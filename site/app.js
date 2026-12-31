/* Shelter Twin. Plain JavaScript, no build step, no server code.
   The visitor's photo is read, shrunk and embedded in the browser; it is never sent anywhere.
   Sponsorship and payment are SIMULATED in this demo (see ledger.js and docs/PAYMENTS.md).
   Care lists are estimates from the listing record until the animal's rescuer confirms, corrects or rejects each item
   (rescuer.js and rescuer.html, also simulated). */
(function () {
  "use strict";

  var SIZE = 224;                           // model input, pixels per side
  var MAX_FILE_BYTES = 40 * 1024 * 1024;    // input limit: file size
  var MAX_PIXELS = 80 * 1000 * 1000;        // input limit: photo area (80 megapixels)
  var CLOSEST = 3, LONGEST = 3;             // ranking: the 3 closest, then 3 longest waits of the other close matches
  var ORT_DIR = "vendor/onnxruntime-web-1.31.1/";
  var CARE_ITEMS = ["vaccination", "deworming", "sterilization", "food"];
  var state = { session: null, gallery: null, emb: null, proj: null, pet: null, species: null, prices: null, loading: null,
    pending: null, matches: null, lastSpecies: null, visitorPhoto: null, visitorThumb: null, ledger: null, checkout: null, lastSponsored: null };

  function $(id) { return document.getElementById(id); }
  function on(id, type, fn) { var e = $(id); if (e) { e.addEventListener(type, fn); } }
  function show(id, yes) { var e = $(id); if (e) { e.hidden = !yes; } }

  function setStatus(text, isError) {
    var e = $("status");
    if (!e) { return; }
    e.textContent = text || "";
    e.className = isError ? "error" : "";
  }

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) { e.className = cls; }
    if (text !== undefined) { e.textContent = text; }
    return e;
  }

  // ---------- model and data ----------

  async function fetchOk(url, what) {
    var r;
    try { r = await fetch(url); } catch (e) { throw new Error("Could not download " + what + ". Check your connection and reload."); }
    if (!r.ok) { throw new Error("Could not download " + what + " (" + r.status + ")."); }
    return r;
  }

  /* Download a file and report progress. If the connection drops part-way, ask for the rest from where it stopped
     (up to 3 more tries) instead of starting again; if the host answers with the whole file, start over. */
  async function download(url, what, total, onBytes) {
    var chunks = [], got = 0, tries = 0;
    function fail() { return new Error("Could not download " + what + ". Check your connection and choose the photo again."); }
    for (;;) {
      var r;
      try { r = await fetch(url, got ? { headers: { Range: "bytes=" + got + "-" } } : undefined); }
      catch (e) { if (++tries > 3) { throw fail(); } await new Promise(function (ok) { setTimeout(ok, 400 * tries); }); continue; }
      if (!r.ok) { throw new Error("Could not download " + what + " (" + r.status + ")."); }
      if (got && r.status !== 206) { onBytes(-got); chunks = []; got = 0; }      // the host sent the whole file again
      try {
        if (!r.body || !r.body.getReader) {
          var all = new Uint8Array(await r.arrayBuffer());
          chunks.push(all); got += all.length; onBytes(all.length);
        } else {
          var reader = r.body.getReader();
          for (;;) {
            var step = await reader.read();
            if (step.done) { break; }
            chunks.push(step.value); got += step.value.length; onBytes(step.value.length);
          }
        }
      } catch (e) {                                   // dropped in the middle: keep what arrived and ask for the rest
        if (++tries > 3) { throw fail(); }
        await new Promise(function (ok) { setTimeout(ok, 400 * tries); });
        continue;
      }
      if (total && got < total) { if (++tries > 3) { throw fail(); } continue; }   // ended early without an error
      break;
    }
    var out = new Uint8Array(got), at = 0;
    chunks.forEach(function (c) { out.set(c, at); at += c.length; });
    return out.buffer;
  }

  function progressUi(done, total) {
    var box = $("dl");
    if (!box) { return; }
    box.hidden = done >= total;
    $("dl-bar").max = total; $("dl-bar").value = Math.min(done, total);
    $("dl-text").textContent = "One-time download of the matching model: " + Math.round(done / 1e6) + " of " + Math.round(total / 1e6) +
      " MB. It is kept on this device for next time.";
  }

  async function loadModel(modelUrl, sizes) {
    if (typeof ort === "undefined") {
      throw new Error("The matching engine did not load. Reload the page; if it keeps failing, your browser may be blocking scripts.");
    }
    if (typeof WebAssembly !== "object") {
      throw new Error("This browser cannot run the matching model (no WebAssembly). Try a current version of Chrome, Edge, Firefox or Safari.");
    }
    ort.env.wasm.wasmPaths = new URL(ORT_DIR, document.baseURI).href;   // must be a full URL for the module import
    ort.env.wasm.numThreads = 1;   // plain static hosting has no cross-origin isolation, so one thread
    var buf;
    if (sizes && sizes.model_bytes) {          // the page path: both big files fetched here, with a progress bar
      var total = sizes.model_bytes + sizes.runtime_bytes, done = 0;
      var tick = function (n) { done += n; progressUi(done, total); };
      progressUi(0, total);
      var both = await Promise.all([download(modelUrl, "the matching model", sizes.model_bytes, tick),
        download(ORT_DIR + "ort-wasm-simd-threaded.wasm", "the matching engine", sizes.runtime_bytes, tick)]);
      buf = both[0];
      ort.env.wasm.wasmBinary = both[1];
      progressUi(total, total);
    } else {
      buf = await (await fetchOk(modelUrl, "the matching model")).arrayBuffer();
    }
    try {
      return await ort.InferenceSession.create(buf, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    } catch (e) {
      throw new Error("The matching model could not start in this browser. (" + (e && e.message ? e.message : e) + ")");
    }
  }

  async function floats(url, expected) {
    var a = new Float32Array(await (await fetchOk(url, "the animal index")).arrayBuffer());
    if (a.length !== expected) { throw new Error("The animal index is damaged. Reload the page."); }
    return a;
  }

  async function loadData() {
    if (state.gallery) { return; }
    var both = await Promise.all([(await fetchOk("gallery/gallery.json", "the animal list")).json(),
      (await fetchOk("prices.json", "the price list")).json()]);
    state.prices = both[1];
    state.gallery = both[0];
    state.ledger = makeLedger();
  }

  async function ensureLoaded() {
    if (state.session) { return; }
    if (!state.loading) {
      state.loading = (async function () {
        await loadData();
        var g = state.gallery;
        if (g.input_size) { SIZE = g.input_size; }
        var v = g.version ? "?v=" + g.version : "";      // a new build gets new addresses, so cached copies are never stale
        var parts = await Promise.all([
          loadModel(g.model + v, g.downloads),
          floats(g.embeddings + v, g.count * g.dim),
          g.projection ? floats(g.projection.file + v, g.projection.rows * g.projection.cols) : null,
          g.pet_check ? floats(g.pet_check.file + v, g.raw_dim + 1) : null,
          g.species_guess ? floats(g.species_guess.file + v, g.raw_dim + 1) : null
        ]);
        state.emb = parts[1]; state.proj = parts[2]; state.pet = parts[3]; state.species = parts[4];
        state.session = parts[0];
      })();
      state.loading.catch(function () { state.loading = null; });
    }
    await state.loading;
  }

  // ---------- photo to model input ----------

  async function decode(file) {
    if (window.createImageBitmap) {
      try { return await createImageBitmap(file, { imageOrientation: "from-image" }); } catch (e) { /* fall through */ }
    }
    return await new Promise(function (resolve, reject) {
      var url = URL.createObjectURL(file);
      var img = new Image();
      img.onload = function () { URL.revokeObjectURL(url); resolve(img); };
      img.onerror = function () { URL.revokeObjectURL(url); reject(new Error("decode")); };
      img.src = url;
    });
  }

  function canvas(w, h) {
    var c = document.createElement("canvas");
    c.width = w; c.height = h;
    return c;
  }

  /* Centre square of the photo, shrunk to size x size. Large photos are halved step by step first,
     which keeps the result close to a proper area-averaged resize. Returns a canvas. */
  function toSquare(src, size) {
    size = size || SIZE;
    var w = src.width, h = src.height;
    if (!w || !h) { throw new Error("empty"); }
    if (w * h > MAX_PIXELS) { throw new Error("too-large"); }
    var side = Math.min(w, h), sx = Math.floor((w - side) / 2), sy = Math.floor((h - side) / 2);
    var cur = src, cx = sx, cy = sy, cs = side;
    while (cs > size * 2) {
      var next = Math.max(size, Math.floor(cs / 2));
      var c = canvas(next, next), x = c.getContext("2d");
      x.imageSmoothingEnabled = true; x.imageSmoothingQuality = "high";
      x.drawImage(cur, cx, cy, cs, cs, 0, 0, next, next);
      cur = c; cx = 0; cy = 0; cs = next;
    }
    var out = canvas(size, size), ctx = out.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
    ctx.drawImage(cur, cx, cy, cs, cs, 0, 0, size, size);
    return out;
  }

  function canvasToTensorData(c) {
    var px = c.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, SIZE, SIZE).data;
    var n = SIZE * SIZE, data = new Float32Array(3 * n);
    for (var i = 0; i < n; i++) {
      data[i] = px[4 * i] / 255;
      data[n + i] = px[4 * i + 1] / 255;
      data[2 * n + i] = px[4 * i + 2] / 255;
    }
    return data;
  }

  async function embedTensorData(session, data) {
    var out = await session.run({ pixels: new ort.Tensor("float32", data, [1, 3, SIZE, SIZE]) });
    var v = out.embedding.data, norm = 0;
    for (var i = 0; i < v.length; i++) { norm += v[i] * v[i]; }
    norm = Math.sqrt(norm) || 1;
    var e = new Float32Array(v.length);
    for (var j = 0; j < v.length; j++) { e[j] = v[j] / norm; }
    return e;
  }

  async function embedFile(session, file) {
    var bmp = await decode(file);
    var sq, big;
    try { sq = toSquare(bmp); big = toSquare(bmp, 512); } finally { if (bmp.close) { bmp.close(); } }
    return { embedding: await embedTensorData(session, canvasToTensorData(sq)), square: sq, photo: big };
  }

  // ---------- matching ----------

  function linear(w, e) {       // w holds the weights then one bias
    var z = w[e.length];
    for (var i = 0; i < e.length; i++) { z += w[i] * e[i]; }
    return z;
  }
  /* Chance that the photo shows a cat or dog. 1 if no check is shipped. */
  function petScore(e) { return state.pet ? 1 / (1 + Math.exp(-linear(state.pet, e))) : 1; }
  /* "dog" or "cat" for the visitor's photo, or null if not shipped. */
  function guessSpecies(e) { return state.species ? (linear(state.species, e) > 0 ? "dog" : "cat") : null; }

  /* Small linear "looks like" layer; then unit length again. */
  function project(e) {
    var g = state.gallery;
    if (!state.proj) { return e; }
    var rows = g.projection.rows, cols = g.projection.cols, out = new Float32Array(rows), norm = 0;
    for (var r = 0; r < rows; r++) {
      var s = 0, o = r * cols;
      for (var c = 0; c < cols; c++) { s += state.proj[o + c] * e[c]; }
      out[r] = s; norm += s * s;
    }
    norm = Math.sqrt(norm) || 1;
    for (var i = 0; i < rows; i++) { out[i] /= norm; }
    return out;
  }

  /* The 12 closest look-alikes of the visitor's species; show the 3 closest, then the 3 of the other 9 that are
     with the highest predicted chance of still waiting after 100 days. (Showing only those hid most animals with short waits.) */
  function rank(rawEmb) {
    var queryEmb = project(rawEmb);
    var g = state.gallery, emb = state.emb, d = g.dim, sims = [];
    var species = guessSpecies(rawEmb);
    state.lastSpecies = species;
    for (var i = 0; i < g.count; i++) {
      if (species && g.animals[i].species !== species) { continue; }
      var s = 0, o = i * d;
      for (var k = 0; k < d; k++) { s += queryEmb[k] * emb[o + k]; }
      sims.push({ i: i, sim: s });
    }
    sims.sort(function (a, b) { return b.sim - a.sim; });
    var close = sims.slice(0, g.close_k);
    close.forEach(function (c, k) { c.rank = k + 1; });
    var first = close.slice(0, CLOSEST).map(function (c) { c.why = "closest"; return c; });
    var rest = close.slice(CLOSEST).sort(function (a, b) {
      return g.animals[b.i].p_wait100 - g.animals[a.i].p_wait100 || a.rank - b.rank;
    }).slice(0, LONGEST).map(function (c) { c.why = "wait"; return c; });
    var out = [];                      // alternate, so the wait-priority animals are not all at the bottom on a phone
    for (var j = 0; j < Math.max(first.length, rest.length); j++) {
      if (first[j]) { out.push(first[j]); }
      if (rest[j]) { out.push(rest[j]); }
    }
    return out;
  }

  // ---------- prices, care lists and the ledger ----------

  function money(x) { return state.prices.currency_prefix + Math.round(x).toLocaleString("en"); }
  function animalName(a) { return "Rescue " + a.species + " #" + a.id; }
  function animalById(id) { var g = state.gallery; return id >= 1 && id <= g.count ? g.animals[id - 1] : null; }

  /* The estimate, worked out from the listing record alone: [{ item, label, cost, clinic }].
     Food is a fixed number of days for every animal (prices.json); it does not depend on the predicted wait. */
  function estimatedCareList(a) { return ShelterRescuer.estimate(a, state.prices); }

  function rescuerStorage() {
    var storage;
    try { storage = window.localStorage; storage.getItem("x"); } catch (e) { storage = null; }
    return storage || (state.rescuerMemory = state.rescuerMemory || ShelterLedger.memoryStorage());
  }

  /* What a sponsor is shown: the estimate, with the rescuer's decisions applied. Each item carries
     status "confirmed" or "estimated"; items the rescuer rejected are not in the list. */
  function careList(a) {
    return ShelterRescuer.apply(rescuerStorage(), a.id, estimatedCareList(a));
  }

  /* The ledger asks this for every line: is it really on that animal's care list, and at what price? */
  function catalog(animalId, item) {
    var a = animalById(animalId);
    if (!a) { return null; }
    if (item === "twin_card") { return { price: state.prices.twin_card.price, label: state.prices.twin_card.label, repeatable: true }; }
    if (CARE_ITEMS.indexOf(item) < 0) { return null; }
    var hit = careList(a).filter(function (c) { return c.item === item; })[0];
    return hit ? { price: Math.round(hit.cost), label: hit.label } : null;
  }

  function makeLedger() {
    var storage;
    try { storage = window.localStorage; storage.getItem("x"); } catch (e) { storage = null; }   // blocked: keep it in memory
    return ShelterLedger.createLedger({ storage: storage || ShelterLedger.memoryStorage(), catalog: catalog });
  }

  // ---------- cards ----------

  function waitWords(p) {
    if (p >= 0.6) { return "Our estimate: likely to still be waiting after 100 days."; }
    if (p >= 0.35) { return "Our estimate: may still be waiting after 100 days."; }
    return "Our estimate: likely to find a home within 100 days.";
  }

  function ageText(m) {
    if (m < 1) { return "under 1 month"; }
    if (m < 24) { return m + (m === 1 ? " month" : " months"); }
    return Math.floor(m / 12) + " years";
  }

  function sum(items) { return items.reduce(function (a, x) { return a + Math.round(x.cost); }, 0); }

  function moneyLine(items) {
    if (!items.length) { return "This animal's rescuer has said that nothing on the estimated list is needed."; }
    var est = items.filter(function (i) { return i.status !== "confirmed"; });
    var clinic = est.filter(function (i) { return i.clinic; }).map(function (i) { return i.label + " " + money(i.cost); });
    var food = est.filter(function (i) { return !i.clinic; })[0];
    var conf = items.filter(function (i) { return i.status === "confirmed"; }).map(function (i) { return i.label.toLowerCase() + " " + money(i.cost); });
    var parts = [];
    if (clinic.length) { parts.push(clinic.join(", ") + " at SPCA Selangor's published clinic rates"); }
    if (food) { parts.push(food.label.toLowerCase() + " " + money(food.cost) + " at our own estimate (the same " + state.prices.food_days + " days for every animal)"); }
    if (conf.length) { parts.push(conf.join(", ") + " as confirmed by the rescuer (simulated)"); }
    return "Where the money goes: " + parts.join("; ") + ". Each item is paid to this animal's rescuer for that item only. " +
      (est.length ? "Items marked \"estimated from the listing\" are worked out from the listing record; a rescuer would confirm them before any real payment."
        : "Every item on this list has been confirmed by the rescuer (simulated).");
  }

  function card(m) {
    var g = state.gallery, a = g.animals[m.i], name = animalName(a), sp = state.lastSpecies;
    var li = el("li", "card");
    var img = el("img");
    img.src = a.photo; img.alt = "Photo of " + name; img.loading = "lazy"; img.draggable = false;
    img.addEventListener("contextmenu", function (e) { e.preventDefault(); });
    if (m.rank === 1 && state.visitorThumb) {          // the closest match is shown beside the visitor's own photo
      var pair = el("div", "pair"), mine = el("figure"), theirs = el("figure"), you = el("img");
      you.src = state.visitorThumb; you.alt = "Your photo"; you.draggable = false;
      mine.appendChild(you); mine.appendChild(el("figcaption", null, "Your photo"));
      theirs.appendChild(img); theirs.appendChild(el("figcaption", null, "Closest look-alike"));
      pair.appendChild(mine); pair.appendChild(theirs);
      li.appendChild(pair);
    } else {
      li.appendChild(img);
    }
    var body = el("div", "body");
    if (m.rank === 1) { body.appendChild(el("span", "badge", "Closest look-alike")); }
    body.appendChild(el("h3", null, name));
    body.appendChild(el("p", "facts", ageText(a.age_months) + " · vaccinated: " + a.vaccinated + " · dewormed: " + a.dewormed +
      " · sterilized: " + a.sterilized));
    var why = el("p", "why");
    why.appendChild(el("b", null, "Why this match: "));
    why.appendChild(document.createTextNode("similar look" + (sp ? ", same species (" + sp + ")" : "") + "."));
    body.appendChild(why);
    var shown = el("p", "why");
    shown.appendChild(el("b", null, "Why shown: "));
    shown.appendChild(document.createTextNode(m.why === "closest" ? "one of the " + CLOSEST + " closest look-alikes."
      : "a close match with a higher chance of still waiting after 100 days."));
    body.appendChild(shown);
    body.appendChild(el("p", "wait", waitWords(a.p_wait100)));

    var items = careList(a), ul = el("ul", "care"), needed = [];
    items.forEach(function (it) {
      var row = el("li");
      var label = el("span", "label", it.label);
      label.appendChild(el("small", "src " + it.status, it.status === "confirmed" ? "confirmed by the rescuer (simulated)" : "estimated from the listing"));
      row.appendChild(label);
      row.appendChild(el("span", "price", money(it.cost)));
      if (state.ledger.isFunded(a.id, it.item)) {
        row.appendChild(el("span", "chip funded", "Funded"));
      } else if (items.length === 1) {
        needed.push(it);            // a one-item list gets only the large button below, not two buttons for one thing
      } else {
        needed.push(it);
        var b = el("button", "small", "Sponsor");
        b.type = "button";
        b.setAttribute("aria-label", "Sponsor " + it.label + " for " + name);
        b.addEventListener("click", function () { openCheckout(a, [it]); });
        row.appendChild(b);
      }
      ul.appendChild(row);
    });
    body.appendChild(ul);
    body.appendChild(el("p", "price-note", moneyLine(items)));
    if (!items.length) {
      body.appendChild(el("p", "allfunded", "Nothing is needed for this animal right now."));
    } else if (needed.length) {
      var all = el("button", "primary", needed.length === items.length && items.length > 1 ? "Sponsor the whole list · " + money(sum(needed))
        : needed.length > 1 ? "Sponsor what is still needed · " + money(sum(needed)) : "Sponsor " + needed[0].label.toLowerCase() + " · " + money(sum(needed)));
      all.type = "button";
      all.addEventListener("click", function () { openCheckout(a, needed); });
      body.appendChild(all);
    } else {
      body.appendChild(el("p", "allfunded", "Fully funded in this demo. Thank you."));
    }
    var tc = el("button", "link", "Twin card only · " + money(state.prices.twin_card.price));
    tc.type = "button";
    tc.addEventListener("click", function () { openCheckout(a, [{ item: "twin_card", label: state.prices.twin_card.label, cost: state.prices.twin_card.price }]); });
    body.appendChild(tc);
    li.appendChild(body);
    return li;
  }

  function render() {
    var list = $("results"), g = state.gallery, matches = state.matches;
    if (!list || !matches) { return; }
    list.textContent = "";
    matches.forEach(function (m) { list.appendChild(card(m)); });
    var sp = state.lastSpecies, pool = sp ? g.animals.filter(function (a) { return a.species === sp; }).length : g.count;
    $("how").textContent = "From " + pool + " rescue " + (sp ? sp + "s" : "animals") + ": the " + CLOSEST + " closest look-alikes, and " +
      LONGEST + " more close matches with the highest chance of still waiting after 100 days.";
    show("results-section", true);
    renderLedger();
  }

  // ---------- simulated checkout ----------

  function simulatedProviderPays(checkoutId, amount) {
    /* Stands in for the payment provider telling the server "this checkout was paid". On a real site this event
       arrives on the server, signed by the provider; the browser cannot send it. */
    return state.ledger.confirm({ checkoutId: checkoutId, paid: true, amount: amount });
  }

  function openCheckout(a, items) {
    state.checkout = { animal: a, items: items };
    var onlyCard = items.length === 1 && items[0].item === "twin_card";
    $("co-name").textContent = onlyCard ? "Twin card for " + animalName(a) : "Sponsor " + animalName(a);
    var ul = $("co-items");
    ul.textContent = "";
    items.forEach(function (it) {
      var li = el("li");
      li.appendChild(el("span", null, it.label));
      li.appendChild(el("span", null, money(it.cost)));
      ul.appendChild(li);
    });
    $("co-total").textContent = money(sum(items));
    $("co-note").textContent = onlyCard ? "A picture of your pet and its shelter twin to save or share. Free with any sponsorship."
      : "Paid to this animal's rescuer for these items. A twin card to save or share is included free.";
    $("co-result").textContent = ""; $("co-result").className = "";
    show("co-pay", true); show("co-card", false);
    $("co-pay").disabled = false;
    var d = $("checkout");
    if (d.showModal) { d.showModal(); } else { d.setAttribute("open", ""); }
  }

  function pay() {
    var c = state.checkout;
    if (!c) { return; }
    var started = state.ledger.start(c.items.map(function (it) { return { animalId: c.animal.id, item: it.item }; }));
    var out = $("co-result");
    if (!started.ok) { out.textContent = started.message; out.className = "error"; render(); return; }
    var done = simulatedProviderPays(started.checkoutId, started.total);
    if (!done.ok) { out.textContent = done.message; out.className = "error"; render(); return; }
    done.refunded.forEach(function (t) { state.ledger.confirmRefund({ txId: t.id, refunded: true }); });   // the simulated provider returns the money
    var lines = done.confirmed.map(function (t) { return t.label + " " + money(t.amount) + " (transaction " + t.id.slice(0, 8) + ")"; });
    out.className = "ok";
    out.textContent = (done.confirmed.length ? "Simulated payment confirmed: " + lines.join("; ") + ". " : "") +
      (done.refunded.length ? done.refunded.length + " item(s) had just been funded by someone else and were refunded. " : "") +
      "Nothing was charged.";
    state.lastSponsored = { animal: c.animal, labels: done.confirmed.filter(function (t) { return t.item !== "twin_card"; }).map(function (t) { return t.label; }) };
    show("co-pay", false);
    show("co-card", done.confirmed.length > 0);
    render();
    var next = done.confirmed.length > 0 ? $("co-card") : document.querySelector("#checkout button[type=submit]");
    if (next) { next.focus(); }                       // the button just pressed is gone: keep keyboard focus inside the checkout
  }

  // ---------- the demo ledger panel ----------

  function renderLedger() {
    var box = $("ledger-rows");
    if (!box || !state.ledger) { return; }
    var tx = state.ledger.list(), t = state.ledger.totals();
    box.textContent = "";
    tx.slice().reverse().forEach(function (x) {
      var tr = el("tr");
      var a = animalById(x.animalId);
      [x.id.slice(0, 8), a ? animalName(a) : String(x.animalId), x.label, money(x.amount), x.state === "started" ? "started, not paid" : x.state.replace("_", " ")].forEach(function (v) { tr.appendChild(el("td", null, v)); });
      var td = el("td");
      if (x.state === "confirmed") {
        var b = el("button", "small", "Refund");
        b.type = "button";
        b.setAttribute("aria-label", "Refund " + x.label + " for " + (a ? animalName(a) : x.animalId));
        b.addEventListener("click", function () {
          state.ledger.refund(x.id, "refund asked in the demo");
          state.ledger.confirmRefund({ txId: x.id, refunded: true });      // the simulated provider confirms it
          render();
        });
        td.appendChild(b);
      }
      tr.appendChild(td);
      box.appendChild(tr);
    });
    $("ledger-summary").textContent = tx.length ? t.items + " item(s) funded, " + money(t.confirmed) + " confirmed, " + money(t.refunded) + " refunded."
      : "No sponsorships yet.";
    show("ledger", true);
  }

  // ---------- twin card (drawn here, from the visitor's own photo; no rescue photo is used) ----------

  function silhouette(ctx, species, cx, cy, r) {
    ctx.save();
    ctx.fillStyle = "#0b6b5d";
    ctx.beginPath(); ctx.arc(cx, cy + r * 0.12, r * 0.62, 0, Math.PI * 2); ctx.fill();          // head
    if (species === "cat") {                                                                      // pointed ears
      ctx.beginPath();
      ctx.moveTo(cx - r * 0.60, cy - r * 0.10); ctx.lineTo(cx - r * 0.50, cy - r * 0.82); ctx.lineTo(cx - r * 0.10, cy - r * 0.42); ctx.closePath();
      ctx.moveTo(cx + r * 0.60, cy - r * 0.10); ctx.lineTo(cx + r * 0.50, cy - r * 0.82); ctx.lineTo(cx + r * 0.10, cy - r * 0.42); ctx.closePath();
      ctx.fill();
    } else {                                                                                      // floppy ears
      ctx.beginPath(); ctx.ellipse(cx - r * 0.62, cy + r * 0.05, r * 0.22, r * 0.46, 0.35, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.ellipse(cx + r * 0.62, cy + r * 0.05, r * 0.22, r * 0.46, -0.35, 0, Math.PI * 2); ctx.fill();
    }
    ctx.fillStyle = "#ffffff";
    ctx.beginPath(); ctx.arc(cx - r * 0.22, cy + r * 0.02, r * 0.07, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(cx + r * 0.22, cy + r * 0.02, r * 0.07, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.ellipse(cx, cy + r * 0.30, r * 0.10, r * 0.07, 0, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  }

  function siteLink() { return location.origin + location.pathname.replace(/[^/]*$/, ""); }

  function wrapText(ctx, text, x, y, maxW, lineH) {
    var words = text.split(" "), line = "";
    for (var i = 0; i < words.length; i++) {
      var t = line ? line + " " + words[i] : words[i];
      if (ctx.measureText(t).width > maxW && line) { ctx.fillText(line, x, y); line = words[i]; y += lineH; } else { line = t; }
    }
    if (line) { ctx.fillText(line, x, y); }
  }

  function drawTwinCard(animal, sponsoredLabels) {
    var W = 1080, H = 1080, c = canvas(W, H), x = c.getContext("2d");
    x.fillStyle = "#f6f4ef"; x.fillRect(0, 0, W, H);
    x.fillStyle = "#1d2433"; x.font = "700 64px system-ui, 'Segoe UI', sans-serif"; x.textBaseline = "top";
    x.fillText("My pet has a shelter twin", 70, 64);
    var top = 190, box = 440;
    x.save(); roundRect(x, 70, top, box, box, 28); x.clip();
    if (state.visitorPhoto) { x.drawImage(state.visitorPhoto, 70, top, box, box); } else { x.fillStyle = "#e7eaf0"; x.fillRect(70, top, box, box); }
    x.restore();
    roundRect(x, 570, top, box, box, 28); x.fillStyle = "#dff1ec"; x.fill();
    silhouette(x, animal.species, 570 + box / 2, top + box / 2, box * 0.42);
    x.fillStyle = "#5b6577"; x.font = "400 34px system-ui, 'Segoe UI', sans-serif";
    x.fillText("My pet", 70, top + box + 18);
    x.fillText(animalName(animal) + ", from past listings", 570, top + box + 18, box);
    x.fillStyle = "#1d2433"; x.font = "600 44px system-ui, 'Segoe UI', sans-serif";
    var line = sponsoredLabels && sponsoredLabels.length ? "I tried sponsoring: " + sponsoredLabels.join(", ").toLowerCase() : "I found my pet's look-alike among rescue animals";
    wrapText(x, line, 70, top + box + 100, W - 140, 56);
    x.fillStyle = "#5c4400"; x.font = "600 30px system-ui, 'Segoe UI', sans-serif";      // the picture travels without the page, so it says so itself
    roundRect(x, 70, top + box + 216, W - 140, 56, 12); x.fillStyle = "#fff3cd"; x.fill();
    x.fillStyle = "#5c4400";
    x.fillText("Demo only: this sponsorship is simulated. No money was paid.", 90, top + box + 229, W - 180);
    x.fillStyle = "#0b6b5d"; x.font = "600 36px system-ui, 'Segoe UI', sans-serif";
    x.fillText("Find your pet's twin: " + siteLink(), 70, H - 150, W - 140);
    x.fillStyle = "#5b6577"; x.font = "400 28px system-ui, 'Segoe UI', sans-serif";
    x.fillText("Shelter Twin demo. The rescue animal is drawn, not photographed. Records: PetFinder.my starter data.", 70, H - 90, W - 140);
    return c;
  }

  function showTwinCard() {
    var s = state.lastSponsored;
    if (!s) { return; }
    var c = drawTwinCard(s.animal, s.labels);
    var holder = $("twin-holder");
    holder.textContent = "";
    c.className = "twin-canvas";
    c.setAttribute("role", "img");
    c.setAttribute("aria-label", "Twin card: your pet's photo beside a drawing of " + animalName(s.animal));
    holder.appendChild(c);
    state.twinCanvas = c;
    var d = $("checkout");
    if (d && d.open && d.close) { d.close(); }
    show("twin-section", true);
    if ($("twin-note")) { $("twin-note").textContent = ""; }
    $("twin-section").scrollIntoView({ block: "start" });
    if ($("twin-save")) { $("twin-save").focus({ preventScroll: true }); }      // keyboard and screen-reader users land on the card's first button
  }

  function saveTwinCard() {
    if (!state.twinCanvas) { return; }
    state.twinCanvas.toBlob(function (blob) {
      var a = document.createElement("a");
      a.href = URL.createObjectURL(blob); a.download = "shelter-twin-card.png";
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(function () { URL.revokeObjectURL(a.href); }, 5000);
    }, "image/png");
  }

  function shareTwinCard() {
    var note = $("twin-note");
    if (!state.twinCanvas) { return; }
    state.twinCanvas.toBlob(async function (blob) {
      var file = new File([blob], "shelter-twin-card.png", { type: "image/png" });
      try {
        if (navigator.canShare && navigator.canShare({ files: [file] })) {
          await navigator.share({ files: [file], title: "My pet has a shelter twin", url: siteLink() });
          note.textContent = "Shared.";
        } else if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(siteLink());
          note.textContent = "This browser cannot share pictures directly. The link is copied; save the card and attach it.";
        } else {
          note.textContent = "This browser cannot share directly. Save the card and share it with this link: " + siteLink();
        }
      } catch (e) { note.textContent = "Not shared."; }
    }, "image/png");
  }

  // ---------- page wiring ----------

  async function handleFile(file) {
    if (!file) { return; }
    show("results-section", false); show("petcheck", false); show("twin-section", false);
    state.pending = null;
    if (!/^image\//.test(file.type || "")) {
      setStatus("That file is not a picture. Please choose a photo (JPEG, PNG or WebP).", true);
      return;
    }
    if (file.size > MAX_FILE_BYTES) {
      setStatus("That photo is very large (over 40 MB). Please choose a smaller one.", true);
      return;
    }
    try {
      setStatus(state.session ? "Looking for look-alikes…" : "Getting the matching model ready…");
      await ensureLoaded();
      setStatus("Looking for look-alikes…");
      var res;
      try { res = await embedFile(state.session, file); }
      catch (e) {
        setStatus(e && e.message === "too-large" ? "That photo has too many pixels for this page. Please choose a smaller one."
          : "We could not read that picture. Please try a different photo (JPEG, PNG or WebP).", true);
        return;
      }
      state.visitorPhoto = res.photo;
      state.visitorThumb = res.square.toDataURL("image/jpeg", 0.8);        // stays in this page; shown beside the closest match
      var prev = $("preview");
      if (prev) { prev.src = state.visitorThumb; prev.hidden = false; prev.alt = "Your photo"; }
      if ($("drop-text")) { $("drop-text").textContent = "Choose another photo"; }
      if (petScore(res.embedding) < (state.gallery.pet_check ? state.gallery.pet_check.threshold : 0)) {   // pet check BEFORE matching
        state.pending = res.embedding;
        setStatus("");
        show("petcheck", true);
        return;
      }
      state.matches = rank(res.embedding);
      render();
      setStatus("");
    } catch (e) {
      show("dl", false);
      setStatus(e && e.message ? e.message : "Something went wrong. Please reload the page.", true);
    }
  }

  function wire() {
    if ("serviceWorker" in navigator && location.protocol !== "file:" && !/[?&]nosw=1/.test(location.search)) {
      navigator.serviceWorker.register("sw.js").catch(function () { /* the page works without it */ });   // keeps the big files for repeat visits
    }
    var file = $("file"), drop = $("drop");
    if (/[?&]embed=1/.test(location.search)) {
      document.body.classList.add("embed");
      if (window.ResizeObserver && window.parent !== window) {      // tell the host page how tall we are
        new ResizeObserver(function () {
          window.parent.postMessage({ type: "shelter-twin-height", height: Math.ceil(document.body.offsetHeight) + 8 }, "*");
        }).observe(document.body);
      }
    }
    if (file) { file.addEventListener("change", function () { handleFile(file.files[0]); file.value = ""; }); }
    if (drop) {
      ["dragenter", "dragover"].forEach(function (t) { drop.addEventListener(t, function (e) { e.preventDefault(); drop.classList.add("over"); }); });
      ["dragleave", "drop"].forEach(function (t) { drop.addEventListener(t, function (e) { e.preventDefault(); drop.classList.remove("over"); }); });
      drop.addEventListener("drop", function (e) { handleFile(e.dataTransfer.files[0]); });
    }
    on("use-anyway", "click", function () {
      if (!state.pending) { return; }
      show("petcheck", false);
      state.matches = rank(state.pending);
      state.pending = null;
      render();
    });
    window.addEventListener("storage", function (e) {             // the rescuer view in another tab changed a care list
      if (e.key === ShelterRescuer.KEY) { render(); }
    });
    on("co-pay", "click", pay);
    on("co-card", "click", showTwinCard);
    on("twin-save", "click", saveTwinCard);
    on("twin-share", "click", shareTwinCard);
    on("ledger-reset", "click", function () { state.ledger.reset(); state.lastSponsored = null; show("twin-section", false); render(); renderLedger(); });
  }

  // exposed for the self-test page and the screenshots
  window.ShelterTwin = { setSize: function (n) { SIZE = n; }, petScore: petScore, guessSpecies: guessSpecies, loadModel: loadModel,
    embedFile: embedFile, embedTensorData: embedTensorData, toSquare: toSquare, canvasToTensorData: canvasToTensorData,
    handleFile: handleFile, loadData: loadData, catalog: catalog, careList: careList, estimatedCareList: estimatedCareList,
    animalName: animalName, money: money, ageText: ageText, render: render, state: state };

  if (document.readyState === "loading") { document.addEventListener("DOMContentLoaded", wire); } else { wire(); }
})();
