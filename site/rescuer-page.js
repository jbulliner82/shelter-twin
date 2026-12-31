/* The simulated rescuer view: confirm, correct or reject each estimated care item of one animal.
   Decisions go to this browser's storage (rescuer.js); the visitor page reads them from there. Nothing is sent anywhere. */
(function () {
  "use strict";
  var state = { gallery: null, prices: null, animal: null, storage: null, ledger: null };
  function $(id) { return document.getElementById(id); }
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) { e.className = cls; } if (text !== undefined) { e.textContent = text; } return e; }
  function money(x) { return state.prices.currency_prefix + Math.round(x).toLocaleString("en"); }
  function say(text, isError) { var m = $("r-msg"); m.textContent = text || ""; m.className = isError ? "error" : ""; }

  function ageText(m) {
    if (m < 1) { return "under 1 month"; }
    if (m < 24) { return m + (m === 1 ? " month" : " months"); }
    return Math.floor(m / 12) + " years";
  }

  function draw() {
    var a = state.animal, box = $("r-items");
    var act = document.activeElement, keep = null;          // the table is redrawn: remember which line and button had the keyboard focus
    if (act && box.contains(act) && act.closest("tr")) { keep = { item: act.closest("tr").getAttribute("data-item"), cls: act.className }; }
    box.textContent = "";
    var mine = ShelterRescuer.get(state.storage, a.id);
    ShelterRescuer.estimate(a, state.prices).forEach(function (it) {
      var d = mine[it.item], funded = state.ledger.isFunded(a.id, it.item);
      var tr = el("tr");
      tr.setAttribute("data-item", it.item);
      tr.appendChild(el("td", null, it.label));
      tr.appendChild(el("td", null, money(it.cost)));
      var priceTd = el("td"), input = el("input");
      input.type = "number"; input.min = "1"; input.max = String(ShelterRescuer.MAX_PRICE); input.step = "1";
      input.value = String(d && d.price !== undefined ? d.price : Math.round(it.cost));
      input.setAttribute("aria-label", "Your price for " + it.label + ", in ringgit");
      input.disabled = funded;
      priceTd.appendChild(input);
      tr.appendChild(priceTd);
      var st = d ? d.state : "estimated";
      tr.appendChild(el("td", "state " + st, funded ? "funded in this demo" : st === "confirmed" ? "confirmed" + (d.price !== undefined ? " at " + money(d.price) : "")
        : st === "rejected" ? "rejected: hidden from sponsors" : "estimated from the listing"));
      var acts = el("td", "acts");
      function button(text, cls, fn) {
        var b = el("button", cls, text);
        b.type = "button"; b.disabled = funded;
        b.addEventListener("click", fn);
        acts.appendChild(b);
      }
      button("Confirm", "small confirm", function () {
        var v = Number(input.value), decision = { state: "confirmed" };
        if (!(input.value !== "" && v === Math.round(it.cost))) { decision.price = v; }      // only a changed price is stored
        var r = ShelterRescuer.decide(state.storage, a.id, it.item, decision);
        say(r.ok ? "Saved: " + it.label + " confirmed." : r.message, !r.ok);
        if (r.ok) { draw(); }
      });
      button("Reject", "small reject", function () {
        var r = ShelterRescuer.decide(state.storage, a.id, it.item, { state: "rejected" });
        say(r.ok ? "Saved: " + it.label + " rejected. Sponsors will not see it." : r.message, !r.ok);
        if (r.ok) { draw(); }
      });
      if (d) {
        button("Back to estimate", "small undo", function () {
          var r = ShelterRescuer.decide(state.storage, a.id, it.item, null);
          say(r.ok ? "Saved: " + it.label + " is back to the estimate." : r.message, !r.ok);
          if (r.ok) { draw(); }
        });
      }
      tr.appendChild(acts);
      box.appendChild(tr);
    });
    if (keep) {
      var row = box.querySelector('tr[data-item="' + keep.item + '"]');
      var same = row && Array.prototype.filter.call(row.querySelectorAll("button, input"), function (b) { return b.className === keep.cls && !b.disabled; })[0];
      var back = same || (row && row.querySelector("button:not([disabled]), input:not([disabled])"));
      if (back) { back.focus(); }
    }
  }

  function open(id) {
    var g = state.gallery;
    if (!(Math.floor(id) === id && id >= 1 && id <= g.count)) { say("Choose a number from 1 to " + g.count + ".", true); $("r-animal").hidden = true; return; }
    var a = state.animal = g.animals[id - 1];
    $("r-photo").src = a.photo; $("r-photo").alt = "Photo of rescue " + a.species + " #" + a.id;
    $("r-name").textContent = "Rescue " + a.species + " #" + a.id;
    $("r-facts").textContent = ageText(a.age_months) + " · vaccinated: " + a.vaccinated + " · dewormed: " + a.dewormed + " · sterilized: " + a.sterilized;
    $("r-animal").hidden = false;
    say("");
    draw();
  }

  async function start() {
    try { state.storage = window.localStorage; state.storage.getItem("x"); } catch (e) { state.storage = ShelterLedger.memoryStorage(); }
    state.ledger = ShelterLedger.createLedger({ storage: state.storage, catalog: function () { return null; } });   // read-only use: which items are funded
    try {
      state.gallery = await (await fetch("gallery/gallery.json")).json();
      state.prices = await (await fetch("prices.json")).json();
    } catch (e) { $("r-range").textContent = "Could not load the animal list. Reload the page."; return; }
    $("r-id").max = String(state.gallery.count);
    $("r-range").textContent = "1 to " + state.gallery.count;
    $("r-form").addEventListener("submit", function (e) { e.preventDefault(); open(Number($("r-id").value)); });
    $("r-photo").addEventListener("contextmenu", function (e) { e.preventDefault(); });
    window.addEventListener("storage", function () { if (state.animal) { draw(); } });      // a sponsor funded something in another tab
    var m = /[?&]animal=(\d+)/.exec(location.search);
    if (m) { $("r-id").value = m[1]; open(Number(m[1])); }
    window.ShelterRescuerPage = { open: open, state: state };
  }

  if (document.readyState === "loading") { document.addEventListener("DOMContentLoaded", start); } else { start(); }
})();
