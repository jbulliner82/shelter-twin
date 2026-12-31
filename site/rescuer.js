/* Rescuer decisions about care items (simulated). Used by the visitor page, the rescuer view and the tests.

   A care list starts as an estimate worked out from the listing record. The animal's rescuer can, for each item:
     confirm it (optionally with a corrected price), or reject it (it is then not shown to sponsors).
   An item with no decision stays "estimated from the listing".
   In this demo the decisions are kept in the browser's own storage and there is no sign-in. On a real site they would be
   kept on the server and only the animal's rescuer could change them. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) { module.exports = factory(); } else { root.ShelterRescuer = factory(); }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  var KEY = "sheltertwin.rescuer.v1";
  var ITEMS = ["vaccination", "deworming", "sterilization", "food"];
  var STATES = ["confirmed", "rejected"];
  var MAX_PRICE = 2000;                    // a rescuer cannot set a price above this (whole ringgit)

  function read(storage) {
    var raw;
    try { raw = JSON.parse(storage.getItem(KEY) || "{}"); } catch (e) { raw = {}; }       // damaged storage: start empty
    var clean = {};
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) { return clean; }
    Object.keys(raw).forEach(function (id) {
      var per = raw[id];
      if (!/^[1-9][0-9]{0,5}$/.test(id) || !per || typeof per !== "object") { return; }
      Object.keys(per).forEach(function (item) {
        var d = per[item];
        if (ITEMS.indexOf(item) < 0 || !d || STATES.indexOf(d.state) < 0) { return; }
        var out = { state: d.state };
        if (d.state === "confirmed" && d.price !== undefined && d.price !== null) {
          if (!validPrice(d.price)) { return; }
          out.price = d.price;
        }
        (clean[id] = clean[id] || {})[item] = out;
      });
    });
    return clean;
  }

  function validPrice(p) { return typeof p === "number" && isFinite(p) && Math.floor(p) === p && p >= 1 && p <= MAX_PRICE; }

  function write(storage, all) {
    try { storage.setItem(KEY, JSON.stringify(all)); return true; } catch (e) { return false; }
  }

  /* decision: { state: "confirmed", price?: whole ringgit } | { state: "rejected" } | null (back to the estimate) */
  function decide(storage, animalId, item, decision) {
    if (!(typeof animalId === "number" && Math.floor(animalId) === animalId && animalId >= 1)) { return { ok: false, error: "bad_animal", message: "Unknown animal." }; }
    if (ITEMS.indexOf(item) < 0) { return { ok: false, error: "bad_item", message: "That is not a care item." }; }
    var all = read(storage), id = String(animalId);
    if (decision === null) {
      if (all[id]) { delete all[id][item]; if (!Object.keys(all[id]).length) { delete all[id]; } }
    } else {
      if (!decision || STATES.indexOf(decision.state) < 0) { return { ok: false, error: "bad_state", message: "Choose confirm or reject." }; }
      var out = { state: decision.state };
      if (decision.state === "confirmed" && decision.price !== undefined && decision.price !== null) {
        if (!validPrice(decision.price)) { return { ok: false, error: "bad_price", message: "The price must be a whole number of ringgit from 1 to " + MAX_PRICE + "." }; }
        out.price = decision.price;
      }
      (all[id] = all[id] || {})[item] = out;
    }
    return write(storage, all) ? { ok: true } : { ok: false, error: "storage", message: "Could not save in this browser." };
  }

  function get(storage, animalId) { return read(storage)[String(animalId)] || {}; }

  /* Turn an estimated care list into the list a sponsor sees: rejected items are dropped, confirmed ones are marked
     and take the rescuer's price if one was given. Estimated items keep status "estimated". */
  function apply(storage, animalId, items) {
    var mine = get(storage, animalId), out = [];
    items.forEach(function (it) {
      var d = mine[it.item], copy = {};
      Object.keys(it).forEach(function (k) { copy[k] = it[k]; });
      if (d && d.state === "rejected") { return; }
      if (d && d.state === "confirmed") {
        copy.status = "confirmed";
        if (d.price !== undefined) { copy.estimate = it.cost; copy.cost = d.price; }
      } else {
        copy.status = "estimated";
      }
      out.push(copy);
    });
    return out;
  }

  /* The estimate, worked out from the listing record alone: [{ item, label, cost, clinic }].
     Food is a fixed number of days for every animal (prices.food_days); it does not depend on the predicted wait. */
  function estimate(a, prices) {
    var p = prices.items, sp = a.species, items = [], days = prices.food_days;
    if (a.vaccinated === "no") { items.push({ item: "vaccination", label: p.vaccination.label, cost: p.vaccination[sp], clinic: true }); }
    if (a.dewormed === "no") { items.push({ item: "deworming", label: p.deworming.label, cost: p.deworming[sp], clinic: true }); }
    if (a.sterilized === "no") { items.push({ item: "sterilization", label: p.sterilization.label, cost: p.sterilization[sp], clinic: true }); }
    items.push({ item: "food", label: p.food_per_day.label + " for " + days + " days", cost: p.food_per_day[sp] * days, clinic: false });
    return items;
  }

  function clear(storage) { try { storage.removeItem(KEY); } catch (e) { /* nothing kept */ } }

  return { KEY: KEY, ITEMS: ITEMS, MAX_PRICE: MAX_PRICE, read: read, decide: decide, get: get, apply: apply, estimate: estimate, clear: clear };
});
