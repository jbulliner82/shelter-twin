/* Sponsorship ledger. One small module with no page code in it, so the same rules can run on a server.

   In this demo it is kept in the browser's local storage and "payments" are simulated.
   In production it would sit on the payment account owner's server (see docs/PAYMENTS.md): the browser may only
   START a checkout; only a verified "payment succeeded" event from the payment provider may CONFIRM it.

   Rules it enforces:
   - every transaction has its own unique id and one state: started -> confirmed -> refund_pending -> refunded
     (a refund is only "refunded" once the payment provider says the money went back)
   - one confirmed sponsorship per care item per animal (a second payment for the same item is refunded at once)
   - prices come from the catalog given to the ledger, never from the caller
   - at most `maxLines` lines per checkout, and at most `maxAttempts` checkout attempts per `windowMs`
*/
(function (root) {
  "use strict";

  function memoryStorage() {
    var m = {};
    return { getItem: function (k) { return k in m ? m[k] : null; }, setItem: function (k, v) { m[k] = String(v); },
      removeItem: function (k) { delete m[k]; } };
  }

  function newId() {
    if (typeof crypto !== "undefined" && crypto.randomUUID) { return crypto.randomUUID(); }
    var b = new Uint8Array(16);
    if (typeof crypto !== "undefined" && crypto.getRandomValues) { crypto.getRandomValues(b); }
    else { for (var i = 0; i < 16; i++) { b[i] = Math.floor(Math.random() * 256); } }
    return Array.prototype.map.call(b, function (x) { return ("0" + x.toString(16)).slice(-2); }).join("");
  }

  /* options:
       storage   : { getItem, setItem, removeItem }  (local storage in the demo, a database on a server)
       catalog   : function (animalId, item) -> { price, label, repeatable } or null when that item cannot be bought
       now, id   : clock and id maker (replaceable in tests)
       key, maxLines, maxAttempts, windowMs */
  function createLedger(options) {
    var o = options || {};
    var storage = o.storage || memoryStorage();
    var catalog = o.catalog;
    var now = o.now || function () { return Date.now(); };
    var makeId = o.id || newId;
    var KEY = o.key || "sheltertwin-ledger-v1";
    var MAX_LINES = o.maxLines || 4, MAX_ATTEMPTS = o.maxAttempts || 5, WINDOW = o.windowMs || 60000;

    function load() {
      try {
        var s = JSON.parse(storage.getItem(KEY) || "null");
        if (s && Array.isArray(s.tx) && Array.isArray(s.attempts)) { return s; }
      } catch (e) { /* damaged or unavailable: start empty */ }
      return { tx: [], attempts: [] };
    }
    function save(s) { try { storage.setItem(KEY, JSON.stringify(s)); } catch (e) { /* storage full or blocked */ } }
    function fail(code, message) { return { ok: false, error: code, message: message }; }

    function fundedIn(s, animalId, item) {
      return s.tx.some(function (t) { return t.state === "confirmed" && t.animalId === animalId && t.item === item && !t.repeatable; });
    }

    /* The browser asks to start a checkout for some lines: [{ animalId, item }]. */
    function start(lines) {
      var s = load(), t = now();
      s.attempts = s.attempts.filter(function (a) { return t - a < WINDOW; });
      if (s.attempts.length >= MAX_ATTEMPTS) {
        save(s);
        return fail("rate_limited", "Too many checkout attempts. Please wait a minute and try again.");
      }
      s.attempts.push(t);
      if (!Array.isArray(lines) || lines.length < 1 || lines.length > MAX_LINES) {
        save(s);
        return fail("bad_request", "A checkout holds between 1 and " + MAX_LINES + " items.");
      }
      var seen = {}, made = [], checkoutId = makeId();
      for (var i = 0; i < lines.length; i++) {
        var l = lines[i] || {};
        if (typeof l.animalId !== "number" || !isFinite(l.animalId) || Math.floor(l.animalId) !== l.animalId ||
            typeof l.item !== "string" || l.item.length > 40) { save(s); return fail("bad_request", "That item is not valid."); }
        var c = catalog ? catalog(l.animalId, l.item) : null;
        if (!c || !(c.price > 0)) { save(s); return fail("unknown_item", "That item is not on this animal's care list."); }
        var k = l.animalId + "|" + l.item;
        if (seen[k]) { save(s); return fail("bad_request", "The same item is listed twice."); }
        seen[k] = true;
        if (!c.repeatable && fundedIn(s, l.animalId, l.item)) {
          save(s);
          return fail("already_funded", c.label + " is already funded for this animal.");
        }
        made.push({ id: makeId(), checkoutId: checkoutId, animalId: l.animalId, item: l.item, label: c.label, amount: c.price,
          repeatable: !!c.repeatable, state: "started", startedAt: t });
      }
      s.tx = s.tx.concat(made);
      save(s);
      return { ok: true, checkoutId: checkoutId, tx: made, total: made.reduce(function (a, x) { return a + x.amount; }, 0) };
    }

    /* Called with the payment provider's "payment succeeded" event. In the demo a simulated provider calls it.
       event: { checkoutId, paid: true, amount }  The amount must equal the ledger's own total. */
    function confirm(event) {
      var s = load(), t = now();
      if (!event || event.paid !== true || typeof event.checkoutId !== "string") { return fail("bad_event", "Not a valid payment event."); }
      var mine = s.tx.filter(function (x) { return x.checkoutId === event.checkoutId; });
      if (!mine.length) { return fail("unknown_checkout", "No such checkout."); }
      if (mine.some(function (x) { return x.state !== "started"; })) { return fail("already_processed", "That checkout was already processed."); }
      var total = mine.reduce(function (a, x) { return a + x.amount; }, 0);
      if (typeof event.amount !== "number" || Math.abs(event.amount - total) > 0.005) { return fail("amount_mismatch", "The paid amount does not match."); }
      var confirmed = [], refunded = [];
      mine.forEach(function (x) {
        if (!x.repeatable && fundedIn(s, x.animalId, x.item)) {      // someone else paid for it first: give the money back
          x.state = "refund_pending"; x.refundAskedAt = t; x.reason = "already funded by another sponsor"; refunded.push(x);
        } else { x.state = "confirmed"; x.confirmedAt = t; confirmed.push(x); }
      });
      save(s);
      return { ok: true, confirmed: confirmed, refunded: refunded };
    }

    function refund(txId, reason) {
      var s = load(), x = s.tx.filter(function (y) { return y.id === txId; })[0];
      if (!x) { return fail("unknown_transaction", "No such transaction."); }
      if (x.state !== "confirmed") { return fail("not_refundable", "Only a confirmed sponsorship can be refunded."); }
      x.state = "refund_pending"; x.refundAskedAt = now(); x.reason = String(reason || "refund asked").slice(0, 80);
      save(s);
      return { ok: true, tx: x };
    }

    /* Called with the payment provider's "refund completed" event: { txId, refunded: true }. */
    function confirmRefund(event) {
      var s = load(), x = event && s.tx.filter(function (y) { return y.id === event.txId; })[0];
      if (!event || event.refunded !== true || !x) { return fail("bad_event", "Not a valid refund event."); }
      if (x.state !== "refund_pending") { return fail("not_pending", "That transaction has no refund pending."); }
      x.state = "refunded"; x.refundedAt = now();
      save(s);
      return { ok: true, tx: x };
    }

    function isFunded(animalId, item) { return fundedIn(load(), animalId, item); }
    function list() { return load().tx.slice(); }
    function totals(animalId) {
      var out = { confirmed: 0, refunded: 0, refund_pending: 0, items: 0 };
      load().tx.forEach(function (x) {
        if (animalId !== undefined && x.animalId !== animalId) { return; }
        if (x.state === "confirmed") { out.confirmed += x.amount; out.items += 1; }
        if (x.state === "refunded") { out.refunded += x.amount; }
        if (x.state === "refund_pending") { out.refund_pending += x.amount; }
      });
      return out;
    }
    function reset() { try { storage.removeItem(KEY); } catch (e) { /* nothing to clear */ } }

    return { start: start, confirm: confirm, refund: refund, confirmRefund: confirmRefund, isFunded: isFunded, list: list, totals: totals, reset: reset };
  }

  var api = { createLedger: createLedger, memoryStorage: memoryStorage };
  if (typeof module !== "undefined" && module.exports) { module.exports = api; } else { root.ShelterLedger = api; }
})(typeof self !== "undefined" ? self : this);
