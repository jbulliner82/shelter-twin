// Tests of site/ledger.js. Usage: node src/test_ledger.cjs
const path = require("node:path");
const assert = require("node:assert");
const { createLedger, memoryStorage } = require(path.join(__dirname, "..", "site", "ledger.js"));

const PRICES = { vaccination: 50, deworming: 5, sterilization: 180, food: 147 };
const catalog = (animalId, item) => {
  if (item === "twin_card") return { price: 10, label: "Twin card", repeatable: true };
  if (animalId < 1 || animalId > 300 || !(item in PRICES)) return null;
  if (animalId === 7 && item === "vaccination") return null;          // animal 7 is already vaccinated
  return { price: PRICES[item], label: item };
};
let clock = 1000, n = 0;
const fresh = (extra = {}) => createLedger({ storage: memoryStorage(), catalog, now: () => clock, ...extra });
const results = [];
const test = (name, fn) => { try { fn(); results.push([name, "pass"]); } catch (e) { results.push([name, "FAIL: " + e.message]); } };

test("a started checkout does not mark the item funded", () => {
  const L = fresh(); const c = L.start([{ animalId: 1, item: "vaccination" }]);
  assert.ok(c.ok); assert.strictEqual(c.tx[0].state, "started"); assert.strictEqual(L.isFunded(1, "vaccination"), false);
});
test("only a payment event with the right amount confirms", () => {
  const L = fresh(); const c = L.start([{ animalId: 1, item: "vaccination" }]);
  assert.strictEqual(L.confirm({ checkoutId: c.checkoutId, paid: true, amount: 1 }).error, "amount_mismatch");
  assert.strictEqual(L.confirm({ checkoutId: c.checkoutId, paid: false, amount: 50 }).error, "bad_event");
  assert.strictEqual(L.isFunded(1, "vaccination"), false);
  assert.ok(L.confirm({ checkoutId: c.checkoutId, paid: true, amount: 50 }).ok);
  assert.strictEqual(L.isFunded(1, "vaccination"), true);
});
test("a confirmed item cannot be started again", () => {
  const L = fresh(); const c = L.start([{ animalId: 1, item: "deworming" }]); L.confirm({ checkoutId: c.checkoutId, paid: true, amount: 5 });
  assert.strictEqual(L.start([{ animalId: 1, item: "deworming" }]).error, "already_funded");
});
test("two visitors pay for the same item: the second is refunded at once", () => {
  const L = fresh(); const a = L.start([{ animalId: 2, item: "sterilization" }]); const b = L.start([{ animalId: 2, item: "sterilization" }]);
  assert.ok(a.ok && b.ok);
  assert.strictEqual(L.confirm({ checkoutId: a.checkoutId, paid: true, amount: 180 }).confirmed.length, 1);
  const r = L.confirm({ checkoutId: b.checkoutId, paid: true, amount: 180 });
  assert.strictEqual(r.confirmed.length, 0); assert.strictEqual(r.refunded.length, 1);
  assert.strictEqual(r.refunded[0].state, "refund_pending");
  assert.strictEqual(L.totals(2).confirmed, 180); assert.strictEqual(L.totals(2).refund_pending, 180); assert.strictEqual(L.totals(2).refunded, 0);
  assert.ok(L.confirmRefund({ txId: r.refunded[0].id, refunded: true }).ok);
  assert.strictEqual(L.totals(2).refunded, 180); assert.strictEqual(L.totals(2).refund_pending, 0);
});
test("a refund is pending until the provider confirms it, and cannot be confirmed twice or from nothing", () => {
  const L = fresh(); const c = L.start([{ animalId: 8, item: "food" }]); const r = L.confirm({ checkoutId: c.checkoutId, paid: true, amount: 147 });
  const id = r.confirmed[0].id;
  assert.strictEqual(L.confirmRefund({ txId: id, refunded: true }).error, "not_pending");
  assert.strictEqual(L.refund(id, "asked").tx.state, "refund_pending");
  assert.strictEqual(L.isFunded(8, "food"), false);
  assert.strictEqual(L.confirmRefund({ txId: id, refunded: false }).error, "bad_event");
  assert.ok(L.confirmRefund({ txId: id, refunded: true }).ok);
  assert.strictEqual(L.confirmRefund({ txId: id, refunded: true }).error, "not_pending");
  assert.strictEqual(L.list()[0].state, "refunded");
});
test("a checkout cannot be confirmed twice", () => {
  const L = fresh(); const c = L.start([{ animalId: 3, item: "food" }]); L.confirm({ checkoutId: c.checkoutId, paid: true, amount: 147 });
  assert.strictEqual(L.confirm({ checkoutId: c.checkoutId, paid: true, amount: 147 }).error, "already_processed");
  assert.strictEqual(L.totals(3).confirmed, 147);
});
test("a refund frees the item for another sponsor", () => {
  const L = fresh(); const c = L.start([{ animalId: 4, item: "food" }]); const r = L.confirm({ checkoutId: c.checkoutId, paid: true, amount: 147 });
  assert.ok(L.refund(r.confirmed[0].id, "test").ok); assert.strictEqual(L.isFunded(4, "food"), false);
  assert.strictEqual(L.refund(r.confirmed[0].id).error, "not_refundable"); assert.ok(L.start([{ animalId: 4, item: "food" }]).ok);
});
test("ids are unique", () => {
  const L = fresh({ maxAttempts: 1000 }); const ids = new Set();
  for (let i = 1; i <= 200; i++) { const c = L.start([{ animalId: i, item: "food" }]); ids.add(c.checkoutId); ids.add(c.tx[0].id); }
  assert.strictEqual(ids.size, 400);
});
test("the price comes from the catalog, not the caller", () => {
  const L = fresh(); const c = L.start([{ animalId: 5, item: "vaccination", amount: 0.01, price: 0.01 }]);
  assert.strictEqual(c.tx[0].amount, 50); assert.strictEqual(c.total, 50);
});
test("items not on the animal's care list, unknown animals and odd input are refused", () => {
  const L = fresh({ maxAttempts: 1000 });
  assert.strictEqual(L.start([{ animalId: 7, item: "vaccination" }]).error, "unknown_item");
  assert.strictEqual(L.start([{ animalId: 9999, item: "food" }]).error, "unknown_item");
  assert.strictEqual(L.start([{ animalId: 1, item: "gold_collar" }]).error, "unknown_item");
  assert.strictEqual(L.start([{ animalId: "1", item: "food" }]).error, "bad_request");
  assert.strictEqual(L.start([{ animalId: 1.5, item: "food" }]).error, "bad_request");
  assert.strictEqual(L.start([{ animalId: 1, item: "x".repeat(41) }]).error, "bad_request");
  assert.strictEqual(L.start([]).error, "bad_request");
  assert.strictEqual(L.start("food").error, "bad_request");
  assert.strictEqual(L.start([{ animalId: 1, item: "food" }, { animalId: 1, item: "food" }]).error, "bad_request");
  assert.strictEqual(L.start([1, 2, 3, 4, 5].map((i) => ({ animalId: i, item: "food" }))).error, "bad_request");
  assert.strictEqual(L.list().length, 0);
});
test("rate limit: the 6th attempt inside a minute is refused, and allowed again after the minute", () => {
  const L = fresh(); clock = 5000;
  for (let i = 1; i <= 5; i++) assert.ok(L.start([{ animalId: 10 + i, item: "food" }]).ok, "attempt " + i);
  assert.strictEqual(L.start([{ animalId: 20, item: "food" }]).error, "rate_limited");
  clock += 61000; assert.ok(L.start([{ animalId: 20, item: "food" }]).ok);
});
test("refused attempts also count toward the rate limit", () => {
  const L = fresh(); clock = 200000;
  for (let i = 0; i < 5; i++) L.start([{ animalId: 1, item: "gold_collar" }]);
  assert.strictEqual(L.start([{ animalId: 1, item: "food" }]).error, "rate_limited");
});
test("the twin card can be bought more than once", () => {
  const L = fresh(); clock = 400000;
  for (let i = 0; i < 2; i++) { const c = L.start([{ animalId: 1, item: "twin_card" }]); assert.ok(L.confirm({ checkoutId: c.checkoutId, paid: true, amount: 10 }).ok); }
  assert.strictEqual(L.totals().confirmed, 20);
});
test("the ledger survives a reload and a reset empties it", () => {
  const storage = memoryStorage(); clock = 600000;
  const A = createLedger({ storage, catalog, now: () => clock }); const c = A.start([{ animalId: 30, item: "food" }]); A.confirm({ checkoutId: c.checkoutId, paid: true, amount: 147 });
  const B = createLedger({ storage, catalog, now: () => clock }); assert.strictEqual(B.isFunded(30, "food"), true);
  B.reset(); assert.strictEqual(createLedger({ storage, catalog }).list().length, 0);
});
test("damaged storage starts empty instead of crashing", () => {
  const storage = memoryStorage(); storage.setItem("sheltertwin-ledger-v1", "{not json");
  assert.strictEqual(createLedger({ storage, catalog }).list().length, 0);
});

for (const [name, r] of results) console.log((r === "pass" ? "pass  " : "FAIL  ") + name + (r === "pass" ? "" : "  -> " + r));
const failed = results.filter((r) => r[1] !== "pass").length;
console.log(`${results.length - failed} of ${results.length} ledger tests passed`);
process.exit(failed ? 1 : 0);
