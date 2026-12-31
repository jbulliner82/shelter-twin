// Tests of the rescuer decisions module (site/rescuer.js) together with the ledger (site/ledger.js).
// Usage: node src/test_rescuer.cjs
const path = require("node:path");
const R = require(path.join(__dirname, "..", "site", "rescuer.js"));
const L = require(path.join(__dirname, "..", "site", "ledger.js"));
const prices = require(path.join(__dirname, "..", "site", "prices.json"));

let pass = 0, fail = 0;
function test(name, fn) {
  try { fn(); pass++; console.log("pass  " + name); } catch (e) { fail++; console.log("FAIL  " + name + "\n      " + e.message); }
}
function eq(a, b, what) { if (JSON.stringify(a) !== JSON.stringify(b)) { throw new Error((what || "") + " expected " + JSON.stringify(b) + ", got " + JSON.stringify(a)); } }

const dog = { id: 7, species: "dog", vaccinated: "no", dewormed: "no", sterilized: "no", p_wait100: 0.9 };
const cat = { id: 8, species: "cat", vaccinated: "yes", dewormed: "yes", sterilized: "not sure", p_wait100: 0.05 };
const fresh = () => L.memoryStorage();
// the same wiring as the visitor page: the ledger asks the care list (with the rescuer's decisions applied) for every line
function shop(storage, animals) {
  const careList = (a) => R.apply(storage, a.id, R.estimate(a, prices));
  const catalog = (id, item) => {
    const a = animals.find((x) => x.id === id);
    if (!a) return null;
    const hit = careList(a).find((c) => c.item === item);
    return hit ? { price: Math.round(hit.cost), label: hit.label } : null;
  };
  return { careList, ledger: L.createLedger({ storage, catalog }) };
}

test("estimate: items come from the record; food is 30 days for every animal, whatever the predicted wait", () => {
  const d = R.estimate(dog, prices), c = R.estimate(cat, prices);
  eq(d.map((i) => i.item), ["vaccination", "deworming", "sterilization", "food"]);
  eq(c.map((i) => i.item), ["food"]);                               // "not sure" is not "no": nothing is invented
  eq(d[3].label, "Food for 30 days"); eq(d[3].cost, 30 * prices.items.food_per_day.dog);
  eq(c[0].cost, 30 * prices.items.food_per_day.cat);
  eq(R.estimate({ ...dog, p_wait100: 0.01 }, prices)[3].cost, d[3].cost, "food does not follow the wait estimate:");
});

test("with no decision every item is marked estimated", () => {
  const s = fresh();
  eq(R.apply(s, 7, R.estimate(dog, prices)).map((i) => i.status), ["estimated", "estimated", "estimated", "estimated"]);
});

test("confirm marks the item confirmed and keeps the estimated price", () => {
  const s = fresh();
  eq(R.decide(s, 7, "vaccination", { state: "confirmed" }), { ok: true });
  const it = R.apply(s, 7, R.estimate(dog, prices))[0];
  eq([it.status, it.cost], ["confirmed", 50]);
});

test("confirm with a corrected price changes what a sponsor is charged", () => {
  const s = fresh(), { careList, ledger } = shop(s, [dog]);
  eq(R.decide(s, 7, "sterilization", { state: "confirmed", price: 150 }), { ok: true });
  const it = careList(dog).find((i) => i.item === "sterilization");
  eq([it.status, it.cost, it.estimate], ["confirmed", 150, 180]);
  const c = ledger.start([{ animalId: 7, item: "sterilization" }]);
  eq([c.ok, c.total], [true, 150]);
  eq(ledger.confirm({ checkoutId: c.checkoutId, paid: true, amount: 180 }).ok, false, "the old price is refused:");
  eq(ledger.confirm({ checkoutId: c.checkoutId, paid: true, amount: 150 }).ok, true);
});

test("a rejected item is not shown and cannot be sponsored", () => {
  const s = fresh(), { careList, ledger } = shop(s, [dog]);
  eq(R.decide(s, 7, "deworming", { state: "rejected" }), { ok: true });
  eq(careList(dog).map((i) => i.item), ["vaccination", "sterilization", "food"]);
  eq(ledger.start([{ animalId: 7, item: "deworming" }]).ok, false);
  eq(ledger.start([{ animalId: 7, item: "vaccination" }]).ok, true, "other items still work:");
});

test("back to estimate removes the decision", () => {
  const s = fresh();
  R.decide(s, 7, "food", { state: "rejected" });
  eq(R.decide(s, 7, "food", null), { ok: true });
  eq(R.apply(s, 7, R.estimate(dog, prices)).map((i) => i.status), ["estimated", "estimated", "estimated", "estimated"]);
  eq(R.read(s), {});
});

test("decisions for one animal do not touch another", () => {
  const s = fresh();
  R.decide(s, 7, "food", { state: "rejected" });
  eq(R.apply(s, 8, R.estimate(cat, prices)).map((i) => [i.item, i.status]), [["food", "estimated"]]);
});

test("bad input is refused: unknown item, bad state, bad prices, bad animal", () => {
  const s = fresh();
  eq(R.decide(s, 7, "gold_collar", { state: "confirmed" }).error, "bad_item");
  eq(R.decide(s, 7, "twin_card", { state: "confirmed" }).error, "bad_item");
  eq(R.decide(s, 7, "food", { state: "approved" }).error, "bad_state");
  for (const p of [0, -5, 0.5, 2001, 1e9, "50", NaN, Infinity]) eq(R.decide(s, 7, "food", { state: "confirmed", price: p }).error, "bad_price", "price " + p + ":");
  for (const id of [0, -1, 1.5, "7", null]) eq(R.decide(s, id, "food", { state: "confirmed" }).error, "bad_animal", "animal " + id + ":");
  eq(R.read(s), {}, "nothing was saved:");
});

test("damaged or hand-edited storage is cleaned on reading, not trusted", () => {
  const s = fresh();
  s.setItem(R.KEY, "{not json");
  eq(R.read(s), {});
  s.setItem(R.KEY, JSON.stringify({ 7: { food: { state: "confirmed", price: 0.01 }, vaccination: { state: "confirmed", price: 999999 }, deworming: { state: "free" },
    gold_collar: { state: "confirmed" }, sterilization: { state: "confirmed", price: 150 } }, "x": { food: { state: "rejected" } }, 9: "oops" }));
  eq(R.read(s), { 7: { sterilization: { state: "confirmed", price: 150 } } });
  s.setItem(R.KEY, JSON.stringify([1, 2, 3]));
  eq(R.read(s), {});
});

test("a tampered price in storage never reaches the ledger", () => {
  const s = fresh(), { ledger } = shop(s, [dog]);
  s.setItem(R.KEY, JSON.stringify({ 7: { vaccination: { state: "confirmed", price: 0.01 } } }));
  const c = ledger.start([{ animalId: 7, item: "vaccination" }]);
  eq([c.ok, c.total], [true, 50], "the estimate is used:");
});

test("when the rescuer rejects every item the list is empty and nothing can be started", () => {
  const s = fresh(), { careList, ledger } = shop(s, [cat]);
  R.decide(s, 8, "food", { state: "rejected" });
  eq(careList(cat), []);
  eq(ledger.start([{ animalId: 8, item: "food" }]).ok, false);
});

console.log(`${pass} of ${pass + fail} rescuer tests passed`);
process.exit(fail ? 1 : 0);
