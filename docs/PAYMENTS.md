# Payments: what the demo does, and how it would run for real

## What is simulated (everything about money)
- No payment is taken anywhere in this project. There is no payment code, no card form and no payment provider.
- "Pretend to pay" calls the ledger directly from the page. In the demo the page plays both roles: the visitor,
  and the payment provider saying "this was paid".
- The ledger is kept in the visitor's own browser (local storage). Each visitor sees only their own sponsorships;
  "Reset demo" empties it. Nothing is shared between visitors, so "funded" in the demo means "funded by you, here".
- Prices for vaccination, deworming and spay or neuter are SPCA Selangor's published clinic rates; food is our own
  estimate, **a fixed 30 days for every animal** (RM 105 for a dog, RM 60 for a cat); the twin card price (RM 10) is
  ours. See `site/prices.json` for the sources. The wait prediction decides only the order of the cards and the
  wording of the wait line; it does not change any amount asked.
- "Paid to this animal's rescuer" describes the intended design. No rescuer is paid by the demo.
- **The care lists are estimates from old records, not confirmed needs.** A record that said "not vaccinated" when the
  listing was made does not prove a vaccination is still outstanding, appropriate now, or priced at RM 50 for that
  rescuer. Every line is therefore marked "estimated from the listing" on the card until the rescuer decides.
- **The rescuer view (`site/rescuer.html`, simulated).** For each estimated line of their animal, the rescuer can
  confirm it, confirm it at a corrected price (whole ringgit, 1 to 2,000), or reject it. A confirmed line is marked
  "confirmed by the rescuer (simulated)" and charged at the rescuer's price; a rejected line is not shown to sponsors
  and the ledger refuses a checkout for it; "Back to estimate" undoes a decision. A line that has already been funded
  is locked. The rescuer cannot add a line that is not on the estimate. Module: `site/rescuer.js`; tests:
  `src/test_rescuer.cjs` (11) and `src/test_rescuer_page.mjs` (30 checks in a browser).
- What the rescuer view does **not** have in the demo: a sign-in (anyone can open any animal), a server (decisions
  live in that browser only, so a decision made on one device is not seen on another), expiry when the animal is
  adopted, proof of expense, or a record of who decided what. No real rescuer has used it.
- The twin card shows a drawing of a dog or cat, not the rescue animal's photo, because the competition's starter
  photos must not be handed out. On PetFinder.my's own site the real listing photo would be used there.

## The ledger module (`site/ledger.js`)
One file with no page code in it, so the same rules can run on a server. Tested by `src/test_ledger.cjs` (15 tests).

| Rule | How the module enforces it |
|---|---|
| Unique transaction ids | `crypto.randomUUID()` for every checkout and every line |
| States | `started` -> `confirmed` -> `refund_pending` -> `refunded`; nothing else. A refund counts as done only when the provider's "refund completed" event arrives (`confirmRefund`) |
| One confirmed sponsorship per item per animal | `start` refuses an item that is already confirmed. If two visitors start the same item before either has paid and both pay, the first payment is confirmed and the second goes to `refund_pending`. So the rule is one FUNDED sponsorship per item; a rare double payment is possible and is returned |
| Prices cannot be set by the visitor | the ledger asks its own catalog for the price of (animal, item) and ignores any amount sent with the request |
| Only real items | the catalog returns nothing for an item that is not on that animal's care list |
| A payment event must match | `confirm` needs `paid: true`, a known checkout id that is still `started`, and the exact total |
| Limits | 1 to 4 lines per checkout; 5 checkout attempts per minute |
| Totals | `totals(animalId)` gives confirmed and refunded amounts per animal or overall |

## How it would sit behind PetFinder.my's own payment account
The ledger moves from the browser to PetFinder.my's server and its storage becomes their database. The page keeps
the same buttons. Only PetFinder.my holds a payment account; we never touch money or card details.

1. The visitor presses Sponsor. The page asks the server to **start** a checkout for (animal, item). The server runs
   `start`: it checks the item is on the care list and still unfunded, takes the price from its own price list,
   records `started`, and creates a payment with the payment provider for exactly that amount, tagged with the
   checkout id.
2. The visitor pays on the provider's own page or widget. Card details go to the provider only.
3. The provider sends PetFinder.my's server a signed "payment succeeded" event. The server checks the signature,
   then runs `confirm` with the checkout id and the amount the provider reports. **Only this event can mark an item
   funded. The browser cannot send it**, and a visitor returning to a "thank you" page changes nothing by itself.
4. If the item was funded by someone else in the meantime, `confirm` marks the line `refund_pending` and the server
   asks the provider to refund it; the line becomes `refunded` only when the provider confirms. To make double
   payments rarer still, the server can hold an item for a few minutes once a checkout for it has started.
5. The page reads item status (funded or still needed) from the server, so every visitor sees the same state and two
   visitors are not asked for the same vaccination.
6. Payout to the rescuer for that item follows PetFinder.my's own process. A sensible rule is to release the money
   against proof (a clinic receipt for the vaccination), and to refund or re-assign if the animal is adopted first.

Not covered by the tests and needed on a real server: database concurrency, several tabs at once, the provider
sending the same event twice, interrupted checkouts, reconciliation with the provider's balance, partial payments,
chargebacks, and rescuer payouts.

What a real deployment still has to decide (not built here): which payment provider and its fees, receipts and tax,
refund policy and time limits, how rescuers are verified and paid, what happens to food money when an animal is
adopted early, and records for audit.

## Reasons a visitor might pay
- It is concrete and small: one named item for one animal at a published clinic price, not a general donation.
- It is personal: the animal looks like the visitor's own pet.
- It shows what is already covered, so the money visibly fills a gap.
- The twin card gives something to keep or share (free with a sponsorship, or RM 10 alone).
None of this has been tested with real visitors.
