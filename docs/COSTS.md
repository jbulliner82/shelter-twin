# Cost sheet (measured 2026-12-27; first table and funds section updated 2026-12-31)

Numbers come from `src/cost_sheet.py` (`results/cost_sheet.json`), the browser tests, and a small search benchmark.
"Compressed" is gzip level 6, which is what a host that compresses responses would send; whether a given host
compresses `.onnx`, `.wasm` and `.bin` files was not checked.

## What a visitor downloads
| When | What | Bytes | Compressed |
|---|---|---|---|
| On arrival | Page, styles, scripts, icon | 121,777 (0.12 MB) | 38,896 |
| On the first photo | Runtime (WebAssembly) | 14,873,590 (14.9 MB) | 3,818,700 |
| On the first photo | Model (8-bit DINOv2 ViT-S/14) | 22,397,617 (22.4 MB) | 15,496,518 |
| On the first photo | Gallery index for 300 animals (records, embeddings, look-alike layer, two small checks, prices) | 1,100,335 (1.1 MB) | 977,952 |
| With the results | 6 photos, about 21.5 KB each | 128,872 | 128,872 |
| **First visit, total** | | **38,622,191 (38.6 MB)** | **20,460,938 (20.5 MB)** |

(This table was re-measured on 2026-12-31 after the round 19 page changes; the per-file table further down is from 2026-12-28 and its page files are a few kilobytes smaller.)

- Someone who only looks at the page and leaves downloads 0.1 MB. The 38 MB arrives only after a photo is chosen,
  behind a progress bar that states the size ("One-time download of the matching model: 12 of 37 MB").
- The model is 58% of the first visit and the runtime 39%.

### A smaller model was tried twice and is not shipped (decided 2026-12-28)
**Smaller-model work has stopped. The site ships the 22.4 MB model, with the one-time download bar.**
Both attempts trained a cut-down copy of the model to imitate the full one (`src/distill.py`, graphics card), and
both missed the rule set before training: at 8 bits, the look-alike score on home photos (same breed in the top six,
tuning half) within 0.02 of the full model, and same species within 0.005.

| Attempt | 8-bit file | Same breed (full model 0.261) | Same species (full model 0.980) | One photo, one thread | Kept |
|---|---|---|---|---|---|
| 3 of the 12 blocks, copying the final output only (60 min) | 6.2 MB | 0.041 | 0.809 | 9 ms | no |
| First 6 blocks, also copying inner layers (97 min) | 11.7 MB | 0.228 (0.033 short; 0.02 allowed) | 0.969 (0.011 short; 0.005 allowed) | 18 ms | no |

- The second attempt would have cut the first visit from 38.6 MB to about 27.3 MB (it also needs no separate
  look-alike layer file, 0.6 MB) and was still improving slowly when its time ran out (0.223 to 0.226 over the last
  four epochs). It was not exported to the site, and nothing in the site changed.
- So the first-visit numbers above are the shipped ones. What still lowers the cost without a new model: a host that
  compresses (20.0 MB), and the service worker (repeat visits download nothing).

### Repeat visit (measured 2026-12-28, `src/measure_visits.mjs`, headless Edge, server counting the bytes it sends)
A service worker (`site/sw.js`) keeps the model, runtime, gallery index and photos on the device; the page files are
re-checked with the server each visit.

| Visit | Arrive | Choose a photo | Total |
|---|---|---|---|
| First | 109,501 bytes (7 requests) | 38,527,944 bytes (15 requests) | 38.6 MB |
| Repeat | 0 bytes (6 "not changed" answers) | 0 bytes (2 "not changed" answers) | 0 bytes of content, 8 small checks |
| Third | 0 bytes (5 checks) | 0 bytes (2 checks) | 0 bytes of content |

The test server answers like ordinary static hosting (it sends an ETag and "not changed" when the browser already has
the file). Each check is a few hundred bytes of headers, not counted above.

### Every first-visit file, with and without compression (`src/size_table.mjs`; gzip level 9, brotli quality 11, or 9 for files over 5 MB)
| File | Bytes | gzip | brotli |
|---|---|---|---|
| index.html | 4,282 | 1,673 | 1,303 |
| style.css | 6,564 | 2,022 | 1,694 |
| app.js | 32,773 | 10,204 | 8,977 |
| ledger.js | 7,769 | 2,786 | 2,390 |
| sw.js | 1,829 | 894 | 698 |
| favicon.svg | 522 | 255 | 225 |
| ort.wasm.min.js (runtime loader) | 53,796 | 17,136 | 15,371 |
| ort-wasm-simd-threaded.mjs | 24,738 | 9,216 | 8,138 |
| ort-wasm-simd-threaded.wasm (runtime) | 14,848,852 | 3,827,372 | 2,798,035 |
| dinov2_vits14_int8.onnx (model) | 22,397,617 | 15,034,034 | 15,044,251 |
| gallery.json | 50,519 | 4,572 | 3,339 |
| prices.json | 1,377 | 624 | 515 |
| embeddings.bin | 460,800 | 425,973 | 422,034 |
| projection.bin | 589,824 | 543,135 | 538,270 |
| petcheck.bin + species.bin | 3,080 | 2,996 | 2,907 |
| 6 photos (already compressed) | 130,710 | 130,710 | 130,710 |
| **Total** | **38,615,052 (38.6 MB)** | **20,013,602 (20.0 MB)** | **18,978,857 (19.0 MB)** |

- The runtime compresses well (14.8 MB to 3.8 MB gzip, 2.8 MB brotli). The model does not (22.4 MB to 15.0 MB).
- A smaller runtime build: the onnxruntime-web 1.31.1 package ships four WebAssembly files, and the one used here is
  already the smallest (14.8 MB; the others are 17.9 MB "jspi", 28.7 MB "asyncify" and 29.5 MB "jsep" for WebGPU).
  There is no single-thread-only file in the package. The site already runs it on one thread and ships no WebGPU or
  JSEP file. A cut-down runtime holding only the operators this model needs would have to be built from source; not
  attempted.

## How the gallery grows
| Animals | Embeddings (384 numbers, 4 bytes each = 1,536 bytes per animal) | Records (167 bytes per animal, about 16 compressed) | Search time per photo (one thread, Node) |
|---|---|---|---|
| 300 (now) | 0.46 MB | 0.05 MB | 0.3 ms |
| 1,000 | 1.5 MB | 0.17 MB | under 1 ms |
| 10,000 | 15.4 MB | 1.7 MB | 2.2 ms |
| 100,000 | 153.6 MB | 16.7 MB | 19.2 ms |

- Photos do not grow the first visit: only the 6 shown are fetched.
- 10,000 animals is workable as is (15 MB more), better with 1-byte numbers (3.8 MB; not built).
- 100,000 animals is too much to send to every visitor (154 MB, or 38 MB at 1 byte per number). At that size the
  index should be split (by species and state, sending only the visitor's part) or the search moved to a small server
  that receives only the 384 numbers, never the photo. Searching is not the limit: 19 ms for 100,000.
- Embeddings barely compress (93% of their size).

## Time per photo on this PC (AMD Ryzen 9 9950X 16-Core Processor, 32 threads; the page uses one)
| Step | Time |
|---|---|
| Model start, files already on disk | about 0.3 s |
| One photo in the browser (headless Edge 159, WebAssembly, one thread) | 135 to 190 ms; first photo about 180 to 220 ms |
| The same model outside the browser, one thread | 32 ms |
| A 6000 x 4000 photo, including shrinking | about 0.2 s |
A phone will be several times slower; not measured.

## Funds per 1,000 visitors
The mix comes from the estimated care lists (worked out from the listing records; no rescuer has confirmed them) of the 300 gallery animals at the prices in `site/prices.json`: every animal
gets the same fixed 30 days of food (RM 105 for a dog, RM 60 for a cat; before round 16 food followed the predicted
wait, which let one uncertain number raise both an animal's exposure and the amount asked for it); 58% need spay or
neuter, 40% vaccination, 24% deworming; 2.2 items per animal; mean item RM 85.47 (median RM 60); mean whole list
RM 189.75; all 300 lists together RM 56,925. (Before round 16, with food for the predicted days and the earlier
gallery: mean item RM 108.32, whole list RM 240.10.)

**What is published and what is ours** (sources, dates and exact figures in `docs/BENCHMARKS.md`, all read 2026-12-31):
- Published: the fee. 3% + RM 1.00 per payment is Stripe Malaysia's own listed price for cards and FPX online banking
  (before round 19 this was an assumption; it turned out to be exactly Stripe's price). Cheaper published prices
  exist for online banking: Billplz RM 1.25 flat on its free plan, toyyibPay RM 1.00 flat.
- Published: a reference rate. In M+R Benchmarks 2026 (2025 data, 180 mostly US nonprofits), 1.3% of the website
  visitors of Wildlife/Animal Welfare groups made a donation (1.6% across all groups).
- Ours: the amount (one average item from our estimated care lists, RM 85.47), the scenario rates 0.5%, 1% and 2%,
  and the idea that each sponsor pays once. **No published figure was found for how sponsor-an-animal or item
  appeals convert**, and nobody has measured this page.

| Row | Visitors who sponsor | Sponsors per 1,000 | One average item each: paid in | Stripe fee | Reaches rescuers | Whole list each: paid in | Stripe fee | Reaches rescuers |
|---|---|---|---|---|---|---|---|---|
| Our scenario | 0.5% | 5 | RM 427 | RM 18 | RM 410 | RM 949 | RM 33 | RM 915 |
| Our scenario | 1% | 10 | RM 855 | RM 36 | RM 819 | RM 1,898 | RM 67 | RM 1,831 |
| **Published benchmark** (M+R 2026, Wildlife/Animal Welfare) | 1.3% | 13 | RM 1,111 | RM 46 | **RM 1,065** | RM 2,467 | RM 87 | RM 2,380 |
| Our scenario | 2% | 20 | RM 1,709 | RM 71 | RM 1,638 | RM 3,795 | RM 134 | RM 3,661 |

- The benchmark row borrows only the rate. M+R's visitors include supporters who arrive from a fundraising email
  already meaning to give; a visitor who came to see their pet's look-alike is a different person, so 1.3% is the
  nearest published reference point and not our forecast. M+R's gift sizes (US$ 66 average one-time gift for
  Wildlife/Animal Welfare) are not used: our amounts are the care-list prices.
- With online banking at a flat RM 1.25 (Billplz, free plan) instead of Stripe, the benchmark row would reach
  RM 1,095 instead of RM 1,065.
- These rows are money capacity under the stated guesses, not a forecast. They do not say how much traffic would
  fund every list: sponsors do not pick evenly, each item can be funded once, and the ranking never shows some animals.
- **The item sponsors pick matters more than the rate.** The table uses the average item (RM 85). At the same guessed
  1% (10 sponsors per 1,000 visitors), after Stripe's fee: everyone picks deworming (RM 5): RM 38.50 reaches
  rescuers; vaccination (RM 50): RM 475; spay or neuter for a dog (RM 180): RM 1,736. A 45-fold range. Nobody has
  measured which item people pick.
- Not counted anywhere here: hosting, payment-provider set-up, a rescuer's time to confirm a care list, refunds, support.
- Twin card alone at RM 10: with Stripe's fee, RM 1.30 of every RM 10 goes to the card fee (13%), so it only
  makes sense bundled, or priced higher. At 1% of visitors it brings RM 100 per 1,000 visitors before fees.
- Small items lose most to a fixed fee: deworming at RM 5 would lose RM 1.15 (23%) at Stripe, RM 1.25 (25%) at Billplz's flat rate, RM 1.00 (20%) at toyyibPay's. Bundling small items is sensible whichever provider is used.

## Hosting
- Running cost of the demo: RM 0 for computing. There is no server; the model runs on the visitor's device.
- Free static hosting, GitHub Pages as the example. Its published limits, read on 2026-12-27 at
  https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits : published sites "may be no
  larger than 1 GB"; "a soft bandwidth limit of 100 GB per month"; source repositories "have a recommended limit of
  1 GB". Our site is about 42 MB, so size is fine.
- Bandwidth is the real limit: 100 GB a month is about 2,590 first visits that choose a photo at 38.6 MB each, or
  about 4,890 if the host compresses. A demo for judges fits; a public launch does not.
- The same page says GitHub Pages is "not intended for or allowed to be used as a free web-hosting service to run
  your online business, e-commerce site" and "shouldn't be used for sensitive transactions like sending passwords or
  credit card numbers". So it suits this demo (nothing is sold, no card details) but not a real payment flow, which
  belongs on PetFinder.my's own site in any case.
- For real traffic the model and runtime would sit on PetFinder.my's own file delivery, where 38.6 MB per new
  visitor is ordinary image-site traffic; what that costs them was not estimated.
