# Shelter Twin

Choose a photo of your pet. A small model in your browser finds rescue animals that look like it, shows the closest
ones plus close matches with the highest predicted chance of still waiting after 100 days, and lets you sponsor one thing each still needs.
Built for the Kaggle hackathon "PetFinder.my - AI Fur Good".

**Live demo:** https://jbulliner82.github.io/shelter-twin-demo/ (the built site, hosted from its own repository,
`jbulliner82/shelter-twin-demo`; this repository holds the code and no photos).

**Status: a working demo. Sponsorship and payment are simulated; no money moves.**

## What is in it
- **Look-alike search in the browser.** DINOv2 ViT-S/14 (8-bit, 22 MB) runs on the visitor's device through
  onnxruntime-web. The photo is never uploaded. A small trained layer tunes the embedding toward "looks like".
- **Pet check and species guess.** Photos that are not a cat or dog are refused (with a "Use it anyway" button);
  results are limited to the visitor's species.
- **Wait-time model.** LightGBM on the listing's table columns and photo features predicts the chance an animal is
  still waiting after 100 days. (A "listings by this rescuer" feature scored better but was dropped: the data has no
  dates, and when the count was not yet known the feature made the model worse than not having it.)
- **Ranking.** The 3 closest look-alikes and 3 more close matches with the highest predicted chance of still waiting after 100 days, shown alternately.
- **Care lists and simulated sponsorship.** Each animal's list is estimated from its record (vaccination, deworming,
  spay or neuter where the record says "no", at SPCA Selangor's published clinic rates, plus a fixed 30 days of food
  for every animal). Each line is marked "estimated from the listing" until the rescuer decides. A small ledger keeps
  one confirmed sponsorship per item. A "twin card" is drawn in the browser to save or share.
- **Rescuer view (simulated).** `site/rescuer.html`: the animal's rescuer confirms each estimated item, corrects its
  price, or rejects it so that sponsors never see it. The demo has no sign-in; decisions stay in the browser.
- **Demo gallery.** 300 single-animal listings from the adoption test table. Photos with visible writing (captions,
  names, watermarks, date stamps, phone numbers, words on clothing or packaging) were screened out
  (`results/gallery_screen.json` says how).
- **Add-on mode.** One script tag puts the box on another page (`site/embed-example.html`).

## Run the site locally
The site is plain files with no build step. It needs the model and gallery, which are not in the repository (see
"Rebuild"). Then serve the `site` folder with any static file server, for example:

    python -m http.server 8000 --directory site

and open http://localhost:8000/ . Opening `index.html` straight from disk does not work, because browsers block the
model download from `file://` pages.

## Rebuild the gallery and models
Requirements: Python 3.13 with torch, timm, onnx, onnxruntime, lightgbm, scikit-learn, pandas, pillow, imagehash
(`requirements.txt` lists the exact version of every package used);
Node 22 or later for the ledger tests and screenshots; the competition data in `data/`; the Oxford-IIIT Pet photos in
`data/outside/oxford_pets` (images and annotations) for the visitor-style test.

**Folds of record.** Every reported number was measured on one particular split of the data. The files that hold it
contain PetIDs, RescuerIDs and photo file names, so they are not in this repository. `results/folds_of_record.json`
holds no identifier; with it, `src/folds_v2.py` rebuilds exactly that split from the competition data and stops if
the result does not match the published checksum (or if `train.csv` is not the same table). The first-version folds
(`splits.py`) are rebuilt fresh; nothing shipped depends on them.

    python -I src/profile_data.py            # data profile and photo hashes (under a minute)
    python -I src/splits.py                  # folds v1 (only used by the first baseline)
    python -I src/folds_v2.py                # grouped folds: rebuilds the folds of record, checked against a checksum
    python -I src/retrieval_eval.py dinov2_vits14      # downloads DINOv2, exports it to ONNX, full precision and 8-bit (3 minutes)
    python -I src/embed_all.py               # embeds every adoption photo (about 25 minutes on a processor)
    python -I src/hard_test.py               # the query/gallery pairs used by later scripts (3 to 9 minutes)
    python -I src/get_open_images.py         # outside photos for the pet check (Open Images, CC BY 2.0; 730 MB the first time)
    python -I src/visitor_and_petcheck.py    # pet check, species guess, visitor-style test (5 minutes)
    python -I src/attr_head.py               # the "looks like" layer (3 minutes)
    python -I src/build_site_data.py table+photo   # writes site/model and site/gallery

Checked on 2026-12-28 by running exactly these lines in an empty folder holding only `src/`, the site's page files
and the data: about 45 minutes in all on a 16-core desktop with other jobs running. With the fold files of record in
place, every file the site ships (model, gallery index, pet check, look-alike layer) came out byte for byte identical
to ours, and the reported numbers were reproduced exactly. Since then the gallery has changed (photos with visible
writing were screened out, round 16) and the folds are rebuilt from a record file with no identifiers (round 13); the
full empty-folder rebuild has not been repeated with those changes.

`python -I src/rebuild_all.py` runs the same lines in order and stops at the first failure.

Tests:

    node src/test_ledger.cjs                 # 15 ledger tests
    node src/test_rescuer.cjs                # 11 tests of the rescuer decisions (confirm, correct, reject) with the ledger
    node src/test_rescuer_page.mjs PET.jpg   # the rescuer view, the "your photo" tile and fixed food in a browser (headless Edge)
    python -I src/site_test.py               # browser parity and error messages (headless Edge)
    node src/screens.mjs PET.jpg NOT_A_PET.jpg         # whole flow, abuse checks and screenshots (headless Edge)
    python -I src/browser_matrix.py PET.jpg NOT_A_PET.jpg   # three browser engines, two emulated phones, slow and broken connections, keyboard, axe-core (see docs/BROWSER-TESTS.md)

`notebooks/shelter_twin.ipynb` walks through the data checks, the wait-time model and the photo-search tests.
`results/experiments.csv` has every measured result, including the ones that did not work.

## Documents
- `docs/PAYMENTS.md`: what is simulated, the ledger rules, and how it would sit behind PetFinder.my's payment account.
- `docs/SAFEGUARDS.md`: the abuse checks, how each was tested, and what a server would add.
- `docs/COSTS.md`: measured download sizes, growth with gallery size, speed, and funds per 1,000 visitors.
- `docs/BENCHMARKS.md`: the published figures behind the money numbers (donation rates, payment fees in Malaysia), each with its source and the date read.
- `docs/BROWSER-TESTS.md`: three browser engines, two emulated phones, slow and broken connections, keyboard-only use, axe-core.
- `docs/BEST-PHOTO.md`: a "best photo" picker on the same embedding, tested against a rule set in advance and not shipped.
- `LICENSES.md` and `CREDITS.md`: every outside model and dataset, with licence and source.

## Licences and credits
- Code in this repository: Apache 2.0 (`LICENSE`, `NOTICE`).
- Animal photos and records: PetFinder.my starter datasets, used with credit for this competition demo. They are not
  in this repository, and the demo shows only a small, shrunken subset.
- DINOv2 ViT-S/14 (Meta AI Research, Apache 2.0); onnxruntime-web (Microsoft, MIT); Open Images photos (CC BY 2.0)
  for the pet check; Oxford-IIIT Pet (CC BY-SA 4.0) for evaluation only. Details in `CREDITS.md`.

## Limits, stated plainly
- Payments are simulated. The ledger lives in each visitor's browser, so "funded" is not shared between visitors.
- Look-alike quality is modest. **Final test, run once (2026-12-31)** under `docs/FINAL-TEST-PROTOCOL.md`, on 6,190
  Oxford-IIIT Pet photos that nothing in the project had opened, each photo processed alone as the browser does. For
  the 2,024 photos whose breed is named in the gallery (refused photos count as failures): 10.6% of the six animals
  shown share the visitor's breed (DINOv2 as published: 9.4%; random animals of the guessed species: 1.3%), and 59% of
  photos get at least one same-breed animal (as published: 50%; random: 7%).
  - Claim A, better than chance: +52 points (31 to 71 when whole breeds are resampled). Supported.
  - Claim B, the trained layer adds something: +9 points (8 to 11 when photos are resampled). Supported by the dated
    rule, but when whole breeds are resampled the range is -0.4 to +21: only 12 breeds can be scored, so the gain is
    **not shown to hold across breeds**.
  - Claim C, the pet check refuses fewer than 8 in 100 real pets: it refused 5.0% (311 of 6,190). Supported.
  - The 3 closest share the breed 18.6% of the time; the 3 wait-priority ones 2.6%. 286 of the 300 animals were shown
    at least once; the third with the longest predicted waits got 51% of the slots.
  - The photos are pedigree pets from one research dataset. Mixed-breed pets, most pets, have no such measure.
- People: two raters only. Shown the system's match beside a random animal of the same species, blind, the entrant
  judged the match more alike on 92% of 145 decided screens and would sponsor it on 72% of 118. One outside rater, on
  openly licensed stand-in photos (not the demo gallery), judged it more alike on 85% of 39 but would sponsor it on
  only 33% of 33. Both saw the likeness; whether likeness raises sponsoring is **not shown**.
- Earlier numbers on the 999 development photos and on "fold 0" of the starter data guided design choices and are
  development results.
- The care lists are estimates from old listing records. The rescuer view that confirms them is simulated: no real
  rescuer has checked a single list.
- Gallery photos were screened for visible writing by an AI assistant and a text recogniser, not by a person; small
  writing may have been missed. Some photos show people.
- The wait-time model is a rough guide (quadratic weighted kappa about 0.42). It under-states waits for animals from
  one-listing rescuers by 10 points and over-states them for rescuers with 21 or more listings by 8. It is shown in
  words, not percentages.
- A first visit that uses a photo downloads about 38.6 MB (20 MB if the host compresses). A repeat visit downloads
  nothing but small "has this changed?" checks.
- Browser coverage (`docs/BROWSER-TESTS.md`): the whole flow passes in Playwright's Chromium, Firefox and WebKit
  builds at laptop size and as an emulated Pixel 7 and iPhone 15, with a slow connection, an interrupted model
  download, keyboard-only use and axe-core checks (261 of 261 checks after fixes). Not tested: real Safari, real
  phones (speed and memory there are unmeasured), a real screen reader.
- The pet check was not tested on toys, drawings or statues of pets.
- Clinic prices are from one organisation's published rates in one state; food cost is our own estimate, and 30 days
  is our choice, not a measured need.
- Predictions come from past listings in one country and may not hold elsewhere or today.
