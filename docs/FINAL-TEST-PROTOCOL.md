# Final test protocol (written 2026-12-29, before the test; the test has NOT been run)

One test, run once, on photos that nothing in this project has ever opened. This file fixes what is measured and how
before anyone sees a result. If the protocol has to change, the change and its reason are written here with a date
before the run, never after.

## The photos
- The reserve: the 6,200 Oxford-IIIT Pet photos (CC BY-SA 4.0) listed in the dataset's annotation list that are in
  neither `results/outside/oxford_split.csv` (999 development photos) nor `results/outside/oxford_rating_150.csv`
  (150 rating-study photos). `lookalike.oxford_reserve()` returns them.
- Before the run, by file name only, without opening a photo: write the list to `results/final/reserve_list.csv` with
  a checksum; assert it has no file name in common with the two lists above; count must be 6,200.
- Duplicate check, by code only: perceptual hash of every reserve photo against the 999, the 150, the Open Images
  photos used and the starter photos (the same rule as the folds: 4 bits or fewer). Reserve photos that match are
  left out and counted in the report. No one browses the reserve.
- They are home photos of pedigree cats and dogs from one research dataset. They do not stand for mixed-breed pets or
  for Malaysian homes; the report says so.

## What is frozen before the run
A file `results/final/FROZEN.json` is written first, holding the SHA-256 of each of these and the git commit:
- `site/model/dinov2_vits14_int8.onnx` (the 8-bit model the browser runs)
- `site/gallery/embeddings.bin`, `projection.bin`, `petcheck.bin`, `species.bin`, `gallery.json` (the 300 animals,
  the look-alike layer, the pet check and its threshold, the species guess, the wait numbers)
- the ranking rule in `site/app.js` (12 closest of the guessed species; 3 closest; 3 of the other 9 with the highest
  predicted chance of still waiting after 100 days; ties by closeness)
- the breed mapping used for scoring (`src/lookalike.py`)
- the scoring script itself, `src/final_test.py`, which must be written and tested on the 999 development photos
  before the run and must refuse to run if `results/final/RESULT.json` already exists.
After FROZEN.json is written, nothing in that list changes. If anything must change, the test has not been run yet and
FROZEN.json is written again; once RESULT.json exists the test is spent.

## Systems compared, on the same photos, same gallery, same pet check and species guess
1. Random animals of the guessed species (1,000 draws per photo, averaged).
2. Colour-and-fur rule (the round-11 histogram baseline), same ranking rule.
3. DINOv2 as published (8-bit, no look-alike layer), same ranking rule.
4. Look-alike layer, six closest (no wait priority).
5. **Shelter Twin as shipped**: look-alike layer, three closest plus three priority.

## What is measured
For every system, on **all** reserve photos, with the counts shown:
- photos refused by the pet check; species guessed wrong; photos whose breed is named in the gallery, and not.
- Among photos whose breed is named in the gallery (the only ones a breed measure can score), counting refused photos
  as failures and also reported without them:
  - **Primary measure: share of photos with at least one animal of the pet's breed among the six shown.**
  - Share of the six that are the pet's breed; the same for the three closest and the three priority slots;
    whether the first card is the pet's breed.
- By species, and by breed.
- Exposure under the shipped rule: animals shown at least once out of 300; share of slots going to the third with the
  highest predicted wait.

## Uncertainty
- Paired differences between systems on the same photos, with 95% intervals from 2,000 bootstrap resamples of
  **breeds** (whole breeds resampled, because photos of one breed are not independent), and a second interval from
  resampling photos, both reported.

## What counts as success (decided now)
- **Claim A, "better than chance":** system 5 beats system 1 on the primary measure, breed-bootstrap interval of the
  difference above zero.
- **Claim B, "our layer adds something":** system 5 beats system 3 on the primary measure, breed-bootstrap interval of
  the difference above zero. If the interval includes zero, the write-up says the layer's gain was **not confirmed**
  and the development numbers are no longer quoted as evidence for it.
- **Claim C, "the pet check is fair to real pets":** it refuses fewer than 8 in 100 reserve photos. If more, the
  write-up gives the measured number as a limitation.
- Development estimates for comparison (round 16, 999 development photos, 324 with a breed in the gallery): at least
  one same-breed animal 60% (shipped), 52% (DINOv2 as published), 7% (random); pet check refused 4%.
- Whatever the result, every number above is reported in the write-up's place for final results, including failures.
  No system, threshold, gallery or rule is changed afterwards and still described with these numbers.

## Run once
- When: after the system is frozen for submission (planned for February 2027), by one command:
  `python -I src/final_test.py`. Processor only.
- It writes `results/final/RESULT.json` and a log, then every later run stops with "the final test has been run".
- Not covered by this test and still open: whether people agree the matches look alike (the rating study), whether
  visitors sponsor, whether rescuers confirm the care lists.

## Amendments (each dated, each made before the test is run)
**2026-12-31, after writing the scoring script and a dry run on the 999 development photos only.** The reserve has
not been opened. `src/final_test.py` exists and has three modes: `--dry-run` (development photos, repeatable),
`--freeze` (writes FROZEN.json, repeatable until the real run) and no flag (the real run, once).
1. **Random baseline is computed exactly**, not by 1,000 draws: for six animals drawn without replacement from the
   gallery animals of the guessed species, the chance of at least one of the pet's breed and the expected share are
   closed-form. Reason: it is the value the draws would converge to, with no noise.
2. **Every photo is embedded on its own**, as the browser does. The 8-bit model sets its number ranges per call, so
   a photo embedded inside a batch comes out slightly different. The script also rebuilds the gallery this way and
   stops unless it matches `site/gallery/embeddings.bin`. The development numbers quoted above (60%, 52%) were made
   with batches; one at a time they are 58% (shipped) and 50% (DINOv2 as published), 7% random, pet check refused 3.9%.
3. **Frozen list extended** to `src/leftovers.py` (the colour-and-fur rule), `src/embed_all.py` (photo loading) and
   `results/site_gallery_ids.csv` (which listing is which gallery animal; private).
4. A real run that starts writes `results/final/STARTED.txt` first; if it then fails, the script refuses to start
   again until what happened is written here.
5. **A warning, not a change.** In the dry run, claim B's difference (shipped minus DINOv2 as published, primary
   measure) was +0.086 with an interval of +0.046 to +0.127 when photos are resampled, but -0.031 to +0.207 when whole
   breeds are resampled, because only 12 breeds can be scored. The reserve has more photos but the same 12 breeds, so
   the breed interval will stay wide and claim B may well come out "not confirmed" under the rule as written. The
   rule is left as written. If it is to change, that is a decision to take and date here before the run.

**2026-12-31, later the same day: claim B settled (a project decision). No reserve photo has been
opened.** This replaces the rule for claim B under "What counts as success" and item 5 above. Nothing else changes.
- **The headline claim is A**: Shelter Twin against random animals of the right species (rule unchanged: the
  breed-resampled interval of the difference is above zero).
- **Claim B** (our layer against DINOv2 as published, primary measure) counts as **supported** only if the 95%
  interval of the paired gain is above zero **when photos are resampled**. The write-up must then report the
  breed-resampled interval beside it and state that only 12 breeds can be scored, so the gain is **not shown to hold
  across breeds**.
- If the photo-resampled interval includes zero, the write-up says the layer's gain was **not confirmed**, and the
  development numbers are no longer quoted as evidence for it.
- Reason: with 12 scoreable breeds a breed-resampled interval cannot be narrow whatever the reserve shows; the limit
  is stated instead of hidden. The script prints both intervals; its printed "claims" line is updated to this rule.
- Development numbers, one photo at a time (the browser's way): 58% shipped, 50% DINOv2 as published, 7% random.
