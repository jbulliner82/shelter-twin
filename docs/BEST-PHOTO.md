# "Best photo" picker: tested, not shipped (2026-12-31)

**Idea.** Use the embedding the site already computes to tell a visitor (as the paid extra) or a rescuer which of
their photos to lead with, by predicting the Pawpularity score: PetFinder.my's own measure of how much attention a
listing photo drew.

**Rule, written into `src/best_photo.py` before any result:** ship only if the picker beats the best simple rule at
choosing the rescuer's own cover photo among one animal's photos, with the 95% range of the gain above zero.

**Result: not kept. Nothing was built into the site.**

## 1. Predicting the score (9,484 Pawpularity photos, five folds, out of fold)
Folds keep duplicate families together and keep the photos shared with the adoption set in their animal's fold; 428
photos matched to the adoption test table (the gallery's source) were left out.

| Predictor | RMSE (range) | Spearman (range) |
|---|---|---|
| Predict the mean | 20.57 (20.19 to 20.96) | 0 |
| **Ridge head on the frozen embedding** | **17.77** (17.40 to 18.11) | **0.469** (0.451 to 0.487) |
| One-hidden-layer network on the embedding | 17.99 | 0.455 |
| Head + the five measurements | 17.77 | 0.469 |
| Ridge on five measurements (sharpness, brightness, contrast, centre focus, resolution) | 20.52 | 0.062 |
| The twelve human-made flags in the table (face, eyes, near, blur, ...) | 20.57 | 0.018 |
| Sharpness alone / centre focus alone / resolution / contrast / brightness | | 0.053 / 0.039 / 0.026 / 0.010 / 0.008 |

So the head does predict the score, far better than any simple rule (squared error lower by 105 points on average,
range 95 to 115), and at about the level a frozen model is known to reach on this data. "Centre focus" is our
stand-in for subject size, because neither data set has subject boxes.

## 2. The test that matters: within one animal's own photos
9,059 adoption listings with 3 or more photos (50,200 photos, 3,656 rescuers). Each animal is scored by the head
that never saw its fold. Does the top-scored photo equal the rescuer's cover (photo 1)?

| Picker | Picks the cover (range, resampling animals) |
|---|---|
| Chance (1 / number of photos) | 22.5% |
| **Ridge head trained on Pawpularity** | **23.3%** (22.4 to 24.2) |
| Best simple rule: highest contrast | 24.1% (23.2 to 25.0) |
| Sharpest / most pixels / most centre focus | 24.0% / 23.8% / 23.8% |
| Five measurements fitted on Pawpularity | 21.7% |
| Reference only: a head trained on cover choice itself | 38.0% (37.0 to 39.1) |

Gain of the head over the best simple rule: **-0.7 points (-2.0 to +0.5)** resampling animals, the same resampling
rescuers. Over chance: +0.8 points (-0.05 to +1.6). The best simple rule was chosen after seeing this test, which
favours the rules; even so, the honest reading is that neither the head nor any simple rule does much better than
chance at naming the cover.

| Photos in the listing | Animals | Chance | Head | Best simple rule | Gain (range) |
|---|---|---|---|---|---|
| 3 | 2,511 | 33.3% | 34.0% | 34.6% | -0.6 (-3.2 to +2.1) |
| 4 | 1,881 | 25.0% | 25.8% | 26.1% | -0.3 (-3.1 to +2.5) |
| 5 | 2,147 | 20.0% | 20.9% | 22.1% | -1.2 (-3.6 to +1.3) |
| 6 to 9 | 1,598 | 14.4% | 15.5% | 16.2% | -0.7 (-3.3 to +1.9) |
| 10 or more | 922 | 7.7% | 8.4% | 9.7% | -1.3 (-4.0 to +1.4) |

## What this does and does not show
- The cover is also simply the photo the rescuer uploaded first, so "agrees with the cover" measures habit as well as
  quality. The picker disagreeing with rescuers is not proof that it is wrong: in 47% of listings it rates another
  photo more than 5 points above the cover. But we have no outcome that says which of an animal's photos would
  have drawn more attention, so we cannot show it is right either, and that is what a paid feature would need.
- Every Pawpularity photo is itself a cover photo. The head learned what separates popular covers from unpopular
  ones across animals (largely which animal it is), not which of one animal's photos is best.
- The embedding does carry what makes a cover: a head trained on cover choice itself reaches 38%. Shipping that
  would teach visitors to imitate rescuers' upload habits, not to draw attention, so it stays a reference number.
- Tested on the full-precision embedding only; the 8-bit browser copy was not run because the rule was already missed.
- What would settle it: PetFinder.my showing the same animal with different cover photos and counting views.

Files: `src/best_photo.py`, `results/best_photo.json`.
