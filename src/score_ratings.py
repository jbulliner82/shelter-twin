"""Score the blind rating study. Reads every CSV in a folder (default results/ratings) and the key.

Reports, with 95% ranges from resampling pets: the share of answers that chose the system's match as more alike
(among answers that chose a side, and counting "can't tell" as half), the same for "which would you sponsor",
both by species, and how often two raters agree on the same pet.
Usage: python -I src/score_ratings.py [folder] [key file]
"""
import glob
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
SEED = 2027


def boot_by_trial(df, value, n=2000):
    """Mean of `value` with a 95% range, resampling pets (trials) so several raters on one pet stay together."""
    per = df.groupby("trial")[value].mean().to_numpy()
    if len(per) == 0:
        return None
    b = per[np.random.RandomState(SEED).randint(0, len(per), size=(n, len(per)))].mean(1)
    return [float(per.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, "ratings")
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not files:
        print(f"No rating files in {folder}. Put the downloaded CSV files there.")
        return 1
    key = pd.read_csv(sys.argv[2] if len(sys.argv) > 2 else os.path.join(RES, "rating_key.csv"))
    df = pd.concat([pd.read_csv(f).assign(file=os.path.basename(f)) for f in files], ignore_index=True)
    df = df.drop_duplicates(["rater", "trial"], keep="last").merge(key, on="trial", how="inner")
    side = lambda r, col: r["left"] if r[col] == "left" else r["right"] if r[col] == "right" else None  # noqa: E731
    for q, col in (("alike", "looks_more_alike"), ("sponsor", "would_sponsor")):
        chosen = df.apply(lambda r: side(r, col), axis=1)
        df[f"{q}_system"] = np.where(chosen.isna(), np.nan, (chosen == df.system_photo).astype(float))
        df[f"{q}_system_half"] = df[f"{q}_system"].fillna(0.5)       # "can't tell" or "neither" counted as half
    out = {"files": len(files), "raters": int(df.rater.nunique()), "answers": int(len(df)), "pets_rated": int(df.trial.nunique()),
           "chance": 0.5, "questions": {}}
    for q, col, none in (("alike", "looks_more_alike", "cant_tell"), ("sponsor", "would_sponsor", "neither")):
        d = df[df[f"{q}_system"].notna()]
        r = {"no_side_chosen_share": float((df[col] == none).mean()),
             "system_chosen_among_sides": boot_by_trial(d, f"{q}_system"),
             "system_chosen_counting_no_side_as_half": boot_by_trial(df, f"{q}_system_half"),
             "by_species": {s: boot_by_trial(d[d.true_species == s], f"{q}_system") for s in ("dog", "cat")},
             "by_rater": {str(k): [float(v.mean()), int(len(v))] for k, v in d.groupby("rater")[f"{q}_system"]}}
        out["questions"][q] = r
    both = df[df.alike_system.notna() & df.sponsor_system.notna()]
    out["sponsor_pick_same_as_alike_pick"] = float((both.alike_system == both.sponsor_system).mean()) if len(both) else None
    # agreement between raters on the same pet: do they pick the same animal as more alike?
    pairs = []
    for a, b in itertools.combinations(sorted(df.rater.unique()), 2):
        m = df[df.rater == a].merge(df[df.rater == b], on="trial", suffixes=("_a", "_b"))
        m = m[m.alike_system_a.notna() & m.alike_system_b.notna()]
        if len(m) >= 5:
            agree = float((m.alike_system_a == m.alike_system_b).mean())
            pa, pb = m.alike_system_a.mean(), m.alike_system_b.mean()
            expected = pa * pb + (1 - pa) * (1 - pb)
            pairs.append({"raters": [str(a), str(b)], "pets_in_common": int(len(m)), "agreement": agree,
                          "kappa": float((agree - expected) / (1 - expected)) if expected < 1 else None})
    out["agreement_between_raters"] = pairs
    json.dump(out, open(os.path.join(folder, "rating_scores.json"), "w"), indent=1)
    f3 = lambda v: "n/a" if v is None else f"{v[0]:.3f} ({v[1]:.3f}-{v[2]:.3f})"  # noqa: E731
    print(f"{out['raters']} rater(s), {out['answers']} answers on {out['pets_rated']} pets. Chance is 0.500.")
    for q, label in (("alike", "Which looks more like this pet?"), ("sponsor", "Which would you sponsor?")):
        r = out["questions"][q]
        print(f"{label}\n  chose the system's match (when a side was chosen): {f3(r['system_chosen_among_sides'])}"
              f"\n  counting no-side answers as half: {f3(r['system_chosen_counting_no_side_as_half'])}; no side chosen in {r['no_side_chosen_share']:.1%}"
              f"\n  dogs {f3(r['by_species']['dog'])}; cats {f3(r['by_species']['cat'])}; by rater {r['by_rater']}")
    print("sponsor pick is the same animal as the alike pick:", out["sponsor_pick_same_as_alike_pick"])
    print("agreement between raters:", pairs or "needs two raters with at least 5 pets in common")
    return 0


if __name__ == "__main__":
    sys.exit(main())
