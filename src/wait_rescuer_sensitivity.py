"""How fragile is the "listings by this rescuer" feature if a live site only knows part of a rescuer's eventual total?

The starter data has no dates, so the count used so far is each rescuer's total in the table, including listings made
after the one being scored. This is a sensitivity analysis, NOT a test over time: we pretend that only a share p of a
rescuer's other listings existed yet when an animal is scored (seen = 1 + Binomial(total - 1, p), drawn per animal,
seed 2027) and see what happens to the score and to the calibration by rescuer size.

Two ways of training are tried for each p:
  A. "trained on totals": the shipped way (training rows carry the full count), scoring rows carry the thinned count.
  B. "trained on thinned": training rows carry counts thinned the same way, so training and scoring agree.
p = 1 is the result of record; p = 0 means every animal looks like a first listing.
Usage: python -I src/wait_rescuer_sensitivity.py
"""
import csv
import datetime
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_a as B  # noqa: E402
import wait_v2 as W  # noqa: E402
from wait_rescuer import count_within  # noqa: E402

RES, ROOT = B.RES, B.ROOT
SHARES = (1.0, 0.75, 0.5, 0.25, 0.0)


def main():
    t0 = time.time()
    tr = pd.read_csv(os.path.join(ROOT, "data", "petfinder-adoption-prediction", "train", "train.csv"))
    tr = tr.merge(pd.read_csv(os.path.join(RES, "folds_v2.csv"))[["PetID", "fold"]], on="PetID", validate="one_to_one")
    y, fold = tr.AdoptionSpeed.to_numpy(), tr.fold.to_numpy()
    y4 = (y == 4).astype(int)
    Xtab = tr.drop(columns=B.DROP + ["fold"]).copy()
    for c in B.CATS:
        Xtab[c] = Xtab[c].astype("category")
    M = W.animal_mean_embeddings(tr.PetID)
    total = tr.RescuerID.map(tr.RescuerID.value_counts()).to_numpy()
    rng = np.random.default_rng(2027)
    u = {p: rng.random(len(tr)) for p in SHARES}          # one fixed draw per share, so both training ways see the same thinning

    def thin(counts, p):
        """seen = 1 + Binomial(count - 1, p), using the fixed uniform draw as the quantile."""
        from scipy.stats import binom
        return 1 + binom.ppf(u[p], np.maximum(counts - 1, 0).astype(int), p) if 0 < p < 1 else (counts if p == 1 else np.ones_like(counts))

    names = ["no count"] + [f"A trained on totals, scored at p={p}" for p in SHARES] + [f"B trained on thinned, scored at p={p}" for p in SHARES if p < 1]
    oof = {n: np.zeros((len(tr), 5)) for n in names}
    pred = {n: np.zeros(len(tr), int) for n in names}
    per = {n: [] for n in names}
    for k in range(5):
        trm, vam = fold != k, fold == k
        tri, vai = np.where(trm)[0], np.where(vam)[0]
        base = pd.concat([Xtab, W.pca_block(M, trm)[0]], axis=1)
        ctr = count_within(tr.RescuerID, trm)             # totals among the training rows
        cva = count_within(tr.RescuerID, vam)             # totals among the scoring rows

        def run(name, train_counts, score_counts):
            X = base.copy()
            if train_counts is not None:
                c = np.full(len(tr), np.nan); c[trm] = train_counts[trm]; c[vam] = score_counts[vam]
                X["rescuer_listings"] = c
            m = getattr(run, "model", None)
            if m is None or name.startswith(("no count", "B")) or name.endswith("p=1.0"):
                m = lgb.LGBMClassifier(**{**B.PARAMS, "n_estimators": 400}).fit(X.iloc[tri], y[tri])
                if name.startswith("A"):
                    run.model = m
            P = m.predict_proba(X.iloc[vai])
            oof[name][vai] = P
            pred[name][vai] = B.classes_from_expected(P @ np.arange(5), y[tri])
            per[name].append(B.metrics(y[vai], pred[name][vai], P[:, 4]))

        run("no count", None, None)
        run.model = None
        for p in SHARES:                                   # A: one model per fold (p=1.0 first), reused for the thinned scoring counts
            run(f"A trained on totals, scored at p={p}", ctr, thin(cva, p))
        for p in SHARES:
            if p < 1:
                run(f"B trained on thinned, scored at p={p}", thin(ctr, p), thin(cva, p))
        print(f"fold {k} done, {(time.time() - t0) / 60:.1f} min", flush=True)

    groups = {"1 listing": total == 1, "2-5": (total >= 2) & (total <= 5), "6-20": (total >= 6) & (total <= 20), "21 and over": total >= 21}
    out = {"note": "sensitivity analysis, not validation over time; seen = 1 + Binomial(total - 1, p) per animal, seed 2027", "variants": {}}
    for n in names:
        r = {m: {"mean": float(np.mean([x[m] for x in per[n]])), "std": float(np.std([x[m] for x in per[n]], ddof=1)),
                 "diff_vs_no_count": float(np.mean([x[m] - b[m] for x, b in zip(per[n], per["no count"])])),
                 "folds_better_than_no_count": int(sum((x[m] < b[m]) if m == "brier_class4" else (x[m] > b[m]) for x, b in zip(per[n], per["no count"])))}
             for m in per[n][0]}
        r["predicted_minus_actual_by_rescuer_total"] = {g: float(oof[n][mk, 4].mean() - y4[mk].mean()) for g, mk in groups.items()}
        out["variants"][n] = r
        print(f"{n:42s} kappa {r['qwk']['mean']:.4f} ({r['qwk']['diff_vs_no_count']:+.4f}, {r['qwk']['folds_better_than_no_count']}/5)  "
              f"pr-auc {r['pr_auc_class4']['mean']:.4f}  brier {r['brier_class4']['mean']:.4f} ({r['brier_class4']['folds_better_than_no_count']}/5)  "
              + "  ".join(f"{g} {v:+.3f}" for g, v in r["predicted_minus_actual_by_rescuer_total"].items()), flush=True)
    out["minutes"] = (time.time() - t0) / 60
    json.dump(out, open(os.path.join(RES, "wait_rescuer_sensitivity.json"), "w"), indent=1)
    with open(os.path.join(RES, "experiments.csv"), "a", newline="") as f:
        w = csv.writer(f)
        for n in names[1:]:
            r = out["variants"][n]
            w.writerow([datetime.date.today().isoformat(), B.code_version(), "wait-time model: rescuer-count sensitivity to a partial listing history (not a time test)",
                        json.dumps({"variant": n}), "qwk (mean of 5 grouped folds, folds_v2.csv)", round(r["qwk"]["mean"], 5),
                        round(out["variants"]["no count"]["qwk"]["mean"], 5), round(out["minutes"], 2),
                        f"brier {r['brier_class4']['mean']:.5f} vs {out['variants']['no count']['brier_class4']['mean']:.5f}; predicted-actual one-listing "
                        f"{r['predicted_minus_actual_by_rescuer_total']['1 listing']:+.3f}, 21+ {r['predicted_minus_actual_by_rescuer_total']['21 and over']:+.3f}"])


if __name__ == "__main__":
    main()
