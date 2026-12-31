"""Round 16: can the "listings by this rescuer" feature be trained so that it is safe when a live site knows only part
of a rescuer's eventual total?

Three models, same LightGBM settings and folds of record:
  none     no count feature
  full     trained on each rescuer's total (the model shipped in round 12)
  partial  trained on partial counts: for each training row a share s ~ Uniform(0, 1) of the rescuer's other listings
           is treated as known (count = 1 + Binomial(total - 1, s)); three training draws (seeds 2027, 2028, 2029)
Each is scored with 0%, 50% and 100% of the other listings known at scoring time (count = 1, 1 + Binomial(total - 1, 0.5),
total; the 50% draw is fixed, seed 2027).
Rule set before the run: keep whichever is never worse than "none" and is well calibrated across the
three; if none is, drop the feature.
No dates exist in the data, so this is a sensitivity analysis, not a test over time.
Usage: python -I src/wait_partial_counts.py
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
KNOWN = (0.0, 0.5, 1.0)
TRAIN_SEEDS = (2027, 2028, 2029)


def partial_counts(total, rng):
    """count = 1 + Binomial(total - 1, s), s ~ Uniform(0, 1) drawn per row."""
    return 1 + rng.binomial(np.maximum(total - 1, 0).astype(int), rng.random(len(total)))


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
    total_all = tr.RescuerID.map(tr.RescuerID.value_counts()).to_numpy()
    half = 1 + np.random.default_rng(2027).binomial(np.maximum(total_all - 1, 0).astype(int), 0.5)   # placeholder shape; redrawn per fold below

    models = ["none", "full"] + [f"partial seed {s}" for s in TRAIN_SEEDS]
    keys = [(m, k) for m in models for k in (KNOWN if m != "none" else (None,))]
    oof = {key: np.zeros((len(tr), 5)) for key in keys}
    pred = {key: np.zeros(len(tr), int) for key in keys}
    per = {key: [] for key in keys}
    for k in range(5):
        trm, vam = fold != k, fold == k
        tri, vai = np.where(trm)[0], np.where(vam)[0]
        base = pd.concat([Xtab, W.pca_block(M, trm)[0]], axis=1)
        ctr = count_within(tr.RescuerID, trm)          # totals among the training rows
        cva = count_within(tr.RescuerID, vam)          # totals among the scoring rows
        rng_s = np.random.default_rng(2027 + k)
        score_counts = {0.0: np.ones(len(tr)), 1.0: np.nan_to_num(cva, nan=1.0),
                        0.5: 1 + rng_s.binomial(np.maximum(np.nan_to_num(cva, nan=1.0) - 1, 0).astype(int), 0.5)}

        def fit(train_counts):
            X = base.copy()
            if train_counts is not None:
                X["rescuer_listings"] = np.where(trm, train_counts, np.nan)
            return lgb.LGBMClassifier(**{**B.PARAMS, "n_estimators": 400}).fit(X.iloc[tri], y[tri])

        def score(key, model, counts):
            X = base.iloc[vai].copy()
            if counts is not None:
                X["rescuer_listings"] = counts[vai].astype(float)
            P = model.predict_proba(X)
            oof[key][vai] = P
            pred[key][vai] = B.classes_from_expected(P @ np.arange(5), y[tri])
            per[key].append(B.metrics(y[vai], pred[key][vai], P[:, 4]))

        score(("none", None), fit(None), None)
        m_full = fit(np.nan_to_num(ctr, nan=1.0))
        for kn in KNOWN:
            score(("full", kn), m_full, score_counts[kn])
        for s in TRAIN_SEEDS:
            m_part = fit(partial_counts(np.nan_to_num(ctr, nan=1.0), np.random.default_rng(s * 10 + k)))
            for kn in KNOWN:
                score((f"partial seed {s}", kn), m_part, score_counts[kn])
        print(f"fold {k} done, {(time.time() - t0) / 60:.1f} min", flush=True)

    groups = {"1 listing": total_all == 1, "2-5": (total_all >= 2) & (total_all <= 5), "6-20": (total_all >= 6) & (total_all <= 20), "21 and over": total_all >= 21}
    # ten equal-size bins of the predicted chance: mean |predicted - actual| over the bins (expected calibration error)
    def ece(p):
        order = np.argsort(p); bins = np.array_split(order, 10)
        return float(np.mean([abs(p[b].mean() - y4[b].mean()) for b in bins]))

    out = {"note": "sensitivity analysis, not validation over time", "results": {}}
    none = per[("none", None)]
    for key in keys:
        r = {}
        for met in ("qwk", "pr_auc_class4", "brier_class4"):
            a = np.array([x[met] for x in per[key]]); d = a - np.array([x[met] for x in none])
            r[met] = {"mean": float(a.mean()), "std": float(a.std(ddof=1)), "diff_vs_none": float(d.mean()), "diff_std": float(d.std(ddof=1)),
                      "folds_better_than_none": int(((d < 0) if met == "brier_class4" else (d > 0)).sum())}
        p4 = oof[key][:, 4]
        r["predicted_minus_actual"] = {"all": float(p4.mean() - y4.mean()), **{g: float(p4[m].mean() - y4[m].mean()) for g, m in groups.items()}}
        r["largest_group_gap"] = float(max(abs(v) for g, v in r["predicted_minus_actual"].items() if g != "all"))
        r["calibration_error_10_bins"] = ece(p4)
        name = key[0] if key[1] is None else f"{key[0]} | {int(key[1] * 100)}% known"
        out["results"][name] = r
        print(f"{name:32s} kappa {r['qwk']['mean']:.4f} ({r['qwk']['diff_vs_none']:+.4f}, {r['qwk']['folds_better_than_none']}/5) "
              f"pr-auc {r['pr_auc_class4']['mean']:.4f} ({r['pr_auc_class4']['diff_vs_none']:+.4f}) brier {r['brier_class4']['mean']:.4f} ({r['brier_class4']['diff_vs_none']:+.4f}, {r['brier_class4']['folds_better_than_none']}/5) "
              f"ece {r['calibration_error_10_bins']:.3f} gaps " + " ".join(f"{v:+.3f}" for v in r["predicted_minus_actual"].values()), flush=True)
    out["minutes"] = (time.time() - t0) / 60
    json.dump(out, open(os.path.join(RES, "wait_partial_counts.json"), "w"), indent=1)
    with open(os.path.join(RES, "experiments.csv"), "a", newline="") as f:
        w = csv.writer(f)
        for name, r in out["results"].items():
            if name == "none":
                continue
            w.writerow([datetime.date.today().isoformat(), B.code_version(), "wait-time model: rescuer count trained on totals or on partial counts, scored with 0/50/100% of other listings known",
                        json.dumps({"variant": name}), "qwk (mean of 5 grouped folds, folds_v2.csv)", round(r["qwk"]["mean"], 5), round(out["results"]["none"]["qwk"]["mean"], 5),
                        round(out["minutes"], 2), f"brier {r['brier_class4']['mean']:.5f} vs {out['results']['none']['brier_class4']['mean']:.5f}; largest rescuer-size gap {r['largest_group_gap']:.3f}; 10-bin calibration error {r['calibration_error_10_bins']:.3f}"])


if __name__ == "__main__":
    main()
