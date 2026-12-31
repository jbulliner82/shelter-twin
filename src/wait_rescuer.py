"""Does a "listings by this rescuer" feature help the wait-time model?

The feature: how many listings the animal's rescuer has.
  - training rows: counted among the training rows only;
  - scoring rows: counted among the scoring rows only (the rescuer's own listings, which a site knows without any outcome).
Folds keep each rescuer whole, so a scoring rescuer has no training rows; the count never uses AdoptionSpeed.

Part 1: 5 grouped folds (folds_v2), table+photo against table+photo+count, same LightGBM settings.
Part 2: calibration of "still waiting after 100 days" by the rescuer's number of listings, and the round-11 weak groups.
Part 3: nested check: choose between the two feature sets and 200/400/800 trees inside the training folds, score outside.
Usage: python -I src/wait_rescuer.py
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
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_a as B  # noqa: E402
import wait_v2 as W  # noqa: E402

RES, ROOT = B.RES, B.ROOT
TREES = (200, 400, 800)


def count_within(rescuer, mask):
    """Listings per rescuer counted among the rows in mask; rows outside the mask get NaN."""
    out = np.full(len(rescuer), np.nan)
    out[mask] = rescuer[mask].map(rescuer[mask].value_counts()).to_numpy()
    return out


def main():
    t0 = time.time()
    tr = pd.read_csv(os.path.join(ROOT, "data", "petfinder-adoption-prediction", "train", "train.csv"))
    tr = tr.merge(pd.read_csv(os.path.join(RES, "folds_v2.csv"))[["PetID", "fold"]], on="PetID", validate="one_to_one")
    y, fold = tr.AdoptionSpeed.to_numpy(), tr.fold.to_numpy()
    y4 = (y == 4).astype(int)
    split_rescuers = int((tr.groupby("RescuerID").fold.nunique() > 1).sum())
    print("rescuers whose listings fall in more than one fold:", split_rescuers)
    Xtab = tr.drop(columns=B.DROP + ["fold"]).copy()
    for c in B.CATS:
        Xtab[c] = Xtab[c].astype("category")
    M = W.animal_mean_embeddings(tr.PetID)

    def design(train_mask, score_mask, with_count):
        X = pd.concat([Xtab, W.pca_block(M, train_mask)[0]], axis=1)
        if with_count:
            c = count_within(tr.RescuerID, train_mask)
            c[score_mask] = count_within(tr.RescuerID, score_mask)[score_mask]
            X["rescuer_listings"] = c
        return X

    def fit_predict(X, tri, vai, trees=400):
        m = lgb.LGBMClassifier(**{**B.PARAMS, "n_estimators": trees}).fit(X.iloc[tri], y[tri])
        return m.predict_proba(X.iloc[vai])

    # ---- part 1: plain 5 folds
    names = {"table+photo": False, "table+photo+rescuer count": True}
    per, oof, pred = {n: [] for n in names}, {n: np.zeros((len(tr), 5)) for n in names}, {n: np.zeros(len(tr), int) for n in names}
    for k in range(5):
        trm, vam = fold != k, fold == k
        tri, vai = np.where(trm)[0], np.where(vam)[0]
        for n, wc in names.items():
            P = fit_predict(design(trm, vam, wc), tri, vai)
            oof[n][vai] = P
            pred[n][vai] = B.classes_from_expected(P @ np.arange(5), y[tri])
            per[n].append(B.metrics(y[vai], pred[n][vai], P[:, 4]))
        print(f"fold {k}: " + " | ".join(f"{n} kappa {per[n][-1]['qwk']:.4f} pr-auc {per[n][-1]['pr_auc_class4']:.4f} brier {per[n][-1]['brier_class4']:.4f}" for n in names), flush=True)
    summ = {}
    for n in names:
        summ[n] = {}
        for met in per[n][0]:
            a = np.array([r[met] for r in per[n]]); d = a - np.array([r[met] for r in per["table+photo"]])
            summ[n][met] = {"mean": float(a.mean()), "std": float(a.std(ddof=1)), "folds": [round(float(x), 5) for x in a],
                            "diff_mean": float(d.mean()), "diff_std": float(d.std(ddof=1)), "diff_folds": [round(float(x), 5) for x in d],
                            "folds_better": int(((d > 0) if met != "brier_class4" else (d < 0)).sum())}

    # ---- part 2: subgroups
    n_list = tr.RescuerID.map(tr.RescuerID.value_counts())
    states = pd.read_csv(os.path.join(ROOT, "data", "petfinder-adoption-prediction", "StateLabels.csv")).set_index("StateID").StateName
    groups = {"rescuer: 1 listing": (n_list == 1), "rescuer: 2-5": (n_list >= 2) & (n_list <= 5), "rescuer: 6-20": (n_list >= 6) & (n_list <= 20),
              "rescuer: 21 and over": (n_list >= 21), "age 0-2 months": tr.Age <= 2, "state Perak": tr.State.map(states) == "Perak",
              "dogs": tr.Type == 1, "cats": tr.Type == 2, "all": pd.Series(True, index=tr.index)}
    sub = {}
    for g, m in groups.items():
        m = m.to_numpy()
        sub[g] = {"animals": int(m.sum()), "still_waiting_share": float(y4[m].mean())}
        for n in names:
            p4 = oof[n][m, 4]
            sub[g][n] = {"kappa": float(cohen_kappa_score(y[m], pred[n][m], weights="quadratic")), "mean_predicted": float(p4.mean()),
                         "predicted_minus_actual": float(p4.mean() - y4[m].mean())}
        print(f"{g:22s} n={sub[g]['animals']:5d} waiting {sub[g]['still_waiting_share']:.3f} | " +
              " | ".join(f"{n}: kappa {sub[g][n]['kappa']:.3f} pred-actual {sub[g][n]['predicted_minus_actual']:+.3f}" for n in names), flush=True)

    # ---- part 3: nested
    outer, chosen = [], []
    for k in range(5):
        scores = {}
        for wc in (False, True):
            for j in [f for f in range(5) if f != k]:
                trm, vam = (fold != k) & (fold != j), fold == j
                X = design(trm, vam, wc)
                for trees in TREES:
                    P = fit_predict(X, np.where(trm)[0], np.where(vam)[0], trees)
                    scores.setdefault((wc, trees), []).append(float(np.mean((P[:, 4] - y4[vam]) ** 2)))
        best = min(scores, key=lambda s: np.mean(scores[s]))
        trm, vam = fold != k, fold == k
        P = fit_predict(design(trm, vam, best[0]), np.where(trm)[0], np.where(vam)[0], best[1])
        outer.append(B.metrics(y[vam], B.classes_from_expected(P @ np.arange(5), y[trm]), P[:, 4]))
        chosen.append({"outer_fold": k, "with_count": bool(best[0]), "trees": best[1], "inner_brier": float(np.mean(scores[best])),
                       "inner_brier_without_count_400": float(np.mean(scores[(False, 400)])), "inner_brier_with_count_400": float(np.mean(scores[(True, 400)]))})
        print(f"outer fold {k}: chose {'WITH' if best[0] else 'without'} count, {best[1]} trees | outer kappa {outer[-1]['qwk']:.4f} "
              f"pr-auc {outer[-1]['pr_auc_class4']:.4f} brier {outer[-1]['brier_class4']:.4f}", flush=True)
    nested = {m: {"mean": float(np.mean([o[m] for o in outer])), "std": float(np.std([o[m] for o in outer], ddof=1)),
                  "folds": [round(float(o[m]), 5) for o in outer]} for m in outer[0]}

    mins = (time.time() - t0) / 60
    out = {"feature": "rescuer_listings: listings by the same rescuer, counted among training rows for training rows and among scoring rows for scoring rows",
           "rescuers_split_across_folds": split_rescuers, "five_folds": summ, "subgroups": sub, "nested": {"chosen": chosen, "outer": nested}, "minutes": mins}
    json.dump(out, open(os.path.join(RES, "wait_rescuer.json"), "w"), indent=1)
    np.save(os.path.join(RES, "oof_wait_table_photo_rescuer.npy"), oof["table+photo+rescuer count"])
    with open(os.path.join(RES, "experiments.csv"), "a", newline="") as f:
        w = csv.writer(f)
        n = "table+photo+rescuer count"
        for met in ("qwk", "pr_auc_class4", "brier_class4"):
            s = summ[n][met]
            w.writerow([datetime.date.today().isoformat(), B.code_version(), "wait-time model: table+photo + listings by this rescuer",
                        json.dumps({"count": "within training rows for training, within scoring rows for scoring", "lgbm": "Baseline A settings"}),
                        f"{met} (mean of 5 grouped folds, folds_v2.csv)", round(s["mean"], 5), round(summ["table+photo"][met]["mean"], 5), round(mins, 2),
                        f"fold std {s['std']:.5f}; paired difference {s['diff_mean']:+.5f} (std of differences {s['diff_std']:.5f}); better on {s['folds_better']} of 5 folds; "
                        f"one-listing rescuers predicted-actual {sub['rescuer: 1 listing']['table+photo']['predicted_minus_actual']:+.3f} -> {sub['rescuer: 1 listing'][n]['predicted_minus_actual']:+.3f}; "
                        f"21+ {sub['rescuer: 21 and over']['table+photo']['predicted_minus_actual']:+.3f} -> {sub['rescuer: 21 and over'][n]['predicted_minus_actual']:+.3f}; "
                        f"nested kappa {nested['qwk']['mean']:.4f} (std {nested['qwk']['std']:.4f}), count chosen in {sum(c['with_count'] for c in chosen)} of 5 outer folds"])
    print(json.dumps({"five_folds": {n: {m: (round(s["mean"], 4), round(s["std"], 4), f"{s['diff_mean']:+.4f}", round(s["diff_std"], 4), s["folds_better"]) for m, s in v.items()} for n, v in summ.items()},
                      "nested": {m: (round(s["mean"], 4), round(s["std"], 4)) for m, s in nested.items()}, "chosen": chosen, "minutes": round(mins, 1)}, indent=1))


if __name__ == "__main__":
    main()
