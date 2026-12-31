"""Nested check of the wait-time model: choose the settings INSIDE the training folds, score OUTSIDE.

Outer loop: the 5 folds of folds_v2. For each outer fold, the other 4 folds are used as an inner 4-fold loop to choose
among 12 settings (features: table, table+text, table+photo, table+text+photo; trees: 200, 400, 800), by the inner
Brier score of "still waiting after 100 days". The chosen setting is then trained on the 4 folds and scored on the
outer fold, which played no part in choosing. Photo components are fitted on training photos only at every level.
Usage: python -I src/wait_nested.py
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

RES, ROOT = B.RES, B.ROOT
FEATURES = {"table": (False, False), "table+text": (True, False), "table+photo": (False, True), "table+text+photo": (True, True)}
TREES = (200, 400, 800)


def main():
    t0 = time.time()
    tr = pd.read_csv(os.path.join(ROOT, "data", "petfinder-adoption-prediction", "train", "train.csv"))
    tr = tr.merge(pd.read_csv(os.path.join(RES, "folds_v2.csv"))[["PetID", "fold"]], on="PetID", validate="one_to_one")
    y, fold = tr.AdoptionSpeed.to_numpy(), tr.fold.to_numpy()
    Xtab = tr.drop(columns=B.DROP + ["fold"]).copy()
    for c in B.CATS:
        Xtab[c] = Xtab[c].astype("category")
    Xtxt = W.text_features(tr.Description)
    M = W.animal_mean_embeddings(tr.PetID)

    def design(fit_mask, feats):
        use_t, use_p = FEATURES[feats]
        parts = [Xtab] + ([Xtxt] if use_t else []) + ([W.pca_block(M, fit_mask)[0]] if use_p else [])
        return pd.concat(parts, axis=1)

    def fit_predict(X, tri, vai, trees):
        m = lgb.LGBMClassifier(**{**B.PARAMS, "n_estimators": trees}).fit(X.iloc[tri], y[tri])
        return m.predict_proba(X.iloc[vai])

    outer, chosen = [], []
    oof = np.zeros((len(tr), 5))
    for k in range(5):
        inner_folds = [f for f in range(5) if f != k]
        scores = {}
        for feats in FEATURES:
            for j in inner_folds:
                tri = np.where((fold != k) & (fold != j))[0]
                vai = np.where(fold == j)[0]
                X = design((fold != k) & (fold != j), feats)
                for trees in TREES:
                    P = fit_predict(X, tri, vai, trees)
                    scores.setdefault((feats, trees), []).append(B.metrics(y[vai], B.classes_from_expected(P @ np.arange(5), y[tri]), P[:, 4])["brier_class4"])
        best = min(scores, key=lambda s: np.mean(scores[s]))
        chosen.append({"outer_fold": k, "features": best[0], "trees": best[1], "inner_brier": float(np.mean(scores[best])),
                       "inner_brier_of_round3_setting": float(np.mean(scores[("table+photo", 400)])),
                       "inner_brier_of_table_400": float(np.mean(scores[("table", 400)]))})
        tri, vai = np.where(fold != k)[0], np.where(fold == k)[0]
        P = fit_predict(design(fold != k, best[0]), tri, vai, best[1])
        oof[vai] = P
        outer.append(B.metrics(y[vai], B.classes_from_expected(P @ np.arange(5), y[tri]), P[:, 4]))
        print(f"outer fold {k}: chose {best[0]}, {best[1]} trees | outer kappa {outer[-1]['qwk']:.4f} pr-auc {outer[-1]['pr_auc_class4']:.4f} "
              f"brier {outer[-1]['brier_class4']:.4f}", flush=True)
    summ = {m: {"mean": float(np.mean([o[m] for o in outer])), "std": float(np.std([o[m] for o in outer], ddof=1)),
                "folds": [round(float(o[m]), 5) for o in outer]} for m in outer[0]}
    earlier = json.load(open(os.path.join(RES, "wait_v2.json")))["variants"]
    y4 = (y == 4)
    bands = {}
    for label, lo, hi in (("under 0.35", 0, 0.35), ("0.35 to 0.60", 0.35, 0.60), ("0.60 and over", 0.60, 1.01)):
        m = (oof[:, 4] >= lo) & (oof[:, 4] < hi)
        bands[label] = {"share_of_animals": float(m.mean()), "actually_still_waiting": float(y4[m].mean())}
    out = {"chosen_per_outer_fold": chosen, "nested_outer_scores": summ,
           "round3_non_nested": {v: {m: earlier[v][m]["mean"] for m in ("qwk", "pr_auc_class4", "brier_class4")} for v in ("table", "table+photo", "table+text+photo")},
           "word_bands_nested": bands, "minutes": (time.time() - t0) / 60}
    json.dump(out, open(os.path.join(RES, "wait_nested.json"), "w"), indent=1)
    with open(os.path.join(RES, "experiments.csv"), "a", newline="") as f:
        w = csv.writer(f)
        for met, s in summ.items():
            w.writerow([datetime.date.today().isoformat(), B.code_version(), "wait-time model, NESTED: settings chosen inside the training folds, scored on the outer fold",
                        json.dumps({"choices": "4 feature sets x 3 tree counts", "chosen": [(c["features"], c["trees"]) for c in chosen]}),
                        f"{met} (mean of 5 outer folds, folds_v2.csv)", round(s["mean"], 5), round(earlier["table+photo"][met]["mean"], 5), round(out["minutes"], 2),
                        f"fold std {s['std']:.5f}; baseline_score column = the round 3 table+photo number chosen on the same folds"])
    print(json.dumps({"nested": {m: (round(s["mean"], 4), round(s["std"], 4)) for m, s in summ.items()}, "round3": out["round3_non_nested"],
                      "bands": bands, "minutes": round(out["minutes"], 1)}, indent=1))


if __name__ == "__main__":
    main()
