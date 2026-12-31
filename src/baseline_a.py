"""Baseline A: wait time from the table columns only. Processor only.

5 folds from results/folds.csv (grouped by rescuer). Three predictors, same folds:
  majority   : always the most common class of the training folds
  age_species: a lookup on species x age band, fitted on the training folds
  lgbm_tab   : LightGBM multiclass on table columns (no RescuerID, PetID, Name, Description)
Metrics per fold: quadratic weighted kappa on the 5 classes, and for
"class 4 (not adopted within 100 days) versus not": PR-AUC and Brier score.
Appends one row per predictor and metric to results/experiments.csv.
"""
import csv
import datetime
import json
import os
import subprocess
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, cohen_kappa_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
DROP = ["RescuerID", "PetID", "Name", "Description", "AdoptionSpeed"]
CATS = ["Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "State"]
PARAMS = dict(objective="multiclass", num_class=5, learning_rate=0.03, n_estimators=400, num_leaves=31,
              min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
              reg_lambda=1.0, cat_smooth=20, random_state=2027, n_jobs=12, verbose=-1)
AGE_BINS = [-1, 2, 5, 11, 35, 10000]  # months: 0-2, 3-5, 6-11, 12-35, 36+


def code_version():
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "no-git"


def classes_from_expected(ev_va, y_tr):
    """Cut the expected class at points that reproduce the training folds' class shares."""
    cum = np.cumsum(np.bincount(y_tr, minlength=5) / len(y_tr))[:-1]
    cuts = np.quantile(ev_va, cum)
    return np.digitize(ev_va, cuts)


def metrics(y, pred_class, p4):
    y4 = (y == 4).astype(int)
    return {"qwk": cohen_kappa_score(y, pred_class, weights="quadratic"),
            "pr_auc_class4": average_precision_score(y4, p4),
            "brier_class4": brier_score_loss(y4, p4)}


def main():
    t0 = time.time()
    tr = pd.read_csv(os.path.join(ROOT, "data", "petfinder-adoption-prediction", "train", "train.csv"))
    folds_name = sys.argv[1] if len(sys.argv) > 1 else "folds.csv"
    tag = os.path.splitext(folds_name)[0]
    folds = pd.read_csv(os.path.join(RES, folds_name))
    tr = tr.merge(folds[["PetID", "fold"]], on="PetID", validate="one_to_one")
    y = tr.AdoptionSpeed.to_numpy()
    X = tr.drop(columns=DROP + ["fold"]).copy()
    for c in CATS:
        X[c] = X[c].astype("category")
    tr["age_band"] = pd.cut(tr.Age, AGE_BINS, labels=False)
    cell = tr.Type.astype(str) + "_" + tr.age_band.astype(str)

    per_fold = {"majority": [], "age_species": [], "lgbm_tab": [], "lgbm_tab_argmax": []}
    minutes = {k: 0.0 for k in per_fold}
    oof = np.zeros((len(tr), 5))
    for k in sorted(tr.fold.unique()):
        tri, vai = np.where(tr.fold != k)[0], np.where(tr.fold == k)[0]
        ytr, yva = y[tri], y[vai]
        prior = np.bincount(ytr, minlength=5) / len(ytr)

        per_fold["majority"].append(metrics(yva, np.full(len(vai), prior.argmax()), np.full(len(vai), prior[4])))

        # species x age band lookup: class = rounded median of the cell, P(class 4) = cell rate (shrunk to prior)
        g = pd.DataFrame({"cell": cell.iloc[tri].to_numpy(), "y": ytr}).groupby("cell").y
        med = g.median().round().astype(int)
        n4, n = g.apply(lambda s: (s == 4).sum()), g.size()
        rate = (n4 + 20 * prior[4]) / (n + 20)
        cva = cell.iloc[vai]
        pc = cva.map(med).fillna(int(np.median(ytr))).astype(int).to_numpy()
        p4 = cva.map(rate).fillna(prior[4]).to_numpy()
        per_fold["age_species"].append(metrics(yva, pc, p4))

        t1 = time.time()
        m = lgb.LGBMClassifier(**PARAMS).fit(X.iloc[tri], ytr)
        P = m.predict_proba(X.iloc[vai])
        oof[vai] = P
        ev = P @ np.arange(5)
        per_fold["lgbm_tab"].append(metrics(yva, classes_from_expected(ev, ytr), P[:, 4]))
        per_fold["lgbm_tab_argmax"].append(metrics(yva, P.argmax(1), P[:, 4]))
        minutes["lgbm_tab"] += (time.time() - t1) / 60
        print(f"fold {k}: " + " | ".join(f"{name} qwk={v[-1]['qwk']:.4f} prauc={v[-1]['pr_auc_class4']:.4f} "
                                          f"brier={v[-1]['brier_class4']:.4f}" for name, v in per_fold.items()), flush=True)

    np.save(os.path.join(RES, f"oof_lgbm_tab_{tag}.npy"), oof)
    summary = {}
    for name, rows in per_fold.items():
        summary[name] = {}
        for met in rows[0]:
            v = np.array([r[met] for r in rows])
            summary[name][met] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)),
                                  "min": float(v.min()), "max": float(v.max()), "folds": [round(float(x), 5) for x in v]}
    # pooled out-of-fold numbers for the LightGBM model
    y4 = (y == 4).astype(int)
    summary["lgbm_tab"]["pooled"] = {"pr_auc_class4": float(average_precision_score(y4, oof[:, 4])),
                                     "brier_class4": float(brier_score_loss(y4, oof[:, 4])),
                                     "class4_share": float(y4.mean())}
    with open(os.path.join(RES, f"baseline_a_{tag}.json"), "w") as f:
        json.dump(summary, f, indent=1)

    ver, today = code_version(), datetime.date.today().isoformat()
    settings = {"majority": "most common class of training folds; P(class4)=training share",
                "age_species": "lookup on species x age band (0-2,3-5,6-11,12-35,36+ months), shrunk 20",
                "lgbm_tab": json.dumps({k: v for k, v in PARAMS.items() if k not in ("verbose", "n_jobs")}),
                "lgbm_tab_argmax": "same model; class = most likely class"}
    what = {"majority": "simple baseline: most common class",
            "age_species": "simple baseline: age and species rule",
            "lgbm_tab": "Baseline A: LightGBM on table columns, class from expected value cut to training shares",
            "lgbm_tab_argmax": "Baseline A variant: most likely class"}
    with open(os.path.join(RES, "experiments.csv"), "a", newline="") as f:
        w = csv.writer(f)
        for name in per_fold:
            for met, s in summary[name].items():  # noqa
                if met == "pooled" or (name == "lgbm_tab_argmax" and met != "qwk"):
                    continue
                base = "" if name == "majority" else round(summary["majority"][met]["mean"], 5)
                w.writerow([today, ver, what[name], settings[name], f"{met} (mean of 5 grouped folds, {folds_name})",
                            round(s["mean"], 5), base, round(minutes[name], 2),
                            f"fold std {s['std']:.5f}; min {s['min']:.5f}; max {s['max']:.5f}; "
                            f"dropped RescuerID, PetID, Name, Description; {folds_name} seed 2027"])
    print(json.dumps(summary, indent=1))
    print(f"total minutes {(time.time() - t0) / 60:.2f}")


if __name__ == "__main__":
    sys.exit(main())
