"""Wait-time model v2: does adding photo and text features to the table model beat the fold wobble?

Variants, all on folds_v2 with the Baseline A LightGBM settings:
  table            : Baseline A
  table+text       : + description length, word count, language guess (no outcome words)
  table+photo      : + mean DINOv2 embedding of the animal's photos, reduced to 32 components
                     (PCA fitted on the training folds only)
  table+text+photo : both
Reports each metric per fold, the paired difference to `table`, and calibration by decile for class 4.
Usage: python -I src/wait_v2.py
"""
import csv
import datetime
import json
import os
import re
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_a as B  # noqa: E402

ROOT, RES = B.ROOT, B.RES
N_COMP = 32
MS = set("yang dan untuk saya ini itu di dengan tidak kucing anjing sangat ada boleh sila anak ekor seekor comel "
         "manja sihat jantan betina berminat hubungi kepada dia mereka telah sudah akan".split())
EN = set("the and is for to a of with she he very please are was has have this that her his it in on who be "
         "looking home loving adopt playful".split())


def lang_guess(text):
    if not isinstance(text, str) or not text.strip():
        return 0  # none
    if sum("\u4e00" <= c <= "\u9fff" for c in text) >= 0.2 * len(text):
        return 3  # Chinese
    words = re.findall(r"[a-z']+", text.lower())
    ms, en = sum(w in MS for w in words), sum(w in EN for w in words)
    if ms == 0 and en == 0:
        return 4  # unknown
    if ms > en:
        return 2  # Malay
    return 5 if ms >= 0.3 * max(en, 1) and ms >= 3 else 1  # mixed, else English


def text_features(desc):
    d = desc.fillna("")
    return pd.DataFrame({"desc_chars": d.str.len(), "desc_words": d.str.split().str.len().fillna(0).astype(int),
                         "desc_lang": pd.Categorical(desc.map(lang_guess), categories=[0, 1, 2, 3, 4, 5])})


def animal_mean_embeddings(pet_ids, split="train"):
    emb = np.load(os.path.join(RES, "emb", f"dinov2_fp32_{split}.npy"))
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    files = pd.read_csv(os.path.join(RES, "emb", f"dinov2_fp32_{split}_files.csv")).file
    pet = files.str.rsplit("-", n=1).str[0]
    mean = pd.DataFrame(emb).groupby(pet.to_numpy()).mean()
    return mean.reindex(pet_ids).to_numpy()  # rows of NaN for animals with no photo


def pca_block(M, fit_rows, seed=2027):
    ok = ~np.isnan(M[:, 0])
    pca = PCA(N_COMP, random_state=seed).fit(M[fit_rows & ok])
    out = np.full((len(M), N_COMP), np.nan, dtype=np.float32)
    out[ok] = pca.transform(M[ok])
    return pd.DataFrame(out, columns=[f"photo_pc{i}" for i in range(N_COMP)]), pca


def decile_table(y4, p):
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    t = pd.DataFrame({"q": q, "p": p, "y": y4}).groupby("q").agg(n=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))
    return [{"decile": int(i) + 1, "n": int(r.n), "predicted": round(float(r.predicted), 4), "actual": round(float(r.actual), 4)}
            for i, r in t.iterrows()]


def main():
    t0 = time.time()
    tr = pd.read_csv(os.path.join(ROOT, "data", "petfinder-adoption-prediction", "train", "train.csv"))
    folds = pd.read_csv(os.path.join(RES, "folds_v2.csv"))
    tr = tr.merge(folds[["PetID", "fold"]], on="PetID", validate="one_to_one")
    y = tr.AdoptionSpeed.to_numpy()
    Xtab = tr.drop(columns=B.DROP + ["fold"]).copy()
    for c in B.CATS:
        Xtab[c] = Xtab[c].astype("category")
    Xtxt = text_features(tr.Description)
    M = animal_mean_embeddings(tr.PetID)
    variants = {"table": (False, False), "table+text": (True, False), "table+photo": (False, True), "table+text+photo": (True, True)}
    per = {v: [] for v in variants}
    oof = {v: np.zeros((len(tr), 5)) for v in variants}
    for k in sorted(tr.fold.unique()):
        tri, vai = np.where(tr.fold != k)[0], np.where(tr.fold == k)[0]
        Xpho, _ = pca_block(M, (tr.fold != k).to_numpy())
        for v, (use_t, use_p) in variants.items():
            X = pd.concat([Xtab] + ([Xtxt] if use_t else []) + ([Xpho] if use_p else []), axis=1)
            m = lgb.LGBMClassifier(**B.PARAMS).fit(X.iloc[tri], y[tri])
            P = m.predict_proba(X.iloc[vai])
            oof[v][vai] = P
            per[v].append(B.metrics(y[vai], B.classes_from_expected(P @ np.arange(5), y[tri]), P[:, 4]))
        print(f"fold {k}: " + " | ".join(f"{v} qwk={per[v][-1]['qwk']:.4f} prauc={per[v][-1]['pr_auc_class4']:.4f} "
                                          f"brier={per[v][-1]['brier_class4']:.4f}" for v in variants), flush=True)
    y4 = (y == 4).astype(int)
    out = {"lang_guess_shares": {str(k): round(float(v), 4) for k, v in
                                 Xtxt.desc_lang.astype(int).value_counts(normalize=True).sort_index().items()},
           "lang_codes": "0 none, 1 English, 2 Malay, 3 Chinese, 4 unknown, 5 mixed", "variants": {}}
    for v in variants:
        out["variants"][v] = {}
        for met in per[v][0]:
            a = np.array([r[met] for r in per[v]])
            b = np.array([r[met] for r in per["table"]])
            d = a - b
            out["variants"][v][met] = {"mean": float(a.mean()), "std": float(a.std(ddof=1)), "folds": [round(float(x), 5) for x in a],
                                       "diff_vs_table_mean": float(d.mean()), "diff_vs_table_std": float(d.std(ddof=1)),
                                       "diff_folds": [round(float(x), 5) for x in d],
                                       "folds_better": int(((d > 0) if met != "brier_class4" else (d < 0)).sum())}
        out["variants"][v]["calibration_class4_deciles"] = decile_table(y4, oof[v][:, 4])
        np.save(os.path.join(RES, f"oof_wait_{v.replace('+', '_')}.npy"), oof[v])
    json.dump(out, open(os.path.join(RES, "wait_v2.json"), "w"), indent=1)

    ver, today, mins = B.code_version(), datetime.date.today().isoformat(), (time.time() - t0) / 60
    with open(os.path.join(RES, "experiments.csv"), "a", newline="") as f:
        w = csv.writer(f)
        for v in variants:
            if v == "table":
                continue
            for met in ("qwk", "pr_auc_class4", "brier_class4"):
                s = out["variants"][v][met]
                w.writerow([today, ver, f"wait-time model v2: {v}",
                            json.dumps({"photo": f"mean DINOv2 embedding, PCA {N_COMP} fitted on training folds",
                                        "text": "chars, words, language guess", "lgbm": "Baseline A settings"}),
                            f"{met} (mean of 5 grouped folds, folds_v2.csv)", round(s["mean"], 5),
                            round(out["variants"]["table"][met]["mean"], 5), round(mins / 3, 2),
                            f"fold std {s['std']:.5f}; paired difference to table {s['diff_vs_table_mean']:+.5f} "
                            f"(std of differences {s['diff_vs_table_std']:.5f}); better on {s['folds_better']} of 5 folds"])
    for v in variants:
        print(v, {m: (round(s["mean"], 4), round(s["std"], 4), f"{s['diff_vs_table_mean']:+.4f}", round(s["diff_vs_table_std"], 4),
                      s["folds_better"]) for m, s in out["variants"][v].items() if m != "calibration_class4_deciles"})
    for v in ("table", "table+text+photo"):
        print(v, "deciles (predicted -> actual):", " ".join(f"{d['predicted']:.2f}->{d['actual']:.2f}"
                                                              for d in out["variants"][v]["calibration_class4_deciles"]))
    print("lang shares", out["lang_guess_shares"], f"minutes {mins:.1f}")


if __name__ == "__main__":
    main()
