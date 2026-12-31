"""Same-animal measures with group listings (Quantity above 1) left out: in a group listing two photos may show
different animals, so those pairs do not test "same animal". Queries and gallery are both limited to single-animal
listings. Full-precision frozen embeddings; folds 1 and 0.
Usage: python -I src/single_animal_eval.py
"""
import csv
import datetime
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit as K  # noqa: E402
import lookalike as L  # noqa: E402
import retrieval_eval as R  # noqa: E402

ROOT, RES = L.ROOT, L.RES


def main():
    files = pd.read_csv(os.path.join(RES, "emb", "dinov2_fp32_train_files.csv")).file
    row = pd.Series(np.arange(len(files)), index=files)
    emb = L.l2(np.load(os.path.join(RES, "emb", "dinov2_fp32_train.npy")))
    tr = pd.read_csv(os.path.join(L.ADOPT, "train", "train.csv"), usecols=["PetID", "Type", "Color1", "Breed1", "Quantity"]).set_index("PetID")
    heads = {"DINOv2 as published": None,
             "+ look-alike layer (shipped)": np.load(os.path.join(ROOT, "models", "head", "lookalike_head_seed0.npy"))}
    old = os.path.join(ROOT, "models", "head", "linear_seed0.pt")
    if os.path.exists(old):
        heads["+ round 3 same-animal head"] = torch.load(old, map_location="cpu")["weight"].numpy()
    out, rows = {}, []
    for fold in (1, 0):
        p = pd.read_csv(os.path.join(RES, f"pairs_fold{fold}.csv"))
        meta = tr.loc[p.PetID].reset_index()
        single = (meta.Quantity == 1).to_numpy()
        q, g = emb[row[p["query"]].to_numpy()], emb[row[p["gallery"]].to_numpy()]
        hist = None
        for name, W in heads.items():
            f = (lambda e: e) if W is None else (lambda e, W=W: L.l2(e @ W.T))
            for label, m in (("all pairs (as reported before)", np.ones(len(p), bool)), ("single-animal listings only", single)):
                hard = p.hard.to_numpy()[m]
                r = {"all": K.score(f(q[m]), f(g[m]), meta[m].reset_index(drop=True)),
                     "hard": K.score(f(q[m]), f(g[m]), meta[m].reset_index(drop=True), hard)}
                out[f"fold{fold} | {name} | {label}"] = r
                print(f"fold {fold} | {name:30s} | {label:32s} | {K.short(r['all'])} | low colour-similarity third r@1 {r['hard']['recall@1']:.3f} "
                      f"({r['hard']['recall@1_ci95'][0]:.3f}-{r['hard']['recall@1_ci95'][1]:.3f}) n={r['hard']['n_queries']}")
                if label.startswith("single"):
                    rows.append([datetime.date.today().isoformat(), R.code_version(), f"same-animal retrieval, group listings left out, {name}",
                                 json.dumps({"fold": fold, "gallery": int(m.sum())}), f"recall@1, fold {fold}, single-animal listings only, {int(m.sum())} pairs",
                                 round(r["all"]["recall@1"], 4), "", "", K.short(r["all"]) + f"; low colour-similarity third r@1 {r['hard']['recall@1']:.3f}"])
        out[f"fold{fold} | group_listing_share"] = float((~single).mean())
    json.dump(out, open(os.path.join(RES, "single_animal_eval.json"), "w"), indent=1)
    with open(os.path.join(RES, "experiments.csv"), "a", newline="") as f:
        csv.writer(f).writerows(rows)


if __name__ == "__main__":
    main()
