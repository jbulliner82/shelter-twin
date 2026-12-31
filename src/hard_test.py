"""Hard test for the same-animal search: the "different background" subset, and a centre crop.

Different background = query and true-match photos whose colour-histogram similarity is in the lowest
third. The cut-off is taken from fold 1 and applied unchanged to fold 0 (the locked test fold).
Also embeds with a centre crop of the middle 70% of each photo to see whether cutting background helps.
Writes results/pairs_fold{0,1}.csv (the query/gallery pairs with the hard flag), results/hard_test.json,
and rows in results/experiments.csv.
Usage: python -I src/hard_test.py
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import csv  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import embed_all as E  # noqa: E402
import evalkit as K  # noqa: E402
import retrieval_eval as R  # noqa: E402

RES = R.RES


def main():
    t0 = time.time()
    sess = E.make_session()
    out, pairs, thr = {}, {}, None
    with mp.Pool(max(1, (os.cpu_count() or 4) - 4)) as pool:
        for fold in (R.DEV_FOLD, R.TEST_FOLD):  # fold 1 first: it sets the cut-off
            qn, gn, meta = R.build_pairs(fold)
            qp = [os.path.join(R.IMG_DIR, f) for f in qn]
            gp = [os.path.join(R.IMG_DIR, f) for f in gn]
            feats = {}
            for tag, centre in (("full", 1.0), ("crop70", 0.7)):
                qi = np.stack(pool.starmap(E.load, [(p, centre) for p in qp], chunksize=32))
                gi = np.stack(pool.starmap(E.load, [(p, centre) for p in gp], chunksize=32))
                feats[f"hist_{tag}"] = (R.colour_hist(qi), R.colour_hist(gi))
                feats[f"dinov2_{tag}"] = (E.embed_imgs(sess, qi), E.embed_imgs(sess, gi))
            hq, hg = feats["hist_full"]
            pair_sim = (K.l2(hq) * K.l2(hg)).sum(1)
            if fold == R.DEV_FOLD:
                thr = float(np.percentile(pair_sim, 100 / 3))
            hard = pair_sim < thr
            pairs[fold] = pd.DataFrame({"PetID": meta.PetID, "query": qn, "gallery": gn,
                                        "hist_sim": pair_sim, "hard": hard})
            pairs[fold].to_csv(os.path.join(RES, f"pairs_fold{fold}.csv"), index=False)
            out[f"fold{fold}"] = {"animals": int(len(qn)), "hard": int(hard.sum()), "hard_share": float(hard.mean())}
            for name, (q, g) in feats.items():
                out[f"fold{fold}"][name] = {"all": K.score(q, g, meta), "hard": K.score(q, g, meta, hard),
                                            "easy": K.score(q, g, meta, ~hard)}
                print(f"fold {fold} {name:14s} ALL  {K.short(out[f'fold{fold}'][name]['all'])}")
                print(f"fold {fold} {name:14s} HARD {K.short(out[f'fold{fold}'][name]['hard'])}", flush=True)
    out["hist_sim_cutoff_from_fold1"] = thr
    json.dump(out, open(os.path.join(RES, "hard_test.json"), "w"), indent=1)

    ver, today, mins = R.code_version(), datetime.date.today().isoformat(), (time.time() - t0) / 60
    names = {"hist_full": "colour histogram", "hist_crop70": "colour histogram, centre 70% crop",
             "dinov2_full": "DINOv2 ViT-S/14 as published", "dinov2_crop70": "DINOv2 ViT-S/14 as published, centre 70% crop"}
    with open(os.path.join(RES, "experiments.csv"), "a", newline="") as f:
        w = csv.writer(f)
        for fold in (R.DEV_FOLD, R.TEST_FOLD):
            for name in names:
                for sub in ("all", "hard"):
                    r = out[f"fold{fold}"][name][sub]
                    base = out[f"fold{fold}"]["hist_full"][sub]["recall@1"]
                    w.writerow([today, ver, f"same-animal retrieval, {names[name]}",
                                json.dumps({"pixels": 224, "hard_cutoff_hist_sim": round(thr, 4), "folds": "folds_v2.csv"}),
                                f"recall@1, fold {fold}, {'different-background third' if sub == 'hard' else 'all pairs'}, "
                                f"{r['n_queries']} queries, gallery {r['gallery']}",
                                round(r["recall@1"], 4), "" if name == "hist_full" else round(base, 4), round(mins, 2),
                                K.short(r)])
    print(f"cut-off {thr:.4f}; minutes {mins:.1f}")


if __name__ == "__main__":
    main()
