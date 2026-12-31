"""Review leftovers, processor only.

A. A colour-and-fur baseline for look-alikes: colour histogram plus two simple texture descriptions (local binary
   patterns and gradient directions), no learned model. Scored on the same measures as the real model.
B. The wait model by subgroup: dogs and cats, age bands, states, rescuers with many or few listings. Kappa, PR-AUC,
   Brier and calibration for each, from the out-of-fold predictions of the shipped setting (table + photo features).
C. A time check, if the data has any date to order by.
Usage: python -I src/leftovers.py
"""
import csv
import datetime
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, cohen_kappa_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import embed_all as E  # noqa: E402
import lookalike as L  # noqa: E402

ROOT, RES = L.ROOT, L.RES


def colour_fur(path):
    """Colour histogram (512), local binary patterns (256) and gradient directions in a 4 x 4 grid (144). Each part unit length."""
    img = E.load(path)
    b = (img // 32).astype(np.int32)
    col = np.sqrt(np.bincount((b[..., 0] * 64 + b[..., 1] * 8 + b[..., 2]).ravel(), minlength=512).astype(np.float32))
    g = img.astype(np.float32).mean(2)
    c = g[1:-1, 1:-1]
    code = np.zeros(c.shape, dtype=np.int32)
    for bit, (dy, dx) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]):
        code |= (g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx] >= c).astype(np.int32) << bit
    lbp = np.sqrt(np.bincount(code.ravel(), minlength=256).astype(np.float32))
    gy, gx = np.gradient(g)
    mag, ang = np.hypot(gx, gy), (np.arctan2(gy, gx) % np.pi) / np.pi * 9
    hog = np.zeros((4, 4, 9), dtype=np.float32)
    step = g.shape[0] // 4
    for i in range(4):
        for j in range(4):
            sl = (slice(i * step, (i + 1) * step), slice(j * step, (j + 1) * step))
            hog[i, j] = np.bincount(np.minimum(ang[sl].astype(int), 8).ravel(), weights=mag[sl].ravel(), minlength=9)
    parts = [col, lbp, hog.ravel()]
    return np.concatenate([p / max(np.linalg.norm(p), 1e-9) for p in parts])


def part_a(out, rows):
    ox, te = L.oxford_split(), L.test_gallery()
    pairs = pd.read_csv(os.path.join(RES, "pairs_fold1.csv"))
    sets = {"ox": [os.path.join(L.OX, "images", f"{n}.jpg") for n in ox.image],
            "te": [os.path.join(L.ADOPT, "test_images", f"{p}-1.jpg") for p in te.PetID],
            "q1": [os.path.join(L.ADOPT, "train_images", f) for f in pairs["query"]],
            "g1": [os.path.join(L.ADOPT, "train_images", f) for f in pairs["gallery"]]}
    with mp.Pool(8) as pool:
        F = {k: np.stack(pool.map(colour_fur, v, chunksize=32)) for k, v in sets.items()}
    meta = L.starter_meta(pairs.PetID)
    feats = {"colour histogram only": slice(0, 512), "colour + fur texture": slice(0, 912), "fur texture only": slice(512, 912)}
    res = {}
    for name, sl in feats.items():
        v = L.visitor_score(F["ox"][:, sl], F["te"][:, sl], ox, te, "tuning")
        s = L.starter_score(F["q1"][:, sl], F["g1"][:, sl], meta)
        res[name] = {"visitor_tuning": v, "starter_fold1": s}
        print(f"{name:24s} {L.line(v, s)}", flush=True)
        rows.append([datetime.date.today().isoformat(), "", f"look-alike baseline without a learned model: {name}",
                     json.dumps({"gallery": len(te), "half": "tuning"}), "visitor-style same breed in top 6, Oxford tuning half",
                     round(v["same_breed_top6"][0], 4), 0.2251, "", L.line(v, s) + "; baseline_score column = DINOv2 as published"])
    # end to end under the shipped rule (300 animals, guessed species, 3 closest + 3 priority), all 999 development photos
    gal = json.load(open(os.path.join(ROOT, "site", "gallery", "gallery.json")))
    p_wait = np.array([a["p_wait100"] for a in gal["animals"]])
    g_dog = np.array([a["species"] == "dog" for a in gal["animals"]])
    site_rows = te.reset_index().set_index("PetID").loc[L.site_gallery_petids(), "index"].to_numpy()
    pc = np.load(os.path.join(ROOT, "models", "petcheck.npz"))
    q_dog = (np.load(os.path.join(RES, "emb", "int8_oxford.npz"))["emb"] @ pc["sw"] + pc["sb"]) > 0
    gb, qb = te.Breed1.to_numpy()[site_rows], ox.Breed1.to_numpy()
    has = (qb > 0) & np.isin(qb, gb)
    sim = np.where(g_dog[None, :] == q_dog[:, None], F["ox"][:, :912] @ F["te"][site_rows][:, :912].T, -np.inf)
    close = np.argsort(-sim, axis=1)[:, :12]
    six = np.array([np.r_[c[:3], c[3:][np.argsort(-p_wait[c[3:]], kind="stable")[:3]]] for c in close])
    e2e = {"same_breed_of_six": L.boot((gb[six[has]] == qb[has][:, None]).mean(1)), "at_least_one_same_breed": L.boot((gb[six[has]] == qb[has][:, None]).any(1)),
           "same_breed_of_3_closest": float((gb[six[has][:, :3]] == qb[has][:, None]).mean()), "breed_queries": int(has.sum())}
    res["end_to_end_colour_fur_same_rule"] = e2e
    print(f"END TO END (shipped rule, colour + fur, within the guessed species): same breed of six {e2e['same_breed_of_six'][0]:.3f} "
          f"({e2e['same_breed_of_six'][1]:.3f}-{e2e['same_breed_of_six'][2]:.3f}); at least one {e2e['at_least_one_same_breed'][0]:.3f}; "
          f"3 closest {e2e['same_breed_of_3_closest']:.3f}", flush=True)
    rows.append([datetime.date.today().isoformat(), "", "END TO END, as shipped rule (300 gallery, species filter, 3 closest + 3 priority): colour + fur texture, no learned model",
                 json.dumps({"queries": 999, "data": "Oxford photos, development data"}), "share of the six shown with the visitor's breed",
                 round(e2e["same_breed_of_six"][0], 4), 0.0162, "", f"at least one same breed {e2e['at_least_one_same_breed'][0]:.3f}; baseline_score column = random animals of the guessed species"])
    out["colour_and_fur"] = res


def part_b(out, rows):
    tr = pd.read_csv(os.path.join(L.ADOPT, "train", "train.csv"))
    tr = tr.merge(pd.read_csv(os.path.join(RES, "folds_v2.csv"))[["PetID", "fold"]], on="PetID", validate="one_to_one")
    P = np.load(os.path.join(RES, "oof_wait_table_photo.npy"))
    y, fold = tr.AdoptionSpeed.to_numpy(), tr.fold.to_numpy()
    pred = np.zeros(len(tr), dtype=int)
    for k in range(5):                                   # classes cut as in the main evaluation: to the training folds' class shares
        tri, vai = fold != k, fold == k
        cuts = np.quantile((P[vai] @ np.arange(5)), np.cumsum(np.bincount(y[tri], minlength=5) / tri.sum())[:-1])
        pred[vai] = np.digitize(P[vai] @ np.arange(5), cuts)
    p4, y4 = P[:, 4], (y == 4).astype(int)
    states = pd.read_csv(os.path.join(L.ADOPT, "StateLabels.csv")).set_index("StateID").StateName
    n_list = tr.RescuerID.map(tr.RescuerID.value_counts())
    top_states = tr.State.value_counts().index[:5]
    groups = {
        "species": tr.Type.map({1: "dog", 2: "cat"}),
        "age": pd.cut(tr.Age, [-1, 2, 5, 11, 35, 10000], labels=["0-2 months", "3-5 months", "6-11 months", "1-2 years", "3 years and over"]).astype(str),
        "state": tr.State.where(tr.State.isin(top_states)).map(states).fillna("all other states"),
        "rescuer's listings": pd.cut(n_list, [0, 1, 5, 20, 100000], labels=["1 listing", "2-5", "6-20", "21 and over"]).astype(str),
        "listing type": np.where(tr.Quantity > 1, "group listing", "single animal"),
    }

    def measures(m):
        e = np.abs(pd.DataFrame({"b": pd.cut(p4[m], np.linspace(0, 1, 11), labels=False, include_lowest=True), "p": p4[m], "y": y4[m]})
                   .groupby("b").agg(n=("y", "size"), p=("p", "mean"), y=("y", "mean")).pipe(lambda d: (d.p - d.y) * d.n / d.n.sum())).sum()
        return {"animals": int(m.sum()), "still_waiting_share": float(y4[m].mean()), "kappa": float(cohen_kappa_score(y[m], pred[m], weights="quadratic")),
                "pr_auc": float(average_precision_score(y4[m], p4[m])), "brier": float(brier_score_loss(y4[m], p4[m])),
                "mean_predicted": float(p4[m].mean()), "predicted_minus_actual": float(p4[m].mean() - y4[m].mean()), "calibration_error": float(e)}

    res = {"all": measures(np.ones(len(tr), bool))}
    print("ALL", json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in res["all"].items()}))
    table = []
    for gname, col in groups.items():
        col = pd.Series(np.asarray(col))
        res[gname] = {}
        for val in sorted(col.unique(), key=lambda v: -int((col == v).sum())):
            m = (col == val).to_numpy()
            r = measures(m)
            res[gname][val] = r
            table.append((gname, val, r))
            print(f"{gname:20s} {val:22s} n={r['animals']:5d} waiting {r['still_waiting_share']:.3f} kappa {r['kappa']:.3f} pr-auc {r['pr_auc']:.3f} "
                  f"brier {r['brier']:.3f} predicted-actual {r['predicted_minus_actual']:+.3f} cal.err {r['calibration_error']:.3f}")
            rows.append([datetime.date.today().isoformat(), "", f"wait-time model by subgroup: {gname} = {val}",
                         json.dumps({"model": "table+photo, out of fold, folds_v2"}), "quadratic weighted kappa within the subgroup", round(r["kappa"], 4),
                         round(res["all"]["kappa"], 4), "", f"n {r['animals']}; PR-AUC {r['pr_auc']:.3f}; Brier {r['brier']:.3f}; mean predicted minus actual "
                         f"{r['predicted_minus_actual']:+.3f}; calibration error {r['calibration_error']:.3f}; baseline_score column = all animals"])
    big = [t for t in table if t[2]["animals"] >= 300]
    res["weakest_by_kappa"] = [(g, v, round(r["kappa"], 3)) for g, v, r in sorted(big, key=lambda t: t[2]["kappa"])[:4]]
    res["worst_calibrated"] = [(g, v, round(r["predicted_minus_actual"], 3)) for g, v, r in sorted(big, key=lambda t: -abs(t[2]["predicted_minus_actual"]))[:4]]
    print("weakest by kappa:", res["weakest_by_kappa"]); print("worst calibrated:", res["worst_calibrated"])
    out["wait_by_subgroup"] = res
    # C. time
    date_like = [c for c in tr.columns if any(w in c.lower() for w in ("date", "time", "year", "month", "day", "created", "posted"))]
    out["time_check"] = {"date_like_columns_in_adoption_train": date_like, "columns": list(tr.columns),
                         "verdict": "no date or order field" if not date_like else "see columns"}
    print("TIME CHECK: date-like columns:", date_like or "none", "| PetID looks like a hash:", tr.PetID.str.fullmatch(r"[0-9a-f]{9}").mean())


def main():
    out, rows = {}, []
    part_b(out, rows)
    part_a(out, rows)
    json.dump(out, open(os.path.join(RES, "leftovers.json"), "w"), indent=1, default=str)
    with open(os.path.join(RES, "experiments.csv"), "a", newline="") as f:
        csv.writer(f).writerows(rows)


if __name__ == "__main__":
    main()
