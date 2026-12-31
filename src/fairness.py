"""Who gets shown? Run the 999 visitor-style photos through the site's ranking rule and count showings per animal.

Uses what the site ships: 8-bit DINOv2 embedding as published, species guess, the 300-animal gallery and its
predicted waits. Compares the current rule with three simple alternatives.
Usage: python -I src/fairness.py
"""
import csv
import datetime
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lookalike as L  # noqa: E402

ROOT, RES = L.ROOT, L.RES
CLOSE_K, SHOW = 12, 6


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())) if x.sum() else 0.0


def main():
    te = L.test_gallery()
    ids = pd.read_csv(os.path.join(RES, "site_gallery_ids.csv"))
    rows = te.reset_index().set_index("PetID").loc[ids.PetID, "index"].to_numpy()
    g = np.load(os.path.join(RES, "emb", "int8_adoption_test_first.npz"))["emb"][rows]
    q = np.load(os.path.join(RES, "emb", "int8_oxford.npz"))["emb"]
    gal = json.load(open(os.path.join(ROOT, "site", "gallery", "gallery.json")))["animals"]
    p_wait = np.array([a["p_wait100"] for a in gal])
    is_dog = np.array([a["species"] == "dog" for a in gal])
    pc = np.load(os.path.join(ROOT, "models", "petcheck.npz"))
    q_dog = (q @ pc["sw"] + pc["sb"]) > 0
    proj = os.path.join(ROOT, "site", "gallery", "projection.bin")
    if os.path.exists(proj):   # the site applies the look-alike head after the species guess
        Wt = np.fromfile(proj, dtype="<f4").reshape(384, 384)
        sim = L.l2(q @ Wt.T) @ L.l2(g @ Wt.T).T
    else:
        sim = q @ g.T
    sim = np.where(is_dog[None, :] == q_dog[:, None], sim, -np.inf)
    close = np.argsort(-sim, axis=1)[:, :CLOSE_K]            # 12 closest, best first
    rng = np.random.RandomState(L.SEED)

    def current(c):
        return c[np.argsort(-p_wait[c], kind="stable")[:SHOW]]

    def closest_only(c):
        return c[:SHOW]

    def three_and_three(c):
        rest = c[3:]
        return np.r_[c[:3], rest[np.argsort(-p_wait[rest], kind="stable")[:3]]]

    def weighted_draw(c):
        w = p_wait[c] + 0.05
        return rng.choice(c, SHOW, replace=False, p=w / w.sum())

    out = {"queries": int(len(q)), "dog_queries": int(q_dog.sum()), "gallery": {"animals": 300, "dogs": int(is_dog.sum())},
           "ever_in_the_12_closest": int(len(np.unique(close))), "policies": {}}
    tercile = pd.qcut(p_wait, 3, labels=["shortest third", "middle third", "longest third"])
    for name, fn in (("current: 12 closest, 6 longest waits", current), ("6 closest only", closest_only),
                     ("3 closest + 3 longest waits of the other 9", three_and_three),
                     ("6 drawn from the 12, chance in proportion to predicted wait", weighted_draw)):
        shown = np.array([fn(c) for c in close])
        counts = np.bincount(shown.ravel(), minlength=300)
        pos = np.array([[np.where(c == a)[0][0] + 1 for a in s] for c, s in zip(close, shown)])
        order = np.sort(counts)[::-1]
        r = {"animals_ever_shown": int((counts > 0).sum()), "animals_never_shown": int((counts == 0).sum()),
             "share_of_showings_top10_animals": float(order[:10].sum() / counts.sum()),
             "share_of_showings_top30_animals": float(order[:30].sum() / counts.sum()),
             "most_shown_animal_share_of_queries": float(order[0] / len(q)),
             "gini": gini(counts), "mean_look_alike_rank_shown": float(pos.mean()),
             "mean_predicted_wait_shown": float(p_wait[shown].mean()),
             "mean_predicted_wait_never_shown": float(p_wait[counts == 0].mean()) if (counts == 0).any() else None,
             "by_wait_third": {str(t): {"animals": int((tercile == t).sum()), "ever_shown": int(((counts > 0) & (tercile == t)).sum()),
                                        "share_of_showings": float(counts[tercile == t].sum() / counts.sum())}
                               for t in tercile.categories}}
        out["policies"][name] = r
        print(f"{name}\n   shown at least once {r['animals_ever_shown']} of 300 | top 10 animals take {r['share_of_showings_top10_animals']:.1%} "
              f"of showings, top 30 take {r['share_of_showings_top30_animals']:.1%} | most-shown animal appears for "
              f"{r['most_shown_animal_share_of_queries']:.1%} of visitors | Gini {r['gini']:.2f} | mean look-alike rank {r['mean_look_alike_rank_shown']:.1f} "
              f"| mean predicted wait shown {r['mean_predicted_wait_shown']:.2f}\n   by predicted wait: "
              + "; ".join(f"{t}: {v['ever_shown']}/{v['animals']} shown, {v['share_of_showings']:.1%} of showings" for t, v in r["by_wait_third"].items()))
    out["gallery_mean_predicted_wait"] = float(p_wait.mean())
    out["wait_third_cutoffs"] = [float(x) for x in np.quantile(p_wait, [1 / 3, 2 / 3])]
    json.dump(out, open(os.path.join(RES, "fairness.json"), "w"), indent=1)
    import subprocess
    try:
        ver = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        ver = "no-git"
    with open(os.path.join(RES, "experiments.csv"), "a", newline="") as f:
        w = csv.writer(f)
        for name, r in out["policies"].items():
            w.writerow([datetime.date.today().isoformat(), ver, f"fairness of showings, rule: {name}",
                        json.dumps({"queries": 999, "gallery": 300, "close_k": CLOSE_K, "show": SHOW}),
                        "gallery animals shown at least once (of 300)", r["animals_ever_shown"], "", "",
                        f"top 10 animals take {r['share_of_showings_top10_animals']:.3f} of showings; Gini {r['gini']:.3f}; "
                        f"mean look-alike rank {r['mean_look_alike_rank_shown']:.2f}; mean predicted wait shown {r['mean_predicted_wait_shown']:.3f}; "
                        f"shortest-wait third shown: {r['by_wait_third']['shortest third']['ever_shown']}/{r['by_wait_third']['shortest third']['animals']}"])
    print(f"ever among the 12 closest for some visitor: {out['ever_in_the_12_closest']} of 300; gallery mean predicted wait {p_wait.mean():.2f}; "
          f"third cut-offs {out['wait_third_cutoffs']}")


if __name__ == "__main__":
    main()
