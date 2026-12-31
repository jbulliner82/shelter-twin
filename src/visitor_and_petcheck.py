"""Two tests with outside photos, both using the model the site ships (8-bit DINOv2, then the linear head).

A. Visitor-style test: about 1,000 Oxford-IIIT Pet photos (home photos, evaluation only) as stand-in visitor
   photos. For the top 6 results: share with the same species, and for breeds that map cleanly to Breed1,
   the same breed. Against the site's 300-animal gallery and against every adoption-test animal with a photo.
   Same numbers for the colour histogram.
B. "Is this a pet?" check: logistic regression on the raw embedding, cats and dogs (starter photos, folds 2-4)
   against non-pet photos (Open Images validation, CC BY 2.0). Threshold set on validation photos; false
   refusals and false accepts reported on held-out photos, including Oxford photos never used for training.
Usage: python -I src/visitor_and_petcheck.py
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
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import embed_all as E  # noqa: E402
import evalkit as K  # noqa: E402
import retrieval_eval as R  # noqa: E402

ROOT, RES = R.ROOT, R.RES
ADOPT = os.path.join(ROOT, "data", "petfinder-adoption-prediction")
OX = os.path.join(ROOT, "data", "outside", "oxford_pets")
OI = os.path.join(ROOT, "data", "outside", "open_images", "images")
INT8 = os.path.join(ROOT, "models", "onnx", "dinov2_vits14_int8_dynamic.onnx")
SEED = 2027
# Oxford breed name -> PetFinder BreedName, where the wording differs
RENAME = {"american pit bull terrier": "pit bull terrier", "newfoundland": "newfoundland dog",
          "scottish terrier": "scottish terrier scottie", "sphynx": "sphynx (hairless cat)"}


def boot_mean(x, n=2000):
    x = np.asarray(x, dtype=float)
    rng = np.random.RandomState(SEED)
    b = x[rng.randint(0, len(x), size=(n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def embed_list(sess, pool, paths, cache_name, with_hist=False):
    cache = os.path.join(RES, "emb", cache_name + ".npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["emb"], (z["hist"] if with_hist else None)
    embs, hists = [], []
    for i in range(0, len(paths), 1024):
        imgs = np.stack(pool.starmap(E.load, [(p, 1.0) for p in paths[i:i + 1024]], chunksize=32))
        embs.append(E.embed_imgs(sess, imgs))
        if with_hist:
            hists.append(R.colour_hist(imgs))
    emb = K.l2(np.concatenate(embs))
    hist = np.concatenate(hists) if with_hist else np.zeros(0)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, emb=emb, hist=hist)
    return emb, (hist if with_hist else None)


def main():
    t0 = time.time()
    rows, out = [], {}
    ver, today = R.code_version(), datetime.date.today().isoformat()

    # ---------- photo lists
    ox = pd.read_csv(os.path.join(OX, "annotations", "list.txt"), sep=" ", comment="#", header=None,
                     names=["image", "class_id", "species", "breed_id"])
    ox["breed"] = ox.image.str.rsplit("_", n=1).str[0].str.replace("_", " ").str.lower()
    ox = ox.groupby("breed").sample(27, random_state=SEED).sort_values("image").reset_index(drop=True)
    ox["Type"] = ox.species.map({2: 1, 1: 2})  # PetFinder: 1 dog, 2 cat; Oxford: 1 cat, 2 dog
    ox_paths = [os.path.join(OX, "images", f"{n}.jpg") for n in ox.image]

    te = pd.read_csv(os.path.join(ADOPT, "test", "test.csv"))
    te = te[(te.PhotoAmt >= 1) & te.Type.isin([1, 2])].reset_index(drop=True)
    te_paths = [os.path.join(ADOPT, "test_images", f"{p}-1.jpg") for p in te.PetID]

    folds = pd.read_csv(os.path.join(RES, "folds_v2.csv")).set_index("PetID").fold
    tr_files = pd.read_csv(os.path.join(RES, "emb", "dinov2_fp32_train_files.csv")).file
    tr_fold = tr_files.str.rsplit("-", n=1).str[0].map(folds)
    rng = np.random.RandomState(SEED)
    pet_tr = tr_files[tr_fold.isin([2, 3, 4])].sample(1500, random_state=rng).tolist()
    pet_va = tr_files[tr_fold == 1].sample(400, random_state=rng).tolist()
    pet_te = tr_files[tr_fold == 0].sample(500, random_state=rng).tolist()

    oi = pd.read_csv(os.path.join(RES, "outside", "open_images_used.csv")).sample(frac=1, random_state=SEED).reset_index(drop=True)
    oi["split"] = "train"
    for kind, g in oi.groupby("kind"):
        n = len(g)
        oi.loc[g.index[: n // 5], "split"] = "test"
        oi.loc[g.index[n // 5: 2 * n // 5], "split"] = "val"
    oi["is_pet"] = oi.kind.str.startswith("pet_")
    oi_paths = [os.path.join(OI, f"{i}.jpg") for i in oi.ImageID]

    sess = E.make_session(INT8)
    with mp.Pool(24) as pool:
        e_ox, h_ox = embed_list(sess, pool, ox_paths, "int8_oxford", True)
        e_te, h_te = embed_list(sess, pool, te_paths, "int8_adoption_test_first", True)
        e_oi, _ = embed_list(sess, pool, oi_paths, "int8_open_images_v2")
        e_ptr, _ = embed_list(sess, pool, [os.path.join(ADOPT, "train_images", f) for f in pet_tr], "int8_pets_train")
        e_pva, _ = embed_list(sess, pool, [os.path.join(ADOPT, "train_images", f) for f in pet_va], "int8_pets_val")
        e_pte, _ = embed_list(sess, pool, [os.path.join(ADOPT, "train_images", f) for f in pet_te], "int8_pets_test")
    print(f"embedded: oxford {len(e_ox)}, adoption test {len(e_te)}, open images {len(e_oi)}, "
          f"pets {len(e_ptr)}/{len(e_pva)}/{len(e_pte)}; {(time.time() - t0) / 60:.1f} min", flush=True)

    # ---------- A. visitor-style test
    old_head = os.path.join(ROOT, "models", "head", "linear_seed0.pt")    # the round 3 same-animal head, if train_head.py was run
    W = torch.load(old_head, map_location="cpu")["weight"].numpy() if os.path.exists(old_head) else None
    proj = lambda e: K.l2(e @ W.T)  # noqa: E731
    breeds = pd.read_csv(os.path.join(ADOPT, "BreedLabels.csv"))
    name_to_id = {(int(t), n.lower()): int(b) for b, t, n in zip(breeds.BreedID, breeds.Type, breeds.BreedName)}
    ox["Breed1"] = [name_to_id.get((t, RENAME.get(b, b)), -1) for t, b in zip(ox.Type, ox.breed)]
    mapped = ox[ox.Breed1 > 0].breed.unique().tolist()
    out["breeds_mapped"] = sorted(mapped)
    out["breeds_not_mapped"] = sorted(set(ox.breed) - set(mapped))
    import lookalike as L
    site_rows = te.reset_index().set_index("PetID").loc[L.site_gallery_petids(), "index"].to_numpy()   # the same 300 the site will show
    gpath = os.path.join(ROOT, "site", "gallery", "gallery.json")       # only there once the site has been built
    p_wait = np.array([a["p_wait100"] for a in json.load(open(gpath))["animals"]]) if os.path.exists(gpath) else None

    out["visitor"] = {}
    for gname, rows_idx in (("site gallery, 300 animals", site_rows), (f"all adoption-test animals with a photo, {len(te)}", np.arange(len(te)))):
        gt, gb = te.Type.to_numpy()[rows_idx], te.Breed1.to_numpy()[rows_idx]
        out["visitor"][gname] = {"gallery_share_dog": float((gt == 1).mean())}
        systems = [("8-bit DINOv2 as published", e_ox, e_te[rows_idx]), ("colour histogram", K.l2(h_ox), K.l2(h_te[rows_idx]))]
        if W is not None:
            systems.insert(0, ("site model (8-bit DINOv2 + head)", proj(e_ox), proj(e_te[rows_idx])))
        for mname, q, g in systems:
            sim = q @ g.T
            top = np.argsort(-sim, axis=1)[:, :6]
            sp = (gt[top] == ox.Type.to_numpy()[:, None]).mean(1)
            r = {"same_species_top6": boot_mean(sp), "same_species_top1": boot_mean(gt[top[:, 0]] == ox.Type.to_numpy()),
                 "same_species_cats": float(sp[ox.Type.to_numpy() == 2].mean()), "same_species_dogs": float(sp[ox.Type.to_numpy() == 1].mean())}
            if len(rows_idx) == 300 and mname.startswith("site") and p_wait is not None:
                top12 = np.argsort(-sim, axis=1)[:, :12]
                order = np.argsort(-p_wait[top12], axis=1, kind="stable")[:, :6]
                shown = np.take_along_axis(top12, order, axis=1)
                r["same_species_as_shown_on_site"] = boot_mean((gt[shown] == ox.Type.to_numpy()[:, None]).mean(1))
            m = (ox.Breed1 > 0).to_numpy()
            present = m & np.isin(ox.Breed1.to_numpy(), gb)
            if present.any():
                qb = ox.Breed1.to_numpy()[present]
                r["same_breed_top6_mapped_breeds_present_in_gallery"] = boot_mean((gb[top[present]] == qb[:, None]).mean(1))
                r["same_breed_any_of_top6"] = boot_mean((gb[top[present]] == qb[:, None]).any(1))
                r["same_breed_chance"] = float(np.mean([(gb == b).mean() for b in qb]))
                r["breed_queries"] = int(present.sum())
                r["breeds_present"] = int(len(set(qb)))
            out["visitor"][gname][mname] = r
            s = r["same_species_top6"]
            print(f"[{gname}] {mname}: same species top-6 {s[0]:.3f} ({s[1]:.3f}-{s[2]:.3f})"
                  + (f"; same breed top-6 {r['same_breed_top6_mapped_breeds_present_in_gallery'][0]:.3f} "
                     f"(chance {r['same_breed_chance']:.3f}, {r['breed_queries']} queries, {r['breeds_present']} breeds); "
                     f"any of 6 {r['same_breed_any_of_top6'][0]:.3f}" if "breed_queries" in r else "")
                  + (f"; as shown on site {r['same_species_as_shown_on_site'][0]:.3f}" if "same_species_as_shown_on_site" in r else ""), flush=True)
            rows.append([today, ver, f"visitor-style test (Oxford-IIIT Pet photos as queries), {mname}",
                         json.dumps({"queries": len(ox), "gallery": gname, "pixels": 224}),
                         "share of top-6 results with the query's species", round(s[0], 4),
                         round(float(np.where(ox.Type.to_numpy() == 1, (gt == 1).mean(), (gt == 2).mean()).mean()), 4), "",
                         f"95% range {s[1]:.3f}-{s[2]:.3f}; cats {r['same_species_cats']:.3f}, dogs {r['same_species_dogs']:.3f}"
                         + (f"; same Breed1 in top-6 {r['same_breed_top6_mapped_breeds_present_in_gallery'][0]:.3f} vs chance "
                            f"{r['same_breed_chance']:.3f} on {r['breed_queries']} queries of {r['breeds_present']} breeds"
                            if "breed_queries" in r else "") + "; baseline_score column = chance"])

    # ---------- B. pet check
    tr_type = pd.read_csv(os.path.join(ADOPT, "train", "train.csv"), usecols=["PetID", "Type"]).set_index("PetID").Type
    type_of = lambda files: tr_type.loc[[f.rsplit("-", 1)[0] for f in files]].to_numpy()  # noqa: E731
    sel = lambda split, pet: ((oi.split == split) & (oi.is_pet == pet)).to_numpy()  # noqa: E731
    neg = {s_: e_oi[sel(s_, False)] for s_ in ("train", "val", "test")}
    oip = {s_: e_oi[sel(s_, True)] for s_ in ("train", "val", "test")}
    oi_kind_test = oi.kind[sel("test", False)].to_numpy()

    def fit_check(pos_train, pos_val, label):
        Xtr = np.vstack([pos_train, neg["train"]])
        ytr = np.r_[np.ones(len(pos_train)), np.zeros(len(neg["train"]))]
        best = None
        for C in (0.1, 1.0, 10.0, 100.0):
            clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xtr, ytr)
            thr = float(np.percentile(clf.predict_proba(pos_val)[:, 1], 2.0))   # refuse at most 2% of validation pets
            fa = float((clf.predict_proba(neg["val"])[:, 1] >= thr).mean())
            if best is None or fa < best[0]:
                best = (fa, C, thr, clf)
        fa_val, C, thr, clf = best
        p_neg = clf.predict_proba(neg["test"])[:, 1]
        res = {"C": C, "threshold": thr, "validation_non_pets_accepted": fa_val, "held_out": {
            "pets refused: starter photos, fold 0 (500)": boot_mean(clf.predict_proba(e_pte)[:, 1] < thr),
            f"pets refused: Open Images cats and dogs ({len(oip['test'])})": boot_mean(clf.predict_proba(oip["test"])[:, 1] < thr),
            "pets refused: Oxford pets, never trained on (999)": boot_mean(clf.predict_proba(e_ox)[:, 1] < thr),
            f"non-pets accepted: all ({len(p_neg)})": boot_mean(p_neg >= thr),
            f"non-pets accepted: other animals ({int((oi_kind_test == 'other_animal').sum())})": boot_mean(p_neg[oi_kind_test == "other_animal"] >= thr),
            f"non-pets accepted: no animal ({int((oi_kind_test == 'random').sum())})": boot_mean(p_neg[oi_kind_test == "random"] >= thr)}}
        print(f"pet check [{label}]: C={C}, threshold {thr:.3f}; validation non-pets accepted {fa_val:.3f}")
        for k, v in res["held_out"].items():
            print(f"  {k}: {v[0]:.3f} ({v[1]:.3f}-{v[2]:.3f})")
            rows.append([today, ver, f"pet check: logistic regression on the 8-bit DINOv2 embedding; positives: {label}",
                         json.dumps({"C": C, "threshold": round(thr, 4), "negatives": f"{len(neg['train'])} Open Images non-pet photos"}),
                         f"held-out error rate, {k}", round(v[0], 4), "", round((time.time() - t0) / 60, 2),
                         f"95% range {v[1]:.3f}-{v[2]:.3f}; threshold set to refuse 2% of validation pets"])
        return clf, thr, res

    out["pet_check"] = {}
    _, _, out["pet_check"]["starter photos only"] = fit_check(e_ptr, e_pva, "starter photos only")
    clf, thr, out["pet_check"]["starter photos + Open Images cats and dogs (shipped)"] = fit_check(
        np.vstack([e_ptr, oip["train"]]), np.vstack([e_pva, oip["val"]]), "starter photos + Open Images cats and dogs")
    # the no-training alternative: refuse when the best match in the site gallery is weak
    g300 = e_te[site_rows]
    best_sim = lambda e: (e @ g300.T).max(1)  # noqa: E731
    thr2 = float(np.percentile(best_sim(np.vstack([e_pva, oip["val"]])), 2.0))
    out["pet_check"]["alternative: best gallery similarity, no training"] = {
        "threshold": thr2, "Oxford pets refused": float((best_sim(e_ox) < thr2).mean()),
        "starter pets fold 0 refused": float((best_sim(e_pte) < thr2).mean()),
        "non-pets accepted": float((best_sim(neg["test"]) >= thr2).mean())}
    print("  alternative (best gallery similarity, no training):", json.dumps(out["pet_check"]["alternative: best gallery similarity, no training"]))

    # ---------- C. species guess (dog or cat) so the site only shows the visitor's species
    kinds = oi.kind.to_numpy()
    oi_type = lambda split: np.where(kinds[sel(split, True)] == "pet_dog", 1, 2)  # noqa: E731
    Xs = np.vstack([e_ptr, oip["train"]])
    ys = np.r_[type_of(pet_tr), oi_type("train")]
    sp = LogisticRegression(C=10.0, max_iter=3000, class_weight="balanced").fit(Xs, (ys == 1).astype(int))
    acc = {"Oxford pets, never trained on (999)": boot_mean((sp.predict(e_ox) == 1) == (ox.Type.to_numpy() == 1)),
           f"Open Images cats and dogs ({len(oip['test'])})": boot_mean((sp.predict(oip["test"]) == 1) == (oi_type("test") == 1)),
           "starter photos, fold 0 (500)": boot_mean((sp.predict(e_pte) == 1) == (type_of(pet_te) == 1))}
    out["species_guess_accuracy"] = acc
    for k, v in acc.items():
        print(f"species guess accuracy, {k}: {v[0]:.3f} ({v[1]:.3f}-{v[2]:.3f})")
        rows.append([today, ver, "species guess (dog or cat): logistic regression on the 8-bit DINOv2 embedding",
                     json.dumps({"C": 10.0, "train": "starter photos (folds 2-4) + Open Images cats and dogs"}),
                     f"held-out accuracy, {k}", round(v[0], 4), "", "", f"95% range {v[1]:.3f}-{v[2]:.3f}"])
    # what the site now does: as-published embedding, gallery limited to the guessed species
    pred_dog = sp.predict(e_ox) == 1
    out["visitor_with_species_filter"] = {}
    for gname, rows_idx in (("site gallery, 300 animals", site_rows), (f"all adoption-test animals with a photo, {len(te)}", np.arange(len(te)))):
        gt, gb = te.Type.to_numpy()[rows_idx], te.Breed1.to_numpy()[rows_idx]
        sim = e_ox @ e_te[rows_idx].T
        sim = np.where((gt == 1)[None, :] == pred_dog[:, None], sim, -np.inf)
        top = np.argsort(-sim, axis=1)[:, :6]
        m = (ox.Breed1 > 0).to_numpy() & np.isin(ox.Breed1.to_numpy(), gb)
        qb = ox.Breed1.to_numpy()[m]
        r = {"same_species_top6": boot_mean((gt[top] == ox.Type.to_numpy()[:, None]).mean(1)),
             "same_breed_top6": boot_mean((gb[top[m]] == qb[:, None]).mean(1)),
             "same_breed_any_of_top6": boot_mean((gb[top[m]] == qb[:, None]).any(1)), "breed_queries": int(m.sum())}
        out["visitor_with_species_filter"][gname] = r
        print(f"[{gname}] as published + species filter: same species top-6 {r['same_species_top6'][0]:.3f} "
              f"({r['same_species_top6'][1]:.3f}-{r['same_species_top6'][2]:.3f}); same breed top-6 {r['same_breed_top6'][0]:.3f}; any of 6 {r['same_breed_any_of_top6'][0]:.3f}")
        rows.append([today, ver, "visitor-style test (Oxford-IIIT Pet photos as queries), 8-bit DINOv2 as published + species filter (as shipped)",
                     json.dumps({"queries": len(ox), "gallery": gname, "pixels": 224}),
                     "share of top-6 results with the query's species", round(r["same_species_top6"][0], 4), "", "",
                     f"95% range {r['same_species_top6'][1]:.3f}-{r['same_species_top6'][2]:.3f}; same Breed1 in top-6 "
                     f"{r['same_breed_top6'][0]:.3f} on {r['breed_queries']} queries"])
    np.savez(os.path.join(ROOT, "models", "petcheck.npz"), w=clf.coef_[0].astype("<f4"), b=np.float32(clf.intercept_[0]), threshold=thr,
             sw=sp.coef_[0].astype("<f4"), sb=np.float32(sp.intercept_[0]))
    json.dump(out, open(os.path.join(RES, "visitor_and_petcheck.json"), "w"), indent=1)
    with open(os.path.join(RES, "experiments.csv"), "a", newline="") as f:
        csv.writer(f).writerows(rows)
    print("breeds mapped:", out["breeds_mapped"])
    print("not mapped:", out["breeds_not_mapped"])


if __name__ == "__main__":
    main()
