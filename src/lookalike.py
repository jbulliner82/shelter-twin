"""The look-alike score: what we optimise and report from round 5 on. Fixed before any training.

A. Visitor-style (home photos from the Oxford-IIIT Pet set, evaluation only), gallery = the first photo of every
   adoption-TEST animal with a photo (3,858):
     - share of the top 6 with the query's species
     - share of the top 6 with the query's breed (queries whose breed maps to a Breed1 label present in the gallery)
   The 999 Oxford photos are split once, by breed, seed 2027: a tuning half (14 per breed) and a locked half
   (13 per breed). Choices use the tuning half. The locked half is reported only for the final pick.
B. Starter photos, fold 1 (query = an animal's first photo, gallery = one photo per animal, true animal excluded),
   share of the top 5 with the same:
     - Breed1, for named-breed queries only (not Mixed Breed, not unknown, not a Domestic Short/Medium/Long Hair
       catch-all, and no second breed)
     - Color1, FurLength, MaturitySize (queries where the value is specified)
PRIMARY number for choices: A, same breed in the top 6, tuning half.
GUARDS: A same species must not fall by more than 0.005; the mean of the four B shares must not fall by more than 0.01.
Every number comes with a 95% range from resampling queries and with its chance level.
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
ADOPT = os.path.join(ROOT, "data", "petfinder-adoption-prediction")
OX = os.path.join(ROOT, "data", "outside", "oxford_pets")
SEED = 2027
CATCH_ALL = {0, 307, 264, 265, 266}   # unknown, Mixed Breed, Domestic Long / Medium / Short Hair
RENAME = {"american pit bull terrier": "pit bull terrier", "newfoundland": "newfoundland dog",
          "scottish terrier": "scottish terrier scottie", "sphynx": "sphynx (hairless cat)"}
GUARD_SPECIES, GUARD_STARTER = 0.005, 0.01


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def named_breed(df):
    return (~df.Breed1.isin(CATCH_ALL)) & ((df.Breed2 == 0) | (df.Breed2 == df.Breed1))


def boot(x, n=2000):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return [float("nan")] * 3
    b = x[np.random.RandomState(SEED).randint(0, len(x), size=(n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def oxford_split():
    """The 999 Oxford photos with their half. Written once to results/outside/oxford_split.csv and then only read."""
    path = os.path.join(RES, "outside", "oxford_split.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    ox = pd.read_csv(os.path.join(OX, "annotations", "list.txt"), sep=" ", comment="#", header=None,
                     names=["image", "class_id", "species", "breed_id"])
    ox["breed"] = ox.image.str.rsplit("_", n=1).str[0].str.replace("_", " ").str.lower()
    ox = ox.groupby("breed").sample(27, random_state=SEED).sort_values("image").reset_index(drop=True)
    breeds = pd.read_csv(os.path.join(ADOPT, "BreedLabels.csv"))
    ids = {(int(t), n.lower()): int(b) for b, t, n in zip(breeds.BreedID, breeds.Type, breeds.BreedName)}
    ox["Type"] = ox.species.map({2: 1, 1: 2})   # PetFinder: 1 dog, 2 cat
    ox["Breed1"] = [ids.get((t, RENAME.get(b, b)), -1) for t, b in zip(ox.Type, ox.breed)]
    rng = np.random.RandomState(SEED)
    ox["half"] = "locked"
    for _, g in ox.groupby("breed"):
        ox.loc[rng.permutation(g.index)[:14], "half"] = "tuning"
    ox[["image", "breed", "Type", "Breed1", "half"]].to_csv(path, index=False)
    return ox[["image", "breed", "Type", "Breed1", "half"]]


def oxford_reserve():
    """FINAL RESERVE. The 6,350 Oxford-IIIT Pet photos that were never drawn into the 999-photo sample: never embedded,
    scored or looked at. All 999 sampled photos have been used for design choices (rounds 4 to 7), including the half
    called "locked", so they are development data. The reserve is to be scored ONCE, end to end, after the system is
    frozen for submission. Do not call this function before then."""
    used = set(oxford_split().image)
    rating = os.path.join(RES, "outside", "oxford_rating_150.csv")   # 150 reserve photos given to the blind rating study only
    if os.path.exists(rating) and not _building_rating_study():
        used |= set(pd.read_csv(rating).image)
    ox = pd.read_csv(os.path.join(OX, "annotations", "list.txt"), sep=" ", comment="#", header=None,
                     names=["image", "class_id", "species", "breed_id"])
    return ox[~ox.image.isin(used)].reset_index(drop=True)


def _building_rating_study():
    return os.path.basename(sys.argv[0]) == "make_rating_study.py" if sys.argv else False


def test_gallery():
    te = pd.read_csv(os.path.join(ADOPT, "test", "test.csv"))
    return te[(te.PhotoAmt >= 1) & te.Type.isin([1, 2])].reset_index(drop=True)


def site_gallery_petids(n=300):
    """The animals in the site's demo gallery: the same draw src/build_site_data.py makes (single-animal test listings
    with a photo, in a fixed random order, seed 2027, leaving out the photos with visible writing listed by position in
    results/gallery_screen.json). Here so that scripts that run BEFORE the site is built can use it."""
    import json
    te = pd.read_csv(os.path.join(ADOPT, "test", "test.csv"))
    ok = te[(te.Quantity == 1) & (te.PhotoAmt >= 1) & te.Type.isin([1, 2])]
    order = ok.sample(frac=1, random_state=SEED)
    screen = os.path.join(RES, "gallery_screen.json")
    if not os.path.exists(screen):
        return order.PetID.tolist()[:n]
    rec = json.load(open(screen))
    left_out, last = set(rec["left_out_positions"]), int(rec["screened_positions"].split(" to ")[1])
    keep = [k for k in range(1, last + 1) if k not in left_out][:n]
    return order.PetID.iloc[[k - 1 for k in keep]].tolist()


def frozen_embeddings():
    """Full-precision DINOv2 embeddings (unit length) for the Oxford photos, the test gallery and the fold-1 pairs."""
    import multiprocessing as mp
    import embed_all as E
    ox, te = oxford_split(), test_gallery()
    p = os.path.join(RES, "emb", "fp32_oxford.npy")
    if os.path.exists(p):
        e_ox = np.load(p)
    else:
        with mp.Pool(24) as pool:
            e_ox = E.embed_paths(E.make_session(), pool, [os.path.join(OX, "images", f"{n}.jpg") for n in ox.image])
        np.save(p, e_ox)
    files = pd.read_csv(os.path.join(RES, "emb", "dinov2_fp32_test_files.csv")).file
    row = pd.Series(np.arange(len(files)), index=files)
    e_te = np.load(os.path.join(RES, "emb", "dinov2_fp32_test.npy"))[row[[f"{p_}-1.jpg" for p_ in te.PetID]].to_numpy()]
    tfiles = pd.read_csv(os.path.join(RES, "emb", "dinov2_fp32_train_files.csv")).file
    trow = pd.Series(np.arange(len(tfiles)), index=tfiles)
    e_tr = np.load(os.path.join(RES, "emb", "dinov2_fp32_train.npy"))
    pairs = pd.read_csv(os.path.join(RES, "pairs_fold1.csv"))
    return {"ox": ox, "te": te, "e_ox": l2(e_ox), "e_te": l2(e_te), "pairs1": pairs,
            "e_q1": l2(e_tr[trow[pairs["query"]].to_numpy()]), "e_g1": l2(e_tr[trow[pairs["gallery"]].to_numpy()]),
            "train_emb": e_tr, "train_row": trow}


def starter_meta(pet_ids):
    tr = pd.read_csv(os.path.join(ADOPT, "train", "train.csv"),
                     usecols=["PetID", "Type", "Breed1", "Breed2", "Color1", "FurLength", "MaturitySize", "Quantity"]).set_index("PetID")
    return tr.loc[pet_ids].reset_index()


def visitor_core(q, g, qt, qb, gt, gb, label=""):
    """q: query embeddings with their species qt and Breed1 qb; g: gallery embeddings with gt, gb."""
    top = np.argsort(-(l2(q) @ l2(g).T), axis=1)[:, :6]
    has = (qb > 0) & np.isin(qb, gb)
    per_query_breed = (gb[top[has]] == qb[has][:, None]).mean(1)
    return {"half": label, "queries": int(len(q)), "breed_queries": int(has.sum()),
            "same_species_top6": boot((gt[top] == qt[:, None]).mean(1)),
            "same_species_chance": float(np.mean([(gt == t).mean() for t in qt])),
            "same_breed_top6": boot(per_query_breed),
            "same_breed_chance": float(np.mean([(gb == b).mean() for b in qb[has]])) if has.any() else float("nan")}, per_query_breed


def visitor_score(q, g, ox, te, half):
    """q: embeddings of all 999 Oxford photos in oxford_split() order; g: the test gallery. half: 'tuning' or 'locked'."""
    m = (ox.half == half).to_numpy()
    return visitor_core(q[m], g, ox.Type.to_numpy()[m], ox.Breed1.to_numpy()[m], te.Type.to_numpy(), te.Breed1.to_numpy(), half)[0]


def starter_score(q, g, meta):
    """Fold-1 starter photos. Row i of q and g is the same animal; that animal is left out of its own results."""
    sim = l2(q) @ l2(g).T
    n = len(sim)
    sim[np.arange(n), np.arange(n)] = -np.inf
    top = np.argpartition(-sim, 5, axis=1)[:, :5]
    out = {}
    for col, ok in (("Breed1", named_breed(meta).to_numpy()), ("Color1", (meta.Color1 > 0).to_numpy()),
                    ("FurLength", (meta.FurLength > 0).to_numpy()), ("MaturitySize", (meta.MaturitySize > 0).to_numpy())):
        v = meta[col].to_numpy()
        counts = pd.Series(v).value_counts()
        out[col] = {"queries": int(ok.sum()), "share": boot((v[top[ok]] == v[ok][:, None]).mean(1)),
                    "chance": float(((counts[v[ok]].to_numpy() - 1) / (n - 1)).mean())}
    out["mean_of_four"] = float(np.mean([out[c]["share"][0] for c in ("Breed1", "Color1", "FurLength", "MaturitySize")]))
    return out


def line(v, s):
    f = lambda x: f"{x[0]:.3f} ({x[1]:.3f}-{x[2]:.3f})"  # noqa: E731
    return (f"visitor[{v['half']}] species {f(v['same_species_top6'])} breed {f(v['same_breed_top6'])} | "
            f"starter breed {f(s['Breed1']['share'])} colour {f(s['Color1']['share'])} fur {f(s['FurLength']['share'])} "
            f"size {f(s['MaturitySize']['share'])} mean4 {s['mean_of_four']:.3f}")


if __name__ == "__main__":
    import json
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    D = frozen_embeddings()
    meta = starter_meta(D["pairs1"].PetID)
    v = visitor_score(D["e_ox"], D["e_te"], D["ox"], D["te"], "tuning")
    s = starter_score(D["e_q1"], D["e_g1"], meta)
    print("Oxford split:", D["ox"].half.value_counts().to_dict(), "| gallery", len(D["te"]))
    print("DINOv2 as published:", line(v, s))
    print("chance: species", round(v["same_species_chance"], 3), "breed", round(v["same_breed_chance"], 4),
          {c: round(s[c]["chance"], 3) for c in ("Breed1", "Color1", "FurLength", "MaturitySize")},
          "| queries:", v["queries"], v["breed_queries"], {c: s[c]["queries"] for c in ("Breed1", "Color1", "FurLength", "MaturitySize")})
    json.dump({"as_published": {"visitor_tuning": v, "starter_fold1": s}}, open(os.path.join(RES, "lookalike_baseline.json"), "w"), indent=1)
