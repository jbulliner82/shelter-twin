"""Round 19, piece B: would a "best photo" picker on the site's own embedding be worth shipping?

PLAN, WRITTEN BEFORE ANY RESULT WAS SEEN (2026-12-31)
1. Score test. A small head on the frozen DINOv2 embedding predicts the Pawpularity score (1 to 100).
   Primary head: ridge regression on the unit-length embedding, strength chosen inside the training folds.
   Second head, reported beside it: a one-hidden-layer network (128 units).
   Folds: results/paw_folds.csv (5 folds; duplicate families stay together; the photos shared with the adoption set
   sit in their animal's fold). Pawpularity photos matched to the adoption TEST table (the site's gallery comes from
   it) are left out altogether.
   Compared with: predict-the-mean; four measurements taken from the same 224-pixel square the model sees
   (sharpness = variance of the Laplacian, brightness = mean luma, contrast = luma spread, centre focus = share of
   edge energy in the middle half, our stand-in for subject size because neither data set has subject boxes), plus
   photo resolution; a ridge on all five; and the twelve human-made flags that come with the Pawpularity table.
   Reported: RMSE and Spearman, out of fold, with ranges from resampling photos.
2. The test that matters. Adoption TRAIN listings with 3 or more photos. Does the picker's top photo equal the
   rescuer's own cover (photo 1)? Each animal is scored by the head that never saw its fold (so never saw a copy of
   its photos). Compared with chance (1 / number of photos) and with every simple rule in BOTH directions, each rule
   also with its direction learned on Pawpularity, and the five-measure ridge.
   "Best simple rule" = whichever of those scores highest on this very test (chosen after the fact, which favours
   the rules, not the head).
   Ranges: 2,000 resamples of animals; also of rescuers.
   KEEP RULE: ship only if the primary head beats the best simple rule on this test and the 95% range of the paired
   gain (resampled by animal) is above zero.
   Stated limit: the cover is also simply the photo the rescuer uploaded first, so agreement with the cover measures
   habit as well as quality.
3. Reference only, never shipped under this rule: a head trained on cover choice itself (logistic regression on the
   photo's embedding minus its listing's mean), with the adoption folds of record.

Usage: python -I src/best_photo.py            (embeds and measures once, then evaluates; processor only)
"""
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
PAW = os.path.join(ROOT, "data", "petfinder-pawpularity-score")
ADOPT = os.path.join(ROOT, "data", "petfinder-adoption-prediction")
EMB = os.path.join(ROOT, "results", "emb")
OUT = os.path.join(ROOT, "results", "best_photo.json")
SIZE = 224
MEASURES = ["sharpness", "brightness", "contrast", "centre_focus", "resolution"]
FLAGS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]
SEED = 2027


def measure(path):
    """Five simple measurements from the same centre square the model sees (plus the original pixel count)."""
    from PIL import Image
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            s = SIZE / min(w, h)
            im2 = im.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.BICUBIC)
            w2, h2 = im2.size
            l, t = (w2 - SIZE) // 2, (h2 - SIZE) // 2
            a = np.asarray(im2.crop((l, t, l + SIZE, t + SIZE)), dtype=np.float32) / 255.0
    except Exception:
        return [np.nan] * 5
    y = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    lap = y[1:-1, :-2] + y[1:-1, 2:] + y[:-2, 1:-1] + y[2:, 1:-1] - 4 * y[1:-1, 1:-1]
    e = lap * lap
    q = SIZE // 4
    return [float(lap.var()), float(y.mean()), float(y.std()), float(e[q:-q, q:-q].sum() / (e.sum() + 1e-12)), float(np.log(w * h))]


def cached(name, fn):
    p = os.path.join(EMB, name)
    if os.path.exists(p):
        return np.load(p)
    v = fn()
    np.save(p, v)
    return v


def boot(values, groups=None, n=2000, seed=SEED):
    """Mean with a 95% range, resampling rows (or whole groups)."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    if groups is None:
        idx = rng.integers(0, len(values), size=(n, len(values)))
        m = values[idx].mean(axis=1)
    else:
        g = pd.Series(values).groupby(np.asarray(groups))
        s, c = g.sum().to_numpy(), g.count().to_numpy()
        idx = rng.integers(0, len(s), size=(n, len(s)))
        m = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    return [round(float(values.mean()), 4), round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]


def spearman_ci(pred, y, n=1000, seed=SEED):
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed)
    r = spearmanr(pred, y).statistic
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        bs.append(spearmanr(pred[i], y[i]).statistic)
    return [round(float(r), 4), round(float(np.quantile(bs, 0.025)), 4), round(float(np.quantile(bs, 0.975)), 4)]


def rmse_ci(pred, y, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    e = (pred - y) ** 2
    idx = rng.integers(0, len(y), size=(n, len(y)))
    m = np.sqrt(e[idx].mean(axis=1))
    return [round(float(np.sqrt(e.mean())), 3), round(float(np.quantile(m, 0.025)), 3), round(float(np.quantile(m, 0.975)), 3)]


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def main():
    from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    import embed_all

    t0 = time.time()
    paw = pd.read_csv(os.path.join(ROOT, "results", "paw_folds.csv")).merge(
        pd.read_csv(os.path.join(PAW, "train.csv")).assign(file=lambda d: d.Id + ".jpg"), on="file")
    cross = pd.read_csv(os.path.join(ROOT, "results", "cross_set_photo_matches.csv"))
    paw["in_gallery_table"] = paw.file.isin(cross.loc[cross.adoption_set == "adoption_test", "paw_file"])
    paw_paths = [os.path.join(PAW, "train", f) for f in paw.file]
    atr_files = pd.read_csv(os.path.join(EMB, "dinov2_fp32_train_files.csv")).file.tolist()
    atr_paths = [os.path.join(ADOPT, "train_images", f) for f in atr_files]

    with mp.Pool(max(1, (os.cpu_count() or 4) - 4)) as pool:
        def embed_paw():
            return embed_all.embed_paths(embed_all.make_session(), pool, paw_paths, log="pawpularity photos").astype(np.float32)
        paw_emb = unit(cached("fp32_paw_all_9912.npy", embed_paw))
        paw_m = cached("measures_paw_all_9912.npy", lambda: np.array(pool.map(measure, paw_paths, chunksize=64), dtype=np.float32))
        atr_m = cached("measures_adoption_train.npy", lambda: np.array(pool.map(measure, atr_paths, chunksize=64), dtype=np.float32))
    atr_emb = unit(np.load(os.path.join(EMB, "dinov2_fp32_train.npy")))
    print(f"embeddings and measurements ready in {(time.time() - t0) / 60:.1f} min", flush=True)

    res = {"when": "2026-12-31", "embedding": "DINOv2 ViT-S/14, full precision, frozen (the site ships the 8-bit copy of the same model)",
           "plan": "see the top of src/best_photo.py, written before any result"}
    keep = ~paw.in_gallery_table.to_numpy()
    y = paw.Pawpularity.to_numpy(dtype=float)
    fold = paw.fold.to_numpy()
    flags = paw[FLAGS].to_numpy(dtype=float)
    res["pawpularity"] = {"photos": int(len(paw)), "left_out_matched_to_gallery_table": int((~keep).sum()), "used": int(keep.sum()),
                          "shared_with_adoption_train_kept_in_their_animals_fold": int(paw.matched_PetID.notna().sum())}

    # ---------- 1. score test ----------
    alphas = [0.1, 0.3, 1, 3, 10, 30, 100]
    oof = {k: np.full(len(y), np.nan) for k in ["mean", "ridge head", "network head", "five measures", "human flags", "head + five measures"]}
    oof.update({m: np.full(len(y), np.nan) for m in MEASURES})
    heads, rule_models, signs = {}, {}, {}
    for f in range(5):
        tr, te = keep & (fold != f), keep & (fold == f)
        oof["mean"][te] = y[tr].mean()
        r = RidgeCV(alphas=alphas).fit(paw_emb[tr], y[tr])
        heads[f] = r
        oof["ridge head"][te] = r.predict(paw_emb[te])
        net = MLPRegressor(hidden_layer_sizes=(128,), alpha=1e-2, early_stopping=True, random_state=SEED, max_iter=300).fit(paw_emb[tr], y[tr])
        oof["network head"][te] = net.predict(paw_emb[te])
        sc = StandardScaler().fit(paw_m[tr])
        rm = Ridge(alpha=1.0).fit(sc.transform(paw_m[tr]), y[tr])
        rule_models[f] = (sc, rm)
        oof["five measures"][te] = rm.predict(sc.transform(paw_m[te]))
        oof["human flags"][te] = Ridge(alpha=1.0).fit(flags[tr], y[tr]).predict(flags[te])
        both = np.hstack([paw_emb, StandardScaler().fit(paw_m[tr]).transform(paw_m)])
        oof["head + five measures"][te] = RidgeCV(alphas=alphas).fit(both[tr], y[tr]).predict(both[te])
        from scipy.stats import spearmanr
        signs[f] = {m: float(np.sign(spearmanr(paw_m[tr, i], y[tr]).statistic) or 1.0) for i, m in enumerate(MEASURES)}
        for i, m in enumerate(MEASURES):
            oof[m][te] = signs[f][m] * paw_m[te, i]
    yk = y[keep]
    score = {}
    for k, v in oof.items():
        p = v[keep]
        score[k] = {"spearman": spearman_ci(p, yk) if k != "mean" else [0.0, 0.0, 0.0]}
        if k not in MEASURES:
            score[k]["rmse"] = rmse_ci(p, yk)
    res["score_test"] = {"results": score, "ridge_strengths_chosen": [float(heads[f].alpha_) for f in range(5)],
                         "rule_directions_learned": signs,
                         "note": "single measurements have no RMSE: they are not on the score's scale; their direction is learned in the training folds"}
    d = (oof["ridge head"][keep] - yk) ** 2 - (oof["five measures"][keep] - yk) ** 2
    res["score_test"]["squared_error_head_minus_five_measures"] = boot(d)
    print(json.dumps(res["score_test"]["results"], indent=1), flush=True)

    # ---------- 2. within one animal's own photos ----------
    files = pd.DataFrame({"file": atr_files})
    files["PetID"] = files.file.str.replace(r"-\d+\.jpg$", "", regex=True)
    files["n"] = files.file.str.extract(r"-(\d+)\.jpg$")[0].astype(int)
    files["row"] = np.arange(len(files))
    folds = pd.read_csv(os.path.join(ROOT, "results", "folds_v2.csv"))
    files = files.merge(folds[["PetID", "fold", "RescuerID"]], on="PetID", how="inner")
    cnt = files.groupby("PetID").n.agg(["count", "min"])
    good = cnt.index[(cnt["count"] >= 3) & (cnt["min"] == 1)]
    files = files[files.PetID.isin(good)].sort_values(["PetID", "n"]).reset_index(drop=True)
    files["photos"] = files.groupby("PetID").n.transform("count")
    rows, afold = files.row.to_numpy(), files.fold.to_numpy()
    pet_codes = files.PetID.astype("category").cat.codes.to_numpy()
    is_cover = (files.n == 1).to_numpy()

    scores = {}
    head_s, net_free, five_s = np.zeros(len(files)), None, np.zeros(len(files))
    learned = {m: np.zeros(len(files)) for m in MEASURES}
    for f in range(5):
        k = afold == f
        head_s[k] = heads[f].predict(atr_emb[rows[k]])
        sc, rm = rule_models[f]
        five_s[k] = rm.predict(sc.transform(atr_m[rows[k]]))
        for i, m in enumerate(MEASURES):
            learned[m][k] = signs[f][m] * atr_m[rows[k], i]
    scores["ridge head (Pawpularity)"] = head_s
    scores["five measures, fitted on Pawpularity"] = five_s
    for i, m in enumerate(MEASURES):
        scores[f"{m}, higher"] = atr_m[rows, i].astype(float)
        scores[f"{m}, lower"] = -atr_m[rows, i].astype(float)
        scores[f"{m}, direction learned on Pawpularity"] = learned[m]
    scores["closest to middle brightness"] = -np.abs(atr_m[rows, 1].astype(float) - 0.5)

    # reference: a head trained on cover choice itself, adoption folds of record
    centred = atr_emb[rows] - pd.DataFrame(atr_emb[rows]).groupby(pet_codes).transform("mean").to_numpy()
    cov = np.zeros(len(files))
    for f in range(5):
        tr, te = afold != f, afold == f
        lr = LogisticRegression(C=1.0, max_iter=500).fit(centred[tr], is_cover[tr])
        cov[te] = lr.decision_function(centred[te])
    scores["reference: head trained on cover choice (not shipped)"] = cov

    def hits(s):
        """Per animal: credit for picking the cover (ties share the credit)."""
        df = pd.DataFrame({"pet": pet_codes, "s": s, "cover": is_cover})
        top = df.groupby("pet").s.transform("max")
        at_top = (df.s == top)
        n_top = at_top.groupby(df.pet).transform("sum")
        return ((at_top & df.cover) / n_top).groupby(df.pet).sum().to_numpy()

    per_pet = files.groupby(pet_codes).agg(photos=("photos", "first"), rescuer=("RescuerID", "first"))
    nphotos, rescuer = per_pet.photos.to_numpy(), per_pet.rescuer.to_numpy()
    H = {k: hits(v) for k, v in scores.items()}
    chance = 1.0 / nphotos
    bands = [("3 photos", nphotos == 3), ("4 photos", nphotos == 4), ("5 photos", nphotos == 5), ("6 to 9 photos", (nphotos >= 6) & (nphotos <= 9)),
             ("10 or more photos", nphotos >= 10), ("all (3 or more)", nphotos >= 3)]
    simple = [k for k in scores if not k.startswith("ridge head") and not k.startswith("reference")]
    best_rule = max(simple, key=lambda k: H[k].mean())
    within = {"animals": int(len(nphotos)), "photos": int(len(files)), "rescuers": int(len(set(rescuer))), "best_simple_rule": best_rule,
              "cover_picked": {}, "by_number_of_photos": {}}
    within["cover_picked"]["chance"] = boot(chance)
    for k in scores:
        within["cover_picked"][k] = boot(H[k])
    head = H["ridge head (Pawpularity)"]
    within["gain_head_over_best_rule"] = {"resampled_by_animal": boot(head - H[best_rule]), "resampled_by_rescuer": boot(head - H[best_rule], rescuer)}
    within["gain_head_over_chance"] = {"resampled_by_animal": boot(head - chance), "resampled_by_rescuer": boot(head - chance, rescuer)}
    within["gain_cover_trained_reference_over_best_rule"] = boot(H["reference: head trained on cover choice (not shipped)"] - H[best_rule])
    for name, mask in bands:
        within["by_number_of_photos"][name] = {"animals": int(mask.sum()), "chance": round(float(chance[mask].mean()), 4),
                                               "head": boot(head[mask]), "best_simple_rule": boot(H[best_rule][mask]),
                                               "gain_head_over_best_rule": boot((head - H[best_rule])[mask]),
                                               "reference_cover_trained": boot(H["reference: head trained on cover choice (not shipped)"][mask])}
    # where the head's pick is NOT the cover: is its pick's own predicted score much higher? (how often the picker disagrees)
    df = pd.DataFrame({"pet": pet_codes, "s": head_s, "cover": is_cover})
    cover_score = df[df.cover].set_index("pet").s
    best_score = df.groupby("pet").s.max()
    within["head_score_gap_between_its_pick_and_the_cover"] = {"mean": round(float((best_score - cover_score).mean()), 2),
                                                             "share_of_animals_where_gap_over_5_points": round(float(((best_score - cover_score) > 5).mean()), 4)}
    gain = within["gain_head_over_best_rule"]["resampled_by_animal"]
    within["keep_rule"] = "ship only if the head beats the best simple rule here and the 95% range of the gain (by animal) is above zero"
    within["kept"] = bool(gain[1] > 0)
    within["limit"] = "the cover is also the photo the rescuer uploaded first; agreement with it measures habit as well as quality"
    res["within_animal"] = within
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    print(json.dumps(within, indent=1))
    np.save(os.path.join(EMB, "best_photo_head_scores_adoption_train.npy"), head_s.astype(np.float32))
    import csv
    with open(os.path.join(ROOT, "results", "experiments.csv"), "a", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerow(["2026-12-31", "round19", "best-photo picker: ridge head on the frozen embedding, trained on Pawpularity",
                                 f"{within['animals']} adoption listings with 3 or more photos; head from the folds that never saw the animal",
                                 "share of listings where the pick is the rescuer's cover", within["cover_picked"]["ridge head (Pawpularity)"][0],
                                 within["cover_picked"][best_rule][0], round((time.time() - t0) / 60, 1),
                                 f"best simple rule: {best_rule}; paired gain {gain}; kept={within['kept']}; chance {within['cover_picked']['chance'][0]}"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
