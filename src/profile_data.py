"""Profile the two starter sets. Processor only.

Usage: python -I src/profile_data.py            (tables + photo hashing)
       python -I src/profile_data.py --no-hash  (tables only)
Writes results/profile.json and results/phash.csv (cache of perceptual hashes).
"""
import collections
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
ADOPT = os.path.join(DATA, "petfinder-adoption-prediction")
PAW = os.path.join(DATA, "petfinder-pawpularity-score")
RES = os.path.join(ROOT, "results")

YN = {1: "yes", 2: "no", 3: "not sure"}
HEALTH = {1: "healthy", 2: "minor injury", 3: "serious injury", 0: "not specified"}


def shares(s, names=None):
    vc = s.value_counts(normalize=True).sort_index()
    return {(names.get(k, str(k)) if names else str(k)): round(float(v), 4) for k, v in vc.items()}


def phash_one(path):
    import imagehash
    from PIL import Image
    try:
        with Image.open(path) as im:
            im.draft("L", (128, 128))
            return path, str(imagehash.phash(im.convert("L")))
    except Exception as e:  # unreadable photo: report, do not stop
        return path, "ERR:" + type(e).__name__


def list_images(folder):
    return [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".jpg")]


def table_profile():
    out = {}
    tr = pd.read_csv(os.path.join(ADOPT, "train", "train.csv"))
    te = pd.read_csv(os.path.join(ADOPT, "test", "test.csv"))
    out["adoption_train_columns"] = list(tr.columns)
    out["adoption_train_rows"] = int(len(tr))
    out["adoption_test_rows"] = int(len(te))
    out["petid_unique"] = bool(tr.PetID.is_unique)

    # photos per animal, counted from files on disk (PetID-n.jpg)
    disk = collections.Counter(f.rsplit("-", 1)[0] for f in os.listdir(os.path.join(ADOPT, "train_images")))
    n_disk = tr.PetID.map(disk).fillna(0).astype(int)
    out["photos_on_disk_train"] = int(sum(disk.values()))
    out["photo_files_without_table_row"] = int(len(set(disk) - set(tr.PetID)))
    out["rows_where_PhotoAmt_differs_from_disk"] = int((n_disk != tr.PhotoAmt.astype(int)).sum())
    by_n = n_disk.value_counts().sort_index()
    out["animals_by_photo_count"] = {str(k): int(v) for k, v in by_n.items() if k <= 10}
    out["animals_by_photo_count"]["11+"] = int(by_n[by_n.index > 10].sum())
    out["animals_with_0_photos"] = int((n_disk == 0).sum())
    out["animals_with_1_photo"] = int((n_disk == 1).sum())
    out["animals_with_2plus_photos"] = int((n_disk >= 2).sum())
    out["photos_per_animal_median"] = float(n_disk.median())

    rc = tr.RescuerID.value_counts()
    out["distinct_rescuers"] = int(len(rc))
    out["largest_rescuer_rows"] = int(rc.iloc[0])
    out["largest_rescuer_share"] = round(float(rc.iloc[0] / len(tr)), 4)
    out["top10_rescuers_share"] = round(float(rc.iloc[:10].sum() / len(tr)), 4)
    out["rescuers_with_1_listing"] = int((rc == 1).sum())
    out["rescuers_shared_train_test"] = int(len(set(tr.RescuerID) & set(te.RescuerID)))

    out["AdoptionSpeed_counts"] = {str(k): int(v) for k, v in tr.AdoptionSpeed.value_counts().sort_index().items()}
    out["AdoptionSpeed_shares"] = shares(tr.AdoptionSpeed)
    out["Type_shares"] = shares(tr.Type, {1: "dog", 2: "cat"})
    for c in ["Vaccinated", "Dewormed", "Sterilized"]:
        out[c + "_shares"] = shares(tr[c], YN)
    out["Health_shares"] = shares(tr.Health, HEALTH)

    fee = tr.Fee
    paid = fee[fee > 0]
    out["Fee"] = {
        "share_free": round(float((fee == 0).mean()), 4),
        "mean_all": round(float(fee.mean()), 2),
        "paid_count": int(len(paid)),
        "paid_quantiles": {q: float(paid.quantile(float(q))) for q in ["0.1", "0.25", "0.5", "0.75", "0.9", "0.99"]},
        "max": float(fee.max()),
    }
    out["Quantity_gt1_share"] = round(float((tr.Quantity > 1).mean()), 4)
    out["Age_months_quantiles"] = {q: float(tr.Age.quantile(float(q))) for q in ["0.25", "0.5", "0.75", "0.9", "0.99"]}
    out["missing_Name"] = int(tr.Name.isna().sum())
    out["missing_Description"] = int(tr.Description.isna().sum())

    pw = pd.read_csv(os.path.join(PAW, "train.csv"))
    out["pawpularity_rows"] = int(len(pw))
    out["pawpularity_columns"] = list(pw.columns)
    out["Pawpularity_mean"] = round(float(pw.Pawpularity.mean()), 3)
    out["Pawpularity_std"] = round(float(pw.Pawpularity.std()), 3)
    out["Pawpularity_min_median_max"] = [float(pw.Pawpularity.min()), float(pw.Pawpularity.median()), float(pw.Pawpularity.max())]
    out["Pawpularity_share_at_100"] = round(float((pw.Pawpularity == 100).mean()), 4)
    return out


def hash_profile():
    cache = os.path.join(RES, "phash.csv")
    sets = {
        "adoption_train": os.path.join(ADOPT, "train_images"),
        "adoption_test": os.path.join(ADOPT, "test_images"),
        "pawpularity_train": os.path.join(PAW, "train"),
    }
    if os.path.exists(cache):
        df = pd.read_csv(cache, dtype=str)
    else:
        rows = []
        workers = max(1, (os.cpu_count() or 4) - 2)
        with mp.Pool(workers) as pool:
            for name, folder in sets.items():
                paths = list_images(folder)
                for p, h in pool.imap_unordered(phash_one, paths, chunksize=256):
                    rows.append((name, os.path.basename(p), h))
                print(name, "hashed", len(paths), flush=True)
        # sorted, so the file does not depend on which worker finished first (the folds are built from it)
        df = pd.DataFrame(rows, columns=["set", "file", "phash"]).sort_values(["set", "file"]).reset_index(drop=True)
        df.to_csv(cache, index=False)

    out = {"hashed": {k: int(v) for k, v in df.set.value_counts().items()},
           "unreadable": int(df.phash.str.startswith("ERR").sum())}
    df = df[~df.phash.str.startswith("ERR")].copy()
    df["h"] = df.phash.map(lambda s: int(s, 16)).astype(np.uint64)
    paw = df[df.set == "pawpularity_train"].reset_index(drop=True)
    ado = df[df.set != "pawpularity_train"].reset_index(drop=True)
    a = ado.h.to_numpy()
    best = np.full(len(paw), 64, dtype=np.int16)
    arg = np.zeros(len(paw), dtype=np.int64)
    ph = paw.h.to_numpy()
    for i in range(0, len(ph), 512):
        d = np.bitwise_count(ph[i:i + 512, None] ^ a[None, :])
        best[i:i + 512] = d.min(axis=1)
        arg[i:i + 512] = d.argmin(axis=1)
    out["pawpularity_photos_with_adoption_match"] = {
        "identical_hash_distance_0": int((best == 0).sum()),
        "distance_le_2": int((best <= 2).sum()),
        "distance_le_4": int((best <= 4).sum()),
        "distance_le_6": int((best <= 6).sum()),
    }
    hit = best <= 4
    matched = ado.iloc[arg[hit]]
    out["matches_le_4_by_adoption_set"] = {k: int(v) for k, v in matched.set.value_counts().items()}
    out["distinct_adoption_animals_matched_le_4"] = int(matched.file.str.rsplit("-", n=1).str[0].nunique())
    pd.DataFrame({"paw_file": paw.file[hit].to_numpy(), "adoption_set": matched.set.to_numpy(),
                  "adoption_file": matched.file.to_numpy(), "distance": best[hit]}
                 ).to_csv(os.path.join(RES, "cross_set_photo_matches.csv"), index=False)
    # duplicates inside each set (identical hash), for context
    for name in sets:
        s = df[df.set == name]
        out[f"identical_hash_groups_inside_{name}"] = int((s.phash.value_counts() > 1).sum())
    # background rate: how often do unrelated photos fall within distance 4? (pawpularity vs itself, excluding self)
    return out


def main():
    os.makedirs(RES, exist_ok=True)
    out = {"tables": table_profile()}
    if "--no-hash" not in sys.argv:
        out["photo_hash"] = hash_profile()
    with open(os.path.join(RES, "profile.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
