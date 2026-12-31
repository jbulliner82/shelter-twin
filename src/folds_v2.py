"""Folds v2: rescuer-grouped folds that also keep duplicate photos together.

1. Photo families: perceptual hashes within 4 bits of each other are one family (chained).
   Built over adoption-train and Pawpularity photos together.
2. Union-find: a rescuer and every animal that shares a photo family with that rescuer's
   animals end up in one group. Groups go to 5 folds, balanced on AdoptionSpeed (seed 2027).
3. Pawpularity photos: a photo whose family holds an adoption-train photo gets that animal's
   fold; the rest are spread over 5 folds by family.
Writes results/folds_v2.csv, results/photo_families.csv, results/paw_folds.csv, results/folds_v2.json.

FOLDS OF RECORD. Every reported number was measured on one particular split. The fold files themselves hold PetID,
RescuerID and photo file names, so they are not published. results/folds_of_record.json (no identifiers) lets this
script rebuild exactly that split from the competition data: it supplies the group numbering used at the time (see
src/make_folds_record.py) and a checksum. The script then
  - stops if train.csv is not the same table (checksum of the PetID column's order),
  - stops if the rebuilt folds do not match the checksum of the folds of record, unless --use-fold-file is given, in
    which case the fold of each row is read from the record file (still checked: no rescuer group may cross folds).
Without folds_of_record.json it makes new folds (same groups, a different and equally valid assignment).
It never overwrites an existing folds_v2.csv unless called with --overwrite.
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
SEED, N_FOLDS, MAX_BITS = 2027, 5, 4


class UF:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, x):
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra

    def labels(self):
        return np.array([self.find(i) for i in range(len(self.p))])


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    if os.path.exists(os.path.join(RES, "folds_v2.csv")) and "--overwrite" not in sys.argv:
        print("results/folds_v2.csv exists: these are the folds of record. Not overwriting (use --overwrite to make new folds).")
        return
    info = {}
    rec_path = os.path.join(RES, "folds_of_record.json")
    record = json.load(open(rec_path)) if os.path.exists(rec_path) and "--overwrite" not in sys.argv else None
    ph = pd.read_csv(os.path.join(RES, "phash.csv"), dtype=str)
    ph = ph[ph.set.isin(["adoption_train", "pawpularity_train"]) & ~ph.phash.str.startswith("ERR")]
    ph = ph.sort_values(["set", "file"]).reset_index(drop=True)   # a fixed order: group numbers, and so the folds, must not depend on file order
    uniq, inv = np.unique(ph.phash.to_numpy(), return_inverse=True)
    h = np.array([int(s, 16) for s in uniq], dtype=np.uint64)
    info["photos"] = int(len(ph))
    info["distinct_hashes"] = int(len(h))

    uf = UF(len(h))
    pairs = 0
    for i in range(0, len(h), 256):
        d = np.bitwise_count(h[i:i + 256, None] ^ h[None, :])
        a, b = np.nonzero(d <= MAX_BITS)
        a = a + i
        keep = a < b
        for x, y in zip(a[keep], b[keep]):
            uf.union(int(x), int(y))
        pairs += int(keep.sum())
    info["near_pairs_of_distinct_hashes"] = pairs
    ph["family"] = uf.labels()[inv]
    fam_size = ph.family.value_counts()
    info["families"] = int(len(fam_size))
    info["families_with_2plus_photos"] = int((fam_size > 1).sum())
    info["largest_families"] = [int(x) for x in fam_size.head(5)]

    ado = ph[ph.set == "adoption_train"].copy()
    ado["PetID"] = ado.file.str.rsplit("-", n=1).str[0]
    tr = pd.read_csv(os.path.join(ROOT, "data", "petfinder-adoption-prediction", "train", "train.csv"),
                     usecols=["PetID", "RescuerID", "AdoptionSpeed"])
    ado = ado.merge(tr[["PetID", "RescuerID"]], on="PetID", how="left", validate="many_to_one")
    info["families_spanning_2plus_animals"] = int((ado.groupby("family").PetID.nunique() > 1).sum())
    info["families_spanning_2plus_rescuers"] = int((ado.groupby("family").RescuerID.nunique() > 1).sum())
    info["animals_sharing_a_photo_with_another_animal"] = int(
        ado[ado.family.map(ado.groupby("family").PetID.nunique()) > 1].PetID.nunique())
    info["animals_sharing_a_photo_with_another_rescuer"] = int(
        ado[ado.family.map(ado.groupby("family").RescuerID.nunique()) > 1].PetID.nunique())

    # union rescuers through shared photo families
    resc = {r: i for i, r in enumerate(tr.RescuerID.unique())}
    fams = {f: len(resc) + i for i, f in enumerate(ado.family.unique())}
    g = UF(len(resc) + len(fams))
    for r, f in zip(ado.RescuerID.to_numpy(), ado.family.to_numpy()):
        g.union(resc[r], fams[f])
    tr["group"] = [g.find(resc[r]) for r in tr.RescuerID]
    if record:
        if sha("\n".join(tr.PetID)) != record["petid_order_sha256"]:
            sys.exit("STOP: train.csv is not the table the folds of record were made on (the PetID column differs in content or order).")
        pos = tr.RescuerID.map(resc)
        members = {k: sorted(v) for k, v in pos.groupby(tr.group).unique().items()}
        multi = sorted(m for m in members.values() if len(m) > 1)
        if len(multi) != len(record["tie_break"]):
            sys.exit(f"STOP: {len(multi)} groups join several rescuers here, but the folds of record had {len(record['tie_break'])}. "
                     "The photo hashes came out differently on this machine (a different image library?), so the folds of record cannot be rebuilt.")
        number = {tuple(m): m[t] for m, t in zip(multi, record["tie_break"])}
        tr["group"] = [m[0] if len(m) == 1 else number[tuple(m)] for m in (members[k] for k in tr.group)]
    else:
        # name each group by its alphabetically first rescuer, so the numbering is the same on every run
        canon = tr.groupby("group").RescuerID.min()
        tr["group"] = pd.factorize(tr.group.map(canon), sort=True)[0]
    gs = tr.group.value_counts()
    info["rescuers"] = int(len(resc))
    info["groups_after_union"] = int(len(gs))
    info["largest_groups_animals"] = [int(x) for x in gs.head(5)]
    info["largest_group_share"] = round(float(gs.iloc[0] / len(tr)), 4)
    info["largest_group_rescuers"] = int(tr[tr.group == gs.index[0]].RescuerID.nunique())

    tr["fold"] = -1
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(sgkf.split(tr, tr.AdoptionSpeed, groups=tr.group)):
        tr.loc[va, "fold"] = k
    if record:
        if sha("".join(map(str, tr.fold))) == record["folds_sha256"]:
            print("folds rebuilt from the data: identical to the folds of record (checksum matches)")
        elif "--use-fold-file" in sys.argv:
            assert sha(record["folds_by_row"]) == record["folds_sha256"], "folds_of_record.json is damaged"
            tr["fold"] = [int(c) for c in record["folds_by_row"]]
            print("rebuilt folds did NOT match the checksum; using the fold of each row from folds_of_record.json, as asked")
        else:
            sys.exit("STOP: the folds rebuilt here do not match the checksum of the folds of record (another scikit-learn or numpy version "
                     "can do this). Nothing was written. To use the recorded fold of each row instead, run again with --use-fold-file.")
    assert (tr.groupby("group").fold.nunique() == 1).all()
    assert (tr.groupby("RescuerID").fold.nunique() == 1).all()
    ado = ado.merge(tr[["PetID", "fold"]], on="PetID")
    assert (ado.groupby("family").fold.nunique() == 1).all(), "a photo family is split across folds"
    tr[["PetID", "RescuerID", "group", "fold"]].to_csv(os.path.join(RES, "folds_v2.csv"), index=False)
    ph.drop(columns=[]).to_csv(os.path.join(RES, "photo_families.csv"), index=False)

    if os.path.exists(os.path.join(RES, "folds.csv")):
        v1 = pd.read_csv(os.path.join(RES, "folds.csv"))
        a1 = ado.merge(v1[["PetID", "fold"]].rename(columns={"fold": "fold_v1"}), on="PetID")
        info["v1_families_split_across_folds"] = int((a1.groupby("family").fold_v1.nunique() > 1).sum())
        info["v1_animals_with_a_photo_also_in_another_fold"] = int(
            a1[a1.family.map(a1.groupby("family").fold_v1.nunique()) > 1].PetID.nunique())
    info["fold_table"] = tr.groupby("fold").agg(
        animals=("PetID", "size"), groups=("group", "nunique"),
        class4_share=("AdoptionSpeed", lambda s: round(float((s == 4).mean()), 4))).reset_index().to_dict("records")

    # Pawpularity photos
    paw = ph[ph.set == "pawpularity_train"].copy()
    fam_fold = ado.groupby("family").fold.first()
    fam_pet = ado.groupby("family").PetID.first()
    paw["fold"] = paw.family.map(fam_fold)
    paw["matched_PetID"] = paw.family.map(fam_pet)
    paw["source"] = np.where(paw.fold.notna(), "adoption_match", "spread_by_family")
    rest = paw.fold.isna()
    rest_idx = np.where(rest)[0]
    rng = np.random.RandomState(SEED)
    fams_rest = paw.family[rest].unique()
    perm = dict(zip(fams_rest, rng.permutation(len(fams_rest))))
    gkf = GroupKFold(n_splits=N_FOLDS)
    grp = paw.family[rest].map(perm).to_numpy()
    fold_rest = np.zeros(len(rest_idx), dtype=int)
    for k, (_, va) in enumerate(gkf.split(rest_idx, groups=grp)):
        fold_rest[va] = k
    paw.loc[rest, "fold"] = fold_rest
    paw["fold"] = paw.fold.astype(int)
    if record:   # the Pawpularity folds of record, by row of its train.csv (their spread was not rebuildable from the data)
        pt = pd.read_csv(os.path.join(ROOT, "data", "petfinder-pawpularity-score", "train.csv"), usecols=["Id"])
        if sha("\n".join(pt.Id)) != record["paw_id_order_sha256"] or sha(record["paw_folds_by_row"]) != record["paw_folds_sha256"]:
            sys.exit("STOP: the Pawpularity train.csv is not the table of record, or folds_of_record.json is damaged.")
        rec_fold = pd.Series([int(c) for c in record["paw_folds_by_row"]], index=pt.Id + ".jpg")
        paw["fold"] = paw.file.map(rec_fold).astype(int)
        matched = paw.source == "adoption_match"
        assert (paw.fold[matched] == paw.family[matched].map(fam_fold)).all(), "a Pawpularity copy of an adoption photo is in another fold"
    assert (paw.groupby("family").fold.nunique() == 1).all()
    paw[["file", "phash", "family", "fold", "source", "matched_PetID"]].to_csv(os.path.join(RES, "paw_folds.csv"), index=False)
    info["paw_matched_to_adoption_train"] = int((paw.source == "adoption_match").sum())
    info["paw_spread_by_family"] = int(rest.sum())
    info["paw_by_fold"] = {str(k): int(v) for k, v in paw.fold.value_counts().sort_index().items()}

    with open(os.path.join(RES, "folds_v2.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
