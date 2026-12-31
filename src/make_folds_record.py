"""Write results/folds_of_record.json: the folds of record with NO starter identifier in it.

The folds of record (results/folds_v2.csv, results/paw_folds.csv) hold PetID, RescuerID and photo file names, so they
cannot be published. This file holds only what is needed to rebuild them from the competition data:
  - tie_break: the fold split is sklearn's StratifiedGroupKFold over groups (a rescuer plus everyone sharing a duplicate
    photo with them). Its result depends on the order of the group numbers. A group of one rescuer is numbered by that
    rescuer's position in train.csv. For the few groups that join several rescuers, the number used when the folds of
    record were made was the position of ONE of its rescuers; tie_break says which one (its rank inside the group),
    listed in order of each group's first rescuer.
  - folds_sha256: checksum of the resulting fold digits in train.csv row order. Rebuilt folds must match it.
  - folds_by_row / paw_folds_by_row: the fold digit of each row of train.csv (adoption / Pawpularity), in file order.
    A fallback, and the only source for the Pawpularity folds.
  - checksums of the id columns' order, to prove the tables are the same files, without listing any id.
Needs the identifier files, so it only runs where the project was built. Usage: python -I src/make_folds_record.py
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd
import sklearn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    tr = pd.read_csv(os.path.join(ROOT, "data", "petfinder-adoption-prediction", "train", "train.csv"), usecols=["PetID", "RescuerID"])
    rec = pd.read_csv(os.path.join(RES, "folds_v2.csv"))
    assert (rec.PetID == tr.PetID).all()
    pos = pd.Series({r: i for i, r in enumerate(tr.RescuerID.unique())})
    rpos = tr.RescuerID.map(pos).to_numpy()
    members = pd.Series(rpos).groupby(rec.group.to_numpy()).unique()          # record group number -> rescuer positions
    multi = sorted((sorted(m), g) for g, m in members.items() if len(m) > 1)
    tie = [m.index(g) for m, g in multi]                                       # the record's number is one member's position
    single_ok = all(int(m[0]) == int(g) for g, m in members.items() if len(m) == 1)
    assert single_ok, "a one-rescuer group is not numbered by its rescuer's position"
    paw = pd.read_csv(os.path.join(ROOT, "data", "petfinder-pawpularity-score", "train.csv"), usecols=["Id"])
    pf = pd.read_csv(os.path.join(RES, "paw_folds.csv"))
    pf["Id"] = pf.file.str.replace(".jpg", "", regex=False)
    pfold = paw.Id.map(pf.set_index("Id").fold)
    paw_digits = "".join("-" if pd.isna(v) else str(int(v)) for v in pfold)
    digits = "".join(map(str, rec.fold))
    out = {"what": "Folds of record for Shelter Twin, with no PetID, RescuerID or file name. See src/make_folds_record.py.",
           "train_rows": int(len(tr)), "petid_order_sha256": sha("\n".join(tr.PetID)), "groups": int(rec.group.nunique()),
           "groups_joining_several_rescuers": len(multi), "tie_break": [int(t) for t in tie],
           "folds_sha256": sha(digits), "folds_by_row": digits,
           "paw_rows": int(len(paw)), "paw_id_order_sha256": sha("\n".join(paw.Id)), "paw_folds_sha256": sha(paw_digits), "paw_folds_by_row": paw_digits,
           "made_with": {"sklearn": sklearn.__version__, "numpy": np.__version__, "seed": 2027, "folds": 5, "max_hash_bits": 4}}
    json.dump(out, open(os.path.join(RES, "folds_of_record.json"), "w"), indent=1)
    print({k: (v if len(str(v)) < 80 else str(v)[:40] + "...") for k, v in out.items()})
    print("Pawpularity rows with no fold (photo unreadable when hashed):", paw_digits.count("-"))


if __name__ == "__main__":
    main()
