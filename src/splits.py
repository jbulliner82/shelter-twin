"""One fixed 5-fold split of the adoption animals, grouped by RescuerID (seed 2027).

Every listing of one rescuer is in one fold, and photos are keyed by PetID, so all
photos of one animal stay in one fold. Folds are also balanced on AdoptionSpeed.
Writes results/folds.csv (PetID, RescuerID, fold). Do not regenerate once models depend on it.
"""
import os

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 2027
N_FOLDS = 5


def main():
    if os.path.exists(os.path.join(ROOT, "results", "folds.csv")):
        print("results/folds.csv exists; keeping it.")
        return
    tr = pd.read_csv(os.path.join(ROOT, "data", "petfinder-adoption-prediction", "train", "train.csv"),
                     usecols=["PetID", "RescuerID", "AdoptionSpeed"])
    tr["fold"] = -1
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(sgkf.split(tr, tr.AdoptionSpeed, groups=tr.RescuerID)):
        tr.loc[va, "fold"] = k
    assert (tr.fold >= 0).all()
    assert (tr.groupby("RescuerID").fold.nunique() == 1).all(), "a rescuer is split across folds"
    assert tr.PetID.is_unique
    out = os.path.join(ROOT, "results", "folds.csv")
    tr[["PetID", "RescuerID", "fold"]].to_csv(out, index=False)
    print("wrote", out)
    print(tr.groupby("fold").agg(animals=("PetID", "size"), rescuers=("RescuerID", "nunique"),
                                 class4_share=("AdoptionSpeed", lambda s: round((s == 4).mean(), 4)),
                                 mean_speed=("AdoptionSpeed", lambda s: round(s.mean(), 3))))


if __name__ == "__main__":
    main()
