"""End-to-end numbers for the system exactly as shipped, on the Oxford photos (DEVELOPMENT data: all 999 have been
used for earlier choices, so these are not an untouched test).

Pipeline scored: 8-bit DINOv2 embedding -> pet check -> species guess -> look-alike layer -> 300-animal gallery ->
3 closest + 3 longest predicted waits of the other 9. Baselines under the same rule: 8-bit DINOv2 as published,
and random animals of the guessed species.
Also: how much the 8-bit model changes the six shown versus full precision; the observed outcome inside the three
"wait in words" bands of the shipped wait model; and same-animal recall with group listings left out.
Usage: python -I src/product_eval.py
"""
import csv
import datetime
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit as K  # noqa: E402
import lookalike as L  # noqa: E402

ROOT, RES = L.ROOT, L.RES


def shown_six(sim, p_wait):
    close = np.argsort(-sim, axis=1)[:, :12]
    out = []
    for c in close:
        rest = c[3:]
        out.append(np.r_[c[:3], rest[np.argsort(-p_wait[rest], kind="stable")[:3]]])
    return np.array(out)


def main():
    ox, te = L.oxford_split(), L.test_gallery()
    ids = pd.read_csv(os.path.join(RES, "site_gallery_ids.csv"))
    rows = te.reset_index().set_index("PetID").loc[ids.PetID, "index"].to_numpy()
    gal = json.load(open(os.path.join(ROOT, "site", "gallery", "gallery.json")))
    p_wait = np.array([a["p_wait100"] for a in gal["animals"]])
    g_dog = np.array([a["species"] == "dog" for a in gal["animals"]])
    gt, gb = te.Type.to_numpy()[rows], te.Breed1.to_numpy()[rows]
    q8 = np.load(os.path.join(RES, "emb", "int8_oxford.npz"))["emb"]
    g8 = np.load(os.path.join(RES, "emb", "int8_adoption_test_first.npz"))["emb"][rows]
    D = L.frozen_embeddings()
    q32, g32 = D["e_ox"], D["e_te"][rows]
    pc = np.load(os.path.join(ROOT, "models", "petcheck.npz"))
    W = np.load(os.path.join(ROOT, "models", "head", "lookalike_head_seed0.npy"))
    proj = lambda e: L.l2(e @ W.T)  # noqa: E731
    accepted = 1 / (1 + np.exp(-(q8 @ pc["w"] + pc["b"]))) >= float(pc["threshold"])
    q_dog = (q8 @ pc["sw"] + pc["sb"]) > 0
    qt, qb = ox.Type.to_numpy(), ox.Breed1.to_numpy()
    mask = lambda s: np.where(g_dog[None, :] == q_dog[:, None], s, -np.inf)  # noqa: E731
    has = (qb > 0) & np.isin(qb, gb)
    out = {"note": "Oxford photos are development data here; all 999 were used for earlier choices.",
           "queries": int(len(ox)), "refused_by_pet_check": float((~accepted).mean()), "species_guess_right": float(((q_dog) == (qt == 1)).mean()),
           "breed_queries": int(has.sum()), "breeds_in_gallery": int(len(set(qb[has]))), "systems": {}}
    shown = {}
    for name, s in (("shipped: 8-bit + look-alike layer", mask(proj(q8) @ proj(g8).T)), ("8-bit DINOv2 as published, same rule", mask(q8 @ g8.T)),
                    ("full precision + look-alike layer, same rule", mask(proj(q32) @ proj(g32).T))):
        six = shown_six(s, p_wait)
        shown[name] = six
        out["systems"][name] = {
            "same_species_of_six": L.boot((gt[six] == qt[:, None]).mean(1)),
            "same_breed_of_six": L.boot((gb[six[has]] == qb[has][:, None]).mean(1)),
            "at_least_one_same_breed": L.boot((gb[six[has]] == qb[has][:, None]).any(1)),
            "same_breed_of_3_closest": L.boot((gb[six[has][:, :3]] == qb[has][:, None]).mean(1)),
            "same_breed_of_3_priority": L.boot((gb[six[has][:, 3:]] == qb[has][:, None]).mean(1))}
    # random animals of the guessed species
    out["systems"]["random animals of the guessed species"] = {
        "same_species_of_six": [float(((q_dog) == (qt == 1)).mean())] * 3,
        "same_breed_of_six": [float(np.mean([(gb[g_dog == d] == b).mean() for b, d in zip(qb[has], q_dog[has])]))] * 3,
        "at_least_one_same_breed": [float(np.mean([1 - (1 - (gb[g_dog == d] == b).mean()) ** 6 for b, d in zip(qb[has], q_dog[has])]))] * 3}
    a, b = shown["shipped: 8-bit + look-alike layer"], shown["full precision + look-alike layer, same rule"]
    overlap = np.array([len(set(x) & set(y)) for x, y in zip(a, b)])
    out["eight_bit_vs_full_precision"] = {"mean_shared_of_six": float(overlap.mean()), "share_of_visitors_with_all_six_same": float((overlap == 6).mean()),
                                          "share_with_4_or_more_same": float((overlap >= 4).mean())}

    # the shipped wait model's word bands, out of fold (table + photo, folds_v2)
    tr = pd.read_csv(os.path.join(L.ADOPT, "train", "train.csv"), usecols=["PetID", "AdoptionSpeed", "Quantity"])
    oof = np.load(os.path.join(RES, "oof_wait_table_photo_rescuer.npy" if "rescuer" in gal.get("wait_model", "") else "oof_wait_table_photo.npy"))[:, 4]
    out["wait_model"] = gal.get("wait_model", "")
    y4 = (tr.AdoptionSpeed == 4).to_numpy()
    bands = {}
    for label, lo, hi in (("likely to find a home within 100 days (under 0.35)", 0, 0.35), ("may still be waiting (0.35 to 0.60)", 0.35, 0.60),
                          ("likely to still be waiting (0.60 and over)", 0.60, 1.01)):
        m = (oof >= lo) & (oof < hi)
        bands[label] = {"animals": int(m.sum()), "share_of_animals": float(m.mean()), "actually_still_waiting": float(y4[m].mean())}
    out["wait_word_bands_out_of_fold"] = bands
    single = (tr.Quantity == 1).to_numpy()
    out["wait_word_bands_single_animal_listings"] = {k: float(y4[single & (oof >= lo) & (oof < hi)].mean())
                                                     for k, lo, hi in (("under 0.35", 0, 0.35), ("0.35 to 0.60", 0.35, 0.60), ("0.60 and over", 0.60, 1.01))}

    # same-animal test with group listings (Quantity above 1) left out, fold 0, as published
    p0 = pd.read_csv(os.path.join(RES, "pairs_fold0.csv"))
    qty = tr.set_index("PetID").Quantity.loc[p0.PetID].to_numpy()
    e = D["train_emb"]
    qe, ge = L.l2(e[D["train_row"][p0["query"]].to_numpy()]), L.l2(e[D["train_row"][p0["gallery"]].to_numpy()])
    meta = pd.read_csv(os.path.join(L.ADOPT, "train", "train.csv"), usecols=["PetID", "Type", "Color1", "Breed1"]).set_index("PetID").loc[p0.PetID].reset_index()
    out["same_animal_fold0_as_published"] = {"group_listing_share_of_pairs": float((qty > 1).mean()),
                                             "recall@1_all_pairs": K.score(qe, ge, meta)["recall@1"],
                                             "recall@1_single_animal_listings_only": K.score(qe, ge, meta, qty == 1)["recall@1"],
                                             "recall@1_group_listings_only": K.score(qe, ge, meta, qty > 1)["recall@1"]}
    json.dump(out, open(os.path.join(RES, "product_eval.json"), "w"), indent=1)
    f3 = lambda v: f"{v[0]:.3f} ({v[1]:.3f}-{v[2]:.3f})"  # noqa: E731
    print(f"queries {out['queries']}; refused by the pet check {out['refused_by_pet_check']:.3f}; species guess right {out['species_guess_right']:.3f}; "
          f"breed queries {out['breed_queries']} over {out['breeds_in_gallery']} breeds")
    for k, v in out["systems"].items():
        print(f"{k}: species {f3(v['same_species_of_six'])} | breed of six {f3(v['same_breed_of_six'])} | at least one {f3(v['at_least_one_same_breed'])}"
              + (f" | 3 closest {v['same_breed_of_3_closest'][0]:.3f} | 3 priority {v['same_breed_of_3_priority'][0]:.3f}" if "same_breed_of_3_closest" in v else ""))
    print("8-bit vs full precision:", out["eight_bit_vs_full_precision"])
    print("wait bands:", json.dumps(bands))
    print("single-animal listings:", out["wait_word_bands_single_animal_listings"])
    print("same animal:", out["same_animal_fold0_as_published"])
    with open(os.path.join(RES, "experiments.csv"), "a", newline="") as f:
        w = csv.writer(f)
        for k, v in out["systems"].items():
            w.writerow([datetime.date.today().isoformat(), "", f"END TO END, as shipped rule (300 gallery, species filter, 3 closest + 3 priority): {k}",
                        json.dumps({"queries": 999, "data": "Oxford photos, development data"}), "share of the six shown with the visitor's breed",
                        round(v["same_breed_of_six"][0], 4), round(out["systems"]["random animals of the guessed species"]["same_breed_of_six"][0], 4), "",
                        f"species {v['same_species_of_six'][0]:.3f}; at least one same breed {v['at_least_one_same_breed'][0]:.3f}; "
                        f"{out['breed_queries']} breed queries; baseline_score column = random animals of the guessed species"])


if __name__ == "__main__":
    main()
