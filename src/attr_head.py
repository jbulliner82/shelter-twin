"""Cheap test on frozen DINOv2 embeddings: can a linear head trained for "looks like" beat the model as published?

Heads (384 -> 384, started as the identity so step 0 IS the as-published model), trained on folds 2-4:
  same_animal : positives are two photos of one animal (the round 3 goal, kept as the secondary measure)
  attribute   : supervised contrastive, positives share species and Breed1 (named breeds only), plus small
                classification heads for Color1, FurLength and MaturitySize on the projected embedding
  mix         : both losses added
Choices (which head, how many steps) use fold 1 and the Oxford tuning half only (src/lookalike.py).
The Oxford locked half is scored once at the end, for the pick and for as-published.
Usage: python -I src/attr_head.py
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import csv  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit as K  # noqa: E402
import lookalike as L  # noqa: E402

ROOT, RES = L.ROOT, L.RES
SEEDS = (0, 1, 2)
STEPS, EVAL_EVERY = 1500, 100
LR, WD = 3e-4, 1e-4
TEMP_ANIMAL, TEMP_ATTR, AUX_WEIGHT = 0.07, 0.1, 0.3
P_BREEDS, K_PHOTOS, BATCH_ANIMALS, BATCH_AUX = 32, 8, 256, 256
MODES = ("same_animal", "attribute", "mix")


def supcon(z, labels, temp):
    """Supervised contrastive loss: for each photo, pull the others with the same label closer than the rest."""
    sim = z @ z.T / temp
    eye = torch.eye(len(z), dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    pos = (labels[:, None] == labels[None, :]) & ~eye
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    has = pos.any(1)
    return -(logp * pos).sum(1)[has].div(pos.sum(1)[has]).mean()


def info_nce(z1, z2, temp):
    logits = z1 @ z2.T / temp
    y = torch.arange(len(z1))
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2


def main():
    t_all = time.time()
    torch.set_num_threads(16)
    D = L.frozen_embeddings()
    ox, te = D["ox"], D["te"]
    meta1 = L.starter_meta(D["pairs1"].PetID)
    hard1 = D["pairs1"].hard.to_numpy()

    # ---- training photos, folds 2-4
    tr = pd.read_csv(os.path.join(L.ADOPT, "train", "train.csv"),
                     usecols=["PetID", "Type", "Breed1", "Breed2", "Color1", "FurLength", "MaturitySize"])
    folds = pd.read_csv(os.path.join(RES, "folds_v2.csv"))[["PetID", "fold"]]
    tr = tr.merge(folds, on="PetID")
    tr["named"] = L.named_breed(tr)
    files = pd.Series(D["train_row"].index)
    ph = pd.DataFrame({"file": files, "PetID": files.str.rsplit("-", n=1).str[0], "row": D["train_row"].to_numpy()}).merge(tr, on="PetID")
    ph = ph[ph.fold.isin([2, 3, 4])].reset_index(drop=True)
    X = torch.from_numpy(L.l2(D["train_emb"][ph.row.to_numpy()]).astype(np.float32))
    named = ph[ph.named]
    breed_animals = named.groupby("Breed1").PetID.nunique().sort_values(ascending=False)
    info = {"train_photos": int(len(ph)), "train_animals": int(ph.PetID.nunique()),
            "named_breed_animals": int(named.PetID.nunique()), "named_breed_photos": int(len(named)),
            "breeds": int(len(breed_animals)), "breeds_with_under_5_animals": int((breed_animals < 5).sum()),
            "top5_breeds_share_of_named_animals": round(float(breed_animals.head(5).sum() / breed_animals.sum()), 3),
            "largest_breed_animals": int(breed_animals.iloc[0]), "median_animals_per_breed": float(breed_animals.median())}
    print("training data:", json.dumps(info), flush=True)
    breed_ids = breed_animals.index.to_numpy()
    breed_p = np.sqrt(breed_animals.to_numpy())
    breed_p = breed_p / breed_p.sum()                       # tempered: common breeds drawn more, but not in proportion
    breed_rows = {b: named.index[named.Breed1 == b].to_numpy() for b in breed_ids}
    # same-animal groups: repeats and shared photos dropped, as in round 3
    fam = pd.read_csv(os.path.join(RES, "photo_families.csv"), dtype={"phash": str})
    fam = fam[fam.set == "adoption_train"]
    fam["PetID"] = fam.file.str.rsplit("-", n=1).str[0]
    solo = fam[fam.family.map(fam.groupby("family").PetID.nunique()) == 1].drop_duplicates(["PetID", "family"])
    pos_of = pd.Series(np.arange(len(ph)), index=ph.file)
    solo = solo[solo.file.isin(pos_of.index)]
    groups = [pos_of[g.to_numpy()].to_numpy() for _, g in solo.groupby("PetID").file if len(g) >= 2]
    aux_cols = {"Color1": 8, "FurLength": 4, "MaturitySize": 5}
    aux_y = {c: torch.from_numpy(ph[c].to_numpy()) for c in aux_cols}

    def scores(Wt):
        f = (lambda e: e) if Wt is None else (lambda e: L.l2(e @ Wt.T))
        v = L.visitor_score(f(D["e_ox"]), f(D["e_te"]), ox, te, "tuning")
        s = L.starter_score(f(D["e_q1"]), f(D["e_g1"]), meta1)
        r = K.score(f(D["e_q1"]), f(D["e_g1"]), meta1)
        rh = K.score(f(D["e_q1"]), f(D["e_g1"]), meta1, hard1)
        return {"visitor": v, "starter": s, "same_animal_r1": r["recall@1"], "same_animal_hard_r1": rh["recall@1"]}

    base = scores(None)
    print("as published:", L.line(base["visitor"], base["starter"]),
          f"| same-animal r@1 {base['same_animal_r1']:.3f} hard {base['same_animal_hard_r1']:.3f}", flush=True)

    out = {"definition": L.__doc__, "training_data": info, "as_published": base, "runs": {}}
    snaps = {}
    for mode in MODES:
        for seed in SEEDS:
            torch.manual_seed(seed)
            rng = np.random.RandomState(seed)
            head = torch.nn.Linear(384, 384, bias=False)
            with torch.no_grad():
                head.weight.copy_(torch.eye(384))
            aux = torch.nn.ModuleDict({c: torch.nn.Linear(384, n) for c, n in aux_cols.items()})
            opt = torch.optim.AdamW(list(head.parameters()) + list(aux.parameters()), lr=LR, weight_decay=WD)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
            curve = {}
            for step in range(1, STEPS + 1):
                loss = 0.0
                if mode in ("same_animal", "mix"):
                    pick = rng.choice(len(groups), BATCH_ANIMALS, replace=False)
                    ab = np.array([rng.choice(groups[i], 2, replace=False) for i in pick])
                    loss = loss + info_nce(F.normalize(head(X[ab[:, 0]]), dim=1), F.normalize(head(X[ab[:, 1]]), dim=1), TEMP_ANIMAL)
                if mode in ("attribute", "mix"):
                    bs = rng.choice(breed_ids, P_BREEDS, replace=False, p=breed_p)
                    idx = np.concatenate([rng.choice(breed_rows[b], K_PHOTOS, replace=len(breed_rows[b]) < K_PHOTOS) for b in bs])
                    z = F.normalize(head(X[idx]), dim=1)
                    loss = loss + supcon(z, torch.from_numpy(np.repeat(bs, K_PHOTOS)), TEMP_ATTR)
                    j = rng.choice(len(ph), BATCH_AUX, replace=False)
                    zj = F.normalize(head(X[j]), dim=1) * 10
                    loss = loss + AUX_WEIGHT * sum(F.cross_entropy(aux[c](zj), aux_y[c][j]) for c in aux_cols)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                if step % EVAL_EVERY == 0:
                    Wt = head.weight.detach().numpy().copy()
                    sc = scores(Wt)
                    curve[step] = {"visitor_breed": sc["visitor"]["same_breed_top6"][0], "visitor_species": sc["visitor"]["same_species_top6"][0],
                                   "starter_mean4": sc["starter"]["mean_of_four"], "starter_breed": sc["starter"]["Breed1"]["share"][0],
                                   "same_animal_r1": sc["same_animal_r1"], "same_animal_hard_r1": sc["same_animal_hard_r1"], "loss": float(loss)}
                    snaps[(mode, seed, step)] = Wt
            out["runs"][f"{mode}_seed{seed}"] = curve
            print(mode, seed, {s_: (round(c["visitor_breed"], 3), round(c["visitor_species"], 3), round(c["starter_mean4"], 3),
                                    round(c["same_animal_r1"], 3)) for s_, c in curve.items() if s_ % 300 == 0}, flush=True)

    # ---- choose on the tuning half: highest primary (visitor same breed), mean of 3 seeds, among steps that pass the guards
    b_breed, b_species, b_mean4 = base["visitor"]["same_breed_top6"][0], base["visitor"]["same_species_top6"][0], base["starter"]["mean_of_four"]
    table, best = [], None
    for mode in MODES:
        for step in range(EVAL_EVERY, STEPS + 1, EVAL_EVERY):
            cs = [out["runs"][f"{mode}_seed{s}"][step] for s in SEEDS]
            m = {k: float(np.mean([c[k] for c in cs])) for k in cs[0]}
            sd = float(np.std([c["visitor_breed"] for c in cs], ddof=1))
            ok = m["visitor_species"] >= b_species - L.GUARD_SPECIES and m["starter_mean4"] >= b_mean4 - L.GUARD_STARTER
            table.append({"mode": mode, "step": step, **m, "visitor_breed_seed_std": sd, "passes_guards": bool(ok)})
            if ok and (best is None or m["visitor_breed"] > best["visitor_breed"]):
                best = table[-1]
    out["table"] = table
    out["best_on_tuning"] = best
    summary = {}
    for mode in MODES:
        rows = [t for t in table if t["mode"] == mode]
        top = max(rows, key=lambda t: t["visitor_breed"])
        topg = max([t for t in rows if t["passes_guards"]], key=lambda t: t["visitor_breed"], default=None)
        summary[mode] = {"best_step_any": top, "best_step_passing_guards": topg, "at_last_step": rows[-1]}
    out["summary_by_mode"] = summary

    # ---- is the best one better than as-published by more than the wobble? paired resampling of the same tuning queries
    def per_query_breed(Wt, half):
        f = (lambda e: e) if Wt is None else (lambda e: L.l2(e @ Wt.T))
        m = (ox.half == half).to_numpy()
        top = np.argsort(-(f(D["e_ox"])[m] @ f(D["e_te"]).T), axis=1)[:, :6]
        qb, gb = ox.Breed1.to_numpy()[m], te.Breed1.to_numpy()
        has = (qb > 0) & np.isin(qb, gb)
        return (gb[top[has]] == qb[has][:, None]).mean(1)

    verdict = {"beats_as_published": False}
    if best is not None:
        diffs = [per_query_breed(snaps[(best["mode"], s, best["step"])], "tuning") - per_query_breed(None, "tuning") for s in SEEDS]
        d = L.boot(np.mean(diffs, axis=0))
        verdict = {"mode": best["mode"], "step": best["step"], "gain_visitor_breed_tuning": d,
                   "seed_std": best["visitor_breed_seed_std"],
                   "beats_as_published": bool(d[1] > 0 and d[0] > 2 * best["visitor_breed_seed_std"])}
        # the locked half, once, for the pick and for as-published
        fb = lambda Wt: (lambda e: e) if Wt is None else (lambda e: L.l2(e @ Wt.T))  # noqa: E731
        locked = {"as_published": L.visitor_score(D["e_ox"], D["e_te"], ox, te, "locked")}
        for s in SEEDS:
            f = fb(snaps[(best["mode"], s, best["step"])])
            locked[f"pick_seed{s}"] = L.visitor_score(f(D["e_ox"]), f(D["e_te"]), ox, te, "locked")
        dl = [per_query_breed(snaps[(best["mode"], s, best["step"])], "locked") - per_query_breed(None, "locked") for s in SEEDS]
        verdict["gain_visitor_breed_locked"] = L.boot(np.mean(dl, axis=0))
        out["locked_half"] = locked
        os.makedirs(os.path.join(ROOT, "models", "head"), exist_ok=True)
        np.save(os.path.join(ROOT, "models", "head", f"lookalike_{best['mode']}_seed0.npy"), snaps[(best["mode"], 0, best["step"])])
        # the one the site build uses, whatever goal won (attribute and mix score within noise of each other)
        np.save(os.path.join(ROOT, "models", "head", "lookalike_head_seed0.npy"), snaps[(best["mode"], 0, best["step"])])
    out["verdict"] = verdict
    json.dump(out, open(os.path.join(RES, "attr_head.json"), "w"), indent=1)

    ver, today, mins = K.__dict__.get("code_version", lambda: "")(), datetime.date.today().isoformat(), (time.time() - t_all) / 60
    import subprocess
    try:
        ver = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        ver = "no-git"
    with open(os.path.join(RES, "experiments.csv"), "a", newline="") as f:
        w = csv.writer(f)
        w.writerow([today, ver, "look-alike score, DINOv2 as published (frozen, full precision)", json.dumps({"gallery": len(te), "half": "tuning"}),
                    "visitor-style same breed in top 6, Oxford tuning half", round(b_breed, 4), round(base["visitor"]["same_breed_chance"], 4), "",
                    L.line(base["visitor"], base["starter"]) + "; baseline_score column = chance"])
        for mode in MODES:
            for label, t in (("best step that passes the guards", summary[mode]["best_step_passing_guards"]), ("last step", summary[mode]["at_last_step"])):
                if t is None:
                    continue
                w.writerow([today, ver, f"look-alike head on frozen DINOv2, goal: {mode} ({label}), mean of 3 seeds",
                            json.dumps({"steps": t["step"], "lr": LR, "identity_init": True, "temps": [TEMP_ANIMAL, TEMP_ATTR], "aux_weight": AUX_WEIGHT}),
                            "visitor-style same breed in top 6, Oxford tuning half", round(t["visitor_breed"], 4), round(b_breed, 4), round(mins / 9, 2),
                            f"seed std {t['visitor_breed_seed_std']:.4f}; species {t['visitor_species']:.3f} (as published {b_species:.3f}); "
                            f"starter mean of four {t['starter_mean4']:.3f} (as published {b_mean4:.3f}); same-animal r@1 {t['same_animal_r1']:.3f} "
                            f"(as published {base['same_animal_r1']:.3f}); passes guards {t['passes_guards']}"])
    print("\nSUMMARY (mean of 3 seeds; as published: breed %.3f species %.3f mean4 %.3f same-animal %.3f / hard %.3f)" %
          (b_breed, b_species, b_mean4, base["same_animal_r1"], base["same_animal_hard_r1"]))
    for mode in MODES:
        for label in ("best_step_any", "best_step_passing_guards", "at_last_step"):
            t = summary[mode][label]
            if t:
                print(f"  {mode:12s} {label:26s} step {t['step']:4d}: breed {t['visitor_breed']:.3f} (seed std {t['visitor_breed_seed_std']:.3f}) "
                      f"species {t['visitor_species']:.3f} mean4 {t['starter_mean4']:.3f} starter breed {t['starter_breed']:.3f} "
                      f"same-animal {t['same_animal_r1']:.3f}/{t['same_animal_hard_r1']:.3f} guards {t['passes_guards']}")
    print("VERDICT:", json.dumps(verdict))
    if "locked_half" in out:
        for k, v in out["locked_half"].items():
            print(f"  locked half, {k}: species {v['same_species_top6'][0]:.3f} breed {v['same_breed_top6'][0]:.3f} "
                  f"({v['same_breed_top6'][1]:.3f}-{v['same_breed_top6'][2]:.3f}), {v['breed_queries']} breed queries")
    print(f"minutes {mins:.1f}")


if __name__ == "__main__":
    main()
