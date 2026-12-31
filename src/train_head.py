"""Small projection head on frozen DINOv2 embeddings, trained to pull photos of one animal together.

Train on folds 2-4 of folds_v2. Every choice (linear or one hidden layer, how many steps) is made on
fold 1. Fold 0 is scored once, for the chosen setting only, with three seeds.
Positives: two different photos of one animal (repeat photos and photos shared with other animals dropped).
Loss: symmetric InfoNCE over a batch of animals.
Usage: python -I src/train_head.py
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
SEEDS = (0, 1, 2)
STEPS, EVAL_EVERY, BATCH, TEMP, OUT_DIM = 3000, 250, 512, 0.07, 256
ARCHS = {"linear": dict(hidden=0, lr=1e-3), "one_hidden": dict(hidden=1024, lr=5e-4)}


def code_version():
    import subprocess
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "no-git"


def make(arch):
    h = ARCHS[arch]["hidden"]
    if h == 0:
        return torch.nn.Linear(384, OUT_DIM, bias=False)
    return torch.nn.Sequential(torch.nn.Linear(384, h), torch.nn.GELU(), torch.nn.Linear(h, OUT_DIM, bias=False))


def main():
    torch.set_num_threads(16)
    emb = K.l2(np.load(os.path.join(RES, "emb", "dinov2_fp32_train.npy")))
    files = pd.read_csv(os.path.join(RES, "emb", "dinov2_fp32_train_files.csv")).file
    row = pd.Series(np.arange(len(files)), index=files)

    ph = pd.read_csv(os.path.join(RES, "photo_families.csv"), dtype={"phash": str})
    ph = ph[ph.set == "adoption_train"].copy()
    ph["PetID"] = ph.file.str.rsplit("-", n=1).str[0]
    ph["idx"] = ph.file.str.rsplit("-", n=1).str[1].str.replace(".jpg", "", regex=False).astype(int)
    ph = ph[ph.family.map(ph.groupby("family").PetID.nunique()) == 1]
    ph = ph.sort_values(["PetID", "idx"]).drop_duplicates(["PetID", "family"])
    folds = pd.read_csv(os.path.join(RES, "folds_v2.csv")).set_index("PetID").fold
    ph["fold"] = ph.PetID.map(folds)
    trn = ph[ph.fold.isin([2, 3, 4])]
    trn = trn[trn.groupby("PetID").file.transform("size") >= 2]
    groups = [row[g.to_numpy()].to_numpy() for _, g in trn.groupby("PetID").file]
    print(f"training animals {len(groups)}, photos {sum(map(len, groups))}", flush=True)

    meta_all = pd.read_csv(os.path.join(ROOT, "data", "petfinder-adoption-prediction", "train", "train.csv"),
                           usecols=["PetID", "Type", "Color1", "Breed1"]).set_index("PetID")
    ev = {}
    for fold in (1, 0):
        p = pd.read_csv(os.path.join(RES, f"pairs_fold{fold}.csv"))
        ev[fold] = (torch.from_numpy(emb[row[p["query"]].to_numpy()]), torch.from_numpy(emb[row[p["gallery"]].to_numpy()]),
                    meta_all.loc[p.PetID].reset_index(), p.hard.to_numpy())

    def evaluate(model, fold):
        q, g, meta, hard = ev[fold]
        with torch.no_grad():
            qe = (q if model is None else model(q)).numpy()
            ge = (g if model is None else model(g)).numpy()
        return {"all": K.score(qe, ge, meta), "hard": K.score(qe, ge, meta, hard)}

    out = {"as_published": {f"fold{f}": evaluate(None, f) for f in (1, 0)}, "runs": {}}
    X = torch.from_numpy(emb)
    snaps = {}
    for arch in ARCHS:
        for seed in SEEDS:
            t0 = time.time()
            torch.manual_seed(seed)
            rng = np.random.RandomState(seed)
            model = make(arch)
            opt = torch.optim.AdamW(model.parameters(), lr=ARCHS[arch]["lr"], weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=ARCHS[arch]["lr"], total_steps=STEPS, pct_start=0.1)
            curve = {}
            for step in range(1, STEPS + 1):
                pick = rng.choice(len(groups), BATCH, replace=False)
                ab = np.array([rng.choice(groups[i], 2, replace=False) for i in pick])
                z1 = F.normalize(model(X[ab[:, 0]]), dim=1)
                z2 = F.normalize(model(X[ab[:, 1]]), dim=1)
                logits = z1 @ z2.T / TEMP
                y = torch.arange(BATCH)
                loss = (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                if step % EVAL_EVERY == 0:
                    model.eval()
                    r = evaluate(model, 1)
                    model.train()
                    curve[step] = {"all_r1": r["all"]["recall@1"], "hard_r1": r["hard"]["recall@1"],
                                   "all_r5": r["all"]["recall@5"], "hard_r5": r["hard"]["recall@5"], "loss": float(loss)}
                    snaps[(arch, seed, step)] = {k: v.clone() for k, v in model.state_dict().items()}
            out["runs"][f"{arch}_seed{seed}"] = {"fold1_curve": curve, "minutes": (time.time() - t0) / 60}
            print(arch, seed, {s: (round(c["all_r1"], 3), round(c["hard_r1"], 3)) for s, c in curve.items()}, flush=True)

    # choose architecture and step on fold 1: mean over seeds of (all r@1 + hard r@1)
    best = None
    for arch in ARCHS:
        for step in range(EVAL_EVERY, STEPS + 1, EVAL_EVERY):
            v = np.mean([out["runs"][f"{arch}_seed{s}"]["fold1_curve"][step]["all_r1"]
                         + out["runs"][f"{arch}_seed{s}"]["fold1_curve"][step]["hard_r1"] for s in SEEDS])
            if best is None or v > best[0]:
                best = (float(v), arch, step)
    _, arch, step = best
    out["chosen"] = {"arch": arch, "step": step, "rule": "highest fold-1 (recall@1 all + recall@1 hard), mean of 3 seeds"}
    out["fold1_by_arch_at_best_step"] = {}
    for a in ARCHS:
        bs = max(range(EVAL_EVERY, STEPS + 1, EVAL_EVERY), key=lambda st: np.mean(
            [out["runs"][f"{a}_seed{s}"]["fold1_curve"][st]["all_r1"] + out["runs"][f"{a}_seed{s}"]["fold1_curve"][st]["hard_r1"]
             for s in SEEDS]))
        out["fold1_by_arch_at_best_step"][a] = {"step": bs, **{m: [out["runs"][f"{a}_seed{s}"]["fold1_curve"][bs][m] for s in SEEDS]
                                                               for m in ("all_r1", "hard_r1", "all_r5", "hard_r5")}}

    ver, today = code_version(), datetime.date.today().isoformat()
    rows = []
    out["chosen_scores"] = {}
    for seed in SEEDS:
        model = make(arch)
        model.load_state_dict(snaps[(arch, seed, step)])
        model.eval()
        for fold in (1, 0):
            r = evaluate(model, fold)
            out["chosen_scores"][f"seed{seed}_fold{fold}"] = r
            for sub in ("all", "hard"):
                rows.append([today, ver, f"same-animal retrieval, DINOv2 frozen + {arch} head, seed {seed}",
                             json.dumps({"arch": arch, "steps": step, "batch": BATCH, "temperature": TEMP, "out_dim": OUT_DIM,
                                         "lr": ARCHS[arch]["lr"], "train_folds": "2,3,4", "chosen_on": "fold 1"}),
                             f"recall@1, fold {fold}, {'different-background third' if sub == 'hard' else 'all pairs'}, "
                             f"{r[sub]['n_queries']} queries", round(r[sub]["recall@1"], 4),
                             round(out["as_published"][f"fold{fold}"][sub]["recall@1"], 4),
                             round(out["runs"][f"{arch}_seed{seed}"]["minutes"], 2), K.short(r[sub])])
        if seed == 0:
            os.makedirs(os.path.join(ROOT, "models", "head"), exist_ok=True)
            torch.save(model.state_dict(), os.path.join(ROOT, "models", "head", f"{arch}_seed0.pt"))
    with open(os.path.join(RES, "experiments.csv"), "a", newline="") as f:
        csv.writer(f).writerows(rows)
    json.dump(out, open(os.path.join(RES, "head_results.json"), "w"), indent=1)

    print("CHOSEN", out["chosen"])
    print("fold1 by arch", json.dumps(out["fold1_by_arch_at_best_step"]))
    for fold in (1, 0):
        for sub in ("all", "hard"):
            print(f"fold {fold} {sub:4s} as published: {K.short(out['as_published'][f'fold{fold}'][sub])}")
            for seed in SEEDS:
                print(f"fold {fold} {sub:4s} head seed {seed}: {K.short(out['chosen_scores'][f'seed{seed}_fold{fold}'][sub])}")


if __name__ == "__main__":
    main()
