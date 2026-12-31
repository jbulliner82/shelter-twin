"""Fine-tune the last blocks of DINOv2 ViT-S/14 plus a linear head. Graphics card job; dry runs work on the processor.

Goal since round 5: "looks like", not "is the same animal". The loss is chosen with --loss:
  attribute   : supervised contrastive, positives share species and Breed1 (named breeds only), plus small
                classification heads for Color1, FurLength and MaturitySize
  same_animal : two photos of one animal are a positive pair (kept as a secondary goal)
  mix         : both added
Training photos: folds 2-4 of folds_v2, with augmentation aimed at backgrounds.

Every epoch it logs the look-alike score of src/lookalike.py (visitor-style same species and same breed on the
Oxford TUNING half; fold-1 shares of same Breed1, Color1, FurLength, MaturitySize) and same-animal recall on fold 1,
writes one line to log.jsonl, saves last.pt, and saves best.pt when the primary number (visitor same breed) improves
while the guards hold. Re-running the same command resumes. --time-budget-min stops cleanly.

KEEP RULE, applied at the end and written to KEEP.json: a run is kept only if its best epoch beats the model as
published (the epoch 0 line) on visitor same breed, with the 95% range of the gain above zero, and the guards hold
(same species not lower by more than 0.005, mean of the four fold-1 shares not lower by more than 0.01).
The Oxford locked half and fold 0 are scored only with --final-test, once, for the chosen run.

Examples
  python -I src/finetune.py --run a_attr_last2 --loss attribute --blocks 2
  python -I src/finetune.py --run dry --loss mix --blocks 2 --device cpu --subset 48 --val-subset 40 --epochs 2 --batch 16 --workers 2
"""
import argparse
import csv
import datetime
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The processor-only helper modules hide the graphics card when they are imported. This script is the one place that may
# use it, so say so before any of them loads.
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("SHELTER_GPU", "0")
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "models", "hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit as K  # noqa: E402
import lookalike as L  # noqa: E402

RES = os.path.join(ROOT, "results")
ADOPT = os.path.join(ROOT, "data", "petfinder-adoption-prediction")
IMG_DIR = os.path.join(ADOPT, "train_images")
TRAIN_FOLDS, VAL_FOLD, TEST_FOLD = (2, 3, 4), 1, 0
TIMM_NAME = "vit_small_patch14_dinov2.lvd142m"
HEAD_ROUND3 = os.path.join(ROOT, "models", "head", "linear_seed0.pt")
AUX = {"Color1": 8, "FurLength": 4, "MaturitySize": 5}


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True)
    a.add_argument("--loss", default="attribute", choices=["attribute", "same_animal", "mix"])
    a.add_argument("--blocks", type=int, default=2, help="how many of the last transformer blocks to train")
    a.add_argument("--img", type=int, default=224, help="input pixels per side (a multiple of 14)")
    a.add_argument("--epochs", type=int, default=12)
    a.add_argument("--batch", type=int, default=128, help="same_animal/mix: animals per batch (two photos each)")
    a.add_argument("--breeds-per-batch", type=int, default=32, help="attribute/mix: breeds per batch")
    a.add_argument("--photos-per-breed", type=int, default=4, help="attribute/mix: photos per breed in a batch")
    a.add_argument("--steps-per-epoch", type=int, default=0, help="0 = one pass over the training animals")
    a.add_argument("--lr", type=float, default=2e-5, help="learning rate of the backbone blocks")
    a.add_argument("--head-lr", type=float, default=2e-4)
    a.add_argument("--wd", type=float, default=0.05)
    a.add_argument("--temp", type=float, default=0.07, help="temperature of the same-animal loss")
    a.add_argument("--attr-temp", type=float, default=0.1, help="temperature of the breed loss")
    a.add_argument("--aux-weight", type=float, default=0.3, help="weight of the colour, fur and size heads")
    a.add_argument("--out-dim", type=int, default=384)
    a.add_argument("--head-init", default="identity", choices=["identity", "lookalike", "round3", "random"],
                   help="lookalike = start from the shipped frozen look-alike layer, so epoch 0 IS the shipped system")
    a.add_argument("--seed", type=int, default=2027)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    a.add_argument("--time-budget-min", type=float, default=0, help="stop cleanly once this many minutes have passed (0 = none)")
    a.add_argument("--subset", type=int, default=0, help="dry run: use only this many training animals")
    a.add_argument("--val-subset", type=int, default=0, help="dry run: use only this many fold-1 pairs and visitor photos")
    a.add_argument("--stop-after-epoch", type=int, default=0, help="testing: stop cleanly after this epoch, as a time budget would")
    a.add_argument("--final-test", action="store_true", help="score the Oxford locked half and fold 0 with best.pt (once) and exit")
    return a.parse_args()


# ---------------------------------------------------------------- data

def load_tables():
    ph = pd.read_csv(os.path.join(RES, "photo_families.csv"), dtype={"phash": str})
    ph = ph[ph.set == "adoption_train"].copy()
    ph["PetID"] = ph.file.str.rsplit("-", n=1).str[0]
    ph["idx"] = ph.file.str.rsplit("-", n=1).str[1].str.replace(".jpg", "", regex=False).astype(int)
    folds = pd.read_csv(os.path.join(RES, "folds_v2.csv"))
    ph = ph.merge(folds[["PetID", "RescuerID", "group", "fold"]], on="PetID", how="left", validate="many_to_one")
    tr = pd.read_csv(os.path.join(ADOPT, "train", "train.csv"),
                     usecols=["PetID", "Type", "Breed1", "Breed2", "Color1", "FurLength", "MaturitySize", "Quantity"])
    tr["named"] = L.named_breed(tr)
    ph = ph.merge(tr, on="PetID", how="left", validate="many_to_one")
    return ph, folds


def data_checks(ph, folds, train_files, pairs):
    """Stop if anything crosses folds. Returns a dict of counts for the log."""
    assert folds.PetID.is_unique, "an animal appears twice in folds_v2"
    assert (folds.groupby("RescuerID").fold.nunique() == 1).all(), "a rescuer crosses folds"
    assert (folds.groupby("group").fold.nunique() == 1).all(), "a rescuer group crosses folds"
    assert ph.fold.notna().all(), "a photo has no fold"
    assert (ph.groupby("family").fold.nunique() == 1).all(), "a duplicate-photo family crosses folds"
    tf = ph[ph.file.isin(train_files)]
    assert len(tf) == len(set(train_files)), "a training photo is missing from the photo table"
    assert set(tf.fold.unique()) <= set(TRAIN_FOLDS), "a training photo is not in folds 2-4"
    eval_files, eval_pets = set(), set()
    for f, p in pairs.items():
        assert set(ph[ph.file.isin(p["query"]) | ph.file.isin(p["gallery"])].fold.unique()) == {f}, f"pairs of fold {f} hold another fold"
        eval_files |= set(p["query"]) | set(p["gallery"])
        eval_pets |= set(p.PetID)
    assert not (set(train_files) & eval_files), "an evaluation photo is in the training set"
    assert not (set(tf.PetID) & eval_pets), "an evaluation animal is in the training set"
    ev = ph[ph.file.isin(eval_files)]
    assert not (set(tf.family) & set(ev.family)), "a training photo is a duplicate of an evaluation photo"
    assert not (set(tf.group) & set(ev.group)), "a rescuer group is in both training and evaluation"
    hashes = pd.read_csv(os.path.join(RES, "phash.csv"), dtype=str)
    bad = hashes[hashes.phash.str.startswith("ERR") & (hashes.set == "adoption_train")].file.tolist()
    return dict(train_animals=int(tf.PetID.nunique()), train_photos=int(len(tf)), train_rescuer_groups=int(tf.group.nunique()),
                train_photo_families=int(tf.family.nunique()), named_breed_animals=int(tf[tf.named].PetID.nunique()),
                named_breed_photos=int(tf.named.sum()), breeds=int(tf[tf.named].Breed1.nunique()), unreadable_known=bad,
                **{f"fold{f}_pairs": int(len(p)) for f, p in pairs.items()},
                **{f"fold{f}_different_background": int(p.hard.sum()) for f, p in pairs.items()})


def training_photos(ph, subset, seed):
    """Photos of folds 2-4 usable for training: repeats inside an animal count once, photos shared with another
    animal are dropped. Returns the table (one row per photo)."""
    t = ph[ph.fold.isin(TRAIN_FOLDS)]
    t = t[t.family.map(ph.groupby("family").PetID.nunique()) == 1]
    t = t.sort_values(["PetID", "idx"]).drop_duplicates(["PetID", "family"])
    if subset:  # dry run: half named-breed animals, half any, so every loss has something to work on
        rng = np.random.RandomState(seed)
        multi = t[t.groupby("PetID").file.transform("size") >= 2]
        named = rng.permutation(multi[multi.named].PetID.unique())[: subset // 2]
        others = rng.permutation(multi[~multi.PetID.isin(named)].PetID.unique())[: subset - len(named)]
        t = t[t.PetID.isin(set(named) | set(others))]
    return t.reset_index(drop=True)


class BorderErase:
    """Paint over random strips along the borders (up to a quarter of each side) with noise or a flat colour.
    Backgrounds live at the borders; the animal is usually in the middle."""

    def __init__(self, p=0.5, max_frac=0.25):
        self.p, self.max_frac = p, max_frac

    def __call__(self, x):  # x: float tensor 3 x H x W in 0..1
        if random.random() > self.p:
            return x
        _, h, w = x.shape
        x = x.clone()
        for side in random.sample(["top", "bottom", "left", "right"], k=random.randint(1, 3)):
            f = random.uniform(0.05, self.max_frac)
            fill = torch.rand(3, 1, 1) if random.random() < 0.5 else None
            if side in ("top", "bottom"):
                n = max(1, int(h * f))
                sl = (slice(None), slice(0, n), slice(None)) if side == "top" else (slice(None), slice(h - n, h), slice(None))
            else:
                n = max(1, int(w * f))
                sl = (slice(None), slice(None), slice(0, n)) if side == "left" else (slice(None), slice(None), slice(w - n, w))
            x[sl] = fill if fill is not None else torch.rand_like(x[sl])
        return x


def train_transform(img):
    from torchvision import transforms as T
    return T.Compose([
        T.RandomResizedCrop(img, scale=(0.3, 1.0), ratio=(0.75, 1.333), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.3, 0.3, 0.2, 0.03)], p=0.6),   # gentle: coat colour is part of "looks like"
        T.RandomApply([T.GaussianBlur(9, sigma=(0.1, 2.0))], p=0.3),
        T.ToTensor(),
        BorderErase(p=0.5),
    ])


def eval_image(path, img):
    """Shorter side to img, centre crop: the same framing the site and the earlier tests use."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = img / min(w, h)
        im = im.resize((max(img, round(w * s)), max(img, round(h * s))), Image.BICUBIC)
        w, h = im.size
        l, t = (w - img) // 2, (h - img) // 2
        return torch.from_numpy(np.asarray(im.crop((l, t, l + img, t + img)), dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255


class PhotoSet(torch.utils.data.Dataset):
    """One augmented training photo with its labels. Index = row of the training photo table.
    An unreadable photo is written down and replaced by another photo of the same animal."""

    def __init__(self, table, img, bad_log):
        self.files = table.file.tolist()
        self.labels = torch.from_numpy(table[["animal", "breed_label", "Color1", "FurLength", "MaturitySize"]].to_numpy().astype(np.int64))
        self.by_animal = {a: g.index.tolist() for a, g in table.groupby("animal")}
        self.img, self.bad_log, self.tf = img, bad_log, None

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        if self.tf is None:
            self.tf = train_transform(self.img)
        tries = [i] + [j for j in self.by_animal[int(self.labels[i, 0])] if j != i]
        for j in tries:
            try:
                with Image.open(os.path.join(IMG_DIR, self.files[j])) as im:
                    return self.tf(im.convert("RGB")), self.labels[i]
            except Exception as e:
                with open(self.bad_log, "a") as f:
                    f.write(f"{self.files[j]}\t{type(e).__name__}: {e}\n")
        raise RuntimeError(f"no readable photo for the animal of {self.files[i]}")


class PairBatches(torch.utils.data.Sampler):
    """Batches of 2 x B photo indices: B animals, two different photos each (first B = view 1, last B = view 2).
    Group listings (Quantity above 1) are left out: two of their photos may show different animals."""

    def __init__(self, table, batch, steps, seed):
        one = table[table.Quantity == 1]
        self.groups = [g.index.to_numpy() for _, g in one.groupby("animal") if len(g) >= 2]
        self.batch, self.steps, self.rng = min(batch, len(self.groups)), steps, np.random.RandomState(seed)

    def __len__(self):
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            pick = self.rng.choice(len(self.groups), self.batch, replace=False)
            ab = np.array([self.rng.choice(self.groups[i], 2, replace=False) for i in pick])
            yield np.r_[ab[:, 0], ab[:, 1]].tolist()


class BreedBatches(torch.utils.data.Sampler):
    """Batches of P breeds x K photos from named-breed animals. Breeds are drawn in proportion to the square root
    of their animal count, so common breeds do not swamp the rest."""

    def __init__(self, table, p, k, steps, seed):
        named = table[table.breed_label >= 0]
        counts = named.groupby("breed_label").animal.nunique()
        self.breeds = counts.index.to_numpy()
        self.prob = np.sqrt(counts.to_numpy()) / np.sqrt(counts.to_numpy()).sum()
        self.rows = {b: named.index[named.breed_label == b].to_numpy() for b in self.breeds}
        self.p, self.k, self.steps, self.rng = min(p, len(self.breeds)), k, steps, np.random.RandomState(seed + 1)

    def __len__(self):
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            bs = self.rng.choice(self.breeds, self.p, replace=False, p=self.prob)
            yield np.concatenate([self.rng.choice(self.rows[b], self.k, replace=len(self.rows[b]) < self.k) for b in bs]).tolist()


class EvalSet(torch.utils.data.Dataset):
    def __init__(self, files, img):
        self.files, self.img = files, img

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return eval_image(os.path.join(IMG_DIR, self.files[i]), self.img)  # an absolute path is used as it is


def seed_worker(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


# ---------------------------------------------------------------- model and losses

class Twin(torch.nn.Module):
    """DINOv2 ViT-S/14 with pixel normalisation baked in (input RGB 0..1) and a linear head. Output is not normalised."""

    def __init__(self, img=224, out_dim=384, blocks=2, pretrained=True):
        super().__init__()
        import timm
        self.m = timm.create_model(TIMM_NAME, pretrained=pretrained, num_classes=0, img_size=img)
        cfg = self.m.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))
        self.head = torch.nn.Linear(self.m.num_features, out_dim, bias=False)
        self.aux = torch.nn.ModuleDict({c: torch.nn.Linear(out_dim, n) for c, n in AUX.items()})  # training only, never exported
        self.split = len(self.m.blocks) - blocks
        for p in self.m.parameters():
            p.requires_grad = False
        for blk in self.m.blocks[self.split:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in self.m.norm.parameters():
            p.requires_grad = True

    def frozen_part(self, x):
        m = self.m
        x = m.patch_embed((x - self.mean) / self.std)
        x = m._pos_embed(x)
        x = m.patch_drop(x)
        x = m.norm_pre(x)
        for blk in m.blocks[:self.split]:
            x = blk(x)
        return x

    def forward(self, x):
        if self.training:
            with torch.no_grad():
                x = self.frozen_part(x)
        else:
            x = self.frozen_part(x)
        for blk in self.m.blocks[self.split:]:
            x = blk(x)
        x = self.m.norm(x)
        x = self.m.forward_head(x, pre_logits=True)
        return self.head(F.normalize(x, dim=1))

    def train(self, mode=True):  # frozen blocks always stay in eval mode
        super().train(mode)
        self.m.patch_embed.eval()
        for blk in self.m.blocks[:self.split]:
            blk.eval()
        return self

    def trainable_state(self):
        keep = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v for k, v in self.state_dict().items() if k in keep}


def build_model(args):
    model = Twin(args.img, args.out_dim, args.blocks)
    if args.head_init == "identity":
        assert args.out_dim == 384, "identity start needs --out-dim 384"
        with torch.no_grad():
            model.head.weight.copy_(torch.eye(384))
    elif args.head_init == "lookalike":
        assert args.out_dim == 384, "the shipped look-alike layer is 384 x 384"
        with torch.no_grad():
            model.head.weight.copy_(torch.from_numpy(np.load(os.path.join(ROOT, "models", "head", "lookalike_head_seed0.npy"))))
    elif args.head_init == "round3":
        assert args.out_dim == 256 and os.path.exists(HEAD_ROUND3), "round3 start needs --out-dim 256 and the round 3 head"
        model.head.load_state_dict(torch.load(HEAD_ROUND3, map_location="cpu"))
    return model


def info_nce(z1, z2, temp):
    logits = z1 @ z2.T / temp
    y = torch.arange(len(z1), device=z1.device)
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2


def supcon(z, labels, temp):
    """Supervised contrastive loss: each photo pulls the others with the same label closer than the rest."""
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    sim = (z @ z.T / temp).masked_fill(eye, -1e4)
    pos = (labels[:, None] == labels[None, :]) & ~eye
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    has = pos.any(1)
    if not has.any():
        return z.sum() * 0
    return -(logp * pos).sum(1)[has].div(pos.sum(1)[has]).mean()


def aux_loss(model, z, lab):
    return sum(F.cross_entropy(model.aux[c](z * 10), lab[:, 2 + i]) for i, c in enumerate(AUX))


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def embed_files(model, files, img, device, batch, workers, amp):
    dl = torch.utils.data.DataLoader(EvalSet(files, img), batch_size=batch, num_workers=workers, shuffle=False)
    out = []
    model.eval()
    for x in dl:
        with torch.autocast("cuda", enabled=amp):
            out.append(F.normalize(model(x.to(device, non_blocking=True)).float(), dim=1).cpu())
    return torch.cat(out).numpy()


def visitor_sets(half, limit=0):
    """Oxford photos of one half as queries against the adoption-TEST gallery. None if the photos are not on disk."""
    if not os.path.exists(os.path.join(L.OX, "annotations", "list.txt")):
        return None
    ox = L.oxford_split()
    ox = ox[ox.half == half]
    te = L.test_gallery()
    if limit:
        ox, te = ox.iloc[:: max(1, len(ox) // limit)].head(limit), te.head(limit * 5)
    return {"half": half, "q_files": [os.path.join(L.OX, "images", f"{n}.jpg") for n in ox.image], "qt": ox.Type.to_numpy(),
            "qb": ox.Breed1.to_numpy(), "g_files": [os.path.join(ADOPT, "test_images", f"{p}-1.jpg") for p in te.PetID],
            "gt": te.Type.to_numpy(), "gb": te.Breed1.to_numpy()}


def evaluate(model, pairs, meta, img, device, batch, workers, amp, visitor):
    """The look-alike score (primary) and same-animal recall (secondary). Returns (numbers, per-query breed shares)."""
    q = embed_files(model, pairs["query"].tolist(), img, device, batch, workers, amp)
    g = embed_files(model, pairs["gallery"].tolist(), img, device, batch, workers, amp)
    hard = pairs.hard.to_numpy()
    one = (meta.Quantity == 1).to_numpy() if "Quantity" in meta else np.ones(len(meta), bool)   # same-animal: single-animal listings only
    m1 = meta[one].reset_index(drop=True)
    out = {"starter": L.starter_score(q, g, meta), "same_animal_all": K.score(q[one], g[one], m1),
           "same_animal_hard": K.score(q[one], g[one], m1, hard[one]) if hard[one].any() else None, "visitor": None}
    per_query = None
    if visitor is not None:
        vq = embed_files(model, visitor["q_files"], img, device, batch, workers, amp)
        vg = embed_files(model, visitor["g_files"], img, device, batch, workers, amp)
        out["visitor"], per_query = L.visitor_core(vq, vg, visitor["qt"], visitor["qb"], visitor["gt"], visitor["gb"], visitor["half"])
    return out, per_query


def brief(r):
    v, s = r["visitor"], r["starter"]
    txt = (f"visitor breed {v['same_breed_top6'][0]:.3f} species {v['same_species_top6'][0]:.3f} | " if v else "visitor: off | ")
    txt += (f"fold 1 breed {s['Breed1']['share'][0]:.3f} colour {s['Color1']['share'][0]:.3f} fur {s['FurLength']['share'][0]:.3f} "
            f"size {s['MaturitySize']['share'][0]:.3f} | same animal r@1 {r['same_animal_all']['recall@1']:.3f}")
    return txt


def primary(r):
    return r["visitor"]["same_breed_top6"][0] if r["visitor"] else r["starter"]["Breed1"]["share"][0]


def guards_hold(r, base):
    ok = r["starter"]["mean_of_four"] >= base["starter"]["mean_of_four"] - L.GUARD_STARTER
    if r["visitor"] and base["visitor"]:
        ok = ok and r["visitor"]["same_species_top6"][0] >= base["visitor"]["same_species_top6"][0] - L.GUARD_SPECIES
    return bool(ok)


def safety_stop(max_temp=85, min_free_gb=30):
    """A reason to stop now, or None: the graphics card is at or over max_temp C, or the disk has under min_free_gb free."""
    import shutil
    import subprocess
    free = shutil.disk_usage(ROOT).free / 1e9
    if free < min_free_gb:
        return f"disk has {free:.0f} GB free, under {min_free_gb} GB"
    try:
        t = float(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True,
                                 text=True, timeout=10).stdout.strip().splitlines()[0])
        if t >= max_temp:
            return f"graphics card at {t:.0f} C, limit {max_temp} C"
    except Exception:
        pass
    return None


def code_version():
    import subprocess
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "no-git"


def log_experiment(args, what, metric, score, baseline, minutes, notes):
    with open(os.path.join(RES, "experiments.csv"), "a", newline="") as f:
        csv.writer(f).writerow([datetime.date.today().isoformat(), code_version(), what,
                                json.dumps({k: v for k, v in vars(args).items() if k != "final_test"}), metric,
                                "" if score is None else round(score, 4), "" if baseline is None else round(baseline, 4),
                                round(minutes, 2), notes])


# ---------------------------------------------------------------- main

def main():
    args = parse()
    assert args.img % 14 == 0, "--img must be a multiple of 14"
    t_start = time.time()
    run_dir = os.path.join(RES, "finetune", args.run)
    os.makedirs(run_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        print("The graphics card was asked for but cannot be used from this process. Stopping rather than running on the processor.")
        return 2
    device = "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    amp = device == "cuda"
    if device == "cpu":
        torch.set_num_threads(min(16, os.cpu_count() or 4))

    ph, folds = load_tables()
    table = training_photos(ph, args.subset, args.seed)
    table["animal"] = pd.factorize(table.PetID)[0]
    breed_ids = {b: i for i, b in enumerate(sorted(table[table.named].Breed1.unique()))}
    table["breed_label"] = [breed_ids[b] if n else -1 for b, n in zip(table.Breed1, table.named)]
    pairs = {f: pd.read_csv(os.path.join(RES, f"pairs_fold{f}.csv")) for f in (VAL_FOLD, TEST_FOLD)}
    counts = data_checks(ph, folds, table.file.tolist(), pairs)
    breed_animals = table[table.named].groupby("Breed1").PetID.nunique().sort_values(ascending=False)
    counts["largest_breed_animals"] = int(breed_animals.iloc[0]) if len(breed_animals) else 0
    counts["breeds_with_under_5_animals"] = int((breed_animals < 5).sum())
    print("DATA CHECKS PASSED:", json.dumps(counts), flush=True)

    val_pairs = pairs[VAL_FOLD].head(args.val_subset) if args.val_subset else pairs[VAL_FOLD]
    val_meta = L.starter_meta(val_pairs.PetID)
    visitor = visitor_sets("tuning", args.val_subset)
    print("look-alike check each epoch: visitor-style", "on (Oxford tuning half)" if visitor else "OFF (outside photos not on disk)",
          "+ fold 1 attributes", flush=True)

    model = build_model(args).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"device {device}; loss {args.loss}; training {n_train / 1e6:.2f}M of {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M weights; "
          f"last {args.blocks} blocks + norm + head; {args.img} pixels", flush=True)
    eval_batch = max(32, args.batch * 2)

    if args.final_test:
        ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        keep = json.load(open(os.path.join(run_dir, "KEEP.json")))
        assert keep["keep"], "this run was not kept under the rule; the locked half is only spent on a kept run"
        flag = os.path.join(run_dir, "LOCKED_SCORED.json")
        assert not os.path.exists(flag), "the locked half and fold 0 were already scored for this run; they are scored once"
        r, _ = evaluate(model, pairs[TEST_FOLD], L.starter_meta(pairs[TEST_FOLD].PetID), args.img, device, eval_batch, args.workers, amp,
                        visitor_sets("locked"))
        json.dump({"epoch": ck["epoch"], "oxford_locked_half_and_fold0": r}, open(flag, "w"), indent=1)
        log_experiment(args, f"FINAL, scored once: fine-tuned DINOv2 ({args.run}), Oxford locked half and fold 0",
                       "visitor-style same breed in top 6, Oxford locked half", primary(r), None, (time.time() - t_start) / 60, brief(r))
        print("LOCKED HALF + FOLD 0:", brief(r))
        return 0

    pair_table = table[(table.groupby("animal").file.transform("size") >= 2) & (table.Quantity == 1)]
    steps = args.steps_per_epoch or max(1, pair_table.animal.nunique() // max(1, min(args.batch, pair_table.animal.nunique())))
    bad_log = os.path.join(run_dir, "unreadable.txt")
    ds = PhotoSet(table, args.img, bad_log)

    def loader(sampler):
        return torch.utils.data.DataLoader(ds, batch_sampler=sampler, num_workers=args.workers, worker_init_fn=seed_worker,
                                           persistent_workers=False, pin_memory=amp)

    bb = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(("head.", "aux."))]
    hh = list(model.head.parameters()) + list(model.aux.parameters())
    opt = torch.optim.AdamW([{"params": bb, "lr": args.lr}, {"params": hh, "lr": args.head_lr}], weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.head_lr], total_steps=steps * args.epochs, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    start_epoch, best, base, base_pq, minutes_before = 0, None, None, None, 0.0
    last = os.path.join(run_dir, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        for k in ("blocks", "img", "loss", "out_dim"):
            assert ck["args"][k] == getattr(args, k), f"checkpoint is from a different setting ({k})"
        model.load_state_dict(ck["model"], strict=False)
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        torch.set_rng_state(ck["torch_rng"])
        random.setstate(ck["py_rng"])
        start_epoch, best, base, minutes_before = ck["epoch"], ck["best"], ck["base"], ck["minutes"]
        base_pq = np.array(ck["base_pq"]) if ck["base_pq"] is not None else None
        print(f"RESUMED from {last} after epoch {start_epoch} ({minutes_before:.1f} min so far)", flush=True)
    if start_epoch == 0:
        with open(os.path.join(run_dir, "args.json"), "w") as f:
            json.dump(vars(args), f, indent=1)
        base, base_pq = evaluate(model, val_pairs, val_meta, args.img, device, eval_batch, args.workers, amp, visitor)
        with open(os.path.join(run_dir, "log.jsonl"), "a") as f:
            f.write(json.dumps({"epoch": 0, "note": "before training" + (" = the model as published" if args.head_init == "identity" else ""),
                                **base}) + "\n")
        print("epoch 0 (before training):", brief(base), flush=True)

    stopped = False
    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        seed = args.seed * 1000 + epoch   # each epoch has its own fixed batches, so a resumed run repeats exactly
        iters = []
        if args.loss in ("same_animal", "mix"):
            iters.append(("pair", iter(loader(PairBatches(table, args.batch, steps, seed)))))
        if args.loss in ("attribute", "mix"):
            iters.append(("breed", iter(loader(BreedBatches(table, args.breeds_per_batch, args.photos_per_breed, steps, seed)))))
        for step_i in range(steps):
            if args.time_budget_min and (time.time() - t_start) / 60 > args.time_budget_min:
                stopped = True
                break
            if step_i % 20 == 0:
                why = safety_stop()
                if why:
                    stopped = True
                    print(f"SAFETY STOP during epoch {epoch}: {why}. Last finished epoch: {epoch - 1}. Run the same command to resume.", flush=True)
                    open(os.path.join(run_dir, "SAFETY_STOP.txt"), "a").write(why + "\n")
                    break
            batches = {name: next(it) for name, it in iters}
            with torch.autocast("cuda", enabled=amp):
                loss = 0.0
                for name, (x, lab) in batches.items():
                    x, lab = x.to(device, non_blocking=True), lab.to(device)
                    z = F.normalize(model(x).float(), dim=1)
                    if name == "pair":
                        b = len(x) // 2
                        loss = loss + info_nce(z[:b], z[b:], args.temp)
                        if args.loss == "mix":
                            loss = loss + args.aux_weight * aux_loss(model, z, lab)
                    else:
                        loss = loss + supcon(z, lab[:, 1], args.attr_temp) + args.aux_weight * aux_loss(model, z, lab)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss))
        del iters
        if stopped:
            print(f"TIME BUDGET reached during epoch {epoch}; stopping. Last finished epoch: {epoch - 1}. "
                  f"Run the same command to resume.", flush=True)
            break
        r, pq = evaluate(model, val_pairs, val_meta, args.img, device, eval_batch, args.workers, amp, visitor)
        ok = guards_hold(r, base)
        minutes = minutes_before + (time.time() - t_start) / 60
        is_best = ok and (best is None or primary(r) > best["primary"])
        if is_best:
            gain = L.boot(pq - base_pq) if (pq is not None and base_pq is not None and len(pq) == len(base_pq) and len(pq)) else None
            best = {"primary": primary(r), "epoch": epoch, "scores": r, "gain_vs_epoch0": gain}
        ck = {"model": model.trainable_state(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
              "torch_rng": torch.get_rng_state(), "py_rng": random.getstate(), "epoch": epoch, "best": best, "base": base,
              "base_pq": None if base_pq is None else base_pq.tolist(), "minutes": minutes, "args": vars(args)}
        torch.save(ck, last + ".tmp")
        os.replace(last + ".tmp", last)
        if is_best:
            torch.save({"model": ck["model"], "epoch": epoch, "args": vars(args), "scores": r}, os.path.join(run_dir, "best.pt"))
        with open(os.path.join(run_dir, "log.jsonl"), "a") as f:
            f.write(json.dumps({"epoch": epoch, "loss": float(np.mean(losses)), "epoch_minutes": (time.time() - t0) / 60,
                                "total_minutes": minutes, "lr": sched.get_last_lr(), "guards_hold": ok, "best": bool(is_best), **r}) + "\n")
        print(f"epoch {epoch}/{args.epochs} loss {np.mean(losses):.4f} {(time.time() - t0) / 60:.1f} min | {brief(r)}"
              f" | guards {'hold' if ok else 'BROKEN'}{' | BEST' if is_best else ''}", flush=True)
        if args.stop_after_epoch and epoch >= args.stop_after_epoch:
            stopped = True
            print(f"STOP requested after epoch {epoch} (testing). Run the same command without --stop-after-epoch to resume.", flush=True)
            break

    bad = open(bad_log).read().splitlines() if os.path.exists(bad_log) else []
    print(f"unreadable images skipped: {len(set(bad))}" + (f" (listed in {bad_log})" if bad else ""), flush=True)
    if stopped:
        print("STOPPED", flush=True)
        return 3 if os.path.exists(os.path.join(run_dir, "SAFETY_STOP.txt")) else 0
    if not os.path.exists(os.path.join(run_dir, "KEEP.json")):
        gain = best["gain_vs_epoch0"] if best else None
        keep = bool(best and gain and gain[1] > 0)
        reason = ("no epoch kept the guards" if best is None else
                  "no paired gain could be computed" if gain is None else
                  f"visitor same breed {primary(base):.3f} -> {best['primary']:.3f} at epoch {best['epoch']}; gain {gain[0]:+.3f} "
                  f"(95% range {gain[1]:+.3f} to {gain[2]:+.3f}); " + ("range above zero and guards hold" if keep else "range includes zero"))
        json.dump({"keep": keep, "reason": reason, "epoch0": base, "best": best}, open(os.path.join(run_dir, "KEEP.json"), "w"), indent=1)
        log_experiment(args, ("DRY RUN (tiny subset, processor) " if args.subset else "")
                       + f"fine-tuned DINOv2 ({args.run}): loss {args.loss}, last {args.blocks} blocks + head, {args.img} px; "
                       + ("KEPT" if keep else "NOT KEPT"),
                       "visitor-style same breed in top 6, Oxford tuning half, best epoch", best["primary"] if best else None, primary(base),
                       minutes_before + (time.time() - t_start) / 60,
                       reason + "; " + (brief(best["scores"]) if best else "") + f"; epoch 0: {brief(base)}; locked half and fold 0 not scored")
        print("KEEP RULE:", "KEPT" if keep else "NOT KEPT", "-", reason, flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
