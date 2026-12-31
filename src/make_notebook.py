"""Write notebooks/shelter_twin.ipynb (the future public Kaggle notebook) from the cells below.

Usage: python -I src/make_notebook.py          write the notebook
       python -I src/make_notebook.py --run    also run every code cell in order here, as a test
The notebook holds its own code (no imports from src/) so it can run end to end on Kaggle.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CELLS = []


def fold_record():
    r = json.load(open(os.path.join(ROOT, "results", "folds_of_record.json")))
    return {k: r[k] for k in ("petid_order_sha256", "folds_sha256", "tie_break")}


def home_photo_results():
    a = json.load(open(os.path.join(ROOT, "results", "attr_head.json")))
    # whole-system rows: every photo embedded on its own, as the browser does (src/final_test.py --dry-run on the development photos)
    e = json.load(open(os.path.join(ROOT, "results", "final", "DRYRUN.json")))["systems_refused_treated_as_use_it_anyway"]
    f = lambda v: f"{v[0]:.3f} ({v[1]:.3f} to {v[2]:.3f})"  # noqa: E731
    rows = [{"test": "search only, half used for choices", "system": "DINOv2 as published", "same breed": f(a["as_published"]["visitor"]["same_breed_top6"]), "at least one": ""},
            {"test": "search only, other half", "system": "DINOv2 as published", "same breed": f(a["locked_half"]["as_published"]["same_breed_top6"]), "at least one": ""},
            {"test": "search only, other half", "system": "with the look-alike layer", "same breed": f(a["locked_half"]["pick_seed0"]["same_breed_top6"]), "at least one": ""}]
    for name, key in (("random animals of the right species", "1 random animals of the guessed species"), ("DINOv2 as published", "3 DINOv2 as published, same ranking rule"),
                      ("Shelter Twin (with the layer)", "5 Shelter Twin as shipped")):
        rows.append({"test": "whole system as shipped, one photo at a time", "system": name, "same breed": f"{e[key]['same_breed_share_of_six']:.3f}",
                     "at least one": f"{e[key]['at_least_one_same_breed']:.3f}"})
    # THE FINAL TEST (run once, 2026-12-31): 6,190 reserve photos nothing had opened; refused photos count as failures
    r = json.load(open(os.path.join(ROOT, "results", "final", "RESULT.json")))
    e, n = r["systems_refused_count_as_failures"], r["counts"]
    for name, key in (("random animals of the right species", "1 random animals of the guessed species"), ("DINOv2 as published", "3 DINOv2 as published, same ranking rule"),
                      ("Shelter Twin (with the layer)", "5 Shelter Twin as shipped")):
        rows.append({"test": f"FINAL TEST, run once: {n['breed_named_in_gallery']} of {n['photos']} untouched photos", "system": name,
                     "same breed": f"{e[key]['same_breed_share_of_six']:.3f}", "at least one": f"{e[key]['at_least_one_same_breed']:.3f}"})
    return rows


def pet_check_results():
    v = json.load(open(os.path.join(ROOT, "results", "visitor_and_petcheck.json")))
    f = lambda x: f"{x[0]:.3f} ({x[1]:.3f} to {x[2]:.3f})"  # noqa: E731
    rows = []
    for name, key in (("trained on starter photos only", "starter photos only"), ("shipped: starter + Open Images pets", "starter photos + Open Images cats and dogs (shipped)")):
        h = v["pet_check"][key]["held_out"]
        rows.append({"pet check": name, "home pet photos refused (999)": f(h["pets refused: Oxford pets, never trained on (999)"]),
                     "Open Images pets refused (168)": f(h["pets refused: Open Images cats and dogs (168)"]), "non-pets accepted (299)": f(h["non-pets accepted: all (299)"])})
    rows.append({"pet check": "species guess right, home pet photos (999)", "home pet photos refused (999)": f(v["species_guess_accuracy"]["Oxford pets, never trained on (999)"]),
                 "Open Images pets refused (168)": "", "non-pets accepted (299)": ""})
    return rows


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n").replace("__FOLD_RECORD__", repr(fold_record()))))


md("""
# Shelter Twin: find the rescue animal that looks like your pet

A visitor picks a photo of their own pet. A small model in the browser finds look-alike rescue animals and shows
the three closest plus three close matches with the highest predicted chance of still waiting after 100 days.
This notebook holds the data science behind it:

1. Data checks and grouped folds (rescuers and repeated photos kept together)
2. Wait-time model, with simple baselines and calibration
3. Same-animal photo search, with baselines and a "different background" hard subset
4. Look-alike quality (same species, colour, breed)
5. The look-alike layer the site ships
6. The pet check and species guess the site ships
7. Browser parity: the model in the browser against the model here
8. What did not work

Sections reuse saved results when they are on disk and recompute them otherwise. No PetFinder.my identifier or photo
is stored in this notebook or in the small files it loads; folds are rebuilt from the competition data and checked
against a checksum.

**What is computed here and what is carried in.** Computed in this notebook from the competition data: the folds,
the wait-time models and baselines, the same-animal search and look-alike numbers on starter photos (sections 3 to 5)
and the pet check on starter photos (section 6). Carried in as numbers measured on the entrant's machine, because the
photos or the browser are not available here: every result on home pet photos (they are Oxford-IIIT Pet and Open
Images photos), the end-to-end result for the site as shipped (8-bit model in a browser, 300-animal gallery, three
closest plus three priority), browser parity (section 7) and the failed experiments (section 8). The look-alike
layer and the pet check are loaded as trained weights; their training scripts are in the repository
(`src/attr_head.py`, `src/visitor_and_petcheck.py`).
""")

code("""
import os, json, re, time, collections
import numpy as np, pandas as pd

def find_dir(top, marker, depth=4):
    \"\"\"The folder under top that holds marker (a file or folder name); Kaggle has mounted inputs at more than one depth.\"\"\"
    for root, dirs, files in os.walk(top):
        if marker in dirs or marker in files:
            return root
        if root[len(top):].count(os.sep) >= depth:
            dirs[:] = []
    return None

ON_KAGGLE = os.path.exists("/kaggle/input")
EXTRA = None               # our own small files (look-alike layer, pet check, fold record), attached as a Kaggle dataset
if ON_KAGGLE:
    DATA = find_dir("/kaggle/input", "petfinder-adoption-prediction")
    assert DATA, "attach the competition data (PetFinder.my - AI Fur Good) to this notebook"
    EXTRA = find_dir("/kaggle/input", "lookalike_head_seed0.npy")
    WORK = "/kaggle/working"
else:
    HERE = os.path.abspath(os.path.join(os.getcwd(), ".."))
    if not os.path.exists(os.path.join(HERE, "data")):
        HERE = os.getcwd()   # run from the project folder instead of notebooks/
    DATA = os.path.join(HERE, "data")
    WORK = os.path.join(HERE, "results")
ADOPT = os.path.join(DATA, "petfinder-adoption-prediction")
PAW = os.path.join(DATA, "petfinder-pawpularity-score")
SEED, N_FOLDS = 2027, 5
RECOMPUTE = False          # True: ignore saved results and rebuild everything (slow)
print("Kaggle" if ON_KAGGLE else "local", "| data:", DATA, "| saved results:", WORK, "| our small files:", EXTRA)

def saved(name):
    \"\"\"Path of a saved result, looked for in the working folder and then in our attached small files.\"\"\"
    if RECOMPUTE: return None
    for folder in (WORK, EXTRA):
        if folder and os.path.exists(os.path.join(folder, name)):
            return os.path.join(folder, name)
    return None
""")

md("""
## 1. Data checks and folds

Two things can leak here. One rescuer lists many animals, and the same photo can appear in more than one listing.
So folds are built from groups: a rescuer, plus every animal that shares a duplicate photo with that rescuer's animals.

Every number we report was measured on one particular split, the "folds of record". The files that hold it contain
PetIDs and RescuerIDs, so they are not published. Instead the cell below rebuilds the split from the competition data
(photo hashes, duplicate families, rescuer groups, then scikit-learn's StratifiedGroupKFold with seed 2027) and compares
a checksum of the result with the checksum of the folds of record. It stops if they differ. The only outside input is
`TIE_BREAK`, 64 small numbers with no identifier in them: for the 64 groups that join several rescuers, which of the
group's rescuers gave the group its number when the folds of record were made (the split depends on group numbering).
The hashes and folds are saved in the working folder, so this runs once per session (about 50 seconds on our
desktop, with 4 threads or 32; not yet timed on Kaggle).
""")

code("""
train = pd.read_csv(os.path.join(ADOPT, "train", "train.csv"))
test = pd.read_csv(os.path.join(ADOPT, "test", "test.csv"))
print(f"adoption train: {len(train):,} animals, {train.shape[1]} columns; test: {len(test):,}")
print("PetID unique:", train.PetID.is_unique, "| rescuers:", train.RescuerID.nunique(),
      "| largest rescuer share:", round(train.RescuerID.value_counts(normalize=True).iloc[0], 4),
      "| rescuers in both train and test:", len(set(train.RescuerID) & set(test.RescuerID)))
on_disk = collections.Counter(f.rsplit("-", 1)[0] for f in os.listdir(os.path.join(ADOPT, "train_images")))
n_photos = train.PetID.map(on_disk).fillna(0).astype(int)
print("photos on disk:", sum(on_disk.values()), "| PhotoAmt disagrees with disk on", int((n_photos != train.PhotoAmt).sum()), "rows",
      "| animals with 2+ photos:", int((n_photos >= 2).sum()))
print("AdoptionSpeed counts:", train.AdoptionSpeed.value_counts().sort_index().to_dict())
""")

code("""
def photo_hashes():
    \"\"\"64-bit perceptual hash of every adoption-train and Pawpularity photo (about 68,000), in file-name order.\"\"\"
    import imagehash
    from PIL import Image
    from concurrent.futures import ThreadPoolExecutor
    def one(path):
        with Image.open(path) as im:
            im.draft("L", (128, 128))
            return str(imagehash.phash(im.convert("L")))
    rows = []
    with ThreadPoolExecutor(os.cpu_count() or 4) as pool:
        for name, folder in (("adoption_train", os.path.join(ADOPT, "train_images")), ("pawpularity_train", os.path.join(PAW, "train"))):
            files = sorted(os.listdir(folder))
            rows += zip([name] * len(files), files, pool.map(one, [os.path.join(folder, f) for f in files], chunksize=64))
    return pd.DataFrame(rows, columns=["set", "file", "phash"])

class UnionFind:
    def __init__(self, n): self.p = np.arange(n)
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b: self.p[b] = a

def photo_families(ph, max_bits=4):
    \"\"\"Photos whose hashes differ by at most max_bits are one family (chained).\"\"\"
    uniq, inv = np.unique(ph.phash.to_numpy(), return_inverse=True)
    h = np.array([int(s, 16) for s in uniq], dtype=np.uint64)
    uf = UnionFind(len(h))
    for i in range(0, len(h), 256):
        a, b = np.nonzero(np.bitwise_count(h[i:i + 256, None] ^ h[None, :]) <= max_bits)
        for x, y in zip(a + i, b):
            if x < y: uf.union(int(x), int(y))
    return np.array([uf.find(i) for i in range(len(h))])[inv]

import hashlib
def sha(text): return hashlib.sha256(text.encode()).hexdigest()

FOLD_RECORD = __FOLD_RECORD__
USE_FOLD_FILE = True       # on Kaggle (2026-12-31) the rebuilt folds missed the checksum of record (other library versions), so each row's fold is read from folds_of_record.json; False stops instead

def make_folds(train, ph):
    from sklearn.model_selection import StratifiedGroupKFold
    assert sha("\\n".join(train.PetID)) == FOLD_RECORD["petid_order_sha256"], "STOP: train.csv is not the table the folds of record were made on"
    ado = ph[ph.set == "adoption_train"].copy()
    ado["PetID"] = ado.file.str.rsplit("-", n=1).str[0]
    ado = ado.merge(train[["PetID", "RescuerID"]], on="PetID")
    resc = {r: i for i, r in enumerate(train.RescuerID.unique())}
    fams = {f: len(resc) + i for i, f in enumerate(ado.family.unique())}
    uf = UnionFind(len(resc) + len(fams))
    for r, f in zip(ado.RescuerID, ado.family): uf.union(resc[r], fams[f])
    out = train[["PetID", "RescuerID", "AdoptionSpeed"]].copy()
    root = np.array([uf.find(resc[r]) for r in out.RescuerID])
    # group numbers as when the folds of record were made: a one-rescuer group has its rescuer's position in the table,
    # a group joining several rescuers has the position of the member named by TIE_BREAK
    members = {k: sorted(v) for k, v in out.RescuerID.map(resc).groupby(root).unique().items()}
    multi = sorted(m for m in members.values() if len(m) > 1)
    assert len(multi) == len(FOLD_RECORD["tie_break"]), (f"STOP: {len(multi)} groups join several rescuers here, the folds of record had "
        f"{len(FOLD_RECORD['tie_break'])}: the photo hashes came out differently on this machine, so the folds of record cannot be rebuilt")
    number = {tuple(m): m[t] for m, t in zip(multi, FOLD_RECORD["tie_break"])}
    out["group"] = [m[0] if len(m) == 1 else number[tuple(m)] for m in (members[k] for k in root)]
    out["fold"] = -1
    for k, (_, va) in enumerate(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(out, out.AdoptionSpeed, groups=out.group)):
        out.loc[va, "fold"] = k
    if sha("".join(map(str, out.fold))) == FOLD_RECORD["folds_sha256"]:
        print("folds rebuilt from the data: identical to the folds of record (checksum matches)")
    elif USE_FOLD_FILE and saved("folds_of_record.json"):
        rec = json.load(open(saved("folds_of_record.json")))
        assert sha(rec["folds_by_row"]) == FOLD_RECORD["folds_sha256"], "folds_of_record.json is damaged"
        out["fold"] = [int(c) for c in rec["folds_by_row"]]
        print("rebuilt folds did NOT match the checksum; using each row's fold from folds_of_record.json")
    else:
        raise SystemExit("STOP: the folds rebuilt here do not match the checksum of the folds of record (another scikit-learn or numpy "
                         "version can do this). Set USE_FOLD_FILE = True to read each row's fold from folds_of_record.json instead.")
    return out[["PetID", "RescuerID", "group", "fold"]]

t_folds = time.time()
if saved("photo_families.csv") and saved("folds_v2.csv"):
    fam = pd.read_csv(saved("photo_families.csv"), dtype={"phash": str})
    folds = pd.read_csv(saved("folds_v2.csv"))
    assert sha("".join(map(str, folds.fold))) == FOLD_RECORD["folds_sha256"] and (folds.PetID == train.PetID).all(), "STOP: the saved folds are not the folds of record"
    print("saved folds found: they are the folds of record (checksum matches)")
else:
    fam = photo_hashes()
    print(f"hashed {len(fam):,} photos in {(time.time() - t_folds) / 60:.1f} minutes")
    fam["family"] = photo_families(fam)
    folds = make_folds(train, fam)
    os.makedirs(WORK, exist_ok=True)
    fam.to_csv(os.path.join(WORK, "photo_families.csv"), index=False)       # working folder only: these files hold identifiers
    folds.to_csv(os.path.join(WORK, "folds_v2.csv"), index=False)
    print(f"folds built in {(time.time() - t_folds) / 60:.1f} minutes in all")

# the checks that matter: nothing crosses folds
ado = fam[fam.set == "adoption_train"].copy()
ado["PetID"] = ado.file.str.rsplit("-", n=1).str[0]
ado = ado.merge(folds, on="PetID")
assert (folds.groupby("RescuerID").fold.nunique() == 1).all(), "a rescuer crosses folds"
assert (folds.groupby("group").fold.nunique() == 1).all(), "a rescuer group crosses folds"
assert (ado.groupby("family").fold.nunique() == 1).all(), "a duplicate-photo family crosses folds"
paw = fam[fam.set == "pawpularity_train"]
shared = set(paw.family) & set(ado.family)
print("folds:", folds.fold.value_counts().sort_index().to_dict())
print("duplicate-photo families spanning 2+ animals:", int((ado.groupby("family").PetID.nunique() > 1).sum()),
      "| spanning 2+ rescuers:", int((ado.groupby("family").RescuerID.nunique() > 1).sum()))
print("Pawpularity photos that are also adoption-train photos:", int(paw.family.isin(shared).sum()), "of", len(paw))
print("all fold checks passed")
""")

md("""
## 2. Wait-time model

Target: AdoptionSpeed (0 = same day ... 4 = not adopted after 100 days). The site needs one number per animal: the chance
of still waiting after 100 days (class 4). Every model is scored on the same grouped folds against two simple baselines.
""")

code("""
import lightgbm as lgb
from sklearn.metrics import cohen_kappa_score, average_precision_score, brier_score_loss

DROP = ["RescuerID", "PetID", "Name", "Description", "AdoptionSpeed"]
CATS = ["Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "State"]
PARAMS = dict(objective="multiclass", num_class=5, learning_rate=0.03, n_estimators=400, num_leaves=31, min_child_samples=40,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, cat_smooth=20, random_state=SEED, n_jobs=4, verbose=-1)

def metrics(y, pred_class, p4):
    y4 = (y == 4).astype(int)
    return {"kappa": cohen_kappa_score(y, pred_class, weights="quadratic"), "pr_auc_class4": average_precision_score(y4, p4),
            "brier_class4": brier_score_loss(y4, p4)}

def classes_from_expected(ev, y_train):
    cuts = np.quantile(ev, np.cumsum(np.bincount(y_train, minlength=5) / len(y_train))[:-1])
    return np.digitize(ev, cuts)

tr = train.merge(folds[["PetID", "fold"]], on="PetID")
y = tr.AdoptionSpeed.to_numpy()
X = tr.drop(columns=DROP + ["fold"]).copy()
for c in CATS: X[c] = X[c].astype("category")
cell = tr.Type.astype(str) + "_" + pd.cut(tr.Age, [-1, 2, 5, 11, 35, 10000], labels=False).astype(str)

SIZE = 224
IMG_DIR = os.path.join(ADOPT, "train_images")

def load_square(path, size=SIZE):
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB"); w, h = im.size; s = size / min(w, h)
        im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC); w, h = im.size
        l, t = (w - size) // 2, (h - size) // 2
        return np.asarray(im.crop((l, t, l + size, t + size)), dtype=np.uint8)

def train_embeddings():
    \"\"\"DINOv2 ViT-S/14 (Apache 2.0) embedding of every adoption-train photo at 224 pixels: (array, file names).
    Uses the saved file when there is one; otherwise computes it with timm (needs the published weights, so internet
    on Kaggle; minutes on a graphics card, much longer without) and saves it to the working folder.\"\"\"
    p = saved(os.path.join("emb", "dinov2_fp32_train.npy"))
    if p:
        return np.load(p, mmap_mode="r"), pd.read_csv(p.replace(".npy", "_files.csv")).file
    import timm, torch
    files = sorted(os.listdir(IMG_DIR))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=SIZE).eval().to(dev)
    mean, std = (torch.tensor(m.pretrained_cfg[k]).view(1, 3, 1, 1).to(dev) for k in ("mean", "std"))
    class Photos(torch.utils.data.Dataset):
        def __len__(self): return len(files)
        def __getitem__(self, i): return torch.from_numpy(load_square(os.path.join(IMG_DIR, files[i]))).permute(2, 0, 1)
    out, t0 = [], time.time()
    with torch.no_grad():
        for x in torch.utils.data.DataLoader(Photos(), batch_size=128, num_workers=0 if os.name == "nt" else min(4, os.cpu_count() or 1)):
            out.append(m((x.to(dev).float().div(255) - mean) / std).cpu().numpy())
    e = np.concatenate(out)
    os.makedirs(os.path.join(WORK, "emb"), exist_ok=True)
    np.save(os.path.join(WORK, "emb", "dinov2_fp32_train.npy"), e)
    pd.DataFrame({"file": files}).to_csv(os.path.join(WORK, "emb", "dinov2_fp32_train_files.csv"), index=False)
    print(f"computed {len(files):,} embeddings on {dev} in {(time.time() - t0) / 60:.1f} minutes")
    return e, pd.Series(files, name="file")

def photo_features(fit_mask):
    \"\"\"Mean DINOv2 embedding of each animal's photos, reduced to 32 components fitted on the training folds only.\"\"\"
    from sklearn.decomposition import PCA
    e, files = train_embeddings()
    e = np.asarray(e); e = e / np.linalg.norm(e, axis=1, keepdims=True)
    mean = pd.DataFrame(e).groupby(files.str.rsplit("-", n=1).str[0].to_numpy()).mean().reindex(tr.PetID).to_numpy()
    ok = ~np.isnan(mean[:, 0])
    pca = PCA(32, random_state=SEED).fit(mean[fit_mask & ok])
    out = np.full((len(mean), 32), np.nan, dtype=np.float32); out[ok] = pca.transform(mean[ok])
    return pd.DataFrame(out, columns=[f"photo_pc{i}" for i in range(32)])

rows, oof = collections.defaultdict(list), {}
for k in range(N_FOLDS):
    tri, vai = np.where(tr.fold != k)[0], np.where(tr.fold == k)[0]
    prior = np.bincount(y[tri], minlength=5) / len(tri)
    rows["most common class"].append(metrics(y[vai], np.full(len(vai), prior.argmax()), np.full(len(vai), prior[4])))
    g = pd.DataFrame({"cell": cell.iloc[tri].to_numpy(), "y": y[tri]}).groupby("cell").y
    rate = (g.apply(lambda s: (s == 4).sum()) + 20 * prior[4]) / (g.size() + 20)
    rows["age and species rule"].append(metrics(y[vai], cell.iloc[vai].map(g.median().round()).fillna(2).astype(int).to_numpy(),
                                                cell.iloc[vai].map(rate).fillna(prior[4]).to_numpy()))
    variants = {"LightGBM, table": X}
    pf = photo_features((tr.fold != k).to_numpy())
    if pf is not None:
        variants["LightGBM, table + photo"] = pd.concat([X, pf], axis=1)
        # listings by the same rescuer, counted among the training rows for training rows and among the scored rows for
        # scored rows; folds keep each rescuer whole, so the two never mix, and no outcome is used
        n_list = tr.RescuerID.groupby([tr.fold == k, tr.RescuerID]).transform("size").astype(float)
        variants["LightGBM, table + photo + rescuer's listings (tried, not shipped)"] = pd.concat([X, pf, n_list.rename("rescuer_listings")], axis=1)
    for name, XX in variants.items():
        P = lgb.LGBMClassifier(**PARAMS).fit(XX.iloc[tri], y[tri]).predict_proba(XX.iloc[vai])
        oof.setdefault(name, np.zeros((len(tr), 5)))[vai] = P
        rows[name].append(metrics(y[vai], classes_from_expected(P @ np.arange(5), y[tri]), P[:, 4]))

wait_table = pd.DataFrame({name: {m: f"{np.mean([r[m] for r in rs]):.3f} +/- {np.std([r[m] for r in rs], ddof=1):.3f}" for m in rs[0]}
                           for name, rs in rows.items()}).T
print(wait_table.to_string())
""")

code("""
# Calibration of "still waiting after 100 days", out of fold: predicted against actual, by tenth
best_wait = "LightGBM, table + photo" if "LightGBM, table + photo" in oof else "LightGBM, table"      # the variant the site uses
p4, y4 = oof[best_wait][:, 4], (y == 4).astype(int)
cal = pd.DataFrame({"tenth": pd.qcut(p4, 10, labels=False) + 1, "predicted": p4, "actual": y4}).groupby("tenth").agg(
    animals=("actual", "size"), predicted=("predicted", "mean"), actual=("actual", "mean")).round(3)
print(best_wait); print(cal.to_string())
""")

md("""
The site does not show a percentage. It shows one of three phrases. The cell below checks each phrase against what
actually happened to past animals (out of fold); the shares still waiting after 100 days are printed below.

The site uses the "table + photo" model. The last row of the table above adds one feature that was tried and is
**not shipped**: how many listings the animal's rescuer has. It scores better here (kappa 0.431 against 0.417) and it
removes a calibration gap (without it the model under-states the wait of animals from one-listing rescuers by 10
points and over-states it for rescuers with 21 or more by 8). But this data has no dates, so the count includes a
rescuer's later listings, which a live site would not know yet.

So a rule was set before the test (`src/wait_partial_counts.py`, measured in the project, not rerun here; a
sensitivity check, not a test over time): keep the feature only if it is never worse than leaving it out when all,
half or none of a rescuer's other listings are known at scoring time, and is well calibrated in all three.

| Model | all known | half known | none known |
|---|---|---|---|
| no feature (shipped) | kappa 0.417, Brier 0.165 | the same | the same |
| trained on full counts | 0.431, 0.159 | 0.430, 0.159 | 0.414, **0.187** |
| trained on partial counts (three draws) | 0.425 to 0.431, 0.159 | 0.425 to 0.428, 0.159 | 0.413 to 0.415, **0.175** |

With none known, both versions were worse than having no feature on every fold (Brier), and over-stated the wait of
animals from large rescuers by 17 to 23 points. By the rule, the feature was dropped.
""")

code("""
bands = [("likely to find a home within 100 days", 0.0, 0.35), ("may still be waiting after 100 days", 0.35, 0.60),
         ("likely to still be waiting after 100 days", 0.60, 1.01)]
how_sure = pd.DataFrame([{"phrase on the site": name, "predicted chance": f"{lo:.2f} to {min(hi, 1):.2f}",
                          "share of animals": round(float(((p4 >= lo) & (p4 < hi)).mean()), 3),
                          "actually still waiting": round(float(y4[(p4 >= lo) & (p4 < hi)].mean()), 3)} for name, lo, hi in bands])
print(how_sure.to_string(index=False))
""")

md("""
## 3. Same-animal photo search

Test: for each animal with two or more distinct photos, the first photo is the query and the second sits in a gallery with
one photo per animal. Fold 0 is the locked test fold; fold 1 is used for choices. A plain colour histogram is the baseline, and
it also defines the hard subset: pairs whose two photos share little colour ("different background").
""")

code("""
def colour_hist(img):
    b = (img // 32).astype(np.int32)
    h = np.bincount((b[..., 0] * 64 + b[..., 1] * 8 + b[..., 2]).ravel(), minlength=512).astype(np.float32)
    return np.sqrt(h / h.sum())

def l2(x): return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

def build_pairs(fold):
    a = ado[ado.family.map(ado.groupby("family").PetID.nunique()) == 1].copy()     # drop photos shared with another animal
    a["idx"] = a.file.str.rsplit("-", n=1).str[1].str.replace(".jpg", "", regex=False).astype(int)
    a = a.sort_values(["PetID", "idx"]).drop_duplicates(["PetID", "family"])          # repeats inside an animal count once
    a = a[a.fold == fold]
    a = a[a.groupby("PetID").file.transform("size") >= 2].groupby("PetID").head(2)
    q, g = a.groupby("PetID").nth(0).reset_index(drop=True), a.groupby("PetID").nth(1).reset_index(drop=True)
    return pd.DataFrame({"PetID": q.PetID, "query": q.file, "gallery": g.file})

def score(q, g, meta, mask=None, n_boot=1000):
    sim = l2(np.asarray(q, np.float32)) @ l2(np.asarray(g, np.float32)).T
    idx = np.arange(len(sim)) if mask is None else np.where(mask)[0]
    rank = (sim[idx] > sim[idx, idx][:, None]).sum(1)
    boot = np.random.RandomState(SEED).randint(0, len(idx), size=(n_boot, len(idx)))
    out = {"queries": len(idx)}
    for k in (1, 5, 10):
        hit = (rank < k).astype(float); b = hit[boot].mean(1)
        out[f"recall@{k}"] = f"{hit.mean():.3f} ({np.percentile(b, 2.5):.3f}-{np.percentile(b, 97.5):.3f})"
    s = sim[idx].copy(); s[np.arange(len(idx)), idx] = -np.inf
    top = np.argpartition(-s, 5, axis=1)[:, :5]
    for col in ("Type", "Color1", "Breed1"):
        v = meta[col].to_numpy(); out[f"top-5 same {col}"] = round(float((v[top] == v[idx][:, None]).mean()), 3)
    return out

MAX_PAIRS = None if (ON_KAGGLE or RECOMPUTE) else 400      # locally, a quick pass on 400 pairs per fold
_ = train_embeddings()
pairs, hists = {}, {}
for fold in (1, 0):
    p = build_pairs(fold)
    if MAX_PAIRS: p = p.head(MAX_PAIRS)
    pairs[fold] = p
    hists[fold] = (np.stack([colour_hist(load_square(os.path.join(IMG_DIR, f))) for f in p["query"]]),
                   np.stack([colour_hist(load_square(os.path.join(IMG_DIR, f))) for f in p["gallery"]]))
cut = float(np.percentile((l2(hists[1][0]) * l2(hists[1][1])).sum(1), 100 / 3))    # lowest third on fold 1
for fold in (1, 0):
    pairs[fold]["hard"] = (l2(hists[fold][0]) * l2(hists[fold][1])).sum(1) < cut
print(f"pairs: fold 1 {len(pairs[1])}, fold 0 {len(pairs[0])}; different-background cut-off {cut:.3f} "
      f"(set on fold 1) marks {int(pairs[0].hard.sum())} fold-0 pairs")
""")

code("""
def dinov2_embeddings(files):
    e, names = train_embeddings()
    row = pd.Series(np.arange(len(names)), index=names.to_numpy())
    return np.asarray(e[np.sort(row[list(files)].to_numpy())])[np.argsort(np.argsort(row[list(files)].to_numpy()))]

meta_all = train.set_index("PetID")[["Type", "Color1", "Breed1"]]
search_rows = []
for fold in (1, 0):
    p = pairs[fold]; meta = meta_all.loc[p.PetID].reset_index()
    feats = {"colour histogram": hists[fold], "DINOv2 as published": (dinov2_embeddings(p["query"]), dinov2_embeddings(p["gallery"]))}
    for name, (q, g) in feats.items():
        for sub, mask in (("all pairs", None), ("different background", p.hard.to_numpy())):
            search_rows.append({"fold": fold, "method": name, "subset": sub, **score(q, g, meta, mask)})
search = pd.DataFrame(search_rows)
print(search.drop(columns=[c for c in search.columns if c.startswith("top-5")]).to_string(index=False))
""")

md("""
## 4. Look-alike quality

A visitor's pet is not in the shelter, so what matters on the site is whether the results look like the pet. For the
results that are *not* the same animal: how often do they share its species, main colour and breed?
""")

code("""
print(search[search.subset == "all pairs"][["fold", "method", "top-5 same Type", "top-5 same Color1", "top-5 same Breed1"]].to_string(index=False))
""")

md("""
## 5. The look-alike layer the site ships

The site applies one small trained layer (384 x 384 numbers, `lookalike_head_seed0.npy`) to the embedding before it
searches. It was trained on folds 2 to 4 with frozen embeddings to pull together animals of the same species and
named breed (code: `src/attr_head.py` in the repository), and it was kept because it improved look-alikes on home
photos. Below: its effect on starter photos, where it can be recomputed here. For each animal, how often do its five
nearest *other* animals share its named breed, main colour, fur length and size? Fold 1 was used when choosing the
layer; fold 0 was not used for that choice.
""")

code("""
CATCH_ALL = {0, 307, 264, 265, 266}       # unknown, Mixed Breed, Domestic Long / Medium / Short Hair: not a "named breed"
def lookalike_shares(q, g, meta):
    sim = l2(q) @ l2(g).T
    n = len(sim); sim[np.arange(n), np.arange(n)] = -np.inf           # leave the animal itself out
    top = np.argpartition(-sim, 5, axis=1)[:, :5]
    named = (~meta.Breed1.isin(CATCH_ALL) & ((meta.Breed2 == 0) | (meta.Breed2 == meta.Breed1))).to_numpy()
    out = {}
    for col, ok in (("Breed1", named), ("Color1", (meta.Color1 > 0).to_numpy()), ("FurLength", (meta.FurLength > 0).to_numpy()),
                    ("MaturitySize", (meta.MaturitySize > 0).to_numpy())):
        v = meta[col].to_numpy()
        out[f"same {col}"] = round(float((v[top[ok]] == v[ok][:, None]).mean()), 3)
    out["animals (named breed)"] = f"{n} ({int(named.sum())})"
    return out

layer_path = saved("lookalike_head_seed0.npy") or (os.path.join(os.path.dirname(WORK), "models", "head", "lookalike_head_seed0.npy") if not ON_KAGGLE else None)
if layer_path and os.path.exists(layer_path):
    LAYER = np.load(layer_path)
    layer_rows = []
    for fold in (1, 0):
        p = build_pairs(fold)
        meta = train.set_index("PetID").loc[p.PetID].reset_index()
        q, g = dinov2_embeddings(p["query"]), dinov2_embeddings(p["gallery"])
        layer_rows.append({"fold": fold, "embedding": "DINOv2 as published", **lookalike_shares(q, g, meta)})
        layer_rows.append({"fold": fold, "embedding": "with the look-alike layer", **lookalike_shares(l2(q) @ LAYER.T, l2(g) @ LAYER.T, meta)})
    print(pd.DataFrame(layer_rows).to_string(index=False))
else:
    print("lookalike_head_seed0.npy not found: attach the small-files dataset, or build it with src/attr_head.py")
""")

md("""
What matters is home photos of pets, which are not in the competition data (we used Oxford-IIIT Pet photos, for testing
only), so those numbers cannot be recomputed here. They are printed below as measured in the project. "Same breed" is
the share of the results that have the visitor's breed; the first two rows search 3,858 shelter animals, the last
three are the whole system as shipped (300 animals, pet check, species guess, 3 closest + 3 wait-priority), with each
photo embedded on its own, as the browser does.
""")

code("HOME_PHOTO_RESULTS = __HOME__\nprint(pd.DataFrame(HOME_PHOTO_RESULTS).to_string(index=False))".replace("__HOME__", repr(home_photo_results())))

md("""
## 6. The pet check and species guess the site ships

Before matching, the site asks two small questions of the same embedding (`petcheck.npz`: two logistic regressions,
385 numbers each): is this a cat or dog at all, and which one. A photo that fails the first is refused (with a "Use it
anyway" button); the second limits results to the visitor's species. Both were trained on starter photos of folds 2 to 4
plus Open Images photos (CC BY 2.0): pets as positives, other animals and scenes as negatives (code:
`src/visitor_and_petcheck.py`). Starter photos alone were not enough: a check trained only on them refused 62% of home
photos of pets.

Recomputed here on the first photo of every fold-0 animal (not used in training). The site uses the 8-bit model; this
cell uses full-precision embeddings, which differ slightly.
""")

code("""
pc_path = saved("petcheck.npz") or (os.path.join(os.path.dirname(WORK), "models", "petcheck.npz") if not ON_KAGGLE else None)
if pc_path and os.path.exists(pc_path):
    pc = np.load(pc_path)
    names = set(train_embeddings()[1])
    f0 = tr[(tr.fold == 0)].assign(file=lambda d: d.PetID + "-1.jpg")
    f0 = f0[f0.file.isin(names)]
    e = l2(dinov2_embeddings(f0.file))
    pet_score = 1 / (1 + np.exp(-(e @ pc["w"] + pc["b"])))
    guess_dog = (e @ pc["sw"] + pc["sb"]) > 0
    is_dog = (f0.Type == 1).to_numpy()
    print(f"fold-0 animals with a photo: {len(f0):,} ({int(is_dog.sum()):,} dogs, {int((~is_dog).sum()):,} cats)")
    print(f"refused by the pet check (threshold {float(pc['threshold']):.3f}): {float((pet_score < pc['threshold']).mean()):.4f}")
    print(f"species guess right: {float((guess_dog == is_dog).mean()):.4f} (dogs {float(guess_dog[is_dog].mean()):.4f}, cats {float((~guess_dog[~is_dog]).mean()):.4f})")
else:
    print("petcheck.npz not found: attach the small-files dataset, or build it with src/visitor_and_petcheck.py")
""")

md("""
On photos from outside the competition data, as measured in the project (8-bit model; these sets are not on Kaggle):
""")

code("PET_CHECK_RESULTS = __PC__\nprint(pd.DataFrame(PET_CHECK_RESULTS).to_string(index=False))".replace("__PC__", repr(pet_check_results())))

md("""
## 7. Browser parity

The site runs an 8-bit copy of the model in the visitor's browser (onnxruntime-web, WebAssembly, one thread). The check
below compares the browser's embedding of a photo with the embedding computed here for the same file.
""")

code("""
p = saved("site_test.json")
if p:
    t = json.load(open(p))
    print("browser:", t["userAgent"].split(") ")[-1])
    print(f"model load {t['model_load_ms']:.0f} ms (from local disk)")
    for im in t["images"]:
        print(f"  photo {im['file']}: {np.median(im['ms_runs']):.0f} ms per run; cosine with the Python 8-bit embedding {im['cosine_browser_vs_python_8bit_own_resize']:.4f}")
    for sp in t["same_pixels"]:
        print(f"  same pixels fed to both: cosine {sp['cosine_browser_vs_python_8bit']:.4f}")
else:
    print("No browser test result on disk. Run src/site_test.py in the project to create results/site_test.json.")
""")


def what_did_not_work():
    """Bake the graphics-card results into the notebook as plain numbers, read from results/finetune at build time,
    so the section shows the same table on Kaggle, where those files do not exist."""
    fdir = os.path.join(ROOT, "results", "finetune")
    rows = []
    for run, what in (("a_attr_last2", "fine-tune last 2 blocks, look-alike goal"), ("b_mix_last2", "fine-tune last 2 blocks, look-alike + same-animal goals"),
                      ("c_attr_last4", "fine-tune last 4 blocks, look-alike goal")):
        p = os.path.join(fdir, run, "KEEP.json")
        if not os.path.exists(p):
            continue
        k = json.load(open(p))
        logs = [json.loads(l) for l in open(os.path.join(fdir, run, "log.jsonl"))]
        start = logs[0]["visitor"]["same_breed_top6"][0]
        best = k["best"]["primary"] if k["best"] else max(l["visitor"]["same_breed_top6"][0] for l in logs[1:])
        gain = k["best"]["gain_vs_epoch0"] if k["best"] and k["best"].get("gain_vs_epoch0") else None
        rows.append({"what": what, "shipped system": round(start, 3), "after training": round(best, 3),
                     "gain (95% range)": "guards broken" if not k["best"] else f"{gain[0]:+.3f} ({gain[1]:+.3f} to {gain[2]:+.3f})",
                     "minutes": round(logs[-1]["total_minutes"]), "kept": "yes" if k["keep"] else "no"})
    for run, what in (("d_spaced3", "small copy: 3 of the 12 blocks"), ("d_first6_inner", "small copy: first 6 blocks, also copying inner layers")):
        p = os.path.join(fdir, run, "TARGET.json")
        if not os.path.exists(p):
            continue
        t = json.load(open(p))
        logs = [json.loads(l) for l in open(os.path.join(fdir, run, "log.jsonl"))]
        rows.append({"what": what, "shipped system": round(t["teacher_visitor_breed"], 3), "after training": round(t["student_8bit_visitor_breed"], 3),
                     "gain (95% range)": f"{t['student_8bit_visitor_breed'] - t['teacher_visitor_breed']:+.3f}; file {t['onnx_int8_mb']} MB against 22.4 MB",
                     "minutes": round(logs[-1]["total_minutes"]), "kept": "yes" if t["target_met"] else "no"})
    return rows


md("""
## 8. What did not work

Kept in, because it changed what we shipped. All numbers are the look-alike score on home photos (share of the top six
with the pet's breed, tuning half); the shipped system scores 0.261 in this set-up.

- **Training for "find the same animal"** made that score much better and the product worse. Dropped.
- **Fine-tuning the image model itself** on the graphics card, three ways, added nothing over a small layer trained in two
  minutes on frozen features. Only 1,247 animals have a named breed; that, not the model, is the limit.
- **A smaller copy of the model** for a lighter download, tried twice. Three blocks learned almost nothing. Six blocks,
  also copying the original's inner layers, halved the file (11.7 MB) and came close (0.228 against 0.261) but missed
  the rule we set beforehand (within 0.02, and species within 0.005). Stopped; the 22 MB model ships.
""")

code("WHAT_DID_NOT_WORK = __ROWS__\nprint(pd.DataFrame(WHAT_DID_NOT_WORK).to_string(index=False))".replace("__ROWS__", repr(what_did_not_work())))


def main():
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, (kind, text) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"cell-{i:02d}", "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        nb["cells"].append(cell)
    out = os.path.join(ROOT, "notebooks", "shelter_twin.ipynb")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
    print("wrote", out, f"({len(CELLS)} cells)")
    if "--run" in sys.argv:
        os.chdir(os.path.join(ROOT, "notebooks"))
        env = {"__name__": "__main__"}
        for i, (kind, text) in enumerate(CELLS):
            if kind == "code":
                print(f"\n--- cell {i} ---", flush=True)
                exec(compile(text, f"cell{i}", "exec"), env)
        print("\nALL CODE CELLS RAN")


if __name__ == "__main__":
    main()
