"""The final test of docs/FINAL-TEST-PROTOCOL.md: the shipped system, end to end, scored ONCE on the Oxford reserve.

    python -I src/final_test.py --dry-run     rehearsal on the 999 DEVELOPMENT photos; never opens a reserve photo;
                                              writes results/final/DRYRUN.json; can be repeated
    python -I src/final_test.py --freeze      writes results/final/FROZEN.json (checksums of everything that must not
                                              change, and the git commit); can be repeated until the real run
    python -I src/final_test.py               THE REAL RUN. Needs FROZEN.json and unchanged files. Opens the reserve,
                                              writes results/final/RESULT.json, and can never be run again.

Processor only. Nothing is sent anywhere. The reserve is touched in exactly one place: reserve_queries(), which only
the real run calls.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import embed_all as E  # noqa: E402
import lookalike as L  # noqa: E402
from leftovers import colour_fur  # noqa: E402
from profile_data import phash_one  # noqa: E402

ROOT, RES = L.ROOT, L.RES
FINAL = os.path.join(RES, "final")
SITE = os.path.join(ROOT, "site")
FROZEN_FILES = ["site/model/dinov2_vits14_int8.onnx", "site/gallery/embeddings.bin", "site/gallery/projection.bin", "site/gallery/petcheck.bin",
                "site/gallery/species.bin", "site/gallery/gallery.json", "site/app.js", "src/lookalike.py", "src/leftovers.py", "src/embed_all.py",
                "src/final_test.py", "results/site_gallery_ids.csv"]
CLOSE_K, CLOSEST, PRIORITY, BOOT, SEED = 12, 3, 3, 2000, 2027
PET_CHECK_LIMIT = 0.08          # claim C


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def frozen_now():
    out = {f: sha256(os.path.join(ROOT, f)) for f in FROZEN_FILES}
    try:
        out["git_commit"] = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        out["git_commit"] = ""
    return out


# ---------- the photos ----------

def breed_ids(images, species):
    """Oxford file name -> (PetFinder Type, Breed1 id or -1), the same mapping as lookalike.oxford_split()."""
    breed = pd.Series(images).str.rsplit("_", n=1).str[0].str.replace("_", " ").str.lower()
    labels = pd.read_csv(os.path.join(L.ADOPT, "BreedLabels.csv"))
    ids = {(int(t), n.lower()): int(b) for b, t, n in zip(labels.BreedID, labels.Type, labels.BreedName)}
    typ = pd.Series(species).map({2: 1, 1: 2}).to_numpy()       # Oxford: 1 cat, 2 dog; PetFinder: 1 dog, 2 cat
    return breed.to_numpy(), typ, np.array([ids.get((int(t), L.RENAME.get(b, b)), -1) for t, b in zip(typ, breed)])


def development_queries():
    ox = L.oxford_split()
    return pd.DataFrame({"image": ox.image, "breed": ox.breed, "Type": ox.Type, "Breed1": ox.Breed1})


def reserve_queries():
    """THE ONLY PLACE THE RESERVE IS NAMED. Called by the real run only."""
    res = L.oxford_reserve()
    used = set(L.oxford_split().image) | set(pd.read_csv(os.path.join(RES, "outside", "oxford_rating_150.csv")).image)
    assert not (set(res.image) & used), "a reserve photo is on a development list"
    assert len(res) == 6200, f"the reserve should hold 6,200 photos, found {len(res)}"
    breed, typ, b1 = breed_ids(res.image, res.species)
    q = pd.DataFrame({"image": res.image.to_numpy(), "breed": breed, "Type": typ, "Breed1": b1})
    q[["image"]].to_csv(os.path.join(FINAL, "reserve_list.csv"), index=False)
    return q


def hashes(paths):
    with mp.Pool(min(16, os.cpu_count() or 4)) as pool:
        return np.array([int(h, 16) if not h.startswith("ERR") else 0 for _, h in pool.map(phash_one, paths, chunksize=64)], dtype=np.uint64)


def near(a, b):
    """For each hash in a: is any hash in b within 4 bits?"""
    hit = np.zeros(len(a), dtype=bool)
    for i in range(0, len(a), 256):
        hit[i:i + 256] = (np.bitwise_count(a[i:i + 256, None] ^ b[None, :]) <= 4).any(1)
    return hit


def duplicate_check(qpaths, against_development):
    """Query photos that copy a starter photo, an Open Images photo we used or (real run only) a development photo."""
    hq = hashes(qpaths)
    st = pd.read_csv(os.path.join(RES, "phash.csv"), dtype=str)
    st = st[~st.phash.str.startswith("ERR")]
    sets = {"starter photos": np.array([int(x, 16) for x in st.phash], dtype=np.uint64)}
    oi = pd.read_csv(os.path.join(RES, "outside", "open_images_used.csv"))
    sets["Open Images photos used"] = hashes([os.path.join(ROOT, "data", "outside", "open_images", "images", f"{i}.jpg") for i in oi.ImageID])
    if against_development:
        dev = list(L.oxford_split().image) + list(pd.read_csv(os.path.join(RES, "outside", "oxford_rating_150.csv")).image)
        sets["development and rating photos"] = hashes([os.path.join(L.OX, "images", f"{n}.jpg") for n in dev])
    drop, counts = np.zeros(len(qpaths), dtype=bool), {}
    for name, h in sets.items():
        hit = near(hq, h)
        counts[name] = int(hit.sum())
        drop |= hit
    return drop, counts


# ---------- the system ----------

def shown_six(sim, p_wait, priority=True):
    """Indices of the six animals shown per photo: 12 closest; 3 closest; 3 of the other 9 with the highest predicted wait
    (ties by closeness). With priority=False: the six closest."""
    close = np.argsort(-sim, axis=1, kind="stable")[:, :CLOSE_K]
    if not priority:
        return close[:, :CLOSEST + PRIORITY]
    return np.array([np.r_[c[:CLOSEST], c[CLOSEST:][np.argsort(-p_wait[c[CLOSEST:]], kind="stable")[:PRIORITY]]] for c in close])


def boot_diff(a, b, groups, rng):
    """Mean of a - b with 95% intervals from resampling photos and from resampling whole groups (breeds)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    by_photo = d[rng.integers(0, n, size=(BOOT, n))].mean(1)
    ug = np.unique(groups)
    sums = np.array([d[groups == g].sum() for g in ug]); cnts = np.array([(groups == g).sum() for g in ug])
    pick = rng.integers(0, len(ug), size=(BOOT, len(ug)))
    by_breed = sums[pick].sum(1) / cnts[pick].sum(1)
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
    return {"difference": float(d.mean()), "interval_resampling_photos": ci(by_photo), "interval_resampling_breeds": ci(by_breed)}


def evaluate(q, label):
    t0 = time.time()
    gal = json.load(open(os.path.join(SITE, "gallery", "gallery.json")))
    n_g, dim = gal["count"], gal["dim"]
    p_wait = np.array([a["p_wait100"] for a in gal["animals"]])
    g_dog = np.array([a["species"] == "dog" for a in gal["animals"]])
    g_proj = np.fromfile(os.path.join(SITE, "gallery", "embeddings.bin"), dtype="<f4").reshape(n_g, dim)
    W = np.fromfile(os.path.join(SITE, "gallery", "projection.bin"), dtype="<f4").reshape(gal["projection"]["rows"], gal["projection"]["cols"])
    pcb = np.fromfile(os.path.join(SITE, "gallery", "petcheck.bin"), dtype="<f4"); spb = np.fromfile(os.path.join(SITE, "gallery", "species.bin"), dtype="<f4")
    pw, pb, sw, sb, threshold = pcb[:-1], pcb[-1], spb[:-1], spb[-1], gal["pet_check"]["threshold"]
    te = pd.read_csv(os.path.join(L.ADOPT, "test", "test.csv")).set_index("PetID")
    ids = pd.read_csv(os.path.join(RES, "site_gallery_ids.csv")).sort_values("id").PetID
    gb = te.Breed1.loc[ids].to_numpy()
    assert ((te.Type.loc[ids].to_numpy() == 1) == g_dog).all(), "gallery id file and gallery.json disagree"
    gpaths = [os.path.join(L.ADOPT, "test_images", f"{p}-1.jpg") for p in ids]
    qpaths = [os.path.join(L.OX, "images", f"{n}.jpg") for n in q.image]

    sess = E.make_session(os.path.join(SITE, "model", "dinov2_vits14_int8.onnx"), threads=min(16, os.cpu_count() or 4))
    # One photo at a time, as the browser does: the 8-bit model sets its number ranges per call, so a photo embedded in a
    # batch comes out slightly different from the same photo embedded alone.
    embed = lambda paths: L.l2(np.stack([E.embed_imgs(sess, E.load(p)[None])[0] for p in paths]))  # noqa: E731
    g_raw = embed(gpaths)                                   # the gallery as published (no layer), from the original photos
    check = float(np.abs(L.l2(g_raw @ W.T) - g_proj).max())
    assert check < 1e-4, f"the gallery rebuilt here does not match site/gallery/embeddings.bin (max difference {check})"
    e = embed(qpaths)
    print(f"{label}: embedded {len(qpaths)} photos and the gallery, {(time.time() - t0) / 60:.1f} min", flush=True)
    with mp.Pool(min(8, os.cpu_count() or 4)) as pool:
        cf_q = np.stack(pool.map(colour_fur, qpaths, chunksize=32))[:, :912]
        cf_g = np.stack(pool.map(colour_fur, gpaths, chunksize=32))[:, :912]

    accepted = 1 / (1 + np.exp(-(e @ pw + pb))) >= threshold
    q_dog = (e @ sw + sb) > 0
    qt, qb, breed = q.Type.to_numpy(), q.Breed1.to_numpy(), q.breed.to_numpy()
    mask = lambda s: np.where(g_dog[None, :] == q_dog[:, None], s, -np.inf)  # noqa: E731
    has = (qb > 0) & np.isin(qb, gb)
    six = {"2 colour-and-fur rule, same ranking rule": shown_six(mask(cf_q @ cf_g.T), p_wait),
           "3 DINOv2 as published, same ranking rule": shown_six(mask(e @ g_raw.T), p_wait),
           "4 look-alike layer, six closest": shown_six(mask(L.l2(e @ W.T) @ g_proj.T), p_wait, priority=False),
           "5 Shelter Twin as shipped": shown_six(mask(L.l2(e @ W.T) @ g_proj.T), p_wait)}

    # per-photo outcomes on the photos whose breed is named in the gallery
    hit = {k: (gb[v] == qb[:, None]) for k, v in six.items()}                 # photos x 6
    # system 1, exact expectation of drawing six animals of the guessed species at random without replacement
    pool_n = np.where(q_dog, g_dog.sum(), (~g_dog).sum())
    k_same = np.array([((gb == b) & (g_dog == d)).sum() for b, d in zip(qb, q_dog)])
    rand_any = np.array([1 - (math.comb(int(n - k), 6) / math.comb(int(n), 6) if n - k >= 6 else 0.0) for n, k in zip(pool_n, k_same)])
    rand_share = k_same / pool_n

    def measures(any_, share, first=None, closest=None, prio=None, sel=has, fail_refused=True):
        ok = accepted if fail_refused else np.ones(len(q), bool)
        m = {"photos": int(sel.sum()), "at_least_one_same_breed": float((any_ * ok)[sel].mean()), "same_breed_share_of_six": float((share * ok)[sel].mean())}
        if first is not None:
            m.update(first_card_same_breed=float((first * ok)[sel].mean()), same_breed_of_3_closest=float((closest * ok)[sel].mean()),
                     same_breed_of_3_priority=float((prio * ok)[sel].mean()))
        return m

    def system(name, fail_refused, sel=has):
        if name.startswith("1"):
            return measures(rand_any, rand_share, sel=sel, fail_refused=fail_refused)
        h = hit[name]
        return measures(h.any(1), h.mean(1), h[:, 0], h[:, :CLOSEST].mean(1), h[:, CLOSEST:].mean(1), sel=sel, fail_refused=fail_refused)

    names = ["1 random animals of the guessed species"] + list(six)
    out = {"label": label, "date": datetime.datetime.now().isoformat(timespec="seconds"), "gallery_check_max_difference": check,
           "counts": {"photos": int(len(q)), "refused_by_pet_check": int((~accepted).sum()), "refused_share": float((~accepted).mean()),
                      "species_guessed_wrong": int((q_dog != (qt == 1)).sum()), "breed_named_in_gallery": int(has.sum()),
                      "breed_not_in_gallery": int((~has).sum()), "breeds_scored": int(len(set(qb[has])))},
           "primary_measure": "share of photos (breed named in the gallery) with at least one same-breed animal among the six; refused photos count as failures",
           "systems_refused_count_as_failures": {n: system(n, True) for n in names},
           "systems_refused_treated_as_use_it_anyway": {n: system(n, False) for n in names}}
    out["by_species"] = {sp: {n: system(n, True, has & (qt == t))["at_least_one_same_breed"] for n in names} | {"photos": int((has & (qt == t)).sum())}
                         for sp, t in (("dog", 1), ("cat", 2))}
    out["by_breed"] = {b: {"photos": int((has & (breed == b)).sum())} | {n: system(n, True, has & (breed == b))["at_least_one_same_breed"] for n in names}
                       for b in sorted(set(breed[has]))}
    rng = np.random.default_rng(SEED)
    prim = {n: ((hit[n].any(1) if n in hit else rand_any) * accepted)[has] for n in names}
    out["paired_differences_primary_measure"] = {f"{a} minus {b}": boot_diff(prim[a], prim[b], breed[has], rng)
                                                 for a, b in ((names[4], names[0]), (names[4], names[2]), (names[4], names[3]), (names[3], names[2]), (names[2], names[1]))}
    s5 = six[names[4]][accepted]
    third = np.argsort(-p_wait, kind="stable")[:n_g // 3]
    out["exposure_shipped_rule"] = {"animals_shown_at_least_once": int(len(np.unique(s5))), "of": int(n_g),
                                    "share_of_slots_to_highest_wait_third": float(np.isin(s5, third).mean())}
    dA = out["paired_differences_primary_measure"][f"{names[4]} minus {names[0]}"]; dB = out["paired_differences_primary_measure"][f"{names[4]} minus {names[2]}"]
    out["claims"] = {"A better than chance (breed interval of 5 minus 1 above zero)": bool(dA["interval_resampling_breeds"][0] > 0),
                     "B our layer adds something (photo interval of 5 minus 3 above zero; rule of 2026-12-31)": bool(dB["interval_resampling_photos"][0] > 0),
                     "B holds across breeds (breed interval of 5 minus 3 above zero; to be reported beside B, 12 breeds only)": bool(dB["interval_resampling_breeds"][0] > 0),
                     f"C pet check refuses fewer than {int(PET_CHECK_LIMIT * 100)} in 100": bool((~accepted).mean() < PET_CHECK_LIMIT)}
    out["minutes"] = (time.time() - t0) / 60
    return out


def report(out):
    c = out["counts"]
    print(f"\n{out['label']}: {c['photos']} photos; refused {c['refused_by_pet_check']} ({c['refused_share']:.1%}); species guessed wrong {c['species_guessed_wrong']}; "
          f"breed named in the gallery {c['breed_named_in_gallery']} ({c['breeds_scored']} breeds), not {c['breed_not_in_gallery']}")
    for key in ("systems_refused_count_as_failures", "systems_refused_treated_as_use_it_anyway"):
        print(key)
        for n, m in out[key].items():
            print(f"  {n:42s} at least one {m['at_least_one_same_breed']:.3f} | of six {m['same_breed_share_of_six']:.3f}"
                  + (f" | first card {m['first_card_same_breed']:.3f} | 3 closest {m['same_breed_of_3_closest']:.3f} | 3 priority {m['same_breed_of_3_priority']:.3f}" if "first_card_same_breed" in m else ""))
    for k, v in out["paired_differences_primary_measure"].items():
        print(f"  {k}: {v['difference']:+.3f}; photos {v['interval_resampling_photos'][0]:+.3f} to {v['interval_resampling_photos'][1]:+.3f}; "
              f"breeds {v['interval_resampling_breeds'][0]:+.3f} to {v['interval_resampling_breeds'][1]:+.3f}")
    print("  by species:", json.dumps(out["by_species"]))
    print("  exposure:", out["exposure_shipped_rule"])
    print("  claims:", out["claims"])


def main():
    os.makedirs(FINAL, exist_ok=True)
    result, frozen, started = (os.path.join(FINAL, f) for f in ("RESULT.json", "FROZEN.json", "STARTED.txt"))
    if "--freeze" in sys.argv:
        if os.path.exists(result) or os.path.exists(started):
            sys.exit("The final test has been run. Nothing can be frozen again.")
        json.dump({"frozen_at": datetime.datetime.now().isoformat(timespec="seconds"), "files": frozen_now()}, open(frozen, "w"), indent=1)
        print("wrote", frozen)
        return
    if "--dry-run" in sys.argv:
        q = development_queries()
        drop, counts = duplicate_check([os.path.join(L.OX, "images", f"{n}.jpg") for n in q.image], against_development=False)
        out = evaluate(q[~drop].reset_index(drop=True), "DRY RUN on the 999 development photos (not a test: these photos guided design choices)")
        out["duplicate_check"] = {"left_out": int(drop.sum()), "matches": counts}
        json.dump(out, open(os.path.join(FINAL, "DRYRUN.json"), "w"), indent=1)
        report(out)
        return
    # ---- the real run ----
    if os.path.exists(result):
        sys.exit("The final test has been run (results/final/RESULT.json exists). It runs once.")
    if os.path.exists(started):
        sys.exit("A real run was started before and did not finish (results/final/STARTED.txt). The reserve may already have been opened. "
                 "Do not delete that file quietly: write what happened into docs/FINAL-TEST-PROTOCOL.md first.")
    if not os.path.exists(frozen):
        sys.exit("Freeze first: python -I src/final_test.py --freeze")
    was, now = json.load(open(frozen))["files"], frozen_now()
    changed = [f for f in FROZEN_FILES if was.get(f) != now[f]]
    if changed:
        sys.exit("These files changed after the freeze: " + ", ".join(changed) + ". Freeze again (the test has not been run).")
    open(started, "w").write(datetime.datetime.now().isoformat(timespec="seconds") + "\n")
    q = reserve_queries()
    drop, counts = duplicate_check([os.path.join(L.OX, "images", f"{n}.jpg") for n in q.image], against_development=True)
    out = evaluate(q[~drop].reset_index(drop=True), "FINAL TEST on the Oxford reserve")
    out["duplicate_check"] = {"left_out": int(drop.sum()), "matches": counts}
    out["frozen"] = was
    out["reserve_list_sha256"] = sha256(os.path.join(FINAL, "reserve_list.csv"))
    json.dump(out, open(result, "w"), indent=1)
    report(out)
    print("\nThe final test has been run. It cannot be run again.")


if __name__ == "__main__":
    main()
