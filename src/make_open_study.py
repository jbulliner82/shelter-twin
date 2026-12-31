"""Build the shareable blind-rating study from openly licensed photos only (Open Images TEST split, CC BY 2.0).

No contest photo and no Oxford photo is used. The Open Images test split was never used before in this project
(the pet check and the student used the validation and training parts).
150 query pets (75 cats, 75 dogs) and a candidate pool of the remaining accepted photos. For each query: the shipped
system's closest pool photo of the same species (never by the same Flickr author, so a second shot of the same animal
cannot be the match) against a random pool photo of the same species. The public folder gets the pairs in a random
order with no label; the key stays in results/rating_key_open.csv.
Usage: python -I src/make_open_study.py            (downloads on first run; the page files are written separately)
"""
import concurrent.futures as cf
import html
import json
import os
import shutil
import sys
import urllib.request

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import embed_all as E  # noqa: E402
import lookalike as L  # noqa: E402

ROOT, RES = L.ROOT, L.RES
D = os.path.join(ROOT, "data", "outside", "open_images")
T = os.path.join(D, "test")
IMG = os.path.join(T, "images")
OUT = os.path.join(ROOT, "share-study")
SEED = 2027
PER_SPECIES = 800          # candidates downloaded per species
N_QUERY = 75               # query pets per species
STUDY = "shelter-twin-open-1"
BY2 = "creativecommons.org/licenses/by/2.0"


def fetch(i):
    dst = os.path.join(IMG, f"{i}.jpg")
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return i, True
    try:
        with urllib.request.urlopen(f"https://open-images-dataset.s3.amazonaws.com/test/{i}.jpg", timeout=60) as r:
            data = r.read()
        with open(dst, "wb") as f:
            f.write(data)
        return i, True
    except Exception as e:
        return i, f"{type(e).__name__}: {e}"


def choose():
    meta = pd.read_csv(os.path.join(T, "test-images-with-rotation.csv"))
    lab = pd.read_csv(os.path.join(T, "test-annotations-human-imagelabels.csv"))
    cls = pd.read_csv(os.path.join(D, "class-descriptions.csv"), header=None, names=["mid", "name"])
    mid = dict(zip(cls.name, cls.mid))
    pos = lab[lab.Confidence == 1]
    people = [m for n, m in mid.items() if n in ("Person", "Man", "Woman", "Boy", "Girl", "Child", "Baby", "Toddler", "People",
                                                  "Selfie", "Face", "Clothing") or n.startswith("Human ")]
    with_people = set(pos[pos.LabelName.isin(people)].ImageID)
    cat_ids, dog_ids = set(pos[pos.LabelName == mid["Cat"]].ImageID), set(pos[pos.LabelName == mid["Dog"]].ImageID)
    ok = meta[meta.License.str.contains(BY2, na=False) & ~meta.ImageID.isin(with_people) & (meta.Rotation.fillna(0) == 0)
              & meta.Author.notna() & meta.OriginalLandingURL.notna()]
    cats, dogs = ok[ok.ImageID.isin(cat_ids - dog_ids)], ok[ok.ImageID.isin(dog_ids - cat_ids)]
    print(f"test images {len(meta)}; CC BY 2.0, no person label, upright: cats {len(cats)}, dogs {len(dogs)}")
    use = pd.concat([cats.sample(min(PER_SPECIES, len(cats)), random_state=SEED).assign(species="cat"),
                     dogs.sample(min(PER_SPECIES, len(dogs)), random_state=SEED).assign(species="dog")])
    return use[["ImageID", "species", "OriginalLandingURL", "License", "Author", "AuthorProfileURL", "Title"]].reset_index(drop=True)


def main():
    os.makedirs(IMG, exist_ok=True)
    listing = os.path.join(RES, "outside", "open_images_test_candidates.csv")
    use = pd.read_csv(listing) if os.path.exists(listing) else choose()
    with cf.ThreadPoolExecutor(16) as ex:
        res = list(ex.map(fetch, use.ImageID))
    failed = {i: r for i, r in res if r is not True}
    use = use[~use.ImageID.isin(failed)].reset_index(drop=True)
    use.to_csv(listing, index=False)
    print(f"have {len(use)} photos; failed downloads {len(failed)}: {list(failed.items())[:3]}")

    cache = os.path.join(RES, "emb", "int8_open_test.npy")
    paths = [os.path.join(IMG, f"{i}.jpg") for i in use.ImageID]
    if os.path.exists(cache) and len(np.load(cache)) == len(use):
        e = np.load(cache)
    else:
        sess = E.make_session(os.path.join(ROOT, "site", "model", "dinov2_vits14_int8.onnx"), threads=8)
        e = np.concatenate([E.embed_imgs(sess, np.stack([E.load(p) for p in paths[i:i + 64]])) for i in range(0, len(paths), 64)])
        e = L.l2(e)
        np.save(cache, e)
    W = np.fromfile(os.path.join(ROOT, "site", "gallery", "projection.bin"), dtype="<f4").reshape(384, 384)
    pc = np.load(os.path.join(ROOT, "models", "petcheck.npz"))
    guess_dog = (e @ pc["sw"] + pc["sb"]) > 0
    refused = 1 / (1 + np.exp(-(e @ pc["w"] + pc["b"]))) < float(pc["threshold"])
    is_dog = (use.species == "dog").to_numpy()
    ex_file = os.path.join(RES, "outside", "open_images_test_excluded.csv")      # looked at by eye: drawings, cards and the like
    excluded = use.ImageID.isin(set(pd.read_csv(ex_file).ImageID) if os.path.exists(ex_file) else set()).to_numpy()
    good = ~refused & (guess_dog == is_dog) & ~excluded
    print(f"pet check refused {int(refused.sum())} of {len(use)}; species guess wrong {int((guess_dog != is_dog).sum())}; kept {int(good.sum())}")

    rng = np.random.RandomState(SEED)
    idx = np.where(good)[0]
    q_idx = np.concatenate([rng.choice(idx[is_dog[idx] == d], N_QUERY, replace=False) for d in (False, True)])
    q_idx = q_idx[rng.permutation(len(q_idx))]
    pool = np.array(sorted(set(idx) - set(q_idx)))
    p = L.l2(e @ W.T)
    author = use.Author.to_numpy()
    sim = p[q_idx] @ p[pool].T
    allowed = (is_dog[pool][None, :] == is_dog[q_idx][:, None]) & (author[pool][None, :] != author[q_idx][:, None])
    sim = np.where(allowed, sim, -np.inf)
    system = pool[sim.argmax(1)]
    rand = np.array([rng.choice(pool[a & (pool != s)]) for a, s in zip(allowed, system)])
    print(f"queries {len(q_idx)} ({int(is_dog[q_idx].sum())} dogs); pool {len(pool)} ({int(is_dog[pool].sum())} dogs); "
          f"distinct system photos {len(set(system))}; median similarity system {np.median(sim.max(1)):.3f}, "
          f"random {np.median([p[q] @ p[r] for q, r in zip(q_idx, rand)]):.3f}")

    for sub in ("q", "p"):
        shutil.rmtree(os.path.join(OUT, sub), ignore_errors=True)
        os.makedirs(os.path.join(OUT, sub))

    def small(i, dst):
        with Image.open(paths[i]) as im:
            im = im.convert("RGB")
            im.thumbnail((384, 384), Image.LANCZOS)
            im.save(dst, "JPEG", quality=80, optimize=True)        # a fresh save: no camera data is carried over

    used = sorted(set(system) | set(rand))
    names = {i: f"p/{n:03d}.jpg" for n, i in zip(rng.permutation(len(used)) + 1, used)}     # file numbers say nothing
    for i, n in names.items():
        small(i, os.path.join(OUT, n))
    trials, key, credits = [], [], []
    for t, (q, s, r) in enumerate(zip(q_idx, system, rand), start=1):
        qn = f"q/{t:03d}.jpg"
        small(q, os.path.join(OUT, qn))
        pair = [names[s], names[r]] if rng.rand() < 0.5 else [names[r], names[s]]
        trials.append([t, qn, pair[0], pair[1]])
        key.append({"trial": t, "query_image": use.ImageID[q], "true_species": use.species[q], "guessed_species": "dog" if guess_dog[q] else "cat",
                    "pet_check_refused": False, "system_photo": names[s], "random_photo": names[r],
                    "system_image": use.ImageID[s], "random_image": use.ImageID[r]})
        credits.append((qn, q))
    credits += sorted((n, i) for i, n in names.items())
    pd.DataFrame(key).to_csv(os.path.join(RES, "rating_key_open.csv"), index=False)
    with open(os.path.join(OUT, "trials.js"), "w", encoding="utf-8") as f:
        f.write("/* The two candidates of each screen are listed in a random order; this file does not say which is which. */\n")
        f.write("window.STUDY = " + json.dumps({"study": STUDY, "trials": trials}, separators=(",", ":")) + ";\n")

    json.dump({"study": STUDY, "trials": trials}, open(os.path.join(RES, "open_study_trials.json"), "w"), separators=(",", ":"))   # no key in it

    esc = lambda s: html.escape(str(s), quote=True)  # noqa: E731
    web = lambda u: u if str(u).startswith("https://") else ""  # noqa: E731
    rows = []
    for n, i in credits:
        u = use.iloc[i]
        title = esc(u.Title) if isinstance(u.Title, str) and u.Title.strip() else "Untitled"
        src = web(u.OriginalLandingURL)
        rows.append(f'<li><span class="n">{esc(n)}</span> “{title}” by {esc(u.Author)}'
                    + (f' · <a href="{esc(src)}" rel="noopener nofollow">source</a>' if src else "")
                    + ' · <a href="https://creativecommons.org/licenses/by/2.0/" rel="license noopener">CC BY 2.0</a></li>')
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>Photo credits</title>
<style>
  body {{ margin: 0; font: 16px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color: #1d2433; background: #f6f4ef; }}
  main {{ max-width: 820px; margin: 0 auto; padding: 20px; }}
  h1 {{ font-size: 1.4rem; margin: 0 0 8px; }}
  li {{ margin: 4px 0; overflow-wrap: anywhere; }}
  .n {{ font-variant-numeric: tabular-nums; color: #5b6577; }}
  a {{ color: #0b6b5d; }}
</style>
</head>
<body>
<main>
<h1>Photo credits</h1>
<p><a href="./">Back to the study</a></p>
<p>Every photo on this site comes from the <a href="https://storage.googleapis.com/openimages/web/index.html" rel="noopener">Open Images</a>
dataset (test split) and is used under the Creative Commons Attribution 2.0 licence (CC BY 2.0). Each photo was made smaller; nothing else was changed.
The photographers are not connected with this study and do not endorse it.</p>
<ul>
{chr(10).join(rows)}
</ul>
</main>
</body>
</html>
"""
    with open(os.path.join(OUT, "credits.html"), "w", encoding="utf-8") as f:
        f.write(page)
    size = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(OUT) for fn in fns)
    json.dump({"study": STUDY, "candidates_downloaded": int(len(use)), "pet_check_refused": int(refused.sum()),
               "species_guess_wrong": int((guess_dog != is_dog).sum()), "queries": int(len(q_idx)), "pool": int(len(pool)),
               "pool_dogs": int(is_dog[pool].sum()), "distinct_system_photos": int(len(set(system))), "photos_published": int(len(used) + len(q_idx)),
               "folder_bytes": int(size)}, open(os.path.join(RES, "open_study_build.json"), "w"), indent=1)
    print(f"{len(trials)} screens; {len(used)} candidate photos + {len(q_idx)} pets written to share-study ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
