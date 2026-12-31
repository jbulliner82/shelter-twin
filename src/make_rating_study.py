"""Build the local blind-rating study in site-dev/ (nothing is published).

150 query photos are drawn ONCE (seed 2027, 4 per breed plus 2) from the Oxford-IIIT Pet photos that were never
sampled before, and are used for this study only. For each: the shipped system's closest match from the 300-animal
gallery, and a random gallery animal of the same species. The page gets the two candidates in a random order with no
label; the key stays in results/rating_key.csv.
Usage: python -I src/make_rating_study.py
"""
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import embed_all as E  # noqa: E402
import lookalike as L  # noqa: E402

ROOT, RES = L.ROOT, L.RES
DEV = os.path.join(ROOT, "site-dev")
SEED = 2027


def main():
    listing = os.path.join(RES, "outside", "oxford_rating_150.csv")
    if os.path.exists(listing):
        q = pd.read_csv(listing)
    else:
        res = L.oxford_reserve()
        res["breed"] = res.image.str.rsplit("_", n=1).str[0].str.replace("_", " ").str.lower()
        q = res.groupby("breed").sample(4, random_state=SEED)
        q = pd.concat([q, res.drop(q.index).sample(2, random_state=SEED)]).sort_values("image").reset_index(drop=True)
        q["Type"] = q.species.map({2: 1, 1: 2})
        q[["image", "breed", "Type"]].to_csv(listing, index=False)
    assert len(q) == 150

    gal = json.load(open(os.path.join(ROOT, "site", "gallery", "gallery.json")))
    g = np.fromfile(os.path.join(ROOT, "site", "gallery", "embeddings.bin"), dtype="<f4").reshape(gal["count"], gal["dim"])
    W = np.fromfile(os.path.join(ROOT, "site", "gallery", "projection.bin"), dtype="<f4").reshape(384, 384)
    pc = np.load(os.path.join(ROOT, "models", "petcheck.npz"))
    g_dog = np.array([a["species"] == "dog" for a in gal["animals"]])
    sess = E.make_session(os.path.join(ROOT, "site", "model", "dinov2_vits14_int8.onnx"), threads=8)
    paths = [os.path.join(L.OX, "images", f"{n}.jpg") for n in q.image]
    e = L.l2(E.embed_imgs(sess, np.stack([E.load(p) for p in paths])))
    q_dog = (e @ pc["sw"] + pc["sb"]) > 0
    refused = 1 / (1 + np.exp(-(e @ pc["w"] + pc["b"]))) < float(pc["threshold"])
    sim = np.where(g_dog[None, :] == q_dog[:, None], L.l2(e @ W.T) @ g.T, -np.inf)
    system = sim.argmax(1)
    rng = np.random.RandomState(SEED)
    rand = np.array([rng.choice(np.where((g_dog == d) & (np.arange(len(g_dog)) != s))[0]) for d, s in zip(q_dog, system)])

    for sub in ("queries", "gallery"):
        shutil.rmtree(os.path.join(DEV, sub), ignore_errors=True)
        os.makedirs(os.path.join(DEV, sub))
    trials, key = [], []
    for i, (p, s, r) in enumerate(zip(paths, system, rand), start=1):
        with Image.open(p) as im:
            im = im.convert("RGB")
            im.thumbnail((512, 512), Image.LANCZOS)
            im.save(os.path.join(DEV, "queries", f"q{i:03d}.jpg"), "JPEG", quality=85)
        photos = []
        for a in (s, r):
            name = os.path.basename(gal["animals"][a]["photo"])
            shutil.copyfile(os.path.join(ROOT, "site", "gallery", "photos", name), os.path.join(DEV, "gallery", name))
            photos.append("gallery/" + name)
        order = [0, 1] if rng.rand() < 0.5 else [1, 0]      # which candidate is listed first in the data file: random too
        trials.append({"t": i, "q": f"queries/q{i:03d}.jpg", "c": [photos[order[0]], photos[order[1]]]})
        key.append({"trial": i, "query_image": q.image[i - 1], "breed": q.breed[i - 1], "true_species": "dog" if q.Type[i - 1] == 1 else "cat",
                    "guessed_species": "dog" if q_dog[i - 1] else "cat", "pet_check_refused": bool(refused[i - 1]),
                    "system_photo": photos[0], "random_photo": photos[1]})
    with open(os.path.join(DEV, "rate-data.js"), "w", encoding="utf-8") as f:
        f.write("/* Trials for the blind rating study. The two candidates of each trial are in a random order; this file does not say which is which. */\n")
        f.write("window.RATE_DATA = " + json.dumps({"study": "shelter-twin-rating-1", "trials": trials}) + ";\n")
    pd.DataFrame(key).to_csv(os.path.join(RES, "rating_key.csv"), index=False)
    print(f"150 trials written. Species guessed right for {int((q_dog == (q.Type.to_numpy() == 1)).sum())} of 150; "
          f"pet check would have refused {int(refused.sum())}; distinct system animals {len(set(system))}; "
          f"queries {q.Type.map({1: 'dog', 2: 'cat'}).value_counts().to_dict()}")


if __name__ == "__main__":
    main()
