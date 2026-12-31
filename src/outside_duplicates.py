"""Are any outside photos (Oxford sample, Open Images) copies of each other or of starter photos? Perceptual hash, 4 bits.
Usage: python -I src/outside_duplicates.py"""
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lookalike as L  # noqa: E402
from profile_data import phash_one  # noqa: E402

ROOT, RES = L.ROOT, L.RES


def main():
    ox = L.oxford_split()
    oi = pd.read_csv(os.path.join(RES, "outside", "open_images_used.csv"))
    sets = {"oxford": [os.path.join(L.OX, "images", f"{n}.jpg") for n in ox.image],
            "open_images": [os.path.join(ROOT, "data", "outside", "open_images", "images", f"{i}.jpg") for i in oi.ImageID]}
    with mp.Pool(24) as pool:
        h = {k: np.array([int(x[1], 16) for x in pool.map(phash_one, v, chunksize=64)], dtype=np.uint64) for k, v in sets.items()}
    st = pd.read_csv(os.path.join(RES, "phash.csv"), dtype=str)
    st = st[~st.phash.str.startswith("ERR")]
    starter = np.array([int(x, 16) for x in st.phash], dtype=np.uint64)

    def near(a, b, same=False):
        n = 0
        pairs = []
        for i in range(0, len(a), 256):
            d = np.bitwise_count(a[i:i + 256, None] ^ b[None, :])
            x, y = np.nonzero(d <= 4)
            for xi, yi in zip(x + i, y):
                if not same or xi < yi:
                    n += 1
                    pairs.append((int(xi), int(yi)))
        return n, pairs

    out = {"oxford_photos": len(h["oxford"]), "open_images_photos": len(h["open_images"]), "starter_photos": int(len(starter))}
    n, pairs = near(h["oxford"], h["oxford"], True)
    out["oxford_vs_oxford_pairs"] = n
    out["oxford_pairs_across_tuning_and_locked"] = int(sum(ox.half[a] != ox.half[b] for a, b in pairs))
    out["oxford_vs_open_images_pairs"] = near(h["oxford"], h["open_images"])[0]
    out["open_images_vs_open_images_pairs"] = near(h["open_images"], h["open_images"], True)[0]
    out["oxford_vs_starter_pairs"] = near(h["oxford"], starter)[0]
    out["open_images_vs_starter_pairs"] = near(h["open_images"], starter)[0]
    json.dump(out, open(os.path.join(RES, "outside_duplicates.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
