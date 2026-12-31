"""Does the linear head (trained on full-precision embeddings) still work on the 8-bit model's embeddings?
Scores fold 0 pairs with the 8-bit DINOv2, as published and with the head. Appends to experiments.csv."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import csv, datetime, json, multiprocessing as mp, sys, time  # noqa: E401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import embed_all as E  # noqa: E402
import evalkit as K  # noqa: E402
import train_head as T  # noqa: E402

ROOT, RES = T.ROOT, T.RES
IMG = os.path.join(ROOT, "data", "petfinder-adoption-prediction", "train_images")


def main():
    t0 = time.time()
    p = pd.read_csv(os.path.join(RES, "pairs_fold0.csv"))
    meta = pd.read_csv(os.path.join(ROOT, "data", "petfinder-adoption-prediction", "train", "train.csv"),
                       usecols=["PetID", "Type", "Color1", "Breed1"]).set_index("PetID").loc[p.PetID].reset_index()
    sess = E.make_session(os.path.join(ROOT, "models", "onnx", "dinov2_vits14_int8_dynamic.onnx"))
    with mp.Pool(24) as pool:
        q = K.l2(E.embed_paths(sess, pool, [os.path.join(IMG, f) for f in p["query"]]))
        g = K.l2(E.embed_paths(sess, pool, [os.path.join(IMG, f) for f in p["gallery"]]))
    W = torch.load(os.path.join(ROOT, "models", "head", "linear_seed0.pt"), map_location="cpu")["weight"].numpy()
    out = {}
    for name, (a, b) in {"8-bit as published": (q, g), "8-bit + linear head": (q @ W.T, g @ W.T)}.items():
        out[name] = {"all": K.score(a, b, meta), "hard": K.score(a, b, meta, p.hard.to_numpy())}
        for sub in ("all", "hard"):
            print(f"{name:22s} {sub:4s} {K.short(out[name][sub])}")
    json.dump(out, open(os.path.join(RES, "int8_head_check.json"), "w"), indent=1)
    with open(os.path.join(RES, "experiments.csv"), "a", newline="") as f:
        w = csv.writer(f)
        for name, r in out.items():
            for sub in ("all", "hard"):
                w.writerow([datetime.date.today().isoformat(), T.code_version(), f"same-animal retrieval, DINOv2 {name} (seed 0)",
                            json.dumps({"model": "dinov2_vits14_int8_dynamic.onnx", "head": "linear 384->256, trained on full-precision embeddings"}),
                            f"recall@1, fold 0, {'different-background third' if sub == 'hard' else 'all pairs'}, {r[sub]['n_queries']} queries",
                            round(r[sub]["recall@1"], 4), "", round((time.time() - t0) / 60, 2), K.short(r[sub])])


if __name__ == "__main__":
    main()
