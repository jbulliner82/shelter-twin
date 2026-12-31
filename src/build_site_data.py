"""Build the demo gallery in site/: 300 animals from the adoption TEST table (never used in training).

For each: one photo shrunk to longest side 384, its embedding from the 8-bit DINOv2 model (the same file
the browser runs), its predicted wait from the wait-time model trained on all of train, and its facts.
Usage: python -I src/build_site_data.py [table|table+text|table+photo|table+text+photo]
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_a as B  # noqa: E402
import embed_all as E  # noqa: E402
import wait_v2 as W  # noqa: E402

ROOT = B.ROOT
SITE = os.path.join(ROOT, "site")
ADOPT = os.path.join(ROOT, "data", "petfinder-adoption-prediction")
N, SEED, LONG_SIDE = 300, 2027, 384
MODEL_SRC = os.path.join(ROOT, "models", "onnx", "dinov2_vits14_int8_dynamic.onnx")
HEAD = os.path.join(ROOT, "models", "head", "linear_seed0.pt")
YN = {1: "yes", 2: "no", 3: "not sure"}


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "table"
    use_t, use_p = "text" in variant, "photo" in variant
    tr = pd.read_csv(os.path.join(ADOPT, "train", "train.csv"))
    te = pd.read_csv(os.path.join(ADOPT, "test", "test.csv"))
    both = pd.concat([tr.drop(columns=["AdoptionSpeed"]), te], ignore_index=True)
    X = both.drop(columns=[c for c in B.DROP if c in both.columns]).copy()
    for c in B.CATS:
        X[c] = X[c].astype("category")
    is_tr = np.arange(len(both)) < len(tr)
    if use_t:
        X = pd.concat([X, W.text_features(both.Description)], axis=1)
    if use_p:
        M = np.vstack([W.animal_mean_embeddings(tr.PetID, "train"), W.animal_mean_embeddings(te.PetID, "test")])
        X = pd.concat([X, W.pca_block(M, is_tr)[0]], axis=1)
    if "rescuer" in variant:
        # Listings by the same rescuer: counted among the training rows for training rows and among the scored rows for
        # scored rows (no rescuer is in both tables). On a live site this is the number of listings the rescuer's account has.
        X["rescuer_listings"] = np.where(is_tr, both.RescuerID.map(tr.RescuerID.value_counts()), both.RescuerID.map(te.RescuerID.value_counts())).astype(float)
        assert not (set(tr.RescuerID) & set(te.RescuerID))
    model = lgb.LGBMClassifier(**B.PARAMS).fit(X[is_tr], tr.AdoptionSpeed)
    P = model.predict_proba(X[~is_tr])

    te = te.assign(p4=P[:, 4])      # round 16: food is a fixed number of days for every animal, so no "days in care" is written
    # Single-animal listings only (Quantity == 1), in a fixed random order; photos with visible writing are left out
    # (results/gallery_screen.json lists their places in this order: no identifier is stored).
    ok = te[(te.Quantity == 1) & (te.PhotoAmt >= 1) & te.Type.isin([1, 2])]
    order = ok.sample(frac=1, random_state=SEED)
    screen = json.load(open(os.path.join(ROOT, "results", "gallery_screen.json")))
    left_out = set(screen["left_out_positions"])
    last = int(screen["screened_positions"].split(" to ")[1])
    keep = [k for k in range(1, last + 1) if k not in left_out][:N]
    assert len(keep) == N, "not enough screened photos for the gallery"
    pick = order.iloc[[k - 1 for k in keep]].reset_index(drop=True)

    gdir = os.path.join(SITE, "gallery")
    shutil.rmtree(gdir, ignore_errors=True)
    os.makedirs(os.path.join(gdir, "photos"))
    os.makedirs(os.path.join(SITE, "model"), exist_ok=True)
    shutil.copyfile(MODEL_SRC, os.path.join(SITE, "model", "dinov2_vits14_int8.onnx"))

    sess = E.make_session(MODEL_SRC, threads=16)
    animals, embs = [], []
    for i, r in pick.iterrows():
        src = os.path.join(ADOPT, "test_images", f"{r.PetID}-1.jpg")
        embs.append(E.embed_imgs(sess, E.load(src)[None])[0])
        with Image.open(src) as im:
            im = im.convert("RGB")
            im.thumbnail((LONG_SIDE, LONG_SIDE), Image.LANCZOS)
            name = f"{i + 1:03d}.jpg"
            im.save(os.path.join(gdir, "photos", name), "JPEG", quality=82, optimize=True)  # no metadata is copied
        animals.append({"id": i + 1, "photo": f"gallery/photos/{name}", "species": "dog" if r.Type == 1 else "cat",
                        "age_months": int(r.Age), "vaccinated": YN[int(r.Vaccinated)], "dewormed": YN[int(r.Dewormed)],
                        "sterilized": YN[int(r.Sterilized)], "p_wait100": round(float(r.p4), 3)})
    emb = np.asarray(embs, dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    # Round 4: the site uses the embedding as published (no head). On home-style photos the same-animal head gave
    # worse look-alikes (fewer of the right species and breed), see results/visitor_and_petcheck.json.
    # Round 5: a linear "looks like" head (src/attr_head.py) is applied after the as-published embedding. It was kept
    # because it raised visitor-style same-breed on the locked Oxford half (0.224 -> 0.265 with the 8-bit model).
    # The pet check and the species guess still read the raw embedding.
    raw_dim = int(emb.shape[1])
    Wt = np.load(os.path.join(ROOT, "models", "head", "lookalike_head_seed0.npy")).astype("<f4")
    Wt.tofile(os.path.join(gdir, "projection.bin"))
    emb = emb @ Wt.T
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    pcz = np.load(os.path.join(ROOT, "models", "petcheck.npz"))
    np.r_[pcz["w"], pcz["b"]].astype("<f4").tofile(os.path.join(gdir, "petcheck.bin"))
    np.r_[pcz["sw"], pcz["sb"]].astype("<f4").tofile(os.path.join(gdir, "species.bin"))
    emb.astype("<f4").tofile(os.path.join(gdir, "embeddings.bin"))
    import hashlib
    hsh = hashlib.sha1()
    for fpath in (os.path.join(SITE, "model", "dinov2_vits14_int8.onnx"), os.path.join(gdir, "projection.bin"), os.path.join(gdir, "petcheck.bin")):
        hsh.update(open(fpath, "rb").read())
    hsh.update(emb.tobytes())
    runtime = os.path.join(SITE, "vendor", "onnxruntime-web-1.31.1", "ort-wasm-simd-threaded.wasm")
    meta = {"version": hsh.hexdigest()[:12],
            "downloads": {"model_bytes": os.path.getsize(os.path.join(SITE, "model", "dinov2_vits14_int8.onnx")),
                          "runtime_bytes": os.path.getsize(runtime)},
            "count": N, "dim": int(emb.shape[1]), "model": "model/dinov2_vits14_int8.onnx",
            "embeddings": "gallery/embeddings.bin",
            "raw_dim": raw_dim, "input_size": 224,
            "projection": {"file": "gallery/projection.bin", "rows": int(Wt.shape[0]), "cols": int(Wt.shape[1])},
            "pet_check": {"file": "gallery/petcheck.bin", "threshold": round(float(pcz["threshold"]), 4)},
            "species_guess": {"file": "gallery/species.bin"}, "close_k": 12, "show": 6,
            "wait_model": f"LightGBM, features: {variant}; trained on the adoption train table; these animals are from the test table",
            "animals": animals}
    json.dump(meta, open(os.path.join(gdir, "gallery.json"), "w"), separators=(",", ":"))
    # keep the PetID mapping out of the site folder
    pick[["PetID"]].assign(id=np.arange(1, N + 1)).to_csv(os.path.join(ROOT, "results", "site_gallery_ids.csv"), index=False)
    size = sum(os.path.getsize(os.path.join(gdir, "photos", f)) for f in os.listdir(os.path.join(gdir, "photos")))
    print(f"gallery: {N} animals, photos {size / 1e6:.1f} MB, dogs {sum(a['species'] == 'dog' for a in animals)}, "
          f"p_wait100 mean {np.mean([a['p_wait100'] for a in animals]):.3f} "
          f"min {min(a['p_wait100'] for a in animals):.3f} max {max(a['p_wait100'] for a in animals):.3f}; variant {variant}")


if __name__ == "__main__":
    main()
