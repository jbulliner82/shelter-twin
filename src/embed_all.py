"""Embed every adoption photo (train and test) once with DINOv2 ViT-S/14, full precision, on the processor.

Writes results/emb/dinov2_fp32_{train,test}.npy (float32, one row per photo) and matching *_files.csv.
Usage: python -I src/embed_all.py
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADOPT = os.path.join(ROOT, "data", "petfinder-adoption-prediction")
OUT = os.path.join(ROOT, "results", "emb")
MODEL = os.path.join(ROOT, "models", "onnx", "dinov2_vits14_fp32.onnx")
SIZE = 224


def load(path, centre=1.0):
    """RGB uint8 SIZE x SIZE: optional centre crop of a fraction of each side, then shorter side to SIZE, centre crop."""
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if centre < 1.0:
            cw, ch = max(1, round(w * centre)), max(1, round(h * centre))
            l, t = (w - cw) // 2, (h - ch) // 2
            im = im.crop((l, t, l + cw, t + ch))
            w, h = im.size
        s = SIZE / min(w, h)
        im = im.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.BICUBIC)
        w, h = im.size
        l, t = (w - SIZE) // 2, (h - SIZE) // 2
        return np.asarray(im.crop((l, t, l + SIZE, t + SIZE)), dtype=np.uint8)


def to_input(imgs):
    return np.ascontiguousarray(imgs.transpose(0, 3, 1, 2), dtype=np.float32) / 255.0


def make_session(path=MODEL, threads=24):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def embed_imgs(sess, imgs, batch=64):
    return np.concatenate([sess.run(None, {"pixels": to_input(imgs[i:i + batch])})[0] for i in range(0, len(imgs), batch)])


def embed_paths(sess, pool, paths, centre=1.0, chunk=2048, log=None):
    out = []
    t0 = time.time()
    for i in range(0, len(paths), chunk):
        imgs = np.stack(pool.starmap(load, [(p, centre) for p in paths[i:i + chunk]], chunksize=32))
        out.append(embed_imgs(sess, imgs))
        if log:
            print(f"{log}: {min(i + chunk, len(paths))}/{len(paths)} in {(time.time() - t0) / 60:.1f} min", flush=True)
    return np.concatenate(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    sess = make_session()
    with mp.Pool(max(1, (os.cpu_count() or 4) - 4)) as pool:
        for name in ("train", "test"):
            dst = os.path.join(OUT, f"dinov2_fp32_{name}.npy")
            if os.path.exists(dst):
                continue
            folder = os.path.join(ADOPT, f"{name}_images")
            files = sorted(f for f in os.listdir(folder) if f.lower().endswith(".jpg"))
            emb = embed_paths(sess, pool, [os.path.join(folder, f) for f in files], log=name)
            np.save(dst, emb.astype(np.float32))
            pd.DataFrame({"file": files}).to_csv(os.path.join(OUT, f"dinov2_fp32_{name}_files.csv"), index=False)


if __name__ == "__main__":
    sys.exit(main())
