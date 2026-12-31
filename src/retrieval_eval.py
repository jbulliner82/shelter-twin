"""Find-the-same-animal test. Processor only (onnxruntime CPU). No fine-tuning.

Fold 0 of folds_v2 is the locked test fold: nothing is chosen on it. Fold 1 is for choices.
For each animal with 2 or more distinct photos (photos whose hash family is shared with
another animal are dropped; repeats inside an animal count once), the first photo is the
query and the second goes in the gallery. Cosine similarity, recall at 1, 5 and 10 with a
95% range from resampling animals. Also: of the top 5 results that are not the true animal,
the share with the same Type, Color1 and Breed1 as the query.

Usage: python -I src/retrieval_eval.py [model_key ...]      (default: all)
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "models", "hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # never touch the graphics card

import csv  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RES = os.path.join(ROOT, "results")
ONNX_DIR = os.path.join(ROOT, "models", "onnx")
IMG_DIR = os.path.join(ROOT, "data", "petfinder-adoption-prediction", "train_images")
SIZE = 224
TEST_FOLD, DEV_FOLD = 0, 1
SEED = 2027

# key -> (timm name, quantization kind, extra create_model arguments)
MODELS = {
    "dinov2_vits14": ("vit_small_patch14_dinov2.lvd142m", "dynamic", {"img_size": SIZE}),
    "dino_vits16": ("vit_small_patch16_224.dino", "dynamic", {}),
    "mobilenetv4_conv_medium": ("mobilenetv4_conv_medium.e500_r224_in1k", "static", {}),
    "efficientnet_lite0": ("efficientnet_lite0.ra_in1k", "static", {}),
    "convnext_nano": ("convnext_nano.in12k_ft_in1k", "static", {}),
}


def code_version():
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "no-git"


def build_pairs(fold):
    ph = pd.read_csv(os.path.join(RES, "photo_families.csv"), dtype={"phash": str})
    ph = ph[ph.set == "adoption_train"].copy()
    ph["PetID"] = ph.file.str.rsplit("-", n=1).str[0]
    ph["idx"] = ph.file.str.rsplit("-", n=1).str[1].str.replace(".jpg", "", regex=False).astype(int)
    shared = ph.groupby("family").PetID.nunique()
    ph = ph[ph.family.map(shared) == 1]
    ph = ph.sort_values(["PetID", "idx"]).drop_duplicates(["PetID", "family"])
    folds = pd.read_csv(os.path.join(RES, "folds_v2.csv"))
    ph = ph[ph.PetID.isin(folds.PetID[folds.fold == fold])]
    ph = ph[ph.groupby("PetID").file.transform("size") >= 2]
    first2 = ph.groupby("PetID").head(2)
    q = first2.groupby("PetID").nth(0).reset_index(drop=True)
    g = first2.groupby("PetID").nth(1).reset_index(drop=True)
    assert (q.PetID.to_numpy() == g.PetID.to_numpy()).all()
    tr = pd.read_csv(os.path.join(ROOT, "data", "petfinder-adoption-prediction", "train", "train.csv"),
                     usecols=["PetID", "Type", "Color1", "Breed1"]).set_index("PetID").loc[q.PetID]
    return q.file.tolist(), g.file.tolist(), tr.reset_index()


def load_one(name):
    from PIL import Image
    with Image.open(os.path.join(IMG_DIR, name)) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = SIZE / min(w, h)
        im = im.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.BICUBIC)
        w, h = im.size
        l, t = (w - SIZE) // 2, (h - SIZE) // 2
        return np.asarray(im.crop((l, t, l + SIZE, t + SIZE)), dtype=np.uint8)


def load_images(names, pool):
    return np.stack(pool.map(load_one, names, chunksize=64))


def colour_hist(imgs):
    b = (imgs // 32).astype(np.int32)
    code = b[..., 0] * 64 + b[..., 1] * 8 + b[..., 2]
    out = np.zeros((len(imgs), 512), dtype=np.float32)
    for i in range(len(imgs)):
        out[i] = np.bincount(code[i].ravel(), minlength=512)
    return np.sqrt(out / out.sum(1, keepdims=True))


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def evaluate(qe, ge, meta, n_boot=2000):
    sim = l2(qe) @ l2(ge).T
    n = len(sim)
    true = sim[np.arange(n), np.arange(n)]
    rank = (sim > true[:, None]).sum(1)  # 0 = the true animal is first
    rng = np.random.RandomState(SEED)
    boot = rng.randint(0, n, size=(n_boot, n))
    out = {"n_animals": int(n)}
    for k in (1, 5, 10):
        hit = (rank < k).astype(float)
        b = hit[boot].mean(1)
        out[f"recall@{k}"] = float(hit.mean())
        out[f"recall@{k}_ci95"] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    out["median_rank_of_true"] = float(np.median(rank) + 1)
    s = sim.copy()
    s[np.arange(n), np.arange(n)] = -np.inf
    top = np.argpartition(-s, 5, axis=1)[:, :5]
    for col in ("Type", "Color1", "Breed1"):
        v = meta[col].to_numpy()
        out[f"top5_same_{col}"] = float((v[top] == v[:, None]).mean())
        counts = pd.Series(v).value_counts()
        out[f"chance_same_{col}"] = float(((counts[v].to_numpy() - 1) / (n - 1)).mean())
    return out


class Wrapped:
    """timm model with the pixel normalisation baked in: input is RGB in 0..1, NCHW."""

    @staticmethod
    def build(name, kwargs):
        import timm
        import torch

        m = timm.create_model(name, pretrained=True, num_classes=0, **kwargs).eval()
        cfg = m.pretrained_cfg

        class W(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.m = m
                self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
                self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))

            def forward(self, x):
                return self.m((x - self.mean) / self.std)

        return W().eval(), sum(p.numel() for p in m.parameters()), cfg


def export_onnx(key):
    import torch
    name, _, kwargs = MODELS[key]
    path = os.path.join(ONNX_DIR, f"{key}_fp32.onnx")
    model, n_params, cfg = Wrapped.build(name, kwargs)
    if not os.path.exists(path):
        x = torch.rand(2, 3, SIZE, SIZE)
        with torch.no_grad():
            torch.onnx.export(model, (x,), path, input_names=["pixels"], output_names=["embedding"],
                              dynamic_axes={"pixels": {0: "n"}, "embedding": {0: "n"}}, opset_version=17,
                              dynamo=False)
    return path, n_params, cfg


class Calib:
    def __init__(self, imgs):
        self.it = iter([{"pixels": to_input(imgs[i:i + 8])} for i in range(0, len(imgs), 8)])

    def get_next(self):
        return next(self.it, None)


def to_input(imgs):
    return np.ascontiguousarray(imgs.transpose(0, 3, 1, 2), dtype=np.float32) / 255.0


def quantize(key, fp32_path, calib_imgs):
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType, quantize_dynamic,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    kind = MODELS[key][1]
    out = os.path.join(ONNX_DIR, f"{key}_int8_{kind}.onnx")
    if os.path.exists(out):
        return out, kind
    if kind == "dynamic":
        quantize_dynamic(fp32_path, out, weight_type=QuantType.QUInt8)
    else:
        pre = os.path.join(ONNX_DIR, f"{key}_pre.onnx")
        quant_pre_process(fp32_path, pre)
        quantize_static(pre, out, Calib(calib_imgs), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        calibrate_method=CalibrationMethod.MinMax)
        os.remove(pre)
    return out, kind


def session(path, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def embed(path, imgs, threads=16, batch=32):
    s = session(path, threads)
    return np.concatenate([s.run(None, {"pixels": to_input(imgs[i:i + batch])})[0] for i in range(0, len(imgs), batch)])


def time_per_photo(path, imgs, threads, runs=30):
    s = session(path, threads)
    x = to_input(imgs[:1])
    for _ in range(5):
        s.run(None, {"pixels": x})
    ts = []
    for i in range(runs):
        x = to_input(imgs[i % len(imgs):i % len(imgs) + 1])
        t = time.perf_counter()
        s.run(None, {"pixels": x})
        ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1000)


def main():
    keys = [a for a in sys.argv[1:] if not a.startswith("-")] or ["colour_hist"] + list(MODELS)
    os.makedirs(ONNX_DIR, exist_ok=True)
    res_path = os.path.join(RES, "retrieval_results.json")
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}
    ver, today = code_version(), datetime.date.today().isoformat()

    data = {}
    with mp.Pool(max(1, (os.cpu_count() or 4) - 4)) as pool:
        for fold in (DEV_FOLD, TEST_FOLD):
            qn, gn, meta = build_pairs(fold)
            data[fold] = (load_images(qn, pool), load_images(gn, pool), meta)
            print(f"fold {fold}: {len(qn)} animals with 2+ distinct photos", flush=True)

    def log_row(key, precision, fold, r, minutes, extra):
        base = results.get("colour_hist", {}).get(f"fold{fold}", {}).get("recall@1", "")
        role = "locked test" if fold == TEST_FOLD else "choices"
        with open(os.path.join(RES, "experiments.csv"), "a", newline="") as f:
            csv.writer(f).writerow([
                today, ver, f"same-animal retrieval, {key}, used as-is ({precision})",
                json.dumps({"model": MODELS[key][0] if key in MODELS else "RGB 8x8x8 histogram", "pixels": SIZE,
                            "precision": precision, "folds": "folds_v2.csv"}),
                f"recall@1, fold {fold} ({role}), {r['n_animals']} animals", round(r["recall@1"], 4),
                "" if key == "colour_hist" else (round(base, 4) if base != "" else ""), round(minutes, 2),
                f"recall@1 95% range {r['recall@1_ci95'][0]:.3f}-{r['recall@1_ci95'][1]:.3f}; "
                f"recall@5 {r['recall@5']:.4f}; recall@10 {r['recall@10']:.4f}; "
                f"top-5 others same Type {r['top5_same_Type']:.3f}, Color1 {r['top5_same_Color1']:.3f}, "
                f"Breed1 {r['top5_same_Breed1']:.3f}; {extra}"])

    for key in keys:
        t0 = time.time()
        entry = {}
        if key == "colour_hist":
            for fold in (DEV_FOLD, TEST_FOLD):
                q, g, meta = data[fold]
                entry[f"fold{fold}"] = evaluate(colour_hist(q), colour_hist(g), meta)
            entry["embedding_size"] = 512
            results[key] = entry
            for fold in (DEV_FOLD, TEST_FOLD):
                log_row(key, "n/a", fold, entry[f"fold{fold}"], (time.time() - t0) / 60, "embedding size 512")
        else:
            try:
                fp32, n_params, cfg = export_onnx(key)
                entry["timm_name"] = MODELS[key][0]
                entry["params_millions"] = round(n_params / 1e6, 2)
                entry["onnx_fp32_mb"] = round(os.path.getsize(fp32) / 1e6, 2)
                for fold in (DEV_FOLD, TEST_FOLD):
                    q, g, meta = data[fold]
                    qe, ge = embed(fp32, q), embed(fp32, g)
                    entry["embedding_size"] = int(qe.shape[1])
                    entry[f"fold{fold}"] = evaluate(qe, ge, meta)
                entry["ms_per_photo_fp32_1thread"] = time_per_photo(fp32, data[DEV_FOLD][0], 1)
                entry["ms_per_photo_fp32_4threads"] = time_per_photo(fp32, data[DEV_FOLD][0], 4)
                extra = (f"embedding size {entry['embedding_size']}; ONNX {entry['onnx_fp32_mb']} MB; "
                         f"{entry['ms_per_photo_fp32_1thread']:.1f} ms per photo on 1 thread, "
                         f"{entry['ms_per_photo_fp32_4threads']:.1f} ms on 4")
                for fold in (DEV_FOLD, TEST_FOLD):
                    log_row(key, "full precision", fold, entry[f"fold{fold}"], (time.time() - t0) / 60, extra)
            except Exception as e:
                entry["error"] = f"{type(e).__name__}: {e}"
                print(key, "FAILED:", entry["error"], flush=True)
                results[key] = entry
                json.dump(results, open(res_path, "w"), indent=1)
                continue
            t1 = time.time()
            try:
                q8, kind = quantize(key, fp32, data[DEV_FOLD][1][:128])
                entry["int8_kind"] = kind
                entry["onnx_int8_mb"] = round(os.path.getsize(q8) / 1e6, 2)
                q, g, meta = data[TEST_FOLD]
                entry["fold0_int8"] = evaluate(embed(q8, q), embed(q8, g), meta)
                entry["ms_per_photo_int8_1thread"] = time_per_photo(q8, data[DEV_FOLD][0], 1)
                entry["ms_per_photo_int8_4threads"] = time_per_photo(q8, data[DEV_FOLD][0], 4)
                log_row(key, f"8-bit {kind}", TEST_FOLD, entry["fold0_int8"], (time.time() - t1) / 60,
                        f"embedding size {entry['embedding_size']}; ONNX {entry['onnx_int8_mb']} MB; "
                        f"{entry['ms_per_photo_int8_1thread']:.1f} ms per photo on 1 thread, "
                        f"{entry['ms_per_photo_int8_4threads']:.1f} ms on 4; "
                        f"full precision recall@1 on this fold {entry['fold0']['recall@1']:.4f}")
            except Exception as e:
                entry["int8_error"] = f"{type(e).__name__}: {e}"
                print(key, "8-bit FAILED:", entry["int8_error"], flush=True)
            results[key] = entry
        entry["minutes"] = round((time.time() - t0) / 60, 2)
        json.dump(results, open(res_path, "w"), indent=1)
        print(key, json.dumps(entry), flush=True)


if __name__ == "__main__":
    main()
