"""Export a fine-tuned run to ONNX, make the 8-bit version, and check that everything still agrees.

Steps: best.pt -> ONNX full precision (pixel normalisation and the head baked in; input RGB 0..1) ->
8-bit (weights only, the recipe that worked for the as-published model) -> checks on fold-1 photos:
  PyTorch vs ONNX full precision, ONNX full precision vs 8-bit (cosine per photo), fold-1 recall for each,
  file sizes and onnxruntime time per photo on one thread.
Usage: python -I src/export_finetuned.py --run a_last2 [--photos 64] [--as-published --img 336]
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit as K  # noqa: E402
import finetune as FT  # noqa: E402

ROOT, RES = FT.ROOT, FT.RES


def session(path, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def run_onnx(sess, x, batch=16):
    return np.concatenate([sess.run(None, {"pixels": x[i:i + batch]})[0] for i in range(0, len(x), batch)])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", default="")
    a.add_argument("--photos", type=int, default=64, help="fold-1 pairs used for the checks")
    a.add_argument("--as-published", action="store_true", help="export the untouched model (no head) at --img, to test an input size")
    a.add_argument("--img", type=int, default=224)
    args = a.parse_args()

    if args.as_published:
        name, img = f"as_published_{args.img}", args.img
        model = FT.Twin(img, 256, 2)
        model.head = torch.nn.Identity()
        out_dir = os.path.join(ROOT, "models", "onnx")
    else:
        ck = torch.load(os.path.join(RES, "finetune", args.run, "best.pt"), map_location="cpu", weights_only=False)
        name, img = args.run, ck["args"]["img"]
        model = FT.Twin(img, ck["args"]["out_dim"], ck["args"]["blocks"])
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        assert not unexpected, unexpected
        out_dir = os.path.join(RES, "finetune", args.run)
    model.eval()

    pairs = pd.read_csv(os.path.join(RES, "pairs_fold1.csv")).head(args.photos)
    meta = pd.read_csv(os.path.join(ROOT, "data", "petfinder-adoption-prediction", "train", "train.csv"),
                       usecols=["PetID", "Type", "Color1", "Breed1"]).set_index("PetID").loc[pairs.PetID].reset_index()
    xq = torch.stack([FT.eval_image(os.path.join(FT.IMG_DIR, f), img) for f in pairs["query"]])
    xg = torch.stack([FT.eval_image(os.path.join(FT.IMG_DIR, f), img) for f in pairs["gallery"]])

    fp32 = os.path.join(out_dir, f"{name}_fp32.onnx")
    int8 = os.path.join(out_dir, f"{name}_int8.onnx")
    with torch.no_grad():
        torch.onnx.export(model, (xq[:2],), fp32, input_names=["pixels"], output_names=["embedding"],
                          dynamic_axes={"pixels": {0: "n"}, "embedding": {0: "n"}}, opset_version=17, dynamo=False)
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(fp32, int8, weight_type=QuantType.QUInt8)

    with torch.no_grad():
        t = time.perf_counter()
        pt_q, pt_g = model(xq).numpy(), model(xg).numpy()
        pt_ms = (time.perf_counter() - t) / (2 * len(xq)) * 1000
    rep = {"run": name, "pixels": img, "embedding_size": int(pt_q.shape[1]), "photos": int(2 * len(xq)),
           "onnx_fp32_mb": round(os.path.getsize(fp32) / 1e6, 1), "onnx_int8_mb": round(os.path.getsize(int8) / 1e6, 1)}
    embs = {"pytorch": (pt_q, pt_g)}
    for tag, path in (("onnx_fp32", fp32), ("onnx_int8", int8)):
        s = session(path, 8)
        embs[tag] = (run_onnx(s, xq.numpy()), run_onnx(s, xg.numpy()))
        s1 = session(path, 1)
        x1 = xq[:1].numpy()
        for _ in range(3):
            s1.run(None, {"pixels": x1})
        ts = []
        for i in range(15):
            t = time.perf_counter()
            s1.run(None, {"pixels": xq[i % len(xq)][None].numpy()})
            ts.append(time.perf_counter() - t)
        rep[f"{tag}_ms_per_photo_1_thread"] = round(float(np.median(ts) * 1000), 1)

    def cos(x, y):
        return (K.l2(x) * K.l2(y)).sum(1)

    both = lambda k: np.vstack(embs[k])  # noqa: E731
    c1 = cos(both("pytorch"), both("onnx_fp32"))
    c2 = cos(both("onnx_fp32"), both("onnx_int8"))
    rep["pytorch_vs_onnx_fp32"] = {"min_cosine": float(c1.min()), "max_abs_difference": float(np.abs(both("pytorch") - both("onnx_fp32")).max())}
    rep["onnx_fp32_vs_int8"] = {"mean_cosine": float(c2.mean()), "min_cosine": float(c2.min())}
    for k, (q, g) in embs.items():
        r = K.score(q, g, meta)
        rep[f"fold1_recall@1_{k}"] = r["recall@1"]
        rep[f"fold1_recall@5_{k}"] = r["recall@5"]
    # 8-bit weights shift each embedding a little (about 0.97 cosine for the as-published model too); recall is the real test
    rep["checks_passed"] = bool(c1.min() > 0.9999 and c2.mean() > 0.95 and c2.min() > 0.90)
    json.dump(rep, open(os.path.join(out_dir, f"{name}_export_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))
    print("EXPORT CHECKS", "PASSED" if rep["checks_passed"] else "FAILED")
    return 0 if rep["checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
