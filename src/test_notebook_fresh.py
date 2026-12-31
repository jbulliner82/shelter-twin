"""Test the notebook's "nothing saved" paths here, as a stand-in for a fresh Kaggle session. PROCESSOR ONLY.

1. Folder search on a made-up Kaggle layout.
2. Photo hashes, duplicate families and folds rebuilt from the competition data in an empty working folder; must match
   the checksum of the folds of record. Timed.
3. The embedding step on 96 photos with nothing saved; must equal the saved embeddings.
The graphics card is hidden three ways before anything else is imported, and the test fails if the notebook reports
any device other than "cpu". Usage: python -I src/test_notebook_fresh.py [--threads N]
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"          # 1: no card visible to this process or its children
import contextlib, io, json, shutil, sys, tempfile, time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

torch.cuda.is_available = lambda: False            # 2: whatever the driver says, the answer is no
assert torch.cuda.device_count() == 0, "a graphics card is visible: refusing to run"   # 3: and check

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "models", "hf_cache"))
os.environ["HF_HUB_OFFLINE"] = "1"


def main():
    threads = int(sys.argv[sys.argv.index("--threads") + 1]) if "--threads" in sys.argv else None
    nb = json.load(open(os.path.join(ROOT, "notebooks", "shelter_twin.ipynb")))
    src = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    env = {"__name__": "nbtest"}
    os.chdir(os.path.join(ROOT, "notebooks"))
    exec(src[0], env)
    report = {}

    t = tempfile.mkdtemp()
    os.makedirs(os.path.join(t, "competitions", "petfinder-ai-fur-good", "petfinder-adoption-prediction"))
    os.makedirs(os.path.join(t, "datasets", "someone", "shelter-twin-small-files"))
    open(os.path.join(t, "datasets", "someone", "shelter-twin-small-files", "lookalike_head_seed0.npy"), "w").close()
    report["folder_search"] = [os.path.relpath(env["find_dir"](t, m), t).replace(os.sep, "/") for m in ("petfinder-adoption-prediction", "lookalike_head_seed0.npy")]
    shutil.rmtree(t)

    work = tempfile.mkdtemp()
    env["WORK"], env["EXTRA"] = work, None
    exec(src[1], env)
    if threads:
        real_count = os.cpu_count
        os.cpu_count = lambda: threads
    t0 = time.time()
    exec(src[2], env)
    report["folds_from_scratch"] = {"seconds": round(time.time() - t0, 1), "threads": threads or os.cpu_count(),
                                    "same_as_saved_folds_of_record": bool((env["folds"].fold.to_numpy() == pd.read_csv(os.path.join(ROOT, "results", "folds_v2.csv")).fold.to_numpy()).all())}
    t0 = time.time()
    exec(src[2], env)                              # second time: the session's saved copy
    report["folds_second_time_seconds"] = round(time.time() - t0, 1)
    if threads:
        os.cpu_count = real_count

    defs = src[3].split("def photo_features")[0].split("SIZE = 224")[1]
    exec("import time\nSIZE = 224" + defs, env)
    real = env["IMG_DIR"]
    files = sorted(os.listdir(real))[:96]
    t = tempfile.mkdtemp(); os.makedirs(os.path.join(t, "img"))
    for f in files:
        shutil.copyfile(os.path.join(real, f), os.path.join(t, "img", f))
    env["IMG_DIR"], env["WORK"] = os.path.join(t, "img"), os.path.join(t, "work")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        e, names = env["train_embeddings"]()
    said = buf.getvalue().strip()
    assert " on cpu " in said, f"the notebook did not report the processor: {said}"
    ref = np.load(os.path.join(ROOT, "results", "emb", "dinov2_fp32_train.npy"), mmap_mode="r")
    rf = pd.read_csv(os.path.join(ROOT, "results", "emb", "dinov2_fp32_train_files.csv")).file
    r = np.asarray(ref[pd.Series(np.arange(len(rf)), index=rf.to_numpy())[list(names)].to_numpy()])
    cos = (e * r).sum(1) / np.linalg.norm(e, axis=1) / np.linalg.norm(r, axis=1)
    report["embedding_step"] = {"notebook_said": said, "photos": int(len(e)), "min_cosine_with_saved": round(float(cos.min()), 6)}
    shutil.rmtree(t, ignore_errors=True); shutil.rmtree(work, ignore_errors=True)
    print(json.dumps(report, indent=1))
    json.dump(report, open(os.path.join(ROOT, "results", "notebook_fresh_test.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
