"""Rebuild the site's model and gallery on your own machine from the competition data.

Before running:
  1. Download the competition data yourself (it is not in this repository and must not be redistributed):
         kaggle competitions download -c petfinder-ai-fur-good
     and unzip it into data/ so that data/petfinder-adoption-prediction and data/petfinder-pawpularity-score exist.
  2. Put the Oxford-IIIT Pet images and annotations in data/outside/oxford_pets (used for testing only).
  3. Install: torch, torchvision, timm, onnx, onnxruntime, lightgbm, scikit-learn, pandas, pillow, imagehash.

Usage: python -I src/rebuild_all.py            run every step in order (about 45 minutes on a 16-core desktop)
       python -I src/rebuild_all.py --from 5   start again at step 5
results/folds_of_record.json (no identifiers) lets step 3 rebuild the exact split every number was measured on; it stops if the checksum differs. One step downloads DINOv2
(Apache 2.0) from Hugging Face and one downloads Open Images photos (CC BY 2.0, about 730 MB the first time).
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS = [
    ("data profile and photo hashes", ["src/profile_data.py"]),
    ("folds v1 (only used by the first baseline)", ["src/splits.py"]),
    ("leak-free folds: the folds of record, rebuilt and checked against a checksum", ["src/folds_v2.py"]),
    ("download DINOv2 ViT-S/14, export to ONNX, 8-bit copy", ["src/retrieval_eval.py", "dinov2_vits14"]),
    ("embed every adoption photo", ["src/embed_all.py"]),
    ("query and gallery pairs", ["src/hard_test.py"]),
    ("outside photos for the pet check (Open Images)", ["src/get_open_images.py"]),
    ("pet check, species guess, visitor-style test", ["src/visitor_and_petcheck.py"]),
    ("the look-alike layer", ["src/attr_head.py"]),
    ("site/model and site/gallery", ["src/build_site_data.py", "table+photo"]),
]


def main():
    for need in ("data/petfinder-adoption-prediction/train/train.csv", "data/petfinder-pawpularity-score/train.csv"):
        if not os.path.exists(os.path.join(ROOT, need)):
            sys.exit(f"missing {need}: download the competition data first (see the top of this file)")
    start = int(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 1
    for i, (what, args) in enumerate(STEPS, 1):
        if i < start:
            continue
        print(f"\n=== step {i} of {len(STEPS)}: {what} ===", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, "-I", "-W", "ignore"] + args, cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"step {i} failed (exit code {r.returncode}). Fix it, then: python -I src/rebuild_all.py --from {i}")
        print(f"step {i} done in {(time.time() - t0) / 60:.1f} minutes", flush=True)
    print("\nDone. Serve the site:  python -m http.server 8000 --directory site   then open http://localhost:8000/")


if __name__ == "__main__":
    main()
