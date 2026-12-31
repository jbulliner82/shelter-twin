"""Copy what should be public into repo-preview/ (a clean folder; nothing is created online).

Takes every file git knows about or would add, drops what is private or local-only, and adds LICENSE and NOTICE.
Never copies: data/, models/, site/model, site/gallery (starter photos and records), checkpoints.
Usage: python -I src/make_repo_preview.py
"""
import fnmatch
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "repo-preview")
EXCLUDE = [
    "results/STATUS.md",            # internal working log: local paths, who asked for what
    "results/rating_key.csv",       # answer key of the blind rating study
    "results/reviews/*",            # raw outside-review text naming the entrant; summarised in AI-USE-LOG.md
    "site-dev/*",                   # the local rating study page: local only (docs/RULES-READING.md)
    "START-RATING.bat", "START-SITE.bat",   # local helpers with this PC's paths
    "docs/WRITEUP-DRAFT.md", "docs/VIDEO-SCRIPT.md", "docs/RULES-READING.md",   # drafts and internal notes
    "src/test_start_files.mjs",     # tests the two local helpers above
    "results/finetune/dry_*/*", "results/finetune/*.log",   # dry runs and raw logs
    ".private-terms.txt", "kaggle-package/*", "repo-preview/*",
    "IMPORT-RATING-CODES.bat", "results/rating_codes.txt", "results/rating_key_open.csv",   # local helper with this PC's paths; raters' codes; study key
    "src/open_study/*", "results/outside/open_images_test_candidates.csv",   # study page names who collects codes; list carries authors' e-mail-style names
    "results/final/run.log", "share-study/*", "demo-site/*", "results/submission/*",
    # files that hold competition identifiers (PetID, RescuerID, photo file names); the rebuild makes them again locally
    "results/folds.csv", "results/folds_v2.csv", "results/photo_families.csv", "results/paw_folds.csv", "results/phash.csv",
    "results/pairs_fold0.csv", "results/pairs_fold1.csv", "results/cross_set_photo_matches.csv", "results/site_gallery_ids.csv",
]
NEVER = ("data/", "models/", "site/model/", "site/gallery/", "site-dev/queries/", "site-dev/gallery/", "results/emb/", "results/ratings/", "results/ratings-open/", "results/ratings-backup/", "results/screens/")
PHOTO_EXT = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp")


def main():
    files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    kept, dropped = [], []
    for f in sorted(files):
        if any(fnmatch.fnmatch(f, pat) for pat in EXCLUDE) or f.startswith(NEVER) or f.lower().endswith(PHOTO_EXT):
            dropped.append(f)
            continue
        os.makedirs(os.path.dirname(os.path.join(OUT, f)) or OUT, exist_ok=True)
        shutil.copyfile(os.path.join(ROOT, f), os.path.join(OUT, f))
        kept.append(f)
    total = sum(os.path.getsize(os.path.join(OUT, f)) for f in kept)
    by_top = {}
    for f in kept:
        top = f.split("/")[0] if "/" in f else "(top level)"
        n, b = by_top.get(top, (0, 0))
        by_top[top] = (n + 1, b + os.path.getsize(os.path.join(OUT, f)))
    print(f"kept {len(kept)} files, {total:,} bytes ({total / 1e6:.1f} MB); dropped {len(dropped)}")
    for top, (n, b) in sorted(by_top.items()):
        print(f"  {top:14s} {n:4d} files {b:12,d} bytes")
    print("dropped:", ", ".join(dropped))
    for must in ("LICENSE", "NOTICE", "README.md", "CREDITS.md", "LICENSES.md", "src/rebuild_all.py"):
        assert os.path.exists(os.path.join(OUT, must)), f"missing {must}"
    bad = [f for f in kept if f.lower().endswith(PHOTO_EXT + (".onnx", ".pt", ".npy", ".npz", ".bin"))]
    print("photos, models or arrays in the preview:", bad or "none")


if __name__ == "__main__":
    main()
