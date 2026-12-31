"""Prepare kaggle-package/ for a PRIVATE Kaggle run of the notebook. Uploads nothing.

kaggle-package/notebook/   shelter_twin.ipynb + kernel-metadata.json (private notebook, competition data attached)
kaggle-package/dataset/    our own small files + dataset-metadata.json (the upload command creates it private)
The Kaggle user name is not written here: both metadata files carry the word KAGGLE_USERNAME, replaced just before
upload by the first command in UPLOAD-COMMANDS.md.
Usage: python -I src/make_kaggle_package.py
"""
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "kaggle-package")
COMPETITION = "petfinder-ai-fur-good"
DATASET_FILES = [   # (source, name in the dataset, what it is)
    ("results/folds_of_record.json", "folds_of_record.json", "the folds of record with no identifier: fold digit per table row, tie-break list, checksums"),
    ("models/head/lookalike_head_seed0.npy", "lookalike_head_seed0.npy", "the trained look-alike layer, 384 x 384 numbers"),
    ("models/petcheck.npz", "petcheck.npz", "pet check and species guess: two small logistic-regression weight sets"),
    ("results/site_test.json", "site_test.json", "browser parity test result shown in section 7 (photo names replaced by labels)"),
]

COMMANDS = r"""# Upload commands (PowerShell). NOT RUN. Each one needs the account owner's yes.

Run from the project folder (the one that holds `kaggle-package`). Both uploads are PRIVATE:
the dataset because `datasets create` is private unless `--public` is given (it is not), the notebook because
its metadata says `"is_private": "true"`. Nothing here makes anything public.

1. Write the Kaggle user name into the two metadata files (reads only the name from the key file, prints nothing):

```powershell
$u = (Get-Content "$env:USERPROFILE\.kaggle\kaggle.json" -Raw | ConvertFrom-Json).username; Get-ChildItem kaggle-package -Recurse -Filter *-metadata.json | ForEach-Object { [IO.File]::WriteAllText($_.FullName, [IO.File]::ReadAllText($_.FullName).Replace('KAGGLE_USERNAME', $u)) }
```

2. Create the private dataset (4 small files, about 0.6 MB):

```powershell
python -m kaggle datasets create -p kaggle-package\dataset
```

3. Wait until it says "ready" (replace NAME with the Kaggle user name):

```powershell
python -m kaggle datasets status NAME/shelter-twin-small-files
```

4. Upload the private notebook and start one run (graphics card and internet on; internet is needed once, to fetch the
   published DINOv2 weights from Hugging Face). This uses some of the account's weekly graphics-card hours.

```powershell
python -m kaggle kernels push -p kaggle-package\notebook
```

5. Check the run, then fetch its output log:

```powershell
python -m kaggle kernels status NAME/shelter-twin-notebook
```

```powershell
python -m kaggle kernels output NAME/shelter-twin-notebook -p kaggle-package\run-output
```

If `python -m kaggle` is not found, use the Python that has the `kaggle` package installed (the project's own environment).

Not known until it runs there: whether the competition data mounts in the folder layout the notebook looks for (it
searches /kaggle/input for `petfinder-adoption-prediction`), and how long the embedding step takes on Kaggle's card.
To make either one public later is a separate decision and a separate command; do not add `--public`.
"""


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, "notebook")); os.makedirs(os.path.join(OUT, "dataset"))
    shutil.copyfile(os.path.join(ROOT, "notebooks", "shelter_twin.ipynb"), os.path.join(OUT, "notebook", "shelter_twin.ipynb"))
    json.dump({"id": "KAGGLE_USERNAME/shelter-twin-notebook", "title": "Shelter Twin notebook", "code_file": "shelter_twin.ipynb",
               "language": "python", "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
               "dataset_sources": ["KAGGLE_USERNAME/shelter-twin-small-files"], "competition_sources": [COMPETITION],
               "kernel_sources": [], "model_sources": []},
              open(os.path.join(OUT, "notebook", "kernel-metadata.json"), "w"), indent=2)
    for src, name, _ in DATASET_FILES:
        shutil.copyfile(os.path.join(ROOT, src), os.path.join(OUT, "dataset", name))
    json.dump({"title": "Shelter Twin small files", "id": "KAGGLE_USERNAME/shelter-twin-small-files", "licenses": [{"name": "other"}],
               "subtitle": "Fold files of record and small model files for the Shelter Twin notebook",
               "description": "PRIVATE. Our own derived files for the Shelter Twin notebook (PetFinder.my - AI Fur Good). No starter photo and no raw "
                              "starter table. Create with `kaggle datasets create` WITHOUT --public, which makes it private."},
              open(os.path.join(OUT, "dataset", "dataset-metadata.json"), "w"), indent=2)
    open(os.path.join(OUT, "UPLOAD-COMMANDS.md"), "w", encoding="utf-8").write(COMMANDS.replace(chr(92) * 2, chr(92)))
    print(f"{'file':52s} {'bytes':>10s}")
    total = 0
    for root, _, names in os.walk(OUT):
        for n in sorted(names):
            p = os.path.join(root, n); total += os.path.getsize(p)
            print(f"{os.path.relpath(p, OUT).replace(os.sep, '/'):52s} {os.path.getsize(p):10,d}")
    print(f"{'total':52s} {total:10,d}")
    for _, name, what in DATASET_FILES:
        print(f"  {name}: {what}")


if __name__ == "__main__":
    main()
