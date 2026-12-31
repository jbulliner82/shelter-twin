"""Scan a folder for things that must not be published: keys and tokens, local paths, user names, e-mail addresses.

Usage: python -I src/scan_secrets.py FOLDER [--terms FILE] [--ids DATA_FOLDER]
With --ids, also looks for competition identifiers: every PetID, RescuerID and Pawpularity Id in the starter tables
under DATA_FOLDER (train and test), anywhere in any file, including inside photo file names such as "<PetID>-1.jpg".
Built-in patterns are generic. Personal words (a real name, a user name, a project name) are read, one per line, from
the --terms file, which is kept out of the repository; the Windows user name of whoever runs the scan is added.
Prints every hit as file:line and writes a count per pattern. Exit code 1 if anything was found.
"""
import os
import re
import sys

GENERIC = {
    "private key block": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "Kaggle key": r"KGAT_[A-Za-z0-9]{20,}|\"key\"\s*:\s*\"[0-9a-f]{32}\"",
    "GitHub token": r"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}",
    "OpenAI or Anthropic key": r"sk-[A-Za-z0-9_\-]{20,}",
    "AWS key": r"AKIA[0-9A-Z]{16}",
    "Hugging Face token": r"hf_[A-Za-z0-9]{30,}",
    "password or secret assignment": r"(?i)(password|passwd|secret|api[_-]?key|access[_-]?token)\s*[=:]\s*[\"'][^\"']{6,}[\"']",
    "Windows user folder": r"(?i)[A-Z]:[\\/]+Users[\\/]+[^\\/\s\"']+",
    "absolute Windows path": r"(?<![A-Za-z])[A-Z]:\\{1,2}[A-Za-z]",
    "e-mail address": r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}",
    "Kaggle key file": r"kaggle\.json",
}
SKIP_EXT = {".wasm", ".png", ".jpg", ".jpeg", ".onnx", ".bin", ".npy", ".npz", ".ico", ".pt"}


def main():
    sys.stdout.reconfigure(errors="replace")
    folder = sys.argv[1]
    terms = [os.environ.get("USERNAME", "")]
    if "--terms" in sys.argv:
        terms += [l.strip() for l in open(sys.argv[sys.argv.index("--terms") + 1], encoding="utf-8") if l.strip()]
    pats = {k: re.compile(v) for k, v in GENERIC.items()}
    for t in sorted({t for t in terms if t}):
        pats[f"personal word #{t[:2]}..."] = re.compile(r"(?i)(?<![A-Za-z])" + re.escape(t) + r"(?![a-z])")
    counts, files = {}, 0
    ids, id_files = set(), {}
    if "--ids" in sys.argv:
        import csv
        data = sys.argv[sys.argv.index("--ids") + 1]
        for rel_csv, cols in (("petfinder-adoption-prediction/train/train.csv", ("PetID", "RescuerID")), ("petfinder-adoption-prediction/test/test.csv", ("PetID", "RescuerID")),
                              ("petfinder-pawpularity-score/train.csv", ("Id",)), ("petfinder-pawpularity-score/test.csv", ("Id",))):
            with open(os.path.join(data, rel_csv), encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    ids.update(row[c] for c in cols)
        print(f"looking for {len(ids):,} competition identifiers")
    token = re.compile(r"[0-9a-f]{9,32}")
    for root, _, names in os.walk(folder):
        for n in names:
            p = os.path.join(root, n)
            rel = os.path.relpath(p, folder).replace("\\", "/")
            for k, rx in pats.items():          # file names too
                if rx.search(rel):
                    counts[k] = counts.get(k, 0) + 1
                    print(f"[{k}] FILE NAME {rel}")
            if os.path.splitext(n)[1].lower() in SKIP_EXT:
                continue
            files += 1
            try:
                text = open(p, encoding="utf-8", errors="replace").read()
            except OSError as e:
                print("could not read", rel, e)
                continue
            if ids:
                hit = [t for t in token.findall(text) if t in ids]
                if hit:
                    id_files[rel] = (len(hit), len(set(hit)))
            for i, line in enumerate(text.splitlines(), 1):
                for k, rx in pats.items():
                    m = rx.search(line)
                    if m:
                        counts[k] = counts.get(k, 0) + 1
                        a = max(0, m.start() - 40)
                        print(f"[{k}] {rel}:{i}: ...{line[a:m.end() + 40]}")
    print(f"\nscanned {files} text files under {folder}")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")
    if ids:
        print(f"competition identifiers: found in {len(id_files)} files")
        for rel, (n, u) in sorted(id_files.items()):
            print(f"  [starter identifier] {rel}: {n:,} occurrences, {u:,} distinct")
    print("CLEAN" if not counts and not id_files else "HITS FOUND")
    sys.exit(1 if counts or id_files else 0)


if __name__ == "__main__":
    main()
