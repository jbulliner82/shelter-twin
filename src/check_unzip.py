"""Compare a zip's entries with the extracted files (names and sizes), then print the folder tree."""
import collections
import os
import sys
import zipfile

data = sys.argv[1]
zpath = os.path.join(data, sys.argv[2]) if len(sys.argv) > 2 else None

if zpath and os.path.exists(zpath):
    bad = 0
    n = 0
    total = 0
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            n += 1
            total += info.file_size
            p = os.path.join(data, info.filename.replace("/", os.sep))
            if not os.path.isfile(p) or os.path.getsize(p) != info.file_size:
                bad += 1
                if bad <= 10:
                    print("MISMATCH", info.filename)
    print(f"zip entries: {n}, bytes: {total}, missing or wrong size: {bad}")

counts = collections.Counter()
sizes = collections.Counter()
exts = collections.defaultdict(collections.Counter)
for root, dirs, files in os.walk(data):
    rel = os.path.relpath(root, data)
    for f in files:
        if f.lower().endswith(".zip") and rel == ".":
            continue
        counts[rel] += 1
        sizes[rel] += os.path.getsize(os.path.join(root, f))
        exts[rel][os.path.splitext(f)[1].lower()] += 1
print("\nfolder | files | MB | types")
for rel in sorted(counts):
    print(f"{rel} | {counts[rel]} | {sizes[rel] / 1e6:.1f} | {dict(exts[rel])}")
print(f"TOTAL | {sum(counts.values())} | {sum(sizes.values()) / 1e6:.1f}")
print("\ntop-level files:")
for f in sorted(os.listdir(data)):
    p = os.path.join(data, f)
    if os.path.isfile(p):
        print(f"  {f}  {os.path.getsize(p) / 1e6:.2f} MB")
