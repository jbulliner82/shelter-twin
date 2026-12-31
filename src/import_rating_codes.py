"""Turn the result codes friends send back from the shared rating study into rating files.

Paste the codes (whole messages are fine, one or many) into results/rating_codes.txt, or give them as arguments.
Each good code becomes results/ratings-open/shelter-twin-open-<nickname>.csv, in the same columns as the local study,
ready for:  python -I src/score_ratings.py results/ratings-open results/rating_key_open.csv
A code is refused if its check letters do not fit, if it names a screen that nickname was never shown, repeats a
screen, or holds a value that cannot be. Nothing else is read from a code.
Usage: python -I src/import_rating_codes.py [codes or a text file] [--out folder]
"""
import datetime
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
PER_RATER = 40
B36 = "0123456789abcdefghijklmnopqrstuvwxyz"
CODE = re.compile(r"ST1\.([A-Za-z0-9_-]{1,20})\.([0-9a-z]{5,200})\.([0-9a-z]{7})(?![0-9a-z])")
A1, A2 = ["left", "right", "cant_tell"], ["left", "right", "neither"]
COLS = ["rater", "study", "trial", "query", "left", "right", "looks_more_alike", "would_sponsor", "seconds", "answered_at"]
M = 0xFFFFFFFF


def fnv(s):
    h = 0x811C9DC5
    for ch in s:
        h = ((h ^ ord(ch)) * 0x01000193) & M
    return h


def imul(a, b):
    return (a * b) & M


def mulberry(a):
    def rnd():
        nonlocal a
        a = (a + 0x6D2B79F5) & M
        t = a
        t = imul(t ^ (t >> 15), t | 1)
        t ^= (t + imul(t ^ (t >> 7), t | 61)) & M
        return ((t ^ (t >> 14)) & M) / 4294967296
    return rnd


def b36(n, width):
    s = ""
    for _ in range(width):
        s = B36[n % 36] + s
        n //= 36
    return s


def screens_for(study, trials, name):
    """The 40 screens the page shows this nickname (the same sum the page does)."""
    rnd, a = mulberry(fnv(study + ":" + name.lower())), list(trials)
    for i in range(len(a) - 1, 0, -1):
        j = int(rnd() * (i + 1))
        a[i], a[j] = a[j], a[i]
    return a[:PER_RATER]


def decode(match, study, trials):
    name, body, chk = match.groups()
    if b36(fnv(f"ST1.{name}.{body}"), 7) != chk:
        return None, "check letters do not fit (the code was cut short or changed)"
    if len(body) % 5 or len(body) // 5 > PER_RATER:
        return None, "wrong length"
    shown = {t[0]: t for t in screens_for(study, trials, name)}
    rows, seen = [], set()
    for k in range(0, len(body), 5):
        v, tenths = int(body[k:k + 3], 36), int(body[k + 3:k + 5], 36)
        t, rest = divmod(v, 18)
        flip, rest = divmod(rest, 9)
        a1, a2 = divmod(rest, 3)
        if t not in shown:
            return None, f"screen {t} was not one of this nickname's 40"
        if t in seen:
            return None, f"screen {t} appears twice"
        seen.add(t)
        _, q, c0, c1 = shown[t]
        rows.append({"rater": name, "study": study, "trial": t, "query": q, "left": c1 if flip else c0, "right": c0 if flip else c1,
                     "looks_more_alike": A1[a1], "would_sponsor": A2[a2], "seconds": f"{tenths / 10:.1f}", "answered_at": ""})
    return rows, None


def main():
    args = sys.argv[1:]
    out = os.path.join(RES, "ratings-open")
    if "--out" in args:
        out = args[args.index("--out") + 1]
        del args[args.index("--out"):args.index("--out") + 2]
    if not args:
        args = [os.path.join(RES, "rating_codes.txt")]
    text = ""
    for a in args:
        text += "\n" + (open(a, encoding="utf-8", errors="replace").read() if os.path.isfile(a) else a)
    spec = json.load(open(os.path.join(RES, "open_study_trials.json")))
    study, trials = spec["study"], [tuple(t) for t in spec["trials"]]
    found = list(CODE.finditer(text))
    if not found:
        print("No code found. A code starts with ST1. and has three dots in it.")
        return 1
    best, bad = {}, 0
    for m in found:
        rows, why = decode(m, study, trials)
        if rows is None:
            bad += 1
            print(f"REFUSED  {m.group(1)}: {why}")
        elif len(rows) > len(best.get(m.group(1).lower(), [])):
            best[m.group(1).lower()] = rows         # the same nickname twice: the longer code wins (they carried on)
    os.makedirs(out, exist_ok=True)
    now = datetime.datetime.now().isoformat(timespec="seconds")
    for rows in best.values():
        name = rows[0]["rater"]
        path = os.path.join(out, f"shelter-twin-open-{name}.csv")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(",".join(COLS) + "\n")
            for r in rows:
                r["answered_at"] = "imported " + now
                f.write(",".join(str(r[c]) for c in COLS) + "\n")
        print(f"ok       {name}: {len(rows)} answers -> {path}")
    print(f"{len(best)} rater(s) written, {bad} code(s) refused.")
    return 0 if best else 1


if __name__ == "__main__":
    sys.exit(main())
