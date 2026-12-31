"""Measure what the site costs to load and what the gallery's care lists are worth. Writes results/cost_sheet.json.
Usage: python -I src/cost_sheet.py"""
import gzip
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = os.path.join(ROOT, "site")
V = "vendor/onnxruntime-web-1.31.1/"
GROUPS = {
    "page (loaded on arrival)": ["index.html", "style.css", "app.js", "ledger.js", "rescuer.js", "favicon.svg", V + "ort.wasm.min.js"],
    "runtime (on first photo)": [V + "ort-wasm-simd-threaded.mjs", V + "ort-wasm-simd-threaded.wasm"],
    "model (on first photo)": ["model/dinov2_vits14_int8.onnx"],
    "gallery index (on first photo)": ["gallery/gallery.json", "prices.json", "gallery/embeddings.bin", "gallery/projection.bin",
                                       "gallery/petcheck.bin", "gallery/species.bin"],
}


def sizes(rel):
    data = open(os.path.join(SITE, rel), "rb").read()
    return len(data), len(gzip.compress(data, 6))


def main():
    out = {"files": {}, "groups": {}}
    for g, files in GROUPS.items():
        raw = gz = 0
        for f in files:
            r, z = sizes(f)
            out["files"][f] = {"bytes": r, "gzip_bytes": z}
            raw, gz = raw + r, gz + z
        out["groups"][g] = {"bytes": raw, "gzip_bytes": gz}
    photos = [os.path.getsize(os.path.join(SITE, "gallery", "photos", f)) for f in os.listdir(os.path.join(SITE, "gallery", "photos"))]
    out["photo_mean_bytes"] = sum(photos) / len(photos)
    out["groups"]["6 result photos (already compressed)"] = {"bytes": round(6 * out["photo_mean_bytes"]), "gzip_bytes": round(6 * out["photo_mean_bytes"])}
    out["first_visit_total"] = {k: sum(v[k] for v in out["groups"].values()) for k in ("bytes", "gzip_bytes")}
    g = json.load(open(os.path.join(SITE, "gallery", "gallery.json")))
    n = g["count"]
    out["per_animal_bytes"] = {"embedding_float32": 4 * g["dim"], "record_in_gallery_json": round(len(json.dumps(g["animals"], separators=(",", ":"))) / n),
                               "record_gzip": round(len(gzip.compress(json.dumps(g["animals"], separators=(",", ":")).encode())) / n),
                               "photo_only_when_shown": round(out["photo_mean_bytes"])}
    emb = open(os.path.join(SITE, "gallery", "embeddings.bin"), "rb").read()
    out["embeddings_gzip_ratio"] = len(gzip.compress(emb, 6)) / len(emb)

    # the gallery's estimated care lists (from the listing records; no rescuer has confirmed them), priced with site/prices.json
    prices = json.load(open(os.path.join(SITE, "prices.json")))
    p, FOOD_DAYS = prices["items"], prices["food_days"]
    items, lists = [], []
    freq = {"vaccination": 0, "deworming": 0, "sterilization": 0, "food": 0}
    for a in g["animals"]:
        sp, mine = a["species"], []
        for key, field in (("vaccination", "vaccinated"), ("deworming", "dewormed"), ("sterilization", "sterilized")):
            if a[field] == "no":
                mine.append(p[key][sp]); freq[key] += 1
        mine.append(round(p["food_per_day"][sp] * FOOD_DAYS)); freq["food"] += 1      # the same fixed number of days for every animal
        items += mine
        lists.append(sum(mine))
    out["care_lists"] = {"animals": n, "share_needing": {k: v / n for k, v in freq.items()}, "items_per_animal": len(items) / n,
                         "mean_item_price": sum(items) / len(items), "mean_whole_list": sum(lists) / n,
                         "gallery_total_need": sum(lists), "median_item_price": sorted(items)[len(items) // 2]}
    json.dump(out, open(os.path.join(ROOT, "results", "cost_sheet.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "files"}, indent=1))
    for f, v in out["files"].items():
        print(f"{f}: {v['bytes']:,} bytes, {v['gzip_bytes']:,} gzipped")


if __name__ == "__main__":
    main()
