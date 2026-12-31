"""Print the same-animal test results as a compact table from results/retrieval_results.json."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
r = json.load(open(os.path.join(ROOT, "results", "retrieval_results.json")))


def f(x, d=3):
    return "-" if x is None else f"{x:.{d}f}"


print("model | dim | f1 r@1 | f0 r@1 (ci) | f0 r@5 | f0 r@10 | f0 int8 r@1 | r@5 | r@10 | fp32 MB | int8 MB | kind | ms fp32 1t/4t | ms int8 1t/4t | f0 top5 Type/Color/Breed")
for k, e in r.items():
    if "fold0" not in e:
        print(k, "ERROR", e.get("error"))
        continue
    a, b, q = e["fold0"], e["fold1"], e.get("fold0_int8", {})
    print(" | ".join([
        k, str(e.get("embedding_size")), f(b["recall@1"]),
        f"{f(a['recall@1'])} ({f(a['recall@1_ci95'][0])}-{f(a['recall@1_ci95'][1])})", f(a["recall@5"]), f(a["recall@10"]),
        f(q.get("recall@1")), f(q.get("recall@5")), f(q.get("recall@10")),
        f(e.get("onnx_fp32_mb"), 1), f(e.get("onnx_int8_mb"), 1), str(e.get("int8_kind")),
        f"{f(e.get('ms_per_photo_fp32_1thread'), 1)}/{f(e.get('ms_per_photo_fp32_4threads'), 1)}",
        f"{f(e.get('ms_per_photo_int8_1thread'), 1)}/{f(e.get('ms_per_photo_int8_4threads'), 1)}",
        f"{f(a['top5_same_Type'])}/{f(a['top5_same_Color1'])}/{f(a['top5_same_Breed1'])}",
        f"f1 r@5 {f(b['recall@5'])} r@10 {f(b['recall@10'])}",
        "int8_error=" + str(e.get("int8_error")) if e.get("int8_error") else "", f"min {e.get('minutes')}"]))
a = r["colour_hist"]["fold0"]
print("chance fold0 Type/Color/Breed:", f(a["chance_same_Type"]), f(a["chance_same_Color1"]), f(a["chance_same_Breed1"]))
