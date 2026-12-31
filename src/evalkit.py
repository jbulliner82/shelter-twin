"""Shared scoring for the same-animal test: recall with ranges, on the full set or a subset, and look-alike shares."""
import numpy as np
import pandas as pd

SEED = 2027


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def score(qe, ge, meta, mask=None, n_boot=2000):
    """Row i of qe and row i of ge are the same animal. The gallery is always the full ge.
    mask picks which queries are scored (None = all)."""
    sim = l2(np.asarray(qe, dtype=np.float32)) @ l2(np.asarray(ge, dtype=np.float32)).T
    n = len(sim)
    idx = np.arange(n) if mask is None else np.where(mask)[0]
    true = sim[idx, idx]
    rank = (sim[idx] > true[:, None]).sum(1)
    rng = np.random.RandomState(SEED)
    boot = rng.randint(0, len(idx), size=(n_boot, len(idx)))
    out = {"n_queries": int(len(idx)), "gallery": int(n)}
    for k in (1, 5, 10):
        hit = (rank < k).astype(float)
        b = hit[boot].mean(1)
        out[f"recall@{k}"] = float(hit.mean())
        out[f"recall@{k}_ci95"] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    s = sim[idx].copy()
    s[np.arange(len(idx)), idx] = -np.inf
    top = np.argpartition(-s, 5, axis=1)[:, :5]
    for col in ("Type", "Color1", "Breed1"):
        v = meta[col].to_numpy()
        out[f"top5_same_{col}"] = float((v[top] == v[idx][:, None]).mean())
        counts = pd.Series(v).value_counts()
        out[f"chance_same_{col}"] = float(((counts[v[idx]].to_numpy() - 1) / (n - 1)).mean())
    return out


def short(r):
    return (f"r@1 {r['recall@1']:.3f} ({r['recall@1_ci95'][0]:.3f}-{r['recall@1_ci95'][1]:.3f}) "
            f"r@5 {r['recall@5']:.3f} ({r['recall@5_ci95'][0]:.3f}-{r['recall@5_ci95'][1]:.3f}) "
            f"r@10 {r['recall@10']:.3f} ({r['recall@10_ci95'][0]:.3f}-{r['recall@10_ci95'][1]:.3f}) "
            f"n={r['n_queries']} same Type/Color1/Breed1 {r['top5_same_Type']:.3f}/{r['top5_same_Color1']:.3f}/{r['top5_same_Breed1']:.3f}")
