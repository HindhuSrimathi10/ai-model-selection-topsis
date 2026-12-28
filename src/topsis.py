"""
topsis.py - TOPSIS ranking for AI model selection.

Criteria expected in the DataFrame:
  accuracy   (higher better)
  cost       (lower better)   monthly USD
  latency    (lower better)   seconds
  reliability(higher better)  0-1
"""
import numpy as np
import pandas as pd

CRITERIA = ["accuracy", "cost", "latency", "reliability"]
BENEFIT  = {"accuracy": True, "cost": False, "latency": False, "reliability": True}


def apply_constraints(df, max_cost=None, min_accuracy=None,
                      max_latency=None, min_reliability=None):
    """Drop models that violate a hard business constraint."""
    out = df.copy()
    if max_cost is not None:        out = out[out.cost <= max_cost]
    if min_accuracy is not None:    out = out[out.accuracy >= min_accuracy]
    if max_latency is not None:     out = out[out.latency <= max_latency]
    if min_reliability is not None: out = out[out.reliability >= min_reliability]
    return out.reset_index(drop=True)


def topsis(df, weights=None):
    """Return df with closeness coefficient and rank (1 = best)."""
    if weights is None:
        weights = {c: 1/len(CRITERIA) for c in CRITERIA}

    mat = df[CRITERIA].astype(float).to_numpy()
    w = np.array([weights[c] for c in CRITERIA], dtype=float)
    w = w / w.sum()

    # 1. vector normalisation
    norm = mat / np.sqrt((mat**2).sum(axis=0) + 1e-12)
    # 2. weighted matrix
    v = norm * w
    # 3. ideal best / worst
    best, worst = [], []
    for j, c in enumerate(CRITERIA):
        if BENEFIT[c]:
            best.append(v[:, j].max()); worst.append(v[:, j].min())
        else:
            best.append(v[:, j].min()); worst.append(v[:, j].max())
    best, worst = np.array(best), np.array(worst)
    # 4. distances
    d_best  = np.sqrt(((v - best)**2).sum(axis=1))
    d_worst = np.sqrt(((v - worst)**2).sum(axis=1))
    # 5. closeness
    score = d_worst / (d_best + d_worst + 1e-12)

    out = df.copy()
    out["topsis_score"] = score.round(4)
    out["rank"] = out["topsis_score"].rank(ascending=False, method="min").astype(int)
    return out.sort_values("rank").reset_index(drop=True)


if __name__ == "__main__":
    demo = pd.DataFrame({
        "model": ["A", "B", "C", "D"],
        "accuracy": [0.88, 0.82, 0.91, 0.75],
        "cost":     [420,   150,   610,   90],
        "latency":  [2.4,   0.9,   3.1,   0.6],
        "reliability": [0.98, 0.95, 0.99, 0.90],
    })
    print(topsis(demo))
