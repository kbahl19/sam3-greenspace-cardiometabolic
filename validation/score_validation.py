"""Score SAM3 against the reference masks for the 50 validation tiles.

  python validation/score_validation.py <sample folder>

Pooled IoU per class is the sum of intersections over the sum of unions across tiles. Tile-level IoU is
undefined (left missing) when a class is absent from both masks. 95% CIs are from 2,000 bootstrap resamples
of tiles.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

P = Path(sys.argv[1])
CLASSES = ["vegetation", "road", "building"]
B, SEED = 2000, 20261102


def mask(path):
    a = np.asarray(Image.open(path).convert("RGBA"))
    return a[..., 3] > 127 if a[..., 3].min() < 255 else a[..., :3].max(-1) > 127


s = pd.read_csv(P / "validation_sample.csv", dtype={"TractFIPS": str})
cond = pd.read_csv(P / "tile_conditions.csv").set_index("sample_id")
missing = [f"{t}_{c}" for t in s.sample_id for c in CLASSES if not (P / "labels" / f"{t}_{c}.png").exists()]
assert not missing, f"{len(missing)} label masks missing, e.g. {missing[:3]}"

rows = []
for t in s.sample_id:
    for c in CLASSES:
        r, m = mask(P / "labels" / f"{t}_{c}.png"), mask(P / "masks" / f"{t}_{c}.png")
        rows.append({"sample_id": t, "class": c, "intersection_px": int((r & m).sum()), "union_px": int((r | m).sum()),
                     "ref_pct": 100 * r.mean(), "sam3_pct": 100 * m.mean()})
d = pd.DataFrame(rows).merge(cond, left_on="sample_id", right_index=True)
d["iou"] = np.where(d["union_px"] > 0, d["intersection_px"] / d["union_px"], np.nan)
d["abs_error_pct_points"] = (d["ref_pct"] - d["sam3_pct"]).abs()
d["zero_detection"] = (d["ref_pct"] > 0) & (d["sam3_pct"] == 0)
out = P / "results"
out.mkdir(exist_ok=True)
d.to_csv(out / "per_tile_class.csv", index=False)

u = d[d["usable"].fillna("yes") == "yes"]
ids = u["sample_id"].unique()
rng = np.random.default_rng(SEED)
boots = [rng.choice(ids, len(ids)) for _ in range(B)]
grp = {k: g for k, g in u.groupby(["sample_id", "class"])}


def stats(g):
    union = g["union_px"].sum()
    return {"pooled_iou": g["intersection_px"].sum() / union if union else np.nan,
            "mean_iou": g["iou"].mean(),
            "mean_abs_error_pct_points": g["abs_error_pct_points"].mean()}


res = []
for c in CLASSES:
    g = u[u["class"] == c]
    row = {"class": c, "n_tiles": len(g), "n_class_present": int(g["iou"].notna().sum()),
           "zero_detection_tiles": int(g["zero_detection"].sum()), **stats(g)}
    bs = [stats(pd.concat([grp[(t, c)] for t in b])) for b in boots]
    for k in ["pooled_iou", "mean_iou", "mean_abs_error_pct_points"]:
        row[f"{k}_lo"], row[f"{k}_hi"] = np.nanpercentile([x[k] for x in bs], [2.5, 97.5])
    res.append(row)
R = pd.DataFrame(res)
R.to_csv(out / "summary_by_class.csv", index=False)
summary = dict(tiles=int(s.shape[0]), not_usable=int((cond["usable"] == "no").sum()),
               zero_detection=u[u["zero_detection"]][["sample_id", "class", "ref_pct", "sam3_pct"]].to_dict("records"))
json.dump(summary, open(out / "summary.json", "w"), indent=1, default=float)
print(R.round(3).to_string(index=False))
print(json.dumps(summary, indent=1, default=float))
