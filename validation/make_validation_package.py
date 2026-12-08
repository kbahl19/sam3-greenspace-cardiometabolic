"""Draw the 50-tile validation sample and extract its images and SAM3 masks.

Tiles are sampled at random from all 31,723 analyzed tiles, stratified by city in proportion to tile count,
with a fixed seed. Run from the repository root:
  python validation/make_validation_package.py <folder with the city tile archives> <masks.tar.gz> <out folder>
"""
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED, N = 20261109, 50
CLASSES = ["vegetation", "road", "building"]

zips, masks_tgz, out = (Path(a) for a in sys.argv[1:4])

tiles = pd.read_csv(ROOT / "data" / "raw" / "sam3_tile_segmentation.csv", dtype={"TractFIPS": str})
tracts = pd.read_csv(ROOT / "data" / "processed" / "tract_analytic_dataset.csv", dtype={"TractFIPS": str})
pop = (tiles[tiles["TractFIPS"].isin(tracts["TractFIPS"])]
       .sort_values(["city", "TractFIPS", "filename"]).reset_index(drop=True))
assert len(pop) == 31723, len(pop)

share = pop["city"].value_counts().sort_index() / len(pop) * N
alloc = np.floor(share).astype(int)
alloc[(share - alloc).sort_values(ascending=False).index[: N - alloc.sum()]] += 1
s = pd.concat([pop[pop["city"] == c].sample(n=int(k), random_state=SEED + i)
               for i, (c, k) in enumerate(alloc.items())])
s = s.sample(frac=1, random_state=SEED).reset_index(drop=True)  # labeling order
s.insert(0, "sample_id", [f"rv_{i + 1:02d}" for i in range(len(s))])

out.mkdir(parents=True, exist_ok=False)
for sub in ("images", "masks", "labels"):
    (out / sub).mkdir()
for city, g in s.groupby("city"):
    with zipfile.ZipFile(next(p for p in sorted(zips.glob("*.zip")) if city.split()[0] in p.stem)) as z:
        for r in g.itertuples():
            (out / "images" / f"{r.sample_id}.png").write_bytes(z.read(f"{r.TractFIPS}/{r.filename}"))
want = {f"/{r.TractFIPS}/{c}_{r.filename}": f"{r.sample_id}_{c}.png" for r in s.itertuples() for c in CLASSES}
with tarfile.open(masks_tgz) as tf:
    for m in tf:
        key = m.name[m.name.find("/", m.name.find("/") + 1):]  # drop "masks/<city folder>"
        if key in want:
            (out / "masks" / want[key]).write_bytes(tf.extractfile(m).read())
assert all((out / "masks" / v).exists() for v in want.values()), "missing SAM3 masks"

s.to_csv(out / "validation_sample.csv", index=False)
pd.DataFrame({"sample_id": s["sample_id"], "usable": "yes", "reason": ""}).to_csv(
    out / "tile_conditions.csv", index=False)

print(f"{len(s)} tiles | allocation {alloc.to_dict()}")
