"""Build the tract-level analytic dataset (787 tracts) from the tile-level SAM3 output and public data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import ENV, PROCESSED, RAW, SES

PLACES_COLS = {"CHD_CrudePrev": "CHD", "STROKE_CrudePrev": "Stroke", "KIDNEY_CrudePrev": "CKD"}

tiles = pd.read_csv(RAW / "sam3_tile_segmentation.csv", dtype={"TractFIPS": str})

# Exposures: mean coverage over all tiles assigned to the tract
agg = tiles.groupby(["TractFIPS", "city"]).agg(
    n_tiles=("filename", "size"), **{c: (c, "mean") for c in ENV}
).reset_index()

# Table S9 exposures: mean over tiles with more than 0.5% building or road pixels (excludes 23.9% of tiles)
BUILT_THRESHOLD_PCT = 0.5
built = tiles[(tiles["building_pct"] > BUILT_THRESHOLD_PCT) | (tiles["road_pct"] > BUILT_THRESHOLD_PCT)]
agg_b = built.groupby("TractFIPS").agg(
    n_tiles_built=("filename", "size"), **{f"{c}_built": (c, "mean") for c in ENV}
).reset_index()

# Tract centroid for spatial analyses: mean of tile-center coordinates
cent = tiles.groupby("TractFIPS")[["latitude", "longitude"]].mean().reset_index()

p21 = pd.read_csv(RAW / "places_2021_tract_outcomes.csv", dtype={"TractFIPS": str}).rename(columns=PLACES_COLS)
p22 = pd.read_csv(RAW / "places_2022_tract_outcomes.csv", dtype={"TractFIPS": str}).rename(
    columns={k: f"{v}_2022" for k, v in PLACES_COLS.items()})
acs = pd.read_csv(RAW / "acs2018_tract_covariates.csv", dtype={"TractFIPS": str})
area = pd.read_csv(RAW / "gazetteer2010_tract_land_area.csv", dtype={"TractFIPS": str})

d = (agg.merge(agg_b, on="TractFIPS", how="left")
        .merge(cent, on="TractFIPS")
        .merge(p21[["TractFIPS", "CHD", "Stroke", "CKD"]], on="TractFIPS", how="left")
        .merge(p22[["TractFIPS", "CHD_2022", "Stroke_2022", "CKD_2022"]], on="TractFIPS", how="left")
        .merge(acs, on="TractFIPS", how="left")
        .merge(area[["TractFIPS", "ALAND_2010_m2"]], on="TractFIPS", how="left"))
assert len(d) == 789, len(d)

incomplete = d[["CHD", "Stroke", "CKD"] + SES].isna().any(axis=1)
print(f"tracts: {len(d)} | dropped for missing outcome/covariate: {incomplete.sum()} "
      f"{sorted(d.loc[incomplete, 'TractFIPS'])} "
      f"({int(d.loc[incomplete, 'n_tiles'].sum())} tiles)")
d = d[~incomplete].copy()

d["log_land_area_km2"] = np.log(d["ALAND_2010_m2"] / 1e6)
assert len(d) == 787 and d[["CHD_2022", "log_land_area_km2", "vegetation_pct_built"]].notna().all().all()

cols = (["TractFIPS", "city", "latitude", "longitude", "n_tiles", "n_tiles_built"]
        + ENV + [f"{c}_built" for c in ENV]
        + ["CHD", "Stroke", "CKD", "CHD_2022", "Stroke_2022", "CKD_2022"]
        + SES + ["ALAND_2010_m2", "log_land_area_km2"])
PROCESSED.mkdir(parents=True, exist_ok=True)
d[cols].sort_values(["city", "TractFIPS"]).to_csv(PROCESSED / "tract_analytic_dataset.csv", index=False)
print(f"wrote {len(d)} tracts, {int(d['n_tiles'].sum())} tiles -> data/processed/tract_analytic_dataset.csv")
