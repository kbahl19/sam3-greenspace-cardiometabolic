"""Optional: rebuild the public-data extracts in data/raw/ from the original sources.

Needs a free Census API key in CENSUS_API_KEY and the CDC PLACES 2021 and 2022 census-tract files (GIS-friendly
format) from data.cdc.gov, passed as the two arguments.
"""
import io
import os
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
tiles = pd.read_csv(RAW / "sam3_tile_segmentation.csv", dtype={"TractFIPS": str})
fips = set(tiles["TractFIPS"])

# CDC PLACES outcomes (crude prevalence)
keep = ["StateAbbr", "CountyName", "TractFIPS", "CHD_CrudePrev", "STROKE_CrudePrev", "KIDNEY_CrudePrev"]
for path, out in zip(sys.argv[1:3], ["places_2021_tract_outcomes.csv", "places_2022_tract_outcomes.csv"]):
    p = pd.read_csv(path, dtype={"TractFIPS": str}, usecols=lambda c: c in keep)
    p["TractFIPS"] = p["TractFIPS"].str.zfill(11)
    p[p["TractFIPS"].isin(fips)][keep].to_csv(RAW / out, index=False)

# ACS 2014-2018 5-year covariates (Census API, all tracts in each study county)
VARS = ["B19013_001E", "B01002_001E", "B01003_001E", "B01001_002E", "B01001_001E", "B03002_004E", "B03002_012E",
        "B03002_001E", "B17001_001E", "B17001_002E", "B25003_003E", "B25003_001E", "B15003_001E"] + [f"B15003_{i:03d}E" for i in range(2, 17)]
key = os.environ["CENSUS_API_KEY"]
frames = []
for st, cty in sorted({(f[:2], f[2:5]) for f in fips}):
    j = requests.get("https://api.census.gov/data/2018/acs/acs5", timeout=60,
                     params={"get": ",".join(VARS), "for": "tract:*", "in": f"state:{st} county:{cty}", "key": key}).json()
    frames.append(pd.DataFrame(j[1:], columns=j[0]))
b = pd.concat(frames, ignore_index=True)
b["TractFIPS"] = b["state"] + b["county"] + b["tract"]
for c in VARS:
    b[c] = pd.to_numeric(b[c], errors="coerce").mask(lambda x: x < 0)  # negative values are suppression codes
acs = pd.DataFrame({
    "TractFIPS": b["TractFIPS"],
    "MedIncome": b["B19013_001E"],
    "MedAge": b["B01002_001E"],
    "TotalPop": b["B01003_001E"],
    "Pct_Male": 100 * b["B01001_002E"] / b["B01001_001E"],
    "Pct_NH_Black": 100 * b["B03002_004E"] / b["B03002_001E"],
    "Pct_Hispanic": 100 * b["B03002_012E"] / b["B03002_001E"],
    "Pct_Poverty": 100 * b["B17001_002E"] / b["B17001_001E"],
    "Pct_LessThanHS": 100 * b[[f"B15003_{i:03d}E" for i in range(2, 17)]].sum(axis=1) / b["B15003_001E"],
    "Pct_RenterOccupied": 100 * b["B25003_003E"] / b["B25003_001E"],
})
acs[acs["TractFIPS"].isin(fips)].sort_values("TractFIPS").to_csv(RAW / "acs2018_tract_covariates.csv", index=False)

# Tract land area: 2010 Census Gazetteer (2010 tract boundaries, which PLACES 2021 uses)
z = zipfile.ZipFile(io.BytesIO(requests.get(
    "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/Gaz_tracts_national.zip", timeout=180).content))
g = pd.read_csv(z.open(z.namelist()[0]), sep="\t", dtype={"GEOID": str}, encoding="latin-1")
g.columns = [c.strip() for c in g.columns]
g["TractFIPS"] = g["GEOID"].str.zfill(11)
g = g[g["TractFIPS"].isin(fips)].rename(columns={"ALAND": "ALAND_2010_m2", "AWATER": "AWATER_2010_m2"})
g[["TractFIPS", "ALAND_2010_m2", "AWATER_2010_m2"]].to_csv(RAW / "gazetteer2010_tract_land_area.csv", index=False)
print("refreshed public extracts in data/raw/")
