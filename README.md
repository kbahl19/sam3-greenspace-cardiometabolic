# Vegetation, Building Coverage, and Cardiometabolic Disease: A Satellite Image Segmentation Study in Seven U.S. Cities

Code and data for the paper:

> Bahl K, Zhang T, Ponnana SR, Dazard JE, Sirasapalli SK, Khraishah H, Dong W, Al-Kindi S, Deo SV, Rajagopalan S,
> Chen Z. Vegetation, Building Coverage, and Cardiometabolic Disease: A Satellite Image Segmentation Study in Seven U.S. Cities. Under review.

We used SAM3 to measure vegetation, road, and building coverage in 31,723 satellite image tiles from 787 census tracts
in seven U.S. cities, and related tract-level coverage to CDC PLACES prevalence of coronary heart disease, stroke, and
chronic kidney disease. Methods are described in the paper.

## Running the analysis

Requires Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

This rebuilds the analytic dataset from `data/raw/` and writes the tables to `outputs/tables/` and Figures 2, 3, S2,
and S3 to `outputs/figures/`. It takes about a minute.

Figures 1 and S1 show satellite imagery, which isn't included. If you have it, set `SATELLITE_IMAGERY_DIR` and
`VALIDATION_IMAGERY_DIR` before running (see `scripts/07_figures.py`).

## Files

```
data/raw/          input data (sources in data/raw/README.md)
data/processed/    analytic dataset and data dictionary
src/analysis.py    shared model and inference code
scripts/           analysis scripts, run in order by run_all.py
segmentation/      SAM3 segmentation script
validation/        segmentation validation: sampling, scoring, results
outputs/           tables and figures
```

| Paper | Script |
|---|---|
| Table 1, Table S6 | `05_descriptives_validation.py` |
| Tables 2, 3, S4, S5 | `02_main_models.py` |
| Tables S1, S2 | `03_interaction.py` |
| Tables S3, S7, S8, S9 | `04_sensitivity.py` |
| Table S10 | `06_ndvi_sensitivity.py` |
| All figures | `07_figures.py` |

## Data not included

The satellite imagery comes from Google Maps and can't be redistributed, so the imagery and the hand-corrected
validation masks are not included. The tile-level SAM3 output is included
(`data/raw/sam3_tile_segmentation.csv`), so all analyses run without the imagery.

Tiles were downloaded from the Google Static Maps API (satellite, zoom 18, 640 x 640 px; imagery circa 2019-2020).
The center of every tile is in the `latitude` and `longitude` columns of `sam3_tile_segmentation.csv`, so the same
locations can be requested again with your own API key, but Google serves current imagery, so new tiles will not
match ours exactly. `segmentation/sam3_segmentation.py` then reproduces the segmentation.

## License

Code: MIT. Data in `data/` and `outputs/`: CC BY 4.0. See `LICENSE`, `LICENSE-DATA.md`, and `CITATION.cff`.
