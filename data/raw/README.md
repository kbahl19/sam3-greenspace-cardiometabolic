# data/raw

| File | Rows | Source |
|---|---|---|
| sam3_tile_segmentation.csv | 31,785 tiles, 789 tracts | SAM3 coverage per 640 x 640 Google Static Maps tile (zoom 18) |
| places_2021_tract_outcomes.csv | 789 | CDC PLACES 2021 release, census tract GIS-friendly file (crude prevalence) |
| places_2022_tract_outcomes.csv | 789 | CDC PLACES 2022 release, same format |
| acs2018_tract_covariates.csv | 789 | U.S. Census Bureau ACS 2014-2018 5-year estimates (Census API; see `scripts/00_fetch_public_data.py` for table codes) |
| gazetteer2010_tract_land_area.csv | 789 | U.S. Census Bureau 2010 Gazetteer, census tracts |
| modis_ndvi_2019_tract.csv | 787 | MODIS NDVI (MOD13Q1, 250 m), 2019 annual mean per tract; missing for 74 tracts |
| tiger2010_cleveland_study_tracts.geojson | 175 | TIGER/Line 2010 tract boundaries for the Cleveland tracts (Figure 1B) |

Two tracts (20209042501, Kansas City KS, population 0; 26163518400, Detroit, median income suppressed) lack ACS covariates and are dropped in `01_build_dataset.py`, leaving 787 tracts and 31,723 tiles.
