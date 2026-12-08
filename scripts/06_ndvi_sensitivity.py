"""Table S10: MODIS NDVI (2019 annual mean) compared with SAM3 vegetation, and the interaction model refit with NDVI."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import ENV, OUTCOMES, RAW, SES, TABLES, fit_cr, formula, load, marginal_effects, webb_exact, zscore

d = load().merge(pd.read_csv(RAW / "modis_ndvi_2019_tract.csv", dtype={"TractFIPS": str}), on="TractFIPS", how="left")
s = d[d["ndvi_2019_mean"].notna()].copy()
for c in ENV + SES:
    s[f"z_{c}"] = zscore(s[c])
s["z_ndvi"] = zscore(s["ndvi_2019_mean"])

# Table S10a: correlation of NDVI with SAM3 vegetation


def within(x):
    return x - s.groupby("city")[x.name].transform("mean")


rows = [dict(group="All tracts", n=len(s), pearson_r=stats.pearsonr(s.ndvi_2019_mean, s.vegetation_pct)[0],
             spearman_rho=stats.spearmanr(s.ndvi_2019_mean, s.vegetation_pct)[0])]
rows.append(dict(group="Within city (city-demeaned)", n=len(s),
                 pearson_r=np.corrcoef(within(s.ndvi_2019_mean), within(s.vegetation_pct))[0, 1], spearman_rho=np.nan))
for c, g in s.groupby("city"):
    rows.append(dict(group=c, n=len(g), pearson_r=stats.pearsonr(g.ndvi_2019_mean, g.vegetation_pct)[0],
                     spearman_rho=stats.spearmanr(g.ndvi_2019_mean, g.vegetation_pct)[0]))
pd.DataFrame(rows).to_csv(TABLES / "tableS10a_ndvi_correlation.csv", index=False)

# Table S10b: interaction models with NDVI in place of SAM3 vegetation
rows = []
for oc in OUTCOMES:
    for exp, label in [("vegetation_pct", "SAM3 vegetation"), ("ndvi", "MODIS NDVI")]:
        main = fit_cr(formula(oc, interaction=False).replace("z_vegetation_pct", f"z_{exp}"), s)
        f_int = formula(oc).replace("z_vegetation_pct", f"z_{exp}")
        term = f"z_{exp}:z_building_pct"
        m = fit_cr(f_int, s)
        wb = webb_exact(s, f_int, term=term)
        out = dict(outcome=oc, exposure=label, n=len(s), veg_beta=main.params[f"z_{exp}"], veg_se=main.bse[f"z_{exp}"],
                   veg_p=main.pvalues[f"z_{exp}"], interaction_beta=m.params[term], interaction_se=m.bse[term],
                   interaction_p_asym=m.pvalues[term], interaction_p_boot=wb["p_boot"])
        for lab, me in zip(["p10", "p90"], marginal_effects(m, s, exposure=f"z_{exp}")):
            out.update({f"veg_effect_bldg_{lab}": me["me"], f"veg_effect_bldg_{lab}_lo": me["lo"],
                        f"veg_effect_bldg_{lab}_hi": me["hi"]})
        rows.append(out)
pd.DataFrame(rows).to_csv(TABLES / "tableS10b_ndvi_models.csv", index=False)
print(f"wrote tableS10a_ndvi_correlation, tableS10b_ndvi_models (n = {len(s)} tracts with NDVI)")
