"""Sensitivity analyses: land area, leave-one-city-out (Table S3), Conley SEs (S7), Moran's I, PLACES 2022 (S8),
and restricted exposures (S9)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from esda.moran import Moran
from libpysal.weights import KNN
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import (ENV, INTERACTION, OUTCOMES, TABLES, conley_se, fit_cr,
                          formula, haversine_km, load, webb_exact, zscore)

d = load()

# Sensitivity: adjustment for log tract land area
d["z_log_land_area"] = zscore(d["log_land_area_km2"])
rows = []
for oc in OUTCOMES:
    m = fit_cr(formula(oc, extra="z_log_land_area"), d)
    rows.append(dict(outcome=oc, beta=m.params[INTERACTION], se=m.bse[INTERACTION], p_asym=m.pvalues[INTERACTION]))
pd.DataFrame(rows).to_csv(TABLES / "sens_land_area.csv", index=False)

# Table S3: leave one city out (full-sample standardization retained)
rows = []
for oc in OUTCOMES:
    wb = webb_exact(d, formula(oc))
    rows.append(dict(sample=f"Full Sample (N={len(d)})", outcome=oc, beta=wb["b"], se=wb["se"],
                     p_asym=fit_cr(formula(oc), d).pvalues[INTERACTION], p_boot=wb["p_boot"]))
for city in sorted(d["city"].unique()):
    sub = d[d["city"] != city]
    for oc in OUTCOMES:
        wb = webb_exact(sub, formula(oc))
        rows.append(dict(sample=f"Excl. {city} (N={len(sub)}, {wb['G']} cities)", outcome=oc, beta=wb["b"], se=wb["se"],
                         p_asym=fit_cr(formula(oc), sub).pvalues[INTERACTION], p_boot=wb["p_boot"]))
pd.DataFrame(rows).to_csv(TABLES / "tableS3_leave_one_city_out.csv", index=False)

# Table S7: Conley standard errors, and residual Moran's I
D = haversine_km(d["latitude"].values, d["longitude"].values)
w = KNN.from_array(d[["longitude", "latitude"]].values, k=8)
w.transform = "r"
conley, moran = [], []
for oc in OUTCOMES:
    m = smf.ols(formula(oc), data=d).fit()
    for cut in (5, 10, 25, 50):
        se = conley_se(m, D, cut)[INTERACTION]
        t = m.params[INTERACTION] / se
        p = 2 * stats.t.sf(abs(t), m.df_resid)   # t reference distribution, n - k degrees of freedom
        conley.append(dict(outcome=oc, cutoff_km=cut, beta=m.params[INTERACTION], conley_se=se, p=p))
    for model, f in [("main_effects", formula(oc, interaction=False)), ("interaction", formula(oc))]:
        np.random.seed(20260801)
        mi = Moran(smf.ols(f, data=d).fit().resid.values, w, permutations=999)
        moran.append(dict(outcome=oc, model=model, moran_I=mi.I, p_sim_one_sided=mi.p_sim, permutations=999))
pd.DataFrame(conley).to_csv(TABLES / "tableS7_conley.csv", index=False)
pd.DataFrame(moran).to_csv(TABLES / "moran_residuals.csv", index=False)

# Table S8: PLACES 2022 outcomes
d22 = load(outcome_suffix="_2022")
rows = []
for oc in OUTCOMES:
    wb = webb_exact(d22, formula(oc))
    rows.append(dict(outcome=oc, beta=wb["b"], se=wb["se"], p_asym=fit_cr(formula(oc), d22).pvalues[INTERACTION],
                     p_boot=wb["p_boot"]))
pd.DataFrame(rows).to_csv(TABLES / "tableS8_places2022.csv", index=False)

# Table S9: exposures restricted to tiles with buildings or roads
db = d.copy()
for c in ENV:
    db[f"z_{c}"] = zscore(db[f"{c}_built"])
rows = []
for oc in OUTCOMES:
    wb = webb_exact(db, formula(oc))
    rows.append(dict(outcome=oc, beta=wb["b"], se=wb["se"], p_asym=fit_cr(formula(oc), db).pvalues[INTERACTION],
                     p_boot=wb["p_boot"]))
pd.DataFrame(rows).to_csv(TABLES / "tableS9_built_tiles.csv", index=False)
print("wrote sens_land_area, tableS3, tableS7, moran_residuals, tableS8, tableS9")
