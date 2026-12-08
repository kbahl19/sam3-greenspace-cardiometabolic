"""Vegetation x building coverage interaction (Table S1), vegetation x income (Table S2), and values reported in the
Results text."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import (INTERACTION, OUTCOMES, TABLES, fit_cr, formula, load,
                          marginal_effects, ses_terms, webb_exact)

d = load()

# Table S1: vegetation x building coverage interaction
rows, models = [], {}
for oc in OUTCOMES:
    f = formula(oc)
    m = models[oc] = fit_cr(f, d)
    wb = webb_exact(d, f)
    lo, hi = marginal_effects(m, d)
    rows.append(dict(outcome=oc, beta=m.params[INTERACTION], se=m.bse[INTERACTION],
                     p_asym=m.pvalues[INTERACTION], p_boot=wb["p_boot"], n_bootstrap_draws=wb["draws"], n_cities=wb["G"],
                     veg_effect_bldg_p10=lo["me"], veg_effect_bldg_p10_lo=lo["lo"], veg_effect_bldg_p10_hi=lo["hi"],
                     veg_effect_bldg_p90=hi["me"], veg_effect_bldg_p90_lo=hi["lo"], veg_effect_bldg_p90_hi=hi["hi"]))
s1 = pd.DataFrame(rows)
s1["q_BH"] = multipletests(s1["p_boot"], method="fdr_bh")[1]   # Benjamini-Hochberg across the three outcomes
s1.to_csv(TABLES / "tableS1_interaction.csv", index=False)

# Results text: difference in vegetation slope between the 90th and 10th percentiles of building coverage
rows = []
gap = np.quantile(d["z_building_pct"], 0.90) - np.quantile(d["z_building_pct"], 0.10)
for oc, m in models.items():
    est, se = m.params[INTERACTION] * gap, m.bse[INTERACTION] * gap
    rows.append(dict(outcome=oc, slope_difference=est, slope_difference_lo=est - 1.96 * se, slope_difference_hi=est + 1.96 * se,
                     pct_change_per_sd_veg_at_bldg_p90=100 * (np.exp(marginal_effects(m, d)[1]["me"]) - 1)))
pd.DataFrame(rows).to_csv(TABLES / "results_text_slope_difference.csv", index=False)

# Results text: interaction in the random-intercept model (M5, REML)
rows = []
for oc in OUTCOMES:
    mm = smf.mixedlm(formula(oc, city_fe=False), d, groups=d["city"]).fit(reml=True)
    rows.append(dict(outcome=oc, beta=mm.params[INTERACTION], se=mm.bse[INTERACTION], p=mm.pvalues[INTERACTION],
                     converged=mm.converged))
pd.DataFrame(rows).to_csv(TABLES / "results_text_m5_interaction.csv", index=False)

# Table S2: income as an alternative moderator
rows = []
term = "z_vegetation_pct:z_MedIncome"
for oc in OUTCOMES:
    rhs = f"z_vegetation_pct + z_building_pct + z_road_pct + {ses_terms()} + C(city)"
    f_int = f"log_{oc} ~ z_vegetation_pct:z_MedIncome + {rhs}"
    m = fit_cr(f_int, d)
    ll1 = smf.ols(f_int, data=d).fit().llf
    ll0 = smf.ols(f"log_{oc} ~ {rhs}", data=d).fit().llf
    rows.append(dict(outcome=oc, beta=m.params[term], se=m.bse[term], p=m.pvalues[term],
                     p_likelihood_ratio=stats.chi2.sf(2 * (ll1 - ll0), 1)))
pd.DataFrame(rows).to_csv(TABLES / "tableS2_income_interaction.csv", index=False)
print("wrote tableS1_interaction, tableS2_income_interaction")
