"""Models without the interaction term.

Table 2: fit of models M1-M5 (M1 built environment only, M2 socioeconomic covariates only, M3 both,
M4 adds city fixed effects, M5 uses a city random intercept instead).
Table 3: coefficients from M4, the primary model.
Tables S4 and S5: variance inflation factors, and results refit without % non-Hispanic Black.
Also the F-tests for adding the three environmental features, reported in the Results text.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import (ENV, INTERACTION, OUTCOMES, SES, TABLES, fit_cr,
                          formula, load, nakagawa_r2, ses_terms)

d = load()
TABLES.mkdir(parents=True, exist_ok=True)
env = "z_vegetation_pct + z_road_pct + z_building_pct"

# Table 2: model fit
rows = []
for oc in OUTCOMES:
    specs = {
        "M1: Built Environment Only": f"log_{oc} ~ {env}",
        "M2: Socioeconomic Only": f"log_{oc} ~ {ses_terms()}",
        "M3: Built Environment + SES": f"log_{oc} ~ {env} + {ses_terms()}",
        "M4: Env + SES + City Fixed Effects": formula(oc, interaction=False),
    }
    for name, f in specs.items():
        m = smf.ols(f, data=d).fit()
        rows.append(dict(outcome=oc, model=name, R2=m.rsquared, adj_R2=m.rsquared_adj, AIC=m.aic, BIC=m.bic))
    mm = smf.mixedlm(f"log_{oc} ~ {env} + {ses_terms()}", d, groups=d["city"]).fit(method="lbfgs", reml=False)
    r2m, r2c = nakagawa_r2(mm)
    rows.append(dict(outcome=oc, model="M5: Mixed Effects (City Random Intercept)", R2=r2m, adj_R2=np.nan,
                     AIC=mm.aic, BIC=mm.bic, R2_conditional=r2c))
pd.DataFrame(rows).to_csv(TABLES / "table2_model_fit.csv", index=False)

# Table 3: M4 coefficients (cluster-robust)
rows = []
for oc in OUTCOMES:
    m = fit_cr(formula(oc, interaction=False), d)
    for v in ENV + SES:
        t = f"z_{v}"
        rows.append(dict(outcome=oc, variable=v, beta=m.params[t], se=m.bse[t], p=m.pvalues[t]))
pd.DataFrame(rows).to_csv(TABLES / "table3_m4_coefficients.csv", index=False)

# Table S4: variance inflation factors
X = d[[f"z_{v}" for v in ENV + SES]].assign(const=1.0)
vif = [dict(variable=v, VIF=variance_inflation_factor(X.values, i)) for i, v in enumerate(ENV + SES)]
pd.DataFrame(vif).sort_values("VIF", ascending=False).to_csv(TABLES / "tableS4_vif.csv", index=False)

# Table S5: models refit without non-Hispanic Black
rows = []
for spec, ex in [("all_covariates", ()), ("without_NH_Black", ("Pct_NH_Black",))]:
    for oc in OUTCOMES:
        mi = fit_cr(formula(oc, exclude_ses=ex), d)
        rows.append(dict(model_version=spec, outcome=oc, term="veg_x_building", beta=mi.params[INTERACTION], p=mi.pvalues[INTERACTION]))
        mm = fit_cr(formula(oc, interaction=False, exclude_ses=ex), d)
        rows.append(dict(model_version=spec, outcome=oc, term="road", beta=mm.params["z_road_pct"], p=mm.pvalues["z_road_pct"]))
pd.DataFrame(rows).to_csv(TABLES / "tableS5_collinearity.csv", index=False)

# Results text: F-tests for adding the three environmental features (classical OLS)
rows = []
for oc in OUTCOMES:
    for label, base, full in [
        ("over_SES", f"log_{oc} ~ {ses_terms()}", f"log_{oc} ~ {env} + {ses_terms()}"),
        ("within_city", f"log_{oc} ~ {ses_terms()} + C(city)", formula(oc, interaction=False)),
    ]:
        m0, m1 = smf.ols(base, data=d).fit(), smf.ols(full, data=d).fit()
        F, p, df_diff = m1.compare_f_test(m0)
        rows.append(dict(outcome=oc, test=label, F=F, df_num=int(df_diff), df_den=int(m1.df_resid), p=p))
pd.DataFrame(rows).to_csv(TABLES / "results_text_block_ftests.csv", index=False)

# Results text: vegetation coefficient in M3 (classical SE)
rows = []
for oc in OUTCOMES:
    m = smf.ols(f"log_{oc} ~ {env} + {ses_terms()}", data=d).fit()
    rows.append(dict(outcome=oc, beta=m.params["z_vegetation_pct"], p=m.pvalues["z_vegetation_pct"]))
pd.DataFrame(rows).to_csv(TABLES / "results_text_m3_vegetation.csv", index=False)
print("wrote table2_model_fit, table3_m4_coefficients, tableS4_vif, tableS5_collinearity, results_text_block_ftests, results_text_m3_vegetation")
