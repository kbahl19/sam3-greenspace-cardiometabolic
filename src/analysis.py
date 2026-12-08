"""Model specification and inference routines shared by the analysis scripts."""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
DATASET = PROCESSED / "tract_analytic_dataset.csv"

OUTCOMES = ["CHD", "Stroke", "CKD"]
ENV = ["vegetation_pct", "road_pct", "building_pct"]
SES = [
    "MedIncome", "MedAge", "TotalPop", "Pct_Male", "Pct_NH_Black",
    "Pct_Hispanic", "Pct_Poverty", "Pct_LessThanHS", "Pct_RenterOccupied",
]
INTERACTION = "z_vegetation_pct:z_building_pct"

# Webb (2014) six-point weight distribution for the wild cluster bootstrap.
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def zscore(s):
    return (s - s.mean()) / s.std()


def load(path=DATASET, outcome_suffix=""):
    """Load the tract dataset, z-score predictors, and log-transform outcomes."""
    d = pd.read_csv(path, dtype={"TractFIPS": str})
    for c in ENV + SES:
        d[f"z_{c}"] = zscore(d[c])
    for oc in OUTCOMES:
        d[f"log_{oc}"] = np.log(d[f"{oc}{outcome_suffix}"])
    return d


def ses_terms(exclude=()):
    return " + ".join(f"z_{c}" for c in SES if c not in exclude)


def formula(outcome, interaction=True, city_fe=True, extra="", exclude_ses=()):
    env = "z_vegetation_pct * z_building_pct + z_road_pct" if interaction else \
        "z_vegetation_pct + z_road_pct + z_building_pct"
    rhs = f"{env} + {ses_terms(exclude_ses)}"
    if extra:
        rhs += f" + {extra}"
    if city_fe:
        rhs += " + C(city)"
    return f"log_{outcome} ~ {rhs}"


def fit_cr(f, d):
    """OLS with cluster-robust (CR1) standard errors clustered on city."""
    return smf.ols(f, data=d).fit(cov_type="cluster", cov_kwds={"groups": d["city"]})


def webb_exact(d, f_full, term=INTERACTION):
    """Wild cluster bootstrap-t with the null imposed and Webb six-point weights.

    All 6**G weight vectors are enumerated, so the p-value is exact. Two-sided: P(|t*| >= |t|).
    """
    d = d.reset_index(drop=True)
    f_null = f_full.replace("z_vegetation_pct * z_building_pct", "z_vegetation_pct + z_building_pct")
    y, X = patsy.dmatrices(f_full, d, return_type="dataframe")
    y0, X0 = patsy.dmatrices(f_null, d, return_type="dataframe")
    k = list(X.columns).index(term)
    Xv, yv = X.values, y.values.ravel()
    n, p = Xv.shape
    XtXi = np.linalg.pinv(Xv.T @ Xv)
    a = (XtXi @ Xv.T)[k]                      # beta_k = a @ y
    h = Xv @ XtXi[k]                          # score weights for coefficient k
    H = Xv @ XtXi @ Xv.T
    cities = d["city"].values
    groups = np.unique(cities)
    G = len(groups)
    Mg = (cities[:, None] == groups[None, :]).astype(float)   # n x G membership
    c = (G / (G - 1)) * ((n - 1) / (n - p))                   # CR1 correction

    b_obs = a @ yv
    e = yv - Xv @ (XtXi @ Xv.T @ yv)
    se_obs = np.sqrt(c * np.sum((Mg.T @ (h * e)) ** 2))
    t_obs = b_obs / se_obs

    b0 = np.linalg.lstsq(X0.values, y0.values.ravel(), rcond=None)[0]
    e0 = y0.values.ravel() - X0.values @ b0
    R = (np.eye(n) - H) @ (e0[:, None] * Mg)   # bootstrap residuals = R @ w
    u = (a * e0) @ Mg                          # bootstrap beta_k = u @ w (restricted fit has beta_k = 0)
    Q = Mg.T @ (h[:, None] * R)                # cluster scores = Q @ w

    count = 0
    total = 0
    W_all = np.array(list(itertools.product(range(6), repeat=G)), dtype=np.int8)
    for start in range(0, len(W_all), 50_000):
        W = WEBB[W_all[start:start + 50_000]].T          # G x B
        num = u @ W
        se = np.sqrt(c * np.sum((Q @ W) ** 2, axis=0))
        count += int(np.sum(np.abs(num / se) >= abs(t_obs) - 1e-12))
        total += W.shape[1]
    return {"b": b_obs, "se": se_obs, "t": t_obs,
            "p_asym": 2 * stats.norm.sf(abs(t_obs)),
            "p_boot": count / total, "draws": total, "G": G}


def marginal_effects(m, d, quantiles=(0.10, 0.90), exposure="z_vegetation_pct"):
    """Slope of the exposure at building-coverage percentiles, with CR1 delta-method 95% CIs."""
    term = f"{exposure}:z_building_pct"
    V = m.cov_params()
    out = []
    for q in quantiles:
        z = np.quantile(d["z_building_pct"], q)
        est = m.params[exposure] + m.params[term] * z
        var = (V.loc[exposure, exposure]
               + z ** 2 * V.loc[term, term]
               + 2 * z * V.loc[exposure, term])
        se = np.sqrt(var)
        out.append({"quantile": q, "z_building": z, "me": est, "lo": est - 1.96 * se, "hi": est + 1.96 * se})
    return out


def haversine_km(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    a = (np.sin((la[:, None] - la[None]) / 2) ** 2
         + np.cos(la[:, None]) * np.cos(la[None]) * np.sin((lo[:, None] - lo[None]) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def conley_se(m, D, cutoff_km):
    """Conley spatial HAC standard errors, uniform kernel (1 if distance <= cutoff)."""
    X = m.model.exog
    u = m.resid.values
    n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    W = (D <= cutoff_km).astype(float)
    V = XtXi @ (X.T @ (W * np.outer(u, u)) @ X) @ XtXi * n / (n - k)
    return pd.Series(np.sqrt(np.diag(V)), index=m.model.exog_names)


def nakagawa_r2(mm):
    """Marginal and conditional R2 (Nakagawa & Schielzeth 2013) for a random-intercept model."""
    fe_var = np.var(np.asarray(mm.model.exog) @ np.asarray(mm.fe_params))
    re_var = float(mm.cov_re.iloc[0, 0])
    total = fe_var + re_var + mm.scale
    return fe_var / total, (fe_var + re_var) / total
