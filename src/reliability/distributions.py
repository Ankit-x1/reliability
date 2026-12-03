"""Step 4: continuous distributions and sampling distributions.

Analysis in this file
---------------------
* Fit a normal distribution to each sensor. Check the fit with skewness, kurtosis,
  D'Agostino-Pearson (all n), and Shapiro-Wilk on a random subsample of 500.
  With n = 10,000 even negligible departures are "significant", so the subsample test
  is the more useful one. Failing to reject is consistent with normality but does not prove it.
* Compare normal vs. lognormal for right-skewed rotational speed (AIC)
* Tool wear vs. a uniform model: descriptive comparison of mean and SD, plus a binned
  chi-square goodness-of-fit test with df reduced for the 2 estimated endpoints.
  (A one-sample KS test is not used: the data are integer-valued and the endpoints
  are estimated from the same sample, so its p-value would be miscalibrated.)
* Use the fitted model: theoretical vs. empirical P(torque > 60 N·m)
* Central Limit Theorem demo: sampling distribution of mean rpm for n = 30
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C


def normal_fits(df: pd.DataFrame, cols=("air_temp_k", "process_temp_k", "rpm", "torque_nm")) -> pd.DataFrame:
    rng = np.random.default_rng(C.RANDOM_STATE)
    rows = []
    for c in cols:
        x = df[c].to_numpy(dtype=float)
        sub = rng.choice(x, size=500, replace=False)
        rows.append({
            "variable": c, "mean": x.mean(), "sd": x.std(ddof=1),
            "skewness": stats.skew(x), "excess_kurtosis": stats.kurtosis(x),
            "dagostino_p_full_n": stats.normaltest(x).pvalue,
            "shapiro_n500_p": stats.shapiro(sub).pvalue,
            "fail_to_reject_normal_n500": bool(stats.shapiro(sub).pvalue > C.ALPHA),
        })
    return pd.DataFrame(rows).set_index("variable")


def rpm_normal_vs_lognormal(df: pd.DataFrame) -> dict:
    x = df["rpm"].to_numpy(dtype=float)
    mu, sd = stats.norm.fit(x)
    s, loc, scale = stats.lognorm.fit(x, floc=0)
    aic_n = 2 * 2 - 2 * stats.norm.logpdf(x, mu, sd).sum()
    aic_l = 2 * 2 - 2 * stats.lognorm.logpdf(x, s, loc, scale).sum()
    return {"aic_normal": float(aic_n), "aic_lognormal": float(aic_l),
            "delta_aic": float(aic_n - aic_l),
            "better": "lognormal" if aic_l < aic_n else "normal",
            "skewness": float(stats.skew(x))}


def tool_wear_uniform(df: pd.DataFrame, n_bins: int = 10) -> dict:
    x = df["tool_wear_min"].to_numpy(dtype=int)
    a, b = int(x.min()), int(x.max())
    support = b - a + 1                                  # discrete uniform on {a, ..., b}
    edges = np.linspace(a, b + 1, n_bins + 1).round().astype(int)
    observed = np.array([((x >= lo) & (x < hi)).sum() for lo, hi in zip(edges[:-1], edges[1:])])
    expected = len(x) * np.diff(edges) / support
    chi2 = float(((observed - expected) ** 2 / expected).sum())
    dof = n_bins - 1 - 2                                 # a and b estimated from the data
    return {
        "a": a, "b": b, "n_bins": n_bins,
        "uniform_mean": (a + b) / 2, "observed_mean": float(x.mean()),
        "uniform_sd": float(np.sqrt((support**2 - 1) / 12)), "observed_sd": float(x.std(ddof=1)),
        "chi2": chi2, "df": dof, "p": float(stats.chi2.sf(chi2, dof)),
        "share_above_200": float((x > 200).mean()),
    }


def torque_tail(df: pd.DataFrame, threshold: float = 60.0) -> dict:
    x = df["torque_nm"]
    mu, sd = x.mean(), x.std(ddof=1)
    z = (threshold - mu) / sd
    return {"threshold": threshold, "mean": float(mu), "sd": float(sd), "z": float(z),
            "p_normal_model": float(stats.norm.sf(z)),
            "p_empirical": float((x > threshold).mean()),
            "p_failure_given_above": float(df.loc[x > threshold, "failure"].mean()),
            "p_failure_given_below": float(df.loc[x <= threshold, "failure"].mean())}


def clt_demo(df: pd.DataFrame, col: str = "rpm", n: int = 30, reps: int = 5000) -> tuple[dict, np.ndarray]:
    rng = np.random.default_rng(C.RANDOM_STATE)
    x = df[col].to_numpy(dtype=float)
    means = rng.choice(x, size=(reps, n), replace=True).mean(axis=1)
    return {
        "variable": col, "n": n, "reps": reps,
        "population_mean": float(x.mean()), "population_skew": float(stats.skew(x)),
        "theoretical_se": float(x.std(ddof=0) / np.sqrt(n)),
        "simulated_mean_of_means": float(means.mean()),
        "simulated_se": float(means.std(ddof=1)),
        "skew_of_means": float(stats.skew(means)),
    }, means
