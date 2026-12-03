"""Step 5: estimation and hypothesis testing.

Analysis in this file
---------------------
* 95% confidence intervals for the failure proportion (Wald and Wilson), overall and by type
* 95% t-intervals for mean sensor values, failure vs. no failure
* Welch two-sample t-tests (failed vs. not) for every sensor and derived variable,
  with Cohen's d, a Mann-Whitney U check, and Bonferroni correction
* Levene test for equal variances (justifies Welch over pooled t)
* Chi-square test of independence: product type × failure
* Two-proportion z-test (two-sided, L vs H) and a 95% CI for p_L − p_H.
  Two-sided because the direction was not specified before looking at the data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C


def proportion_ci(x: int, n: int, alpha: float = C.ALPHA) -> dict:
    p = x / n
    z = stats.norm.ppf(1 - alpha / 2)
    wald_half = z * np.sqrt(p * (1 - p) / n)
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return {"x": int(x), "n": int(n), "p_hat": p,
            "wald_low": p - wald_half, "wald_high": p + wald_half,
            "wilson_low": centre - half, "wilson_high": centre + half}


def failure_rate_cis(df: pd.DataFrame) -> pd.DataFrame:
    rows = [{"group": "All", **proportion_ci(df["failure"].sum(), len(df))}]
    for t in C.TYPE_ORDER:
        s = df.loc[df["type"] == t, "failure"]
        rows.append({"group": t, **proportion_ci(s.sum(), len(s))})
    return pd.DataFrame(rows).set_index("group")


def mean_ci(x: np.ndarray, alpha: float = C.ALPHA) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    t = stats.t.ppf(1 - alpha / 2, len(x) - 1)
    return m, m - t * se, m + t * se


def group_comparisons(df: pd.DataFrame) -> pd.DataFrame:
    """H0: mu_fail = mu_ok   vs   H1: mu_fail != mu_ok   (for each variable)."""
    variables = C.SENSORS + C.DERIVED
    fail = df[df["failure"] == 1]
    ok = df[df["failure"] == 0]
    m = len(variables)
    rows = []
    for v in variables:
        a, b = fail[v].to_numpy(float), ok[v].to_numpy(float)
        mf, lf, hf = mean_ci(a)
        mo, lo, ho = mean_ci(b)
        welch = stats.ttest_ind(a, b, equal_var=False)
        lev = stats.levene(a, b)
        mw = stats.mannwhitneyu(a, b, alternative="two-sided")
        pooled_sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                            / (len(a) + len(b) - 2))
        rows.append({
            "variable": v,
            "mean_fail": mf, "ci_fail_low": lf, "ci_fail_high": hf,
            "mean_ok": mo, "ci_ok_low": lo, "ci_ok_high": ho,
            "diff": mf - mo,
            "welch_t": welch.statistic, "welch_df": welch.df, "welch_p": welch.pvalue,
            "welch_p_bonferroni": min(1.0, welch.pvalue * m),
            "levene_p": lev.pvalue,
            "mannwhitney_p": mw.pvalue,
            "cohens_d": (mf - mo) / pooled_sd,
            "significant": bool(welch.pvalue * m < C.ALPHA),
        })
    return pd.DataFrame(rows).set_index("variable")


def type_independence(df: pd.DataFrame) -> dict:
    table = pd.crosstab(df["type"], df["failure"])
    chi2, p, dof, expected = stats.chi2_contingency(table, correction=False)
    n = table.to_numpy().sum()
    cramers_v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))

    # Two-proportion z-test, H0: p_L = p_H vs H1: p_L != p_H (two-sided)
    xL, nL = df.loc[df["type"] == "L", "failure"].agg(["sum", "count"])
    xH, nH = df.loc[df["type"] == "H", "failure"].agg(["sum", "count"])
    pL, pH = xL / nL, xH / nH
    pp = (xL + xH) / (nL + nH)
    z = (pL - pH) / np.sqrt(pp * (1 - pp) * (1 / nL + 1 / nH))
    # 95% CI for p_L - p_H (unpooled standard error, the unpooled two-proportion standard error)
    se = np.sqrt(pL * (1 - pL) / nL + pH * (1 - pH) / nH)
    zc = stats.norm.ppf(1 - C.ALPHA / 2)
    return {
        "contingency": table.to_dict(),
        "chi2": float(chi2), "df": int(dof), "p": float(p),
        "min_expected": float(expected.min()), "cramers_v": float(cramers_v),
        "pL": float(pL), "pH": float(pH), "z_L_vs_H": float(z),
        "p_two_sided_L_vs_H": float(2 * stats.norm.sf(abs(z))),
        "diff_L_minus_H": float(pL - pH),
        "diff_ci_low": float(pL - pH - zc * se), "diff_ci_high": float(pL - pH + zc * se),
        "relative_risk_L_vs_H": float(pL / pH),
    }
