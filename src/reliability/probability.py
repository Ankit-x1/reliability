"""Step 3: probability.

Analysis in this file
---------------------
* Relative-frequency probabilities: P(F), P(F | type), P(mode | F)
* Law of total probability and Bayes' theorem: P(type | F) from P(F | type) and P(type)
* Joint and conditional probabilities of two "stress" events (top-10% torque, top-10% wear):
  - descriptive check P(A ∩ B) vs P(A)·P(B), plus a chi-square test of association
  - P(F | A), P(F | B), P(F | A ∩ B) with 95% Wilson intervals
* Discrete models for failures in blocks of n = 100 consecutive UDI-ordered operations:
  - Binomial(n, p) and its Poisson(λ = np) approximation
  - chi-square goodness of fit against the observed block counts
  - dispersion: Fano factor (var/mean) and observed variance / binomial variance
  - Geometric distribution as an independent-trial baseline (operations, not time)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .inference import proportion_ci


def basic_probabilities(df: pd.DataFrame) -> dict:
    p_f = df["failure"].mean()
    p_type = df["type"].value_counts(normalize=True).reindex(C.TYPE_ORDER)
    p_f_given_type = df.groupby("type", observed=True)["failure"].mean().reindex(C.TYPE_ORDER)

    # Law of total probability and Bayes: P(T | F) = P(F | T) P(T) / sum_T P(F | T) P(T)
    total = (p_f_given_type * p_type).sum()
    p_type_given_f_bayes = p_f_given_type * p_type / total
    p_type_given_f_empirical = (df.loc[df["failure"] == 1, "type"]
                                .value_counts(normalize=True).reindex(C.TYPE_ORDER))

    failed = df[df["failure"] == 1]
    return {
        "n": len(df),
        "p_failure": float(p_f),
        "p_type": {t: float(v) for t, v in p_type.items()},
        "p_failure_given_type": {t: float(v) for t, v in p_f_given_type.items()},
        "total_probability_check": float(total),
        "p_type_given_failure_bayes": {t: float(v) for t, v in p_type_given_f_bayes.items()},
        "p_type_given_failure_empirical": {t: float(v) for t, v in p_type_given_f_empirical.items()},
        "p_mode_given_failure": {C.MODE_NAMES[m]: float(failed[m].mean()) for m in C.MODES},
    }


def stress_events(df: pd.DataFrame, q: float = 0.90) -> dict:
    """A = torque in top (1-q), B = tool wear in top (1-q). How does failure risk combine?"""
    A = df["torque_nm"] >= df["torque_nm"].quantile(q)
    B = df["tool_wear_min"] >= df["tool_wear_min"].quantile(q)
    F = df["failure"] == 1

    # Association between the two stress events (2x2 table)
    chi2, p_assoc, _, _ = stats.chi2_contingency(pd.crosstab(A, B), correction=False)

    def cond(mask, name):
        ci = proportion_ci(int(F[mask].sum()), int(mask.sum()))
        return {f"p_F_given_{name}": ci["p_hat"], f"ci_{name}_low": ci["wilson_low"],
                f"ci_{name}_high": ci["wilson_high"], f"n_{name}": ci["n"], f"x_{name}": ci["x"]}

    out = {
        "quantile": q,
        "torque_threshold": float(df["torque_nm"].quantile(q)),
        "wear_threshold": float(df["tool_wear_min"].quantile(q)),
        "p_A": float(A.mean()), "p_B": float(B.mean()), "p_A_and_B": float((A & B).mean()),
        "p_A_times_p_B": float(A.mean() * B.mean()),
        "assoc_chi2": float(chi2), "assoc_p": float(p_assoc),
        "p_F": float(F.mean()),
    }
    for mask, name in [(A, "A"), (B, "B"), (A & B, "A_and_B"), (~A & ~B, "neither")]:
        out.update(cond(mask, name))
    return out


def risk_grid(df: pd.DataFrame, bins: int = 5) -> pd.DataFrame:
    """P(F) for each torque-quintile × tool-wear-quintile cell (for a heatmap)."""
    t = pd.qcut(df["torque_nm"], bins)
    w = pd.qcut(df["tool_wear_min"], bins)
    return df.groupby([t, w], observed=True)["failure"].mean().unstack()


def block_counts(failure: np.ndarray, n: int) -> np.ndarray:
    """Failures in consecutive, non-overlapping blocks of n rows (trailing remainder dropped)."""
    failure = np.asarray(failure)
    m = len(failure) // n
    return failure[: m * n].reshape(m, n).sum(axis=1)


def _pooled_gof(observed: np.ndarray, expected: np.ndarray, n_params: int) -> tuple[float, int, float]:
    """Chi-square GOF after pooling adjacent bins until each expected count is >= 5."""
    obs_p, exp_p, co, ce = [], [], 0, 0.0
    for o, e in zip(observed, expected):
        co += o; ce += e
        if ce >= 5:
            obs_p.append(co); exp_p.append(ce); co, ce = 0, 0.0
    if ce > 0 or co > 0:
        obs_p[-1] += co; exp_p[-1] += ce
    obs_p, exp_p = np.array(obs_p, float), np.array(exp_p, float)
    exp_p *= obs_p.sum() / exp_p.sum()
    df_ = len(obs_p) - 1 - n_params
    chi2 = float(((obs_p - exp_p) ** 2 / exp_p).sum())
    return chi2, df_, float(stats.chi2.sf(chi2, df_))


def batch_model(df: pd.DataFrame, n: int = C.BATCH_SIZE) -> tuple[dict, pd.DataFrame]:
    """Compare failures per block of n consecutive operations with Binomial / Poisson models."""
    p = float(df["failure"].mean())
    lam = n * p
    blocks = block_counts(df["failure"].to_numpy(), n)
    m = len(blocks)
    k_max = int(max(blocks.max(), stats.binom.ppf(0.9999, n, p)))
    k = np.arange(k_max + 1)
    observed = np.bincount(blocks, minlength=k_max + 1)
    exp_binom = m * stats.binom.pmf(k, n, p)
    table = pd.DataFrame({"k_failures": k, "observed_blocks": observed,
                          "binomial_expected": exp_binom,
                          "poisson_expected": m * stats.poisson.pmf(k, lam)})

    exp_gof = exp_binom.copy()
    exp_gof[-1] += m * stats.binom.sf(k_max, n, p)          # upper tail into last bin
    chi2, gof_df, gof_p = _pooled_gof(observed, exp_gof, n_params=1)   # p was estimated

    obs_var = float(blocks.var(ddof=1))
    binom_var = n * p * (1 - p)
    return {
        "block_size": n, "n_blocks": int(m), "p_hat": p,
        "binomial_mean": lam, "binomial_var": binom_var,
        "observed_mean": float(blocks.mean()), "observed_var": obs_var,
        "fano_factor": obs_var / float(blocks.mean()),           # var / mean
        "variance_ratio_binomial": obs_var / binom_var,           # observed var / binomial var
        "max_block_failures": int(blocks.max()),
        "blocks_with_10plus": int((blocks >= 10).sum()),
        "blocks_with_0_to_3": int((blocks <= 3).sum()),
        "p_zero_failures_binom": float(stats.binom.pmf(0, n, p)),
        "p_zero_failures_poisson": float(stats.poisson.pmf(0, lam)),
        "p_at_least_5_binom": float(stats.binom.sf(4, n, p)),
        "p_at_least_5_poisson": float(stats.poisson.sf(4, lam)),
        "p_at_least_5_observed": float((blocks >= 5).mean()),
        "gof_chi2": chi2, "gof_df": gof_df, "gof_p": gof_p,
        # Independent-trial baseline only: counts operations, says nothing about elapsed time
        "geometric_mean_ops_to_first_failure": 1 / p,
        "p_no_failure_in_20_ops": (1 - p) ** 20,
    }, table
