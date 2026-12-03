"""Step 2: descriptive statistics.

Analysis in this file
---------------------
* Summary statistics for each sensor/derived variable (mean, SD, quartiles, skewness, CV)
* Group means and SDs: failure vs. no failure
* Failure counts by failure mode and by product type
* Pearson correlation matrix
"""
from __future__ import annotations

import pandas as pd

from . import config as C

VARS = C.SENSORS + C.DERIVED


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df[VARS]
    out = pd.DataFrame({
        "mean": d.mean(), "sd": d.std(ddof=1), "min": d.min(),
        "q1": d.quantile(0.25), "median": d.median(), "q3": d.quantile(0.75),
        "max": d.max(), "skewness": d.skew(), "cv_pct": 100 * d.std() / d.mean(),
    })
    out.index.name = "variable"
    return out


def group_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("failure_label")[VARS].agg(["mean", "std"]).T.unstack()
    g.columns = [f"{grp}_{stat}" for grp, stat in g.columns]
    g.index.name = "variable"
    return g


def mode_counts(df: pd.DataFrame) -> pd.DataFrame:
    counts = df[C.MODES].sum().rename("count").to_frame()
    counts["mode"] = [C.MODE_NAMES[m] for m in counts.index]
    counts["share_of_failures_pct"] = 100 * counts["count"] / df["failure"].sum()
    return counts.sort_values("count", ascending=False)


def type_counts(df: pd.DataFrame) -> pd.DataFrame:
    t = df.groupby("type", observed=True)["failure"].agg(n="count", failures="sum")
    t["rate_pct"] = 100 * t["failures"] / t["n"]
    return t


def correlations(df: pd.DataFrame) -> pd.DataFrame:
    return df[VARS + ["failure"]].corr()
