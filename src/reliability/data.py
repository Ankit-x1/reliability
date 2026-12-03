"""Step 1: load, validate, audit, and add engineered features.

Analysis in this file
---------------------
* Schema and range checks (raise ValueError, not assert, so checks survive `python -O`)
* Data-quality audit:
  - does `failure` agree with OR(failure-mode flags)?
  - observed product-type shares and failure-mode counts vs. the UCI description
* Derived physics features: temperature difference, mechanical power, strain
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


class DataValidationError(ValueError):
    """Raised when the input data does not match the expected schema or ranges."""


def load_raw(path=C.RAW_CSV) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_data.py")
    df = pd.read_csv(path, encoding="utf-8-sig")   # the file starts with a byte-order mark
    return df.rename(columns=C.RENAME)


def validate(df: pd.DataFrame) -> None:
    """Fail loudly if the data is not what we expect."""
    expected = set(C.RENAME.values())
    missing = expected - set(df.columns)
    if missing:
        raise DataValidationError(f"Missing columns: {sorted(missing)}")
    n_na = int(df[list(expected)].isna().sum().sum())
    if n_na:
        raise DataValidationError(f"{n_na} missing values found")
    if not df["udi"].is_unique:
        raise DataValidationError("Duplicate UDI values")
    unknown = set(df["type"]) - set(C.TYPE_ORDER)
    if unknown:
        raise DataValidationError(f"Unknown product types: {unknown}")
    checks = {
        "torque_nm": df["torque_nm"] >= 0,
        "rpm": df["rpm"] > 0,
        "tool_wear_min": df["tool_wear_min"] >= 0,
        "air_temp_k": df["air_temp_k"].between(250, 350),
        "process_temp_k": df["process_temp_k"].between(250, 350),
    }
    for col, ok in checks.items():
        if not ok.all():
            raise DataValidationError(f"{(~ok).sum()} out-of-range values in {col}")
    for col in ["failure", *C.MODES]:
        if not set(df[col].unique()) <= {0, 1}:
            raise DataValidationError(f"{col} is not binary")


def audit(df: pd.DataFrame) -> dict:
    """Document label inconsistencies and differences from the published dataset description."""
    any_mode = df[C.MODES].max(axis=1)
    type_share = df["type"].value_counts(normalize=True).reindex(C.TYPE_ORDER)
    mode_counts = df[C.MODES].sum()
    return {
        "failure_without_mode": int(((df["failure"] == 1) & (any_mode == 0)).sum()),
        "mode_without_failure": int(((df["failure"] == 0) & (any_mode == 1)).sum()),
        "mode_without_failure_breakdown": {
            m: int(((df["failure"] == 0) & (df[m] == 1)).sum()) for m in C.MODES},
        "multi_mode_failures": int((df[C.MODES].sum(axis=1) > 1).sum()),
        "type_share_observed": {t: float(type_share[t]) for t in C.TYPE_ORDER},
        "type_share_uci": C.UCI_TYPE_SHARE,
        "type_counts": {t: int((df["type"] == t).sum()) for t in C.TYPE_ORDER},
        "mode_counts_observed": {m: int(mode_counts[m]) for m in C.MODES},
        "mode_counts_uci": C.UCI_MODE_COUNTS,
    }


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["temp_diff_k"] = df["process_temp_k"] - df["air_temp_k"]
    df["power_w"] = df["torque_nm"] * df["rpm"] * 2 * np.pi / 60
    df["strain_min_nm"] = df["tool_wear_min"] * df["torque_nm"]
    df["type"] = pd.Categorical(df["type"], categories=C.TYPE_ORDER, ordered=True)
    df["failure_label"] = np.where(df["failure"] == 1, "Failure", "No failure")
    return df


def load_clean(save: bool = True) -> tuple[pd.DataFrame, dict]:
    """Full pipeline: raw -> validated -> audited -> engineered. Returns (df, audit)."""
    df = load_raw()
    validate(df)
    report = audit(df)
    df = add_features(df)
    # Decision: the original `failure` column is the response variable. Inconsistent rows
    # are documented in the audit and README; no labels are changed or deleted.
    if save:
        C.PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(C.PROCESSED_CSV, index=False)
    return df, report
