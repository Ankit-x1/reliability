"""Step 6: reconstruct the documented failure mechanisms from the measured variables.

The UCI description states how each failure mode was generated. Because the labels were
*generated* by these rules, matching them is a reconstruction check (does our feature
engineering and reading of the documentation reproduce the labels?), not independent
validation of a physical model.

* HDF, PWF, OSF: deterministic thresholds, so exact agreement is expected.
* TWF: UCI says the tool is replaced or fails at a randomly selected wear time between
  200 and 240 min. A wear window is therefore only a broad screening condition, not the
  mechanism itself.
"""
from __future__ import annotations

import pandas as pd

OSF_LIMIT = {"L": 11000, "M": 12000, "H": 13000}
TWF_WINDOW = (200, 240)


def rule_predictions(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["hdf"] = (df["temp_diff_k"] < 8.6) & (df["rpm"] < 1380)
    out["pwf"] = (df["power_w"] < 3500) | (df["power_w"] > 9000)
    out["osf"] = df["strain_min_nm"] > df["type"].astype(str).map(OSF_LIMIT)
    out["twf"] = df["tool_wear_min"].between(*TWF_WINDOW)      # screening window only
    return out.astype(int)


def rule_agreement(df: pd.DataFrame) -> pd.DataFrame:
    pred = rule_predictions(df)
    rows = []
    for mode in pred.columns:
        y, yhat = df[mode], pred[mode]
        tp = int(((y == 1) & (yhat == 1)).sum())
        fp = int(((y == 0) & (yhat == 1)).sum())
        fn = int(((y == 1) & (yhat == 0)).sum())
        rows.append({
            "mode": mode, "kind": "screening window" if mode == "twf" else "deterministic rule",
            "recorded": int(y.sum()), "rule_flags": int(yhat.sum()),
            "true_pos": tp, "false_pos": fp, "false_neg": fn,
            "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
        })
    return pd.DataFrame(rows).set_index("mode")


def twf_outside_window(df: pd.DataFrame) -> list[int]:
    """Tool-wear values of recorded TWF cases that fall outside the 200-240 min window."""
    m = (df["twf"] == 1) & ~df["tool_wear_min"].between(*TWF_WINDOW)
    return sorted(df.loc[m, "tool_wear_min"].astype(int).tolist())
