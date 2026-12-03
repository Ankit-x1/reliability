"""Step 7: regression and predictive modelling.

Analysis in this file
---------------------
* Simple linear regression: torque on rotational speed (slope CI, R², residuals),
  plus a log-log fit testing H0: slope = -1 (a single constant-power curve)
* Logistic regression (statsmodels, full data, for INFERENCE):
    Model A: raw sensors + product type
    Model B: physics features (ΔT, rpm, power, power², strain) + product type
  Reported as odds ratios per 1 SD with 95% CIs, compared by AIC.
* Hold-out evaluation (for PREDICTION), leakage-free:
    1. stratified train/test split FIRST
    2. feature construction + scaling are pipeline steps fitted on training rows only
    3. decision threshold chosen on out-of-fold (5-fold CV) training predictions
    4. test set used exactly once
  Scaling is applied only in the logistic pipelines; the random forest does not need it.
Failure-mode flags (TWF, HDF, ...) are never predictors, because that would leak the answer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C

FEATURES_A = ["air_temp_k", "process_temp_k", "rpm", "torque_nm", "tool_wear_min"]
FEATURES_B = ["temp_diff_k", "rpm", "power_w", "power_sq", "strain_min_nm"]
RAW_INPUTS = ["air_temp_k", "process_temp_k", "rpm", "torque_nm", "tool_wear_min",
              "temp_diff_k", "power_w", "strain_min_nm", "type"]


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Build the model matrix. Any statistic it needs (power mean/SD for power²) is learned in fit()."""

    def __init__(self, feature_set: str = "physics"):
        self.feature_set = feature_set

    def fit(self, X: pd.DataFrame, y=None):
        self.power_mean_ = float(X["power_w"].mean())
        self.power_sd_ = float(X["power_w"].std())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        d = X.copy()
        d["power_sq"] = ((d["power_w"] - self.power_mean_) / self.power_sd_) ** 2
        cols = FEATURES_B if self.feature_set == "physics" else FEATURES_A
        out = d[cols].astype(float)
        t = d["type"].astype(str)
        out["type_M"] = (t == "M").astype(float)      # L is the baseline category
        out["type_H"] = (t == "H").astype(float)
        return out


# ---------------------------------------------------------------- linear regression
def torque_rpm_regression(df: pd.DataFrame) -> dict:
    fit = sm.OLS(df["torque_nm"], sm.add_constant(df["rpm"])).fit()
    lo, hi = fit.conf_int().loc["rpm"]

    fit_log = sm.OLS(np.log(df["torque_nm"].clip(lower=0.1)), sm.add_constant(np.log(df["rpm"]))).fit()
    b, se = fit_log.params["rpm"], fit_log.bse["rpm"]
    t_minus1 = (b + 1) / se
    return {
        "intercept": float(fit.params["const"]), "slope": float(fit.params["rpm"]),
        "slope_ci_low": float(lo), "slope_ci_high": float(hi),
        "slope_p": float(fit.pvalues["rpm"]), "r2": float(fit.rsquared),
        "residual_se": float(np.sqrt(fit.scale)),
        "loglog_slope": float(b), "loglog_slope_se": float(se), "loglog_r2": float(fit_log.rsquared),
        "loglog_t_vs_minus1": float(t_minus1),
        "loglog_p_vs_minus1": float(2 * stats.t.sf(abs(t_minus1), fit_log.df_resid)),
        "_fitted": fit.fittedvalues.to_numpy(), "_resid": fit.resid.to_numpy(),
    }


# ---------------------------------------------------------------- logistic regression (inference)
def logistic_inference(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Inference on the full dataset (no train/test split is needed for estimating effects)."""
    y = df["failure"]
    out, tables = {}, []
    for name, fset in [("A_raw", "raw"), ("B_physics", "physics")]:
        X = FeatureBuilder(fset).fit_transform(df[RAW_INPUTS])
        cont = [c for c in X.columns if not c.startswith("type_")]
        X[cont] = (X[cont] - X[cont].mean()) / X[cont].std()          # odds ratio per 1 SD
        fit = sm.Logit(y, sm.add_constant(X)).fit(disp=False, maxiter=200)
        ci = fit.conf_int()
        tables.append(pd.DataFrame({
            "model": name, "coef": fit.params, "se": fit.bse, "p": fit.pvalues,
            "odds_ratio": np.exp(fit.params),
            "or_ci_low": np.exp(ci[0]), "or_ci_high": np.exp(ci[1]),
        }).drop(index="const"))
        out[name] = {"aic": float(fit.aic), "pseudo_r2": float(fit.prsquared), "llr_p": float(fit.llr_pvalue)}
    table = pd.concat(tables)
    table.index.name = "term"
    return out, table


# ---------------------------------------------------------------- hold-out evaluation (prediction)
def make_models() -> dict[str, Pipeline]:
    return {
        "Logistic (raw sensors)": Pipeline([
            ("features", FeatureBuilder("raw")), ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000))]),
        "Logistic (physics features)": Pipeline([
            ("features", FeatureBuilder("physics")), ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000))]),
        "Random forest (benchmark)": Pipeline([
            ("features", FeatureBuilder("physics")),
            ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                             class_weight="balanced_subsample",
                                             random_state=C.RANDOM_STATE, n_jobs=-1))]),
    }


def split(df: pd.DataFrame):
    X, y = df[RAW_INPUTS], df["failure"].to_numpy()
    return train_test_split(X, y, test_size=C.TEST_SIZE, stratify=y, random_state=C.RANDOM_STATE)


def f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    pr, rc, th = precision_recall_curve(y_true, scores)
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
    return float(th[np.argmax(f1)])


def holdout_evaluation(df: pd.DataFrame) -> tuple[dict, dict]:
    X_tr, X_te, y_tr, y_te = split(df)
    cv = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    metrics, curves = {}, {}
    for name, pipe in make_models().items():
        # Threshold from out-of-fold predictions: each training row is scored by a model
        # that never saw it, and the test set is not involved at all.
        oof = cross_val_predict(clone(pipe), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        thr = f1_threshold(y_tr, oof)

        pipe.fit(X_tr, y_tr)
        p_te = pipe.predict_proba(X_te)[:, 1]
        yhat = (p_te >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, yhat, labels=[0, 1]).ravel()
        metrics[name] = {
            "roc_auc": float(roc_auc_score(y_te, p_te)),
            "avg_precision": float(average_precision_score(y_te, p_te)),
            "oof_roc_auc_train": float(roc_auc_score(y_tr, oof)),
            "threshold": thr, "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "recall": tp / (tp + fn), "precision": tp / (tp + fp) if tp + fp else 0.0,
        }
        fpr, tpr, _ = roc_curve(y_te, p_te)
        prec, rec, _ = precision_recall_curve(y_te, p_te)
        curves[name] = {"fpr": fpr, "tpr": tpr, "precision": prec, "recall": rec}
    metrics["_meta"] = {
        "train_size": int(len(y_tr)), "test_size": int(len(y_te)),
        "test_failures": int(y_te.sum()), "baseline_ap": float(y_te.mean()),
        "threshold_method": f"F1-maximising threshold on {C.CV_FOLDS}-fold out-of-fold training predictions",
    }
    return metrics, curves
