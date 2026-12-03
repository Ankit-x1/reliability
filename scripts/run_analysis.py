"""Run the full analysis pipeline end to end.

Usage:
    python scripts/run_analysis.py

Outputs:
    results/tables/*.csv     all numeric results
    results/figures/*.png    all figures
    results/summary.json     every number quoted in README.md and index.html
                             (full float precision; formatting happens in build_report.py)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from reliability import config as C  # noqa: E402
from reliability import (data, descriptive, distributions, inference,  # noqa: E402
                         modeling, plots, probability, rules)


def _save_table(df, name):
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLE_DIR / f"{name}.csv", float_format="%.6g")


def jsonable(obj):
    """Convert numpy types to JSON types WITHOUT rounding. Keys starting with '_' (arrays) are dropped,
    except '_meta'."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()
                if not str(k).startswith("_") or str(k) == "_meta"}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    return obj


def main() -> None:
    print("1/7  Loading, validating and auditing data")
    df, audit = data.load_clean()

    print("2/7  Descriptive statistics")
    modes = descriptive.mode_counts(df)
    corr = descriptive.correlations(df)
    for t, n in [(descriptive.summary_table(df), "descriptive_summary"),
                 (descriptive.group_table(df), "descriptive_by_failure"),
                 (modes, "failure_modes"), (descriptive.type_counts(df), "failure_by_type"),
                 (corr, "correlations")]:
        _save_table(t, n)

    print("3/7  Probability")
    basic = probability.basic_probabilities(df)
    stress = probability.stress_events(df)
    grid = probability.risk_grid(df)
    batch, batch_tbl = probability.batch_model(df)
    _save_table(batch_tbl.set_index("k_failures"), "block_counts_vs_binomial")
    _save_table(grid, "risk_grid_torque_wear")

    print("4/7  Distributions and CLT")
    nfits = distributions.normal_fits(df)
    _save_table(nfits, "normal_fits")
    rpm_fit = distributions.rpm_normal_vs_lognormal(df)
    wear_fit = distributions.tool_wear_uniform(df)
    tail = distributions.torque_tail(df)
    clt_info, clt_means = distributions.clt_demo(df)

    print("5/7  Estimation and hypothesis tests")
    rate_ci = inference.failure_rate_cis(df)
    comp = inference.group_comparisons(df)
    indep = inference.type_independence(df)
    _save_table(rate_ci, "failure_rate_ci")
    _save_table(comp, "hypothesis_tests_failed_vs_ok")

    print("6/7  Rule reconstruction, regression and models")
    rule_tbl = rules.rule_agreement(df)
    _save_table(rule_tbl, "rule_reconstruction")
    reg = modeling.torque_rpm_regression(df)
    logit_fit, logit_tbl = modeling.logistic_inference(df)
    _save_table(logit_tbl, "logistic_odds_ratios")
    metrics, curves = modeling.holdout_evaluation(df)

    print("7/7  Figures")
    plots.failure_modes(modes)
    plots.failure_rate_by_type(rate_ci)
    plots.distributions_by_failure(df)
    plots.operating_envelope(df)
    plots.risk_heatmap(grid)
    plots.batch_counts(batch_tbl, batch)
    plots.qq_plots(df)
    plots.clt(df, clt_means, clt_info)
    plots.effect_sizes(comp)
    plots.regression(df, reg)
    plots.odds_ratios(logit_tbl)
    plots.model_curves(curves, metrics)
    plots.correlation_heatmap(corr)

    summary = {
        "data": {"n": len(df), "failures": int(df["failure"].sum()), "audit": audit},
        "probability": basic,
        "stress_events": stress,
        "batch_model": batch,
        "distributions": {"normal_fits": nfits.reset_index().to_dict(orient="records"),
                          "rpm": rpm_fit, "tool_wear_uniform": wear_fit,
                          "torque_tail": tail, "clt": clt_info},
        "inference": {"failure_rate_ci": rate_ci.reset_index().to_dict(orient="records"),
                      "group_tests": comp.reset_index().to_dict(orient="records"),
                      "type_independence": {k: v for k, v in indep.items() if k != "contingency"}},
        "rules": rule_tbl.reset_index().to_dict(orient="records"),
        "twf_outside_window_wear": rules.twf_outside_window(df),
        "regression": reg,
        "logistic": {"fit": logit_fit, "odds_ratios": logit_tbl.reset_index().to_dict(orient="records")},
        "models": metrics,
    }
    C.SUMMARY_JSON.write_text(json.dumps(jsonable(summary), indent=2))

    print("\n========== KEY RESULTS ==========")
    print(f"P(failure) = {basic['p_failure']:.4f}  95% Wilson CI "
          f"[{rate_ci.loc['All', 'wilson_low']:.4f}, {rate_ci.loc['All', 'wilson_high']:.4f}]")
    print(f"P(F | A and B) = {stress['p_F_given_A_and_B']:.3f}  "
          f"[{stress['ci_A_and_B_low']:.3f}, {stress['ci_A_and_B_high']:.3f}]  n = {stress['n_A_and_B']}")
    print(f"Blocks: Fano = {batch['fano_factor']:.2f}, var/binomial var = {batch['variance_ratio_binomial']:.2f}, "
          f"GOF p = {batch['gof_p']:.2e}")
    for name in curves:
        m = metrics[name]
        print(f"{name:30s} AUC = {m['roc_auc']:.3f}  AP = {m['avg_precision']:.3f}  "
              f"recall = {m['recall']:.3f}  precision = {m['precision']:.3f}")
    print(f"\nWrote {C.SUMMARY_JSON.relative_to(C.ROOT)}, tables and figures.")


if __name__ == "__main__":
    main()
