import math

import numpy as np
import pandas as pd
import pytest

from reliability import inference, probability, rules


def test_total_probability_and_bayes(df):
    p = probability.basic_probabilities(df)
    assert p["total_probability_check"] == pytest.approx(p["p_failure"])
    for t in ("L", "M", "H"):
        assert p["p_type_given_failure_bayes"][t] == pytest.approx(p["p_type_given_failure_empirical"][t])


def test_block_counts():
    x = np.array([1, 0, 0, 1, 1, 1, 0])
    assert probability.block_counts(x, 3).tolist() == [1, 3]       # trailing row dropped


def test_dispersion_metrics_are_distinct_and_correct(df):
    s, _ = probability.batch_model(df)
    n, p = s["block_size"], s["p_hat"]
    assert s["binomial_var"] == pytest.approx(n * p * (1 - p))
    assert s["fano_factor"] == pytest.approx(s["observed_var"] / s["observed_mean"])
    assert s["variance_ratio_binomial"] == pytest.approx(s["observed_var"] / s["binomial_var"])
    assert s["variance_ratio_binomial"] != pytest.approx(s["fano_factor"])


def test_gof_p_is_finite_and_not_rounded_to_zero(df):
    s, _ = probability.batch_model(df)
    assert math.isfinite(s["gof_p"]) and 0 < s["gof_p"] < 1e-6
    assert s["gof_df"] >= 1


def test_binomial_data_passes_gof():
    rng = np.random.default_rng(0)
    sim = pd.DataFrame({"failure": rng.binomial(1, 0.034, 20_000)})
    s, _ = probability.batch_model(sim)
    assert s["gof_p"] > 0.01 and 0.6 < s["variance_ratio_binomial"] < 1.6


def test_stress_event_ci(df):
    s = probability.stress_events(df)
    assert (s["x_A_and_B"], s["n_A_and_B"]) == (63, 92)
    assert s["ci_A_and_B_low"] == pytest.approx(0.584, abs=0.002)
    assert s["ci_A_and_B_high"] == pytest.approx(0.771, abs=0.002)
    assert s["assoc_p"] == pytest.approx(0.153, abs=0.002)


def test_wilson_ci_bounds():
    ci = inference.proportion_ci(0, 50)
    assert ci["wilson_low"] == pytest.approx(0, abs=1e-12) and ci["wilson_high"] > 0   # Wald would give [0, 0]
    ci = inference.proportion_ci(339, 10_000)
    assert ci["wilson_low"] < ci["p_hat"] < ci["wilson_high"]


def test_two_proportion_ci_matches_test(df):
    t = inference.type_independence(df)
    assert t["diff_ci_low"] > 0                      # CI excludes 0 ...
    assert t["p_two_sided_L_vs_H"] < 0.05            # ... consistent with the test


def test_rules(df):
    agree = rules.rule_agreement(df)
    for mode in ("hdf", "pwf", "osf"):
        assert agree.loc[mode, "recall"] == 1.0 and agree.loc[mode, "precision"] == 1.0
    assert agree.loc["twf", "false_neg"] == 3
    assert rules.twf_outside_window(df) == [198, 246, 253]
