import numpy as np
import pytest

from reliability import modeling


def test_feature_builder_learns_from_training_rows_only(df):
    X_tr, X_te, y_tr, y_te = modeling.split(df)
    fb = modeling.FeatureBuilder("physics").fit(X_tr)
    assert fb.power_mean_ == pytest.approx(X_tr["power_w"].mean())
    assert fb.power_mean_ != pytest.approx(df["power_w"].mean(), abs=1e-9)


def test_pipelines_fit_scaler_on_training_rows_only(df):
    X_tr, X_te, y_tr, _ = modeling.split(df)
    pipe = modeling.make_models()["Logistic (physics features)"].fit(X_tr, y_tr)
    feats = pipe.named_steps["features"].transform(X_tr)
    np.testing.assert_allclose(pipe.named_steps["scale"].mean_, feats.mean().to_numpy())


def test_split_is_stratified_and_disjoint(df):
    X_tr, X_te, y_tr, y_te = modeling.split(df)
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert abs(y_tr.mean() - y_te.mean()) < 0.002


def test_no_failure_mode_leakage():
    for col in ("twf", "hdf", "pwf", "osf", "rnf", "failure"):
        assert col not in modeling.RAW_INPUTS


def test_f1_threshold():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert modeling.f1_threshold(y, s) == pytest.approx(0.8)


def test_holdout_metrics_are_valid(df):
    metrics, _ = modeling.holdout_evaluation(df)
    meta = metrics.pop("_meta")
    assert meta["test_size"] == 3000
    for m in metrics.values():
        assert 0.5 < m["roc_auc"] <= 1 and 0 <= m["recall"] <= 1 and 0 <= m["precision"] <= 1
        assert m["tp"] + m["fn"] == meta["test_failures"]
