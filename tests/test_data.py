import numpy as np
import pytest

from reliability import data


def test_shape_and_no_missing(df):
    assert len(df) == 10_000
    assert df.isna().sum().sum() == 0


def test_power_feature_is_physical(df):
    r = df.iloc[0]
    assert r["power_w"] == pytest.approx(r["torque_nm"] * r["rpm"] * 2 * np.pi / 60)


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.drop(columns="torque_nm"), "Missing columns"),
    (lambda d: d.assign(torque_nm=-1.0), "out-of-range"),
    (lambda d: d.assign(type="X"), "Unknown product types"),
    (lambda d: d.assign(failure=2), "not binary"),
    (lambda d: d.assign(udi=1), "Duplicate"),
])
def test_validation_rejects_bad_data(raw, mutate, message):
    with pytest.raises(data.DataValidationError, match=message):
        data.validate(mutate(raw.copy()))


def test_audit_documents_known_discrepancies(raw):
    a = data.audit(raw)
    assert a["failure_without_mode"] == 9
    assert a["mode_without_failure"] == 18
    assert a["type_counts"] == {"L": 6000, "M": 2997, "H": 1003}
    assert a["mode_counts_observed"]["rnf"] == 19 and a["mode_counts_uci"]["rnf"] == 5
