from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pit_feature_store import Severity, SkewThresholds, detect_skew, ks_statistic, psi


@pytest.fixture
def frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    n = 2000
    off = pd.DataFrame(
        {
            "id": np.arange(n),
            "ts": pd.Timestamp("2025-01-01"),
            "amount": rng.gamma(3.0, 20.0, n),
            "count": rng.poisson(4, n).astype(float),
            "tier": rng.choice(["a", "b", "c"], n),
        }
    )
    return off, off.copy()


KEYS = ["id", "ts"]
FEATS = ["amount", "count", "tier"]


def test_identical_frames_are_clean(frames) -> None:
    off, on = frames
    report = detect_skew(off, on, FEATS, keys=KEYS)
    assert report.mode == "paired"
    assert report.n_matched == len(off)
    assert report.flagged() == []
    assert all(
        f.mismatch_rate == 0.0 and f.psi == pytest.approx(0.0, abs=1e-9) for f in report.features
    )


def test_float_noise_below_tolerance_is_not_skew(frames) -> None:
    off, on = frames
    on["amount"] = on["amount"] * (1 + 1e-9)
    assert detect_skew(off, on, FEATS, keys=KEYS).flagged() == []


def test_unit_bug_is_high_severity(frames) -> None:
    off, on = frames
    on["amount"] = on["amount"] * 100
    report = detect_skew(off, on, FEATS, keys=KEYS)
    assert report.flagged(Severity.HIGH) == ["amount"]
    assert report.get("amount").mismatch_rate == 1.0
    assert report.get("amount").ks == pytest.approx(1.0, abs=0.01)
    assert report.get("count").severity is Severity.OK


def test_null_fill_is_detected_as_null_mismatch(frames) -> None:
    off, on = frames
    off.loc[off.index[:300], "count"] = np.nan  # offline knows these are missing
    on["count"] = on["count"].fillna(0.0)  # serving silently defaults them to zero
    f = detect_skew(off, on, FEATS, keys=KEYS).get("count")
    assert f.null_mismatch_rate == pytest.approx(300 / 2000)
    assert f.severity is Severity.HIGH
    assert f.offline_null_rate == pytest.approx(0.15)
    assert f.online_null_rate == 0.0


def test_categorical_drift_is_detected(frames) -> None:
    off, on = frames
    on["tier"] = on["tier"].str.upper()
    f = detect_skew(off, on, FEATS, keys=KEYS).get("tier")
    assert f.severity is Severity.HIGH
    assert f.mean_offline is None and f.ks is None


def test_small_partial_mismatch_is_medium(frames) -> None:
    off, on = frames
    on.loc[on.index[:30], "count"] += 5  # 1.5% of rows
    f = detect_skew(off, on, FEATS, keys=KEYS).get("count")
    assert f.severity is Severity.MEDIUM
    assert 0.014 < f.mismatch_rate < 0.016


def test_unmatched_rows_are_reported(frames) -> None:
    off, on = frames
    on = on.iloc[:1500]
    report = detect_skew(off, on, FEATS, keys=KEYS)
    assert (report.n_offline, report.n_online, report.n_matched) == (2000, 1500, 1500)


def test_distribution_mode_without_keys(frames) -> None:
    off, on = frames
    rng = np.random.default_rng(1)
    on = on.sample(frac=1.0, random_state=1).reset_index(drop=True)
    clean = detect_skew(off, on, FEATS)
    assert clean.mode == "distribution" and clean.flagged() == []
    assert all(f.mismatch_rate is None for f in clean.features)
    shifted = on.copy()
    shifted["amount"] = shifted["amount"] + rng.normal(60, 5, len(shifted))
    assert detect_skew(off, shifted, FEATS).flagged(Severity.HIGH) == ["amount"]


def test_duplicate_keys_are_refused(frames) -> None:
    off, on = frames
    with pytest.raises(ValueError, match="uniquely"):
        detect_skew(off, pd.concat([on, on.iloc[:1]]), FEATS, keys=KEYS)


def test_missing_feature_column_is_refused(frames) -> None:
    off, on = frames
    with pytest.raises(KeyError):
        detect_skew(off, on.drop(columns=["amount"]), FEATS, keys=KEYS)


def test_thresholds_are_configurable(frames) -> None:
    off, on = frames
    on.loc[on.index[:30], "count"] += 5
    strict = SkewThresholds(mismatch_medium=0.001, mismatch_high=0.01)
    assert (
        detect_skew(off, on, FEATS, keys=KEYS, thresholds=strict).get("count").severity
        is Severity.HIGH
    )


def test_psi_and_ks_basics() -> None:
    a = pd.Series(np.linspace(0, 1, 1000))
    assert psi(a, a) == pytest.approx(0.0, abs=1e-9)
    assert psi(a, a + 5) > 1.0
    assert ks_statistic(a, a) == 0.0
    assert ks_statistic(a, a + 5) == 1.0
    assert ks_statistic(a, pd.Series([], dtype=float)) is None
    constant = pd.Series([3.0] * 50)
    assert psi(constant, constant) == pytest.approx(0.0, abs=1e-9)


def test_report_serialisation(frames) -> None:
    off, on = frames
    on["amount"] = on["amount"] * 2
    report = detect_skew(off, on, FEATS, keys=KEYS)
    d = report.to_dict()
    assert d["mode"] == "paired" and len(d["features"]) == 3
    md = report.to_markdown()
    assert "`amount`" in md and "high" in md
