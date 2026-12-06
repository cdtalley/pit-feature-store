from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pit_feature_store import JoinError, OfflineStore, verify_point_in_time
from pit_feature_store import joins as joins_module

from .conftest import spine_of

ENGINES = ["duckdb", "pandas"]


@pytest.mark.parametrize("engine", ENGINES)
def test_picks_latest_value_at_or_before_prediction_time(store: OfflineStore, engine) -> None:
    spine = spine_of((1, "2025-01-09"), (1, "2025-01-08"), (1, "2025-01-20"), (1, "2025-01-01"))
    got = store.get_historical_features(spine, ["usage:logins"], engine=engine)
    # exact timestamp match is inclusive; the Jan 15 row is invisible on Jan 9
    assert got["usage__logins"].tolist() == [20, 20, 30, 10]


@pytest.mark.parametrize("engine", ENGINES)
def test_never_returns_a_future_value(store: OfflineStore, engine) -> None:
    spine = spine_of((1, "2024-12-31"), (2, "2025-01-09"))
    got = store.get_historical_features(spine, ["usage:logins"], engine=engine)
    assert got["usage__logins"].isna().all()  # entity 2 first appears Jan 10; entity 1 Jan 1


@pytest.mark.parametrize("engine", ENGINES)
def test_ttl_expires_stale_values(store: OfflineStore, engine) -> None:
    # entity 1's last row before Jan 30 is Jan 15; ttl is 10 days
    spine = spine_of((1, "2025-01-25"), (1, "2025-01-26"))
    got = store.get_historical_features(spine, ["usage:logins"], engine=engine)
    assert got["usage__logins"].iloc[0] == 30  # exactly 10 days old: still valid
    assert pd.isna(got["usage__logins"].iloc[1])
    assert pd.isna(got["usage___feature_ts"].iloc[1])


@pytest.mark.parametrize("engine", ENGINES)
def test_late_arriving_rows_are_invisible_until_they_arrive(store: OfflineStore, engine) -> None:
    spine = spine_of((1, "2025-01-25"), (1, "2025-02-10"))
    got = store.get_historical_features(spine, ["billing:failed", "billing:plan"], engine=engine)
    # the Jan 20 invoice was true on Jan 25 but only ingested on Feb 5
    assert got["billing__failed"].tolist() == [0, 3]
    assert got["billing__plan"].tolist() == ["basic", "pro"]


@pytest.mark.parametrize("engine", ENGINES)
def test_ignoring_arrival_time_leaks_the_late_row(store: OfflineStore, engine) -> None:
    spine = spine_of((1, "2025-01-25"))
    got = store.get_historical_features(
        spine, ["billing:failed"], engine=engine, use_created_ts=False
    )
    assert got["billing__failed"].tolist() == [3]


def test_retraining_set_is_reproducible_after_late_data_lands(
    store: OfflineStore, billing_rows: pd.DataFrame
) -> None:
    spine = spine_of((1, "2025-01-25"), (1, "2025-02-01"))
    before = store.get_historical_features(spine, ["billing"])
    late = pd.DataFrame(
        {
            "customer_id": [1],
            "invoice_ts": pd.to_datetime(["2025-01-24"]),
            "ingested_ts": pd.to_datetime(["2025-03-01"]),
            "failed": [9],
            "plan": ["team"],
        }
    )
    store.ingest("billing", late)
    after = store.get_historical_features(spine, ["billing"])
    pd.testing.assert_frame_equal(before, after)


@pytest.mark.parametrize("engine", ENGINES)
def test_preserves_spine_order_duplicates_and_extra_columns(store: OfflineStore, engine) -> None:
    spine = spine_of((2, "2025-01-11"), (1, "2025-01-09"), (2, "2025-01-11"))
    spine["label"] = [1, 0, 1]
    spine.index = [10, 20, 30]
    got = store.get_historical_features(spine, ["usage:logins"], engine=engine)
    assert list(got.index) == [10, 20, 30]
    assert got["label"].tolist() == [1, 0, 1]
    assert got["usage__logins"].tolist() == [99, 20, 99]


@pytest.mark.parametrize("engine", ENGINES)
def test_composite_entity_keys(engine) -> None:
    from datetime import timedelta

    from pit_feature_store import FeatureRegistry, FeatureView

    reg = FeatureRegistry()
    reg.register(
        FeatureView("m", ("acct", "region"), ("score",), timestamp_col="ts", ttl=timedelta(days=30))
    )
    s = OfflineStore(reg)
    s.ingest(
        "m",
        pd.DataFrame(
            {
                "acct": [1, 1],
                "region": ["us", "eu"],
                "ts": pd.to_datetime(["2025-01-01", "2025-01-02"]),
                "score": [1.0, 2.0],
            }
        ),
    )
    spine = pd.DataFrame(
        {
            "acct": [1, 1],
            "region": ["eu", "us"],
            "event_timestamp": pd.to_datetime(["2025-01-05"] * 2),
        }
    )
    got = s.get_historical_features(spine, ["m:score"], engine=engine)
    assert got["m__score"].tolist() == [2.0, 1.0]


def test_duplicate_source_rows_keep_the_last_one() -> None:
    from pit_feature_store import FeatureRegistry, FeatureView

    reg = FeatureRegistry()
    reg.register(FeatureView("m", ("k",), ("x",), timestamp_col="ts"))
    s = OfflineStore(reg)
    report = s.ingest(
        "m",
        pd.DataFrame({"k": [1, 1], "ts": pd.to_datetime(["2025-01-01"] * 2), "x": [1.0, 2.0]}),
    )
    assert report.duplicates_dropped == 1
    for engine in ENGINES:
        got = s.get_historical_features(
            spine_of((1, "2025-01-02")).rename(columns={"customer_id": "k"}), ["m:x"], engine=engine
        )
        assert got["m__x"].tolist() == [2.0]


def test_engines_agree_on_randomized_inputs(registry) -> None:
    for seed in range(12):
        rng = np.random.default_rng(seed)
        n_src, n_spine = 400, 300
        base = pd.Timestamp("2025-01-01")
        usage = pd.DataFrame(
            {
                "customer_id": rng.integers(1, 15, n_src),
                "ts": base + pd.to_timedelta(rng.integers(0, 90, n_src), unit="D"),
                "logins": rng.integers(0, 50, n_src),
            }
        )
        event = base + pd.to_timedelta(rng.integers(0, 90, n_src), unit="D")
        billing = pd.DataFrame(
            {
                "customer_id": rng.integers(1, 15, n_src),
                "invoice_ts": event,
                "ingested_ts": event + pd.to_timedelta(rng.integers(0, 40, n_src), unit="D"),
                "failed": rng.integers(0, 5, n_src),
                "plan": rng.choice(["a", "b", "c"], n_src),
            }
        )
        s = OfflineStore(registry)
        s.ingest("usage", usage)
        s.ingest("billing", billing)
        spine = pd.DataFrame(
            {
                "customer_id": rng.integers(1, 17, n_spine),
                "event_timestamp": base + pd.to_timedelta(rng.integers(0, 130, n_spine), unit="D"),
            }
        )
        for use_created in (True, False):
            a = s.get_historical_features(
                spine, ["usage", "billing"], engine="duckdb", use_created_ts=use_created
            )
            b = s.get_historical_features(
                spine, ["usage", "billing"], engine="pandas", use_created_ts=use_created
            )
            pd.testing.assert_frame_equal(a, b, check_dtype=False)
            verify_point_in_time(a, ["usage", "billing"])  # property: no value from the future


def test_returned_value_is_the_maximal_visible_row(store: OfflineStore) -> None:
    """For every output, no visible row has a later event time than the one returned."""
    spine = spine_of(*[(1, str(d.date())) for d in pd.date_range("2025-01-01", "2025-02-15")])
    got = store.get_historical_features(spine, ["usage:logins"])
    raw = store.raw("usage")
    raw = raw[raw["customer_id"] == 1]
    for t, used in zip(got["event_timestamp"], got["usage___feature_ts"], strict=True):
        visible = raw[raw["ts"] <= t]["ts"]
        expected = visible.max() if len(visible) else pd.NaT
        ttl_ok = pd.notna(expected) and (t - expected) <= pd.Timedelta(days=10)
        if ttl_ok:
            assert used == expected
        else:
            assert pd.isna(used)


def test_timezone_aware_inputs_are_normalised_to_utc(registry) -> None:
    from pit_feature_store import FeatureRegistry, FeatureView

    reg = FeatureRegistry()
    reg.register(FeatureView("m", ("k",), ("x",), timestamp_col="ts"))
    s = OfflineStore(reg)
    s.ingest(
        "m",
        pd.DataFrame(
            {"k": [1], "ts": pd.to_datetime(["2025-01-01 12:00"]).tz_localize("UTC"), "x": [5]}
        ),
    )
    spine = pd.DataFrame(
        {
            "k": [1, 1],
            # 2025-01-01 08:00 in New York is 13:00 UTC, after the row; 06:00 is 11:00 UTC, before
            "event_timestamp": pd.to_datetime(["2025-01-01 08:00", "2025-01-01 06:00"]).tz_localize(
                "America/New_York"
            ),
        }
    )
    got = s.get_historical_features(spine, ["m:x"])
    assert got["m__x"].iloc[0] == 5
    assert pd.isna(got["m__x"].iloc[1])


def test_spine_validation(store: OfflineStore) -> None:
    with pytest.raises(JoinError, match="missing required columns"):
        store.get_historical_features(pd.DataFrame({"customer_id": [1]}), ["usage"])
    bad = spine_of((1, "2025-01-01"))
    bad.loc[0, "event_timestamp"] = pd.NaT
    with pytest.raises(JoinError, match="nulls"):
        store.get_historical_features(bad, ["usage"])
    bad_key = pd.DataFrame(
        {"customer_id": [None], "event_timestamp": pd.to_datetime(["2025-01-01"])}
    )
    with pytest.raises(JoinError, match="entity key"):
        store.get_historical_features(bad_key, ["usage"])


def test_ingest_validates_columns(registry) -> None:
    s = OfflineStore(registry)
    with pytest.raises(JoinError, match="missing columns"):
        s.ingest("usage", pd.DataFrame({"customer_id": [1]}))
    with pytest.raises(JoinError, match="no data ingested"):
        s.raw("billing")


def test_empty_spine_returns_empty_frame(store: OfflineStore) -> None:
    got = store.get_historical_features(spine_of(), ["usage:logins"])
    assert len(got) == 0
    assert "usage__logins" in got.columns


def test_rows_without_event_time_are_dropped_and_reported(registry) -> None:
    s = OfflineStore(registry)
    df = pd.DataFrame(
        {
            "customer_id": [1, 1],
            "ts": [pd.Timestamp("2025-01-01"), pd.NaT],
            "logins": [1, 2],
        }
    )
    report = s.ingest("usage", df)
    assert report.null_timestamp_dropped == 1


def test_auto_engine_falls_back_to_pandas_without_duckdb(store: OfflineStore, monkeypatch) -> None:
    monkeypatch.setattr(joins_module, "duckdb_available", lambda: False)
    spine = spine_of((1, "2025-01-09"))
    assert store.get_historical_features(spine, ["usage:logins"])["usage__logins"].tolist() == [20]
    with pytest.raises(ImportError):
        store.get_historical_features(spine, ["usage:logins"], engine="duckdb")


def test_unknown_engine_is_rejected(store: OfflineStore) -> None:
    with pytest.raises(ValueError, match="unknown engine"):
        store.get_historical_features(spine_of((1, "2025-01-09")), ["usage"], engine="spark")  # type: ignore[arg-type]
