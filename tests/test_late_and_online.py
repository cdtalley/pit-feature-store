from __future__ import annotations

from datetime import timedelta

import pandas as pd
import pytest

from pit_feature_store import (
    JoinError,
    OfflineStore,
    OnlineStore,
    late_arrival_report,
)

from .conftest import spine_of


def test_late_arrival_report_measures_lag(registry, billing_rows) -> None:
    view = registry.get("billing")
    rep = late_arrival_report(billing_rows, view, threshold=timedelta(days=7))
    assert rep.n_rows == 2
    assert rep.n_late == 1
    assert rep.share_late == 0.5
    assert rep.lag_max == timedelta(days=16)
    assert rep.n_created_before_event == 0
    assert rep.to_dict()["lag_max_hours"] == 16 * 24


def test_late_arrival_report_flags_clock_bugs(registry) -> None:
    df = pd.DataFrame(
        {
            "customer_id": [1],
            "invoice_ts": pd.to_datetime(["2025-01-05"]),
            "ingested_ts": pd.to_datetime(["2025-01-04"]),
            "failed": [0],
            "plan": ["a"],
        }
    )
    assert late_arrival_report(df, registry.get("billing")).n_created_before_event == 1


def test_late_arrival_report_needs_created_col(registry, usage_rows) -> None:
    with pytest.raises(ValueError, match="no created_col"):
        late_arrival_report(usage_rows, registry.get("usage"))


def test_ingest_report_includes_lateness(store: OfflineStore, billing_rows) -> None:
    report = store.ingest("billing", billing_rows)
    assert report.late is not None and report.late.n_rows == 2
    assert report.rows_total == 4  # two ingests of the same two rows


def test_online_matches_offline_when_materialized_on_time(store: OfflineStore) -> None:
    online = OnlineStore(store)
    t = pd.Timestamp("2025-01-17")
    online.materialize(t)
    entities = pd.DataFrame({"customer_id": [1, 2]})
    got = online.get_online_features(entities, ["usage:logins", "billing:plan"], now=t)
    off = store.get_historical_features(
        entities.assign(event_timestamp=t), ["usage:logins", "billing:plan"]
    )
    assert got["usage__logins"].tolist() == off["usage__logins"].tolist() == [30, 99]
    assert got["billing__plan"].fillna("none").tolist() == ["basic", "none"]
    assert off["billing__plan"].fillna("none").tolist() == ["basic", "none"]


def test_online_snapshot_respects_arrival_time(store: OfflineStore) -> None:
    online = OnlineStore(store)
    entities = pd.DataFrame({"customer_id": [1]})
    online.materialize(pd.Timestamp("2025-01-25"))
    early = online.get_online_features(entities, ["billing:failed"], now=pd.Timestamp("2025-01-25"))
    assert early["billing__failed"].tolist() == [0]
    online.materialize(pd.Timestamp("2025-02-10"))
    later = online.get_online_features(entities, ["billing:failed"], now=pd.Timestamp("2025-02-10"))
    assert later["billing__failed"].tolist() == [3]


def test_online_ttl_applies_at_read_time(store: OfflineStore) -> None:
    online = OnlineStore(store)
    online.materialize(pd.Timestamp("2025-01-16"))
    entities = pd.DataFrame({"customer_id": [1]})
    fresh = online.get_online_features(entities, ["usage:logins"], now=pd.Timestamp("2025-01-16"))
    stale = online.get_online_features(entities, ["usage:logins"], now=pd.Timestamp("2025-02-20"))
    assert fresh["usage__logins"].tolist() == [30]
    assert stale["usage__logins"].isna().all()


def test_online_requires_materialization(store: OfflineStore) -> None:
    with pytest.raises(JoinError, match="materialize"):
        OnlineStore(store).get_online_features(
            pd.DataFrame({"customer_id": [1]}), ["usage"], now=pd.Timestamp("2025-01-01")
        )


def test_unknown_entities_get_nulls_online(store: OfflineStore) -> None:
    online = OnlineStore(store)
    online.materialize(pd.Timestamp("2025-01-17"))
    got = online.get_online_features(
        pd.DataFrame({"customer_id": [404]}), ["usage:logins"], now=pd.Timestamp("2025-01-17")
    )
    assert got["usage__logins"].isna().all()


def test_spine_helper_is_empty_safe() -> None:
    assert len(spine_of()) == 0
