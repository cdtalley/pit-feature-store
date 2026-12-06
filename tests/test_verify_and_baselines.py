from __future__ import annotations

import pandas as pd
import pytest

from pit_feature_store import (
    LeakageError,
    OfflineStore,
    naive_latest_join,
    naive_nearest_join,
    verify_point_in_time,
)

from .conftest import spine_of


def test_point_in_time_retrieval_passes_verification(store: OfflineStore) -> None:
    spine = spine_of((1, "2025-01-09"), (1, "2025-02-10"), (2, "2025-01-12"))
    joined = store.get_historical_features(spine, ["usage", "billing"])
    reports = verify_point_in_time(joined, ["usage", "billing"])
    assert all(r.ok for r in reports)


def test_naive_latest_join_is_caught(store: OfflineStore) -> None:
    spine = spine_of((1, "2025-01-09"))
    joined = naive_latest_join(store, spine, ["usage"])
    assert joined["usage__logins"].tolist() == [30]  # the Jan 15 value, six days in the future
    with pytest.raises(LeakageError, match="usage"):
        verify_point_in_time(joined, ["usage"])
    (report,) = verify_point_in_time(joined, ["usage"], strict=False)
    assert report.n_future == 1 and report.max_lead_days == pytest.approx(6.0)


def test_naive_nearest_join_leaks_when_the_closest_row_is_later(store: OfflineStore) -> None:
    spine = spine_of((1, "2025-01-14"), (1, "2025-01-10"))
    joined = naive_nearest_join(store, spine, ["usage"])
    assert joined["usage__logins"].tolist() == [30, 20]  # Jan 15 is 1 day away, Jan 8 is 2
    (report,) = verify_point_in_time(joined, ["usage"], strict=False)
    assert report.n_future == 1


def test_naive_joins_preserve_row_order(store: OfflineStore) -> None:
    spine = spine_of((2, "2025-01-11"), (1, "2025-01-01"), (2, "2025-01-20"))
    for fn in (naive_latest_join, naive_nearest_join):
        out = fn(store, spine, ["usage:logins"])
        assert out["customer_id"].tolist() == [2, 1, 2]
        assert len(out) == 3


def test_verify_requires_provenance(store: OfflineStore) -> None:
    joined = store.get_historical_features(
        spine_of((1, "2025-01-09")), ["usage"], include_provenance=False
    )
    with pytest.raises(KeyError, match="include_provenance"):
        verify_point_in_time(joined, ["usage"])


def test_provenance_nulls_are_not_violations(store: OfflineStore) -> None:
    joined = store.get_historical_features(spine_of((1, "2024-01-01")), ["usage"])
    (report,) = verify_point_in_time(joined, ["usage"])
    assert report.n_rows == 0 and report.ok
    assert pd.isna(joined["usage___feature_ts"].iloc[0])
