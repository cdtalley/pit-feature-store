from __future__ import annotations

from datetime import timedelta

import pandas as pd
import pytest

from pit_feature_store import FeatureRegistry, FeatureView, OfflineStore


@pytest.fixture
def registry() -> FeatureRegistry:
    reg = FeatureRegistry()
    reg.register(
        FeatureView(
            name="usage",
            entity_keys=("customer_id",),
            features=("logins",),
            timestamp_col="ts",
            ttl=timedelta(days=10),
        )
    )
    reg.register(
        FeatureView(
            name="billing",
            entity_keys=("customer_id",),
            features=("failed", "plan"),
            timestamp_col="invoice_ts",
            created_col="ingested_ts",
            ttl=None,
        )
    )
    return reg


@pytest.fixture
def usage_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": [1, 1, 1, 2],
            "ts": pd.to_datetime(["2025-01-01", "2025-01-08", "2025-01-15", "2025-01-10"]),
            "logins": [10, 20, 30, 99],
        }
    )


@pytest.fixture
def billing_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": [1, 1],
            "invoice_ts": pd.to_datetime(["2025-01-02", "2025-01-20"]),
            "ingested_ts": pd.to_datetime(["2025-01-03", "2025-02-05"]),  # second is 16 days late
            "failed": [0, 3],
            "plan": ["basic", "pro"],
        }
    )


@pytest.fixture
def store(registry: FeatureRegistry, usage_rows, billing_rows) -> OfflineStore:
    s = OfflineStore(registry)
    s.ingest("usage", usage_rows)
    s.ingest("billing", billing_rows)
    return s


def spine_of(*rows: tuple[int, str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": [r[0] for r in rows],
            "event_timestamp": pd.to_datetime([r[1] for r in rows]),
        }
    )
