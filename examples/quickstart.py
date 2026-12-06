"""Point-in-time retrieval, TTL, late-arriving data and skew detection in about 60 lines."""

from datetime import timedelta

import pandas as pd

from pit_feature_store import (
    FeatureRegistry,
    FeatureView,
    OfflineStore,
    OnlineStore,
    detect_skew,
    verify_point_in_time,
)

# 1. Declare what each feature means: entity, event time, arrival time, TTL.
registry = FeatureRegistry()
registry.register(
    FeatureView(
        name="billing",
        entity_keys=("customer_id",),
        features=("failed_payments",),
        timestamp_col="invoice_ts",
        created_col="ingested_ts",  # when the warehouse learned about the row
        ttl=timedelta(days=45),
    )
)

# 2. Ingest raw rows. The Jan 20 invoice only lands in the warehouse on Feb 5.
store = OfflineStore(registry)
store.ingest(
    "billing",
    pd.DataFrame(
        {
            "customer_id": [1, 1],
            "invoice_ts": pd.to_datetime(["2025-01-02", "2025-01-20"]),
            "ingested_ts": pd.to_datetime(["2025-01-03", "2025-02-05"]),
            "failed_payments": [0, 3],
        }
    ),
)

# 3. Ask for features as of each prediction time. There is no "latest value" call.
spine = pd.DataFrame(
    {
        "customer_id": [1, 1],
        "event_timestamp": pd.to_datetime(["2025-01-25", "2025-02-10"]),
        "churned": [0, 1],
    }
)
train = store.get_historical_features(spine, ["billing:failed_payments"])
print(train[["event_timestamp", "billing__failed_payments"]])
verify_point_in_time(train, ["billing"])  # raises LeakageError if any value is from the future

# 4. Compare what serving returns with what the offline store says it should have returned.
online = OnlineStore(store)
online.materialize(pd.Timestamp("2025-01-25"))  # snapshot is stale by Feb 10
served = online.get_online_features(
    spine[["customer_id"]].iloc[[1]], ["billing:failed_payments"], now=pd.Timestamp("2025-02-10")
).assign(event_timestamp=pd.Timestamp("2025-02-10"))
report = detect_skew(
    train.iloc[[1]], served, ["billing__failed_payments"], keys=["customer_id", "event_timestamp"]
)
print(report.to_markdown())
