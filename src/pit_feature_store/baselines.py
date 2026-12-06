"""The joins that cause leakage. They exist so the demo and tests can measure the damage.

Do not use these for real training sets. Each one emits the same provenance columns as
:meth:`OfflineStore.get_historical_features`, so :func:`verify_point_in_time` can catch them.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from .joins import JoinError, prepare_source, to_naive_us, validate_spine
from .registry import FeatureRegistry, output_column, provenance_column
from .store import OfflineStore


def _wanted(registry: FeatureRegistry, features: Sequence[str]) -> dict[str, list[str]]:
    return registry.resolve(features)


def naive_latest_join(
    store: OfflineStore,
    spine: pd.DataFrame,
    features: Sequence[str],
    *,
    timestamp_col: str = "event_timestamp",
) -> pd.DataFrame:
    """Join the *current* feature row per entity, ignoring the prediction time.

    This is what ``spine.merge(feature_table.drop_duplicates(key, keep="last"), on=key)`` does,
    and it is how most leaked churn and fraud models are built: the feature table is a snapshot
    taken at pull time, so rows for customers who already churned or were already flagged carry
    the aftermath.
    """
    result = spine.reset_index(drop=True).copy()
    for view_name, feats in _wanted(store.registry, features).items():
        view = store.registry.get(view_name)
        validate_spine(spine, view.entity_keys, timestamp_col)
        src = prepare_source(view, store.raw(view_name), use_created_ts=False).frame
        latest = src.sort_values("__ts", kind="stable").drop_duplicates(
            list(view.entity_keys), keep="last"
        )
        keep = latest[[*view.entity_keys, "__ts", *feats]].rename(
            columns={"__ts": provenance_column(view_name)}
            | {f: output_column(view_name, f) for f in feats}
        )
        result = result.merge(keep, on=list(view.entity_keys), how="left")
    result.index = spine.index
    return result


def naive_nearest_join(
    store: OfflineStore,
    spine: pd.DataFrame,
    features: Sequence[str],
    *,
    timestamp_col: str = "event_timestamp",
) -> pd.DataFrame:
    """``merge_asof(direction="nearest")``: looks like an as-of join but can pick a later row.

    The nearest feature row is sometimes just after the prediction time. It is the most common
    "I used an as-of join" bug because the call is one keyword away from the correct one.
    """
    result = spine.reset_index(drop=True).copy()
    for view_name, feats in _wanted(store.registry, features).items():
        view = store.registry.get(view_name)
        validate_spine(spine, view.entity_keys, timestamp_col)
        src = prepare_source(view, store.raw(view_name), use_created_ts=False).frame
        if len(src) == 0:
            raise JoinError(f"view {view_name!r} has no rows")
        left = result[[*view.entity_keys]].copy()
        left["__t"] = to_naive_us(result[timestamp_col])
        left["__rid"] = range(len(left))
        for k in view.entity_keys:
            src[k] = src[k].astype(left[k].dtype)
        merged = pd.merge_asof(
            left.sort_values("__t", kind="stable"),
            src.sort_values("__ts", kind="stable")[[*view.entity_keys, "__ts", *feats]],
            left_on="__t",
            right_on="__ts",
            by=list(view.entity_keys),
            direction="nearest",
        ).sort_values("__rid")
        for f in feats:
            result[output_column(view_name, f)] = merged[f].to_numpy()
        result[provenance_column(view_name)] = merged["__ts"].to_numpy()
    result.index = spine.index
    return result
