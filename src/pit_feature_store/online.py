"""A minimal online store: latest value per entity, as materialised at a point in time."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import pandas as pd

from .joins import JoinError, prepare_source, to_naive_us
from .registry import output_column
from .store import OfflineStore


class OnlineStore:
    """Serving-side view of an :class:`OfflineStore`.

    ``materialize(as_of)`` keeps, for each entity, the latest row visible at ``as_of`` (using
    the same event/arrival rules as the offline join). ``get_online_features(entities, now)``
    reads that snapshot and applies each view's TTL relative to ``now``. If materialisation
    runs late, or is skipped, ``now`` moves ahead of the snapshot and values go stale. The skew
    detector exists to notice exactly that.
    """

    def __init__(self, offline: OfflineStore) -> None:
        self.offline = offline
        self._snapshots: dict[str, pd.DataFrame] = {}
        self._as_of: pd.Timestamp | None = None

    @property
    def as_of(self) -> pd.Timestamp | None:
        return self._as_of

    def materialize(
        self, as_of: datetime | pd.Timestamp, views: Sequence[str] | None = None
    ) -> None:
        cutoff = pd.Timestamp(as_of)
        if cutoff.tzinfo is not None:
            cutoff = cutoff.tz_convert("UTC").tz_localize(None)
        cutoff = cutoff.as_unit("us")
        for name in views or list(self.offline.registry.views):
            view = self.offline.registry.get(name)
            src = prepare_source(view, self.offline.raw(name)).frame
            visible = src[src["__ts"] <= cutoff]
            if "__created" in visible.columns:
                visible = visible[visible["__created"] <= cutoff]
            sort_cols = ["__ts"] + (["__created"] if "__created" in visible.columns else [])
            latest = visible.sort_values(sort_cols, kind="stable").drop_duplicates(
                list(view.entity_keys), keep="last"
            )
            self._snapshots[name] = latest.reset_index(drop=True)
        self._as_of = cutoff

    def get_online_features(
        self, entities: pd.DataFrame, features: Sequence[str], now: datetime | pd.Timestamp
    ) -> pd.DataFrame:
        """Return the materialised features for ``entities`` as seen at ``now``."""
        if self._as_of is None:
            raise JoinError("call materialize() before get_online_features()")
        now_ts = pd.Timestamp(now)
        if now_ts.tzinfo is not None:
            now_ts = now_ts.tz_convert("UTC").tz_localize(None)
        now_ts = now_ts.as_unit("us")
        result = entities.reset_index(drop=True).copy()
        for view_name, feats in self.offline.registry.resolve(features).items():
            view = self.offline.registry.get(view_name)
            snap = self._snapshots.get(view_name)
            if snap is None:
                raise JoinError(f"view {view_name!r} was not materialised")
            keys = list(view.entity_keys)
            right = snap[[*keys, "__ts", *feats]].copy()
            for k in keys:
                right[k] = right[k].astype(result[k].dtype)
            merged = result[keys].merge(right, on=keys, how="left")
            if view.ttl is not None:
                expired = (
                    (now_ts - to_naive_us(merged["__ts"])) > pd.Timedelta(view.ttl)
                ).to_numpy()
                for f in feats:
                    merged[f] = merged[f].mask(expired)
            for f in feats:
                result[output_column(view_name, f)] = merged[f].to_numpy()
        return result
