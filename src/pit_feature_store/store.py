"""Offline store: ingest raw feature rows, retrieve point-in-time-correct training sets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from .joins import Engine, JoinError, asof_join, prepare_source, validate_spine
from .late import LateArrivalReport, late_arrival_report
from .registry import FeatureRegistry, output_column, provenance_column


@dataclass(frozen=True)
class IngestReport:
    view: str
    rows_in: int
    rows_total: int
    null_timestamp_dropped: int
    duplicates_dropped: int
    late: LateArrivalReport | None


class OfflineStore:
    """Holds raw feature rows per view and answers as-of queries against them.

    The only way to read features is :meth:`get_historical_features`, and it requires a spine
    of ``(entity keys, prediction time)``. There is no "give me the latest value" method.
    """

    def __init__(self, registry: FeatureRegistry) -> None:
        self.registry = registry
        self._raw: dict[str, pd.DataFrame] = {}

    def ingest(self, view_name: str, df: pd.DataFrame) -> IngestReport:
        """Append rows for a view. Safe to call again later with late-arriving rows."""
        view = self.registry.get(view_name)
        prepared = prepare_source(view, df)  # validates columns and timestamps up front
        previous = self._raw.get(view_name)
        combined = (
            prepared_raw(view_name, self.registry, df)
            if previous is None
            else pd.concat([previous, prepared_raw(view_name, self.registry, df)])
        )
        self._raw[view_name] = combined.reset_index(drop=True)
        late = late_arrival_report(df, view) if view.created_col is not None else None
        return IngestReport(
            view=view_name,
            rows_in=prepared.rows_in,
            rows_total=len(self._raw[view_name]),
            null_timestamp_dropped=prepared.null_timestamp_dropped,
            duplicates_dropped=prepared.duplicates_dropped,
            late=late,
        )

    def raw(self, view_name: str) -> pd.DataFrame:
        if view_name not in self._raw:
            raise JoinError(f"no data ingested for view {view_name!r}")
        return self._raw[view_name]

    def get_historical_features(
        self,
        spine: pd.DataFrame,
        features: Sequence[str],
        *,
        timestamp_col: str = "event_timestamp",
        engine: Engine = "auto",
        use_created_ts: bool = True,
        include_provenance: bool = True,
    ) -> pd.DataFrame:
        """Join features onto ``spine`` as of each row's ``timestamp_col``.

        Args:
            spine: One row per prediction: entity key columns, the prediction time and any
                labels or extra columns you want carried along. Row order is preserved.
            features: ``"view:feature"`` references (or a bare view name for all its features).
            timestamp_col: Name of the prediction-time column in ``spine``.
            engine: ``"auto"`` (DuckDB if installed, else pandas), ``"duckdb"`` or ``"pandas"``.
            use_created_ts: Respect each view's arrival timestamp (late-arriving data).
            include_provenance: Add ``<view>___feature_ts`` columns recording the event time
                each value came from, so :func:`pit_feature_store.verify_point_in_time` can
                audit the result.

        Returns:
            ``spine`` with one column per feature named ``<view>__<feature>``.
        """
        wanted = self.registry.resolve(features)
        result = spine.reset_index(drop=True).copy()
        for view_name, feats in wanted.items():
            view = self.registry.get(view_name)
            validate_spine(spine, view.entity_keys, timestamp_col)
            source = prepare_source(view, self.raw(view_name), use_created_ts=use_created_ts).frame
            joined = asof_join(
                result,
                source,
                view,
                feats,
                timestamp_col,
                engine=engine,
                use_created_ts=use_created_ts,
            )
            for f in feats:
                result[output_column(view_name, f)] = joined[f].to_numpy()
            if include_provenance:
                result[provenance_column(view_name)] = joined["_feature_ts"].to_numpy()
        result.index = spine.index
        return result


def prepared_raw(view_name: str, registry: FeatureRegistry, df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the declared source columns of ``df`` (raw values, original dtypes)."""
    view = registry.get(view_name)
    return df[list(view.source_columns)].copy()
