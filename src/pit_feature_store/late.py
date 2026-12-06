"""Late-arriving data diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd

from .registry import FeatureView


@dataclass(frozen=True)
class LateArrivalReport:
    """How far behind the event timeline a feed delivers its rows.

    ``lag`` is ``created - event``: how long after a value became true the pipeline learned it.
    """

    view: str
    n_rows: int
    n_late: int
    n_created_before_event: int
    lag_p50: timedelta
    lag_p95: timedelta
    lag_max: timedelta
    threshold: timedelta

    @property
    def share_late(self) -> float:
        return self.n_late / self.n_rows if self.n_rows else 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "view": self.view,
            "n_rows": self.n_rows,
            "n_late": self.n_late,
            "share_late": round(self.share_late, 4),
            "n_created_before_event": self.n_created_before_event,
            "lag_p50_hours": self.lag_p50.total_seconds() / 3600,
            "lag_p95_hours": self.lag_p95.total_seconds() / 3600,
            "lag_max_hours": self.lag_max.total_seconds() / 3600,
            "threshold_hours": self.threshold.total_seconds() / 3600,
        }


def late_arrival_report(
    df: pd.DataFrame, view: FeatureView, threshold: timedelta = timedelta(0)
) -> LateArrivalReport:
    """Summarise ingestion lag for a view that declares a ``created_col``.

    Rows whose lag exceeds ``threshold`` count as late. Rows created *before* their event time
    are counted separately because they usually mean a clock or timezone bug upstream.
    """
    if view.created_col is None:
        raise ValueError(f"view {view.name!r} has no created_col; lag cannot be measured")
    event = pd.to_datetime(df[view.timestamp_col])
    created = pd.to_datetime(df[view.created_col])
    lag = (created - event).dropna()
    if lag.empty:
        zero = timedelta(0)
        return LateArrivalReport(view.name, 0, 0, 0, zero, zero, zero, threshold)
    seconds = lag.dt.total_seconds().to_numpy(dtype="float64")
    return LateArrivalReport(
        view=view.name,
        n_rows=len(lag),
        n_late=int((lag > pd.Timedelta(threshold)).sum()),
        n_created_before_event=int((lag < pd.Timedelta(0)).sum()),
        lag_p50=timedelta(seconds=float(np.percentile(seconds, 50))),
        lag_p95=timedelta(seconds=float(np.percentile(seconds, 95))),
        lag_max=timedelta(seconds=float(seconds.max())),
        threshold=threshold,
    )
