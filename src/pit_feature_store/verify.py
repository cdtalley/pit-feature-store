"""Audit a retrieved training set: did any value come from the future?"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from .joins import to_naive_us
from .registry import provenance_column


class LeakageError(AssertionError):
    """Raised by :func:`verify_point_in_time` when a value postdates its prediction time."""


@dataclass(frozen=True)
class ViolationReport:
    view: str
    n_rows: int
    n_future: int
    max_lead_days: float

    @property
    def ok(self) -> bool:
        return self.n_future == 0


def verify_point_in_time(
    joined: pd.DataFrame,
    views: Sequence[str],
    *,
    timestamp_col: str = "event_timestamp",
    strict: bool = True,
) -> list[ViolationReport]:
    """Check that every value's provenance timestamp is ``<=`` the row's prediction time.

    ``joined`` must come from ``get_historical_features(..., include_provenance=True)`` (or a
    baseline that emits the same provenance columns).
    """
    reports: list[ViolationReport] = []
    t = to_naive_us(joined[timestamp_col])
    for view in views:
        col = provenance_column(view)
        if col not in joined.columns:
            raise KeyError(f"{col!r} not found; retrieve with include_provenance=True")
        ts = to_naive_us(joined[col])
        lead = (ts - t).dt.total_seconds() / 86400.0
        future = lead > 0
        reports.append(
            ViolationReport(
                view=view,
                n_rows=int(ts.notna().sum()),
                n_future=int(future.sum()),
                max_lead_days=float(lead[future].max()) if future.any() else 0.0,
            )
        )
    bad = [r for r in reports if not r.ok]
    if strict and bad:
        detail = "; ".join(
            f"{r.view}: {r.n_future}/{r.n_rows} values are up to {r.max_lead_days:.1f} days "
            f"after the prediction time"
            for r in bad
        )
        raise LeakageError(f"future values in training set: {detail}")
    return reports
