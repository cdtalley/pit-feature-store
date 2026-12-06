"""As-of (time-travel) join engine.

Semantics, for a spine row ``(entity, t)`` and a view with rows ``(entity, event, created)``:

1. A feature row is *visible* if ``event <= t`` and, when ``created`` is used, ``created <= t``.
2. Among visible rows for the entity, the one with the greatest ``event`` wins (ties broken by
   the greatest ``created``).
3. If ``t - event > ttl`` the value is expired and returned as null.
4. If no row is visible the features are null.

There is deliberately no code path that looks at a row that fails rule 1.

Two interchangeable engines implement these rules: DuckDB (``ASOF`` join, or a windowed
join when ``created`` is used) and a pure pandas fallback (``merge_asof`` or a chunked
merge-and-filter). The test suite checks that they agree on randomized inputs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .registry import FeatureView

Engine = Literal["auto", "duckdb", "pandas"]

_RID = "__rid"
_T = "__t"
_TS = "__ts"
_CREATED = "__created"
_CHUNK = 20_000


class JoinError(ValueError):
    """Raised when a spine or source frame cannot be joined safely."""


@dataclass(frozen=True)
class PreparedSource:
    frame: pd.DataFrame
    rows_in: int
    null_timestamp_dropped: int
    duplicates_dropped: int


def to_naive_us(series: pd.Series) -> pd.Series:
    """Parse to timezone-naive UTC ``datetime64[us]`` so both engines compare like with like."""
    parsed = pd.to_datetime(series, utc=False)
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
    return parsed.astype("datetime64[us]")


def duckdb_available() -> bool:
    try:
        import duckdb  # noqa: F401
    except ImportError:  # pragma: no cover - exercised via monkeypatch in tests
        return False
    return True


def resolve_engine(engine: Engine) -> Literal["duckdb", "pandas"]:
    if engine == "pandas":
        return "pandas"
    if engine == "duckdb":
        if not duckdb_available():
            raise ImportError("engine='duckdb' requested but duckdb is not installed")
        return "duckdb"
    if engine == "auto":
        return "duckdb" if duckdb_available() else "pandas"
    raise ValueError(f"unknown engine {engine!r}")


def validate_spine(spine: pd.DataFrame, keys: Sequence[str], ts_col: str) -> None:
    missing = [c for c in (*keys, ts_col) if c not in spine.columns]
    if missing:
        raise JoinError(f"spine is missing required columns: {missing}")
    if spine[ts_col].isna().any():
        raise JoinError(
            f"spine column {ts_col!r} contains nulls; every row needs a prediction time"
        )
    for k in keys:
        if spine[k].isna().any():
            raise JoinError(f"spine entity key {k!r} contains nulls")


def prepare_source(
    view: FeatureView, df: pd.DataFrame, *, use_created_ts: bool = True
) -> PreparedSource:
    """Select, normalise and de-duplicate a view's source rows."""
    missing = [c for c in view.source_columns if c not in df.columns]
    if missing:
        raise JoinError(f"source for view {view.name!r} is missing columns: {missing}")
    rows_in = len(df)
    frame = df[list(view.source_columns)].copy()
    frame[view.timestamp_col] = to_naive_us(frame[view.timestamp_col])
    has_created = view.created_col is not None
    if has_created:
        frame[view.created_col] = to_naive_us(frame[view.created_col])
    # A row with no event time (or, when tracked, no arrival time) cannot be placed on the
    # timeline, so it can never be proven visible at any prediction time. Drop and count it.
    required = [view.timestamp_col, *view.entity_keys]
    if has_created:
        required.append(view.created_col)
    before = len(frame)
    frame = frame.dropna(subset=required)
    null_dropped = before - len(frame)

    sort_cols = [*view.entity_keys, view.timestamp_col]
    if has_created:
        sort_cols.append(view.created_col)
    frame = frame.sort_values(sort_cols, kind="stable")
    dedupe_cols = [*view.entity_keys, view.timestamp_col]
    if has_created and use_created_ts:
        dedupe_cols.append(view.created_col)
    before = len(frame)
    frame = frame.drop_duplicates(subset=dedupe_cols, keep="last")
    dupes = before - len(frame)

    rename = {view.timestamp_col: _TS}
    if has_created:
        rename[view.created_col] = _CREATED
    frame = frame.rename(columns=rename).reset_index(drop=True)
    return PreparedSource(frame, rows_in, null_dropped, dupes)


def _align_key_dtypes(spine_keys: pd.DataFrame, source: pd.DataFrame, keys: Sequence[str]) -> None:
    for k in keys:
        if spine_keys[k].dtype != source[k].dtype:
            try:
                source[k] = source[k].astype(spine_keys[k].dtype)
            except (ValueError, TypeError) as exc:
                raise JoinError(
                    f"entity key {k!r} has incompatible dtypes: "
                    f"spine={spine_keys[k].dtype}, source={source[k].dtype}"
                ) from exc


def _asof_pandas(
    spine_keys: pd.DataFrame,
    src: pd.DataFrame,
    keys: Sequence[str],
    cols: Sequence[str],
    use_created: bool,
) -> pd.DataFrame:
    if not use_created:
        left = spine_keys.sort_values(_T, kind="stable")
        right = src.sort_values(_TS, kind="stable")
        merged = pd.merge_asof(
            left,
            right[[*keys, _TS, *cols]],
            left_on=_T,
            right_on=_TS,
            by=list(keys),
            direction="backward",
            allow_exact_matches=True,
        )
        return merged[[_RID, _TS, *cols]]

    parts: list[pd.DataFrame] = []
    for start in range(0, len(spine_keys), _CHUNK):
        chunk = spine_keys.iloc[start : start + _CHUNK]
        joined = chunk.merge(src, on=list(keys), how="inner")
        visible = joined[(joined[_TS] <= joined[_T]) & (joined[_CREATED] <= joined[_T])]
        best = visible.sort_values([_RID, _TS, _CREATED], kind="stable").drop_duplicates(
            _RID, keep="last"
        )
        parts.append(best[[_RID, _TS, *cols]])
    if not parts:
        return pd.DataFrame({_RID: pd.Series(dtype="int64")})
    return pd.concat(parts, ignore_index=True)


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _asof_duckdb(
    spine_keys: pd.DataFrame,
    src: pd.DataFrame,
    keys: Sequence[str],
    cols: Sequence[str],
    use_created: bool,
) -> pd.DataFrame:
    import duckdb

    con = duckdb.connect(":memory:")
    try:
        con.register("spine", spine_keys)
        con.register("src", src)
        on_keys = " AND ".join(f"s.{_quote(k)} = r.{_quote(k)}" for k in keys)
        select_cols = ", ".join(f"r.{_quote(c)} AS {_quote(c)}" for c in cols)
        if not use_created:
            sql = (
                f"SELECT s.{_RID} AS {_RID}, r.{_TS} AS {_TS}, {select_cols} "
                f"FROM spine s ASOF LEFT JOIN src r ON {on_keys} AND s.{_T} >= r.{_TS}"
            )
        else:
            sql = (
                f"SELECT s.{_RID} AS {_RID}, r.{_TS} AS {_TS}, {select_cols} "
                f"FROM spine s JOIN src r ON {on_keys} "
                f"AND r.{_TS} <= s.{_T} AND r.{_CREATED} <= s.{_T} "
                f"QUALIFY row_number() OVER ("
                f"PARTITION BY s.{_RID} ORDER BY r.{_TS} DESC, r.{_CREATED} DESC) = 1"
            )
        return con.execute(sql).df()
    finally:
        con.close()


def asof_join(
    spine: pd.DataFrame,
    source: pd.DataFrame,
    view: FeatureView,
    features: Sequence[str],
    ts_col: str,
    *,
    engine: Engine = "auto",
    use_created_ts: bool = True,
) -> pd.DataFrame:
    """Point-in-time join of one view onto ``spine``.

    Args:
        spine: Prediction requests, one row per ``(entity keys, ts_col)``. May contain
            duplicates and any extra columns; row order is preserved.
        source: Raw feature rows for ``view`` (already normalised by :func:`prepare_source`).
        view: The registered view that describes ``source``.
        features: Subset of the view's features to return.
        ts_col: Spine column holding each row's prediction time.
        engine: ``"duckdb"``, ``"pandas"`` or ``"auto"`` (DuckDB when installed).
        use_created_ts: Honour ``view.created_col``. Turn this off only to measure how much
            late-arriving data would have leaked.

    Returns:
        A frame with ``len(spine)`` rows and the default ``RangeIndex``, holding the
        requested features plus ``_feature_ts`` (the event time each value came from).
    """
    validate_spine(spine, view.entity_keys, ts_col)
    cols = list(features)
    use_created = view.created_col is not None and use_created_ts
    chosen = resolve_engine(engine)

    spine_keys = spine[list(view.entity_keys)].reset_index(drop=True).copy()
    spine_keys[_T] = to_naive_us(spine[ts_col]).reset_index(drop=True)
    spine_keys.insert(0, _RID, np.arange(len(spine_keys), dtype="int64"))

    src = source.copy()
    _align_key_dtypes(spine_keys, src, view.entity_keys)
    if not use_created and _CREATED in src.columns:
        src = src.drop(columns=[_CREATED])

    if len(spine_keys) == 0 or len(src) == 0:
        res = pd.DataFrame({_RID: pd.Series(dtype="int64")})
        for c in (_TS, *cols):
            res[c] = pd.Series(dtype="float64")
        res[_TS] = pd.Series(dtype="datetime64[us]")
    elif chosen == "duckdb":
        res = _asof_duckdb(spine_keys, src, view.entity_keys, cols, use_created)
    else:
        res = _asof_pandas(spine_keys, src, view.entity_keys, cols, use_created)

    out = res.set_index(_RID).reindex(spine_keys[_RID])
    out.index = pd.RangeIndex(len(out))
    out[_TS] = out[_TS].astype("datetime64[us]")
    for c in cols:
        if out[c].dtype == object:
            # DuckDB yields None and pandas yields NaN for missing strings; make them agree.
            out[c] = out[c].where(out[c].notna(), np.nan)

    if view.ttl is not None:
        age = spine_keys[_T] - out[_TS]
        expired = (age > pd.Timedelta(view.ttl)).to_numpy()
        for c in (_TS, *cols):
            out[c] = out[c].mask(expired)
    return out.rename(columns={_TS: "_feature_ts"})[["_feature_ts", *cols]]
