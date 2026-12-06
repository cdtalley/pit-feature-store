"""Training/serving skew detection: compare offline feature values with what serving returned.

Two modes:

* **Paired** (``keys`` given): rows are matched on entity keys (and the prediction time), and
  every feature is compared value by value. This is the strict check: the offline store
  re-computed the value that serving *should* have returned, so any mismatch is a bug.
* **Distribution** (``keys=None``): no row-level match is possible, so the two columns are
  compared with PSI, a KS statistic and a null-rate difference.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
import pandas as pd


class Severity(IntEnum):
    OK = 0
    MEDIUM = 1
    HIGH = 2

    @property
    def label(self) -> str:
        return self.name.lower()


@dataclass(frozen=True)
class SkewThresholds:
    """Cut-offs for flagging a feature. Defaults follow common PSI rules of thumb."""

    mismatch_medium: float = 0.01
    mismatch_high: float = 0.05
    psi_medium: float = 0.10
    psi_high: float = 0.25
    rtol: float = 1e-6
    atol: float = 1e-9
    bins: int = 10


@dataclass(frozen=True)
class FeatureSkew:
    feature: str
    n_compared: int
    mismatch_rate: float | None
    null_mismatch_rate: float | None
    offline_null_rate: float
    online_null_rate: float
    mean_offline: float | None
    mean_online: float | None
    psi: float
    ks: float | None
    severity: Severity
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        def r(x: float | None) -> float | None:
            return None if x is None else round(float(x), 4)

        return {
            "feature": self.feature,
            "n_compared": self.n_compared,
            "mismatch_rate": r(self.mismatch_rate),
            "null_mismatch_rate": r(self.null_mismatch_rate),
            "offline_null_rate": r(self.offline_null_rate),
            "online_null_rate": r(self.online_null_rate),
            "mean_offline": r(self.mean_offline),
            "mean_online": r(self.mean_online),
            "psi": r(self.psi),
            "ks": r(self.ks),
            "severity": self.severity.label,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class SkewReport:
    mode: str
    n_offline: int
    n_online: int
    n_matched: int
    features: tuple[FeatureSkew, ...]

    def flagged(self, minimum: Severity = Severity.MEDIUM) -> list[str]:
        return [f.feature for f in self.features if f.severity >= minimum]

    def get(self, feature: str) -> FeatureSkew:
        for f in self.features:
            if f.feature == feature:
                return f
        raise KeyError(feature)

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "n_offline": self.n_offline,
            "n_online": self.n_online,
            "n_matched": self.n_matched,
            "features": [f.to_dict() for f in self.features],
        }

    def to_markdown(self) -> str:
        lines = [
            f"Skew report ({self.mode}): {self.n_matched:,} matched rows "
            f"(offline {self.n_offline:,}, online {self.n_online:,})",
            "",
            "| Feature | Severity | Mismatch | Null mismatch | PSI | Reasons |",
            "|---|---|---:|---:|---:|---|",
        ]
        for f in self.features:
            mm = "n/a" if f.mismatch_rate is None else f"{f.mismatch_rate:.1%}"
            nm = "n/a" if f.null_mismatch_rate is None else f"{f.null_mismatch_rate:.1%}"
            lines.append(
                f"| `{f.feature}` | {f.severity.label} | {mm} | {nm} | {f.psi:.3f} | "
                f"{'; '.join(f.reasons) or '-'} |"
            )
        return "\n".join(lines)


def psi(offline: pd.Series, online: pd.Series, bins: int = 10) -> float:
    """Population stability index of ``online`` against ``offline``.

    Numeric columns are binned on offline quantiles; everything else on category frequency.
    Nulls get their own bin so a null-fill bug shows up. A small epsilon avoids log(0).
    """
    eps = 1e-6
    off_null, on_null = offline.isna(), online.isna()
    if pd.api.types.is_numeric_dtype(offline) and not pd.api.types.is_bool_dtype(offline):
        a = offline[~off_null].to_numpy(dtype="float64")
        b = online[~on_null].to_numpy(dtype="float64")
        if len(a) == 0 or len(b) == 0:
            edges = np.array([-np.inf, np.inf])
        else:
            edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
            edges[0], edges[-1] = -np.inf, np.inf
            if len(edges) < 2:
                edges = np.array([-np.inf, np.inf])
        pa = np.histogram(a, bins=edges)[0].astype("float64")
        pb = np.histogram(b, bins=edges)[0].astype("float64")
    else:
        cats = pd.Index(pd.concat([offline[~off_null], online[~on_null]]).unique())
        pa = offline[~off_null].value_counts().reindex(cats, fill_value=0).to_numpy(dtype="float64")
        pb = online[~on_null].value_counts().reindex(cats, fill_value=0).to_numpy(dtype="float64")
    pa = np.append(pa, float(off_null.sum()))
    pb = np.append(pb, float(on_null.sum()))
    pa = np.clip(pa / max(pa.sum(), 1.0), eps, None)
    pb = np.clip(pb / max(pb.sum(), 1.0), eps, None)
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def ks_statistic(offline: pd.Series, online: pd.Series) -> float | None:
    """Two-sample Kolmogorov-Smirnov statistic on non-null values (numeric only)."""
    a = np.sort(offline.dropna().to_numpy(dtype="float64"))
    b = np.sort(online.dropna().to_numpy(dtype="float64"))
    if len(a) == 0 or len(b) == 0:
        return None
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / len(a)
    cdf_b = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _grade(
    feature: str,
    off: pd.Series,
    on: pd.Series,
    paired: bool,
    th: SkewThresholds,
) -> FeatureSkew:
    numeric = _is_numeric(off) and _is_numeric(on)
    mismatch = null_mismatch = None
    if paired:
        both_null = off.isna().to_numpy() & on.isna().to_numpy()
        one_null = off.isna().to_numpy() ^ on.isna().to_numpy()
        if numeric:
            close = np.isclose(
                off.to_numpy(dtype="float64"),
                on.to_numpy(dtype="float64"),
                rtol=th.rtol,
                atol=th.atol,
                equal_nan=False,
            )
        else:
            close = (off.astype("object") == on.astype("object")).to_numpy()
        same = both_null | (close & ~one_null)
        mismatch = float(1.0 - same.mean()) if len(same) else 0.0
        null_mismatch = float(one_null.mean()) if len(one_null) else 0.0
    p = psi(off, on, th.bins)
    ks = ks_statistic(off, on) if numeric else None

    sev = Severity.OK
    reasons: list[str] = []
    if mismatch is not None:
        if mismatch >= th.mismatch_high:
            sev = Severity.HIGH
        elif mismatch >= th.mismatch_medium:
            sev = max(sev, Severity.MEDIUM)
        if mismatch >= th.mismatch_medium:
            reasons.append(f"{mismatch:.1%} of paired values differ")
        if null_mismatch is not None and null_mismatch >= th.mismatch_medium:
            reasons.append(f"{null_mismatch:.1%} null on one side only")
    if p >= th.psi_high:
        sev = Severity.HIGH
        reasons.append(f"PSI {p:.2f} >= {th.psi_high}")
    elif p >= th.psi_medium:
        sev = max(sev, Severity.MEDIUM)
        reasons.append(f"PSI {p:.2f} >= {th.psi_medium}")
    return FeatureSkew(
        feature=feature,
        n_compared=len(off),
        mismatch_rate=mismatch,
        null_mismatch_rate=null_mismatch,
        offline_null_rate=float(off.isna().mean()) if len(off) else 0.0,
        online_null_rate=float(on.isna().mean()) if len(on) else 0.0,
        mean_offline=float(off.mean()) if numeric and off.notna().any() else None,
        mean_online=float(on.mean()) if numeric and on.notna().any() else None,
        psi=p,
        ks=ks,
        severity=sev,
        reasons=tuple(reasons),
    )


def detect_skew(
    offline: pd.DataFrame,
    online: pd.DataFrame,
    features: Sequence[str],
    *,
    keys: Sequence[str] | None = None,
    thresholds: SkewThresholds | None = None,
) -> SkewReport:
    """Compare offline (point-in-time recomputed) feature values with online (served) values.

    Args:
        offline: Frame holding the values the offline store says were correct.
        online: Frame holding the values serving actually returned (for example from logs).
        features: Column names present in both frames.
        keys: Columns that identify a row in both frames (entity keys plus prediction time).
            Pass ``None`` for distribution-only comparison.
        thresholds: Flagging cut-offs.
    """
    th = thresholds or SkewThresholds()
    missing = [f for f in features if f not in offline.columns or f not in online.columns]
    if missing:
        raise KeyError(f"features missing from one side: {missing}")
    if keys is None:
        graded = tuple(_grade(f, offline[f], online[f], False, th) for f in features)
        return SkewReport("distribution", len(offline), len(online), 0, graded)

    key_list = list(keys)
    dup_off = offline.duplicated(key_list).any()
    dup_on = online.duplicated(key_list).any()
    if dup_off or dup_on:
        raise ValueError("keys must uniquely identify rows on both sides for paired comparison")
    left = offline[[*key_list, *features]]
    right = online[[*key_list, *features]]
    merged = left.merge(right, on=key_list, how="inner", suffixes=("__off", "__on"))
    graded = tuple(_grade(f, merged[f"{f}__off"], merged[f"{f}__on"], True, th) for f in features)
    return SkewReport("paired", len(offline), len(online), len(merged), graded)
