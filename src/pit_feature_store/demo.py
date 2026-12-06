"""End-to-end demo: naive join vs point-in-time join, plus injected serving faults.

Everything is generated from synthetic data. ``run_demo`` writes ``results.json``,
``auc_inflation.png`` and ``skew_report.md`` into the output directory.
"""

from __future__ import annotations

import json
import platform
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import sklearn

from .baselines import naive_latest_join, naive_nearest_join
from .modeling import run_seeds
from .online import OnlineStore
from .plots import plot_auc_inflation
from .skew import Severity, SkewReport, detect_skew
from .synthetic import (
    ENTITY,
    FEATURES,
    TS,
    ChurnWorld,
    SyntheticConfig,
    build_store,
    make_churn_world,
)
from .verify import verify_point_in_time

SERVING_DATES = ("2025-10-31", "2025-11-30", "2025-12-31")

# Faults injected into the "serving" side, and the offline feature columns they corrupt.
INJECTED_FAULTS: dict[str, tuple[str, ...]] = {
    "stale usage materialization (14 days behind)": (
        "usage__logins_7d",
        "usage__active_days_7d",
    ),
    "unit bug: monthly_charge served in cents": ("billing__monthly_charge",),
    "lookup misses return null for 10% of entities": ("profile__seats",),
    "label drift: plan_tier casing changed": ("billing__plan_tier",),
}


def summarize(results: dict[int, list[Any]]) -> dict[str, dict[str, float]]:
    """Mean and standard deviation of each variant's AUCs across seeds."""
    names = [r.name for r in next(iter(results.values()))]
    out: dict[str, dict[str, float]] = {}
    for name in names:
        rows = [r for per_seed in results.values() for r in per_seed if r.name == name]
        off = np.array([r.offline_auc for r in rows])
        prod = np.array([r.production_auc for r in rows])
        out[name] = {
            "offline_auc_mean": round(float(off.mean()), 4),
            "offline_auc_std": round(float(off.std()), 4),
            "production_auc_mean": round(float(prod.mean()), 4),
            "production_auc_std": round(float(prod.std()), 4),
            "inflation_mean": round(float((off - prod).mean()), 4),
        }
    return out


def leakage_counts(world: ChurnWorld) -> dict[str, dict[str, dict[str, float]]]:
    """How many joined values came from after the prediction time, per method and view."""
    store = build_store(world)
    spine = world.spine
    frames = {
        "naive_latest": naive_latest_join(store, spine, FEATURES),
        "naive_nearest": naive_nearest_join(store, spine, FEATURES),
        "point_in_time": store.get_historical_features(spine, FEATURES),
    }
    views = list(store.registry.views)
    out: dict[str, dict[str, dict[str, float]]] = {}
    for method, frame in frames.items():
        reports = verify_point_in_time(frame, views, strict=False)
        out[method] = {
            r.view: {
                "values": r.n_rows,
                "from_the_future": r.n_future,
                "share": round(r.n_future / r.n_rows, 4) if r.n_rows else 0.0,
                "max_lead_days": round(r.max_lead_days, 1),
            }
            for r in reports
        }
    return out


def _serving_logs(world: ChurnWorld, faulty: bool, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    store = build_store(world)
    online = OnlineStore(store)
    rng = np.random.default_rng(seed)
    cols = store.registry.feature_columns(FEATURES)
    off_parts, on_parts = [], []
    for date in SERVING_DATES:
        t = pd.Timestamp(date)
        entities = world.spine.loc[world.spine[TS] == t, [ENTITY]].reset_index(drop=True)
        request = entities.assign(**{TS: t})
        off_parts.append(store.get_historical_features(request, FEATURES, include_provenance=False))
        online.materialize(t)
        served = online.get_online_features(entities, FEATURES, now=t)
        if faulty:
            online.materialize(t - timedelta(days=14), views=["usage"])
            stale = online.get_online_features(entities, FEATURES, now=t)
            for c in INJECTED_FAULTS["stale usage materialization (14 days behind)"]:
                served[c] = stale[c]
            served["billing__monthly_charge"] = served["billing__monthly_charge"] * 100
            miss = rng.random(len(served)) < 0.10
            served["profile__seats"] = served["profile__seats"].mask(miss)
            served["billing__plan_tier"] = served["billing__plan_tier"].str.capitalize()
        served[TS] = t
        on_parts.append(served)
    del cols
    return pd.concat(off_parts, ignore_index=True), pd.concat(on_parts, ignore_index=True)


def run_skew_demo(world: ChurnWorld) -> dict[str, Any]:
    """Compare offline and served values for a healthy pipeline and for one with injected bugs."""
    store = build_store(world)
    cols = store.registry.feature_columns(FEATURES)
    reports: dict[str, SkewReport] = {}
    for label, faulty in (("healthy", False), ("faulty", True)):
        offline, served = _serving_logs(world, faulty, seed=world.config.seed)
        reports[label] = detect_skew(offline, served, cols, keys=[ENTITY, TS])
    injected = {c for fault in INJECTED_FAULTS.values() for c in fault}
    flagged = set(reports["faulty"].flagged(Severity.MEDIUM))
    return {
        "serving_dates": list(SERVING_DATES),
        "rows_compared": reports["healthy"].n_matched,
        "injected_faults": {k: list(v) for k, v in INJECTED_FAULTS.items()},
        "healthy_flagged": reports["healthy"].flagged(Severity.MEDIUM),
        "faulty_flagged": sorted(flagged),
        "missed": sorted(injected - flagged),
        "false_alarms": sorted(flagged - injected),
        "reports": {k: v.to_dict() for k, v in reports.items()},
        "markdown": {k: v.to_markdown() for k, v in reports.items()},
    }


def run_demo(
    out_dir: str | Path, *, n_customers: int = 3000, seeds: Sequence[int] = (0, 1, 2, 3, 4)
) -> dict[str, Any]:
    """Run the full experiment and write artifacts to ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    per_seed = run_seeds(n_customers, list(seeds))
    summary = summarize(per_seed)
    world = make_churn_world(SyntheticConfig(n_customers=n_customers, seed=seeds[0]))
    skew = run_skew_demo(world)

    results = {
        "data": "synthetic",
        "n_customers": n_customers,
        "seeds": list(seeds),
        "prediction_rows": len(world.spine),
        "churn_rate_next_month": round(float(world.spine["churned_next_month"].mean()), 4),
        "environment": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "duckdb": duckdb.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "summary": summary,
        "per_seed": {str(seed): [r.to_dict() for r in rows] for seed, rows in per_seed.items()},
        "future_values_by_method": leakage_counts(world),
        "skew": {k: v for k, v in skew.items() if k != "markdown"},
    }
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    plot_auc_inflation(summary, out / "auc_inflation.png")
    (out / "skew_report.md").write_text(
        "# Skew report: healthy pipeline\n\n"
        + skew["markdown"]["healthy"]
        + "\n\n# Skew report: pipeline with injected faults\n\n"
        + skew["markdown"]["faulty"]
        + "\n",
        encoding="utf-8",
    )
    return results
