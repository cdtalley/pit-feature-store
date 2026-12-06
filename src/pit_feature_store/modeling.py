"""Model fitting and the naive-vs-point-in-time experiment."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .baselines import naive_latest_join, naive_nearest_join
from .registry import FeatureRegistry
from .synthetic import (
    CATEGORICAL,
    FEATURES,
    LABEL,
    TS,
    ChurnWorld,
    SyntheticConfig,
    build_store,
    make_churn_world,
)


def encode(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Numeric matrix with fixed category codes (so train and test never disagree)."""
    out = pd.DataFrame(index=df.index)
    for col in columns:
        if col in CATEGORICAL:
            cat = pd.Categorical(df[col], categories=CATEGORICAL[col])
            out[col] = pd.Series(cat.codes, index=df.index).replace(-1, np.nan).astype("float64")
        else:
            out[col] = df[col].astype("float64")
    return out


def fit_model(x: pd.DataFrame, y: pd.Series, seed: int) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=seed)
    # One thread: these tables are small, and OpenMP oversubscription on a busy machine
    # makes boosting orders of magnitude slower than it needs to be.
    with threadpool_limits(limits=1):
        return model.fit(x, y)


def auc(model: HistGradientBoostingClassifier, x: pd.DataFrame, y: pd.Series) -> float:
    with threadpool_limits(limits=1):
        scores = model.predict_proba(x)[:, 1]
    return float(roc_auc_score(y, scores))


@dataclass(frozen=True)
class VariantResult:
    """AUC of one training-set construction method.

    ``offline_auc`` is what the team sees: train and test built the same way.
    ``production_auc`` scores the same model on point-in-time test features, which is what
    serving would actually hand it.
    """

    name: str
    offline_auc: float
    production_auc: float

    @property
    def inflation(self) -> float:
        return self.offline_auc - self.production_auc

    def to_dict(self) -> dict[str, float | str]:
        return {
            "variant": self.name,
            "offline_auc": round(self.offline_auc, 4),
            "production_auc": round(self.production_auc, 4),
            "inflation": round(self.inflation, 4),
        }


def run_experiment(
    world: ChurnWorld, *, train_until: str = "2025-08-31", seed: int = 0
) -> list[VariantResult]:
    """Train the same model on four ways of building the feature matrix.

    The split is temporal: snapshots up to ``train_until`` train, later snapshots test.
    Production features are always the point-in-time join with arrival times respected.
    """
    store = build_store(world)
    spine = world.spine
    cols = store.registry.feature_columns(FEATURES)

    builders: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
        "naive_latest": lambda s: naive_latest_join(store, s, FEATURES),
        "naive_nearest": lambda s: naive_nearest_join(store, s, FEATURES),
        "pit_event_time_only": lambda s: store.get_historical_features(
            s, FEATURES, use_created_ts=False
        ),
        "point_in_time": lambda s: store.get_historical_features(s, FEATURES),
    }
    is_train = spine[TS] <= pd.Timestamp(train_until)
    train, test = spine[is_train], spine[~is_train]
    prod_test = encode(builders["point_in_time"](test), cols)
    y_train, y_test = train[LABEL], test[LABEL]

    results: list[VariantResult] = []
    for name, build in builders.items():
        x_train = encode(build(train), cols)
        x_test = encode(build(test), cols)
        model = fit_model(x_train, y_train, seed)
        results.append(
            VariantResult(name, auc(model, x_test, y_test), auc(model, prod_test, y_test))
        )
    return results


def run_seeds(n_customers: int, seeds: Sequence[int]) -> dict[int, list[VariantResult]]:
    out: dict[int, list[VariantResult]] = {}
    for seed in seeds:
        world = make_churn_world(SyntheticConfig(n_customers=n_customers, seed=seed))
        out[seed] = run_experiment(world, seed=seed)
    return out


__all__ = [
    "FeatureRegistry",
    "VariantResult",
    "auc",
    "encode",
    "fit_model",
    "run_experiment",
    "run_seeds",
]
