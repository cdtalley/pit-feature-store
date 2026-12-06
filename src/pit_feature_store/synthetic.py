"""Synthetic subscription-churn world with feature feeds that keep updating after a customer leaves.

Nothing here is real customer data. The generator is built so that the *honest* signal is modest
(behaviour decays in the six weeks before a customer churns) while the *aftermath* is loud
(usage drops to zero and a cancellation flag is set once the customer has left). A join that
ignores prediction time reads the aftermath; a point-in-time join cannot.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd

from .registry import FeatureRegistry, FeatureView
from .store import OfflineStore

LABEL = "churned_next_month"
TS = "event_timestamp"
ENTITY = "customer_id"

FEATURES: tuple[str, ...] = (
    "profile:contract_type",
    "profile:seats",
    "usage:logins_7d",
    "usage:active_days_7d",
    "support:tickets_30d",
    "support:cancel_requested",
    "billing:failed_payments_90d",
    "billing:monthly_charge",
    "billing:plan_tier",
)
CATEGORICAL: dict[str, tuple[str, ...]] = {
    "profile__contract_type": ("monthly", "annual", "two_year"),
    "billing__plan_tier": ("basic", "pro", "team"),
}

_PLAN_PRICE = {"basic": 29.0, "pro": 79.0, "team": 199.0}


@dataclass(frozen=True)
class SyntheticConfig:
    n_customers: int = 3000
    seed: int = 42
    first_snapshot: str = "2025-01-31"
    n_snapshots: int = 12
    data_end: str = "2026-03-01"


@dataclass(frozen=True)
class ChurnWorld:
    spine: pd.DataFrame
    sources: dict[str, pd.DataFrame]
    churn_dates: pd.Series
    config: SyntheticConfig


def make_registry() -> FeatureRegistry:
    reg = FeatureRegistry()
    reg.register(
        FeatureView(
            name="profile",
            entity_keys=(ENTITY,),
            features=("contract_type", "seats"),
            timestamp_col="signup_ts",
            ttl=None,
            description="Static account attributes, valid from signup until changed.",
        )
    )
    reg.register(
        FeatureView(
            name="usage",
            entity_keys=(ENTITY,),
            features=("logins_7d", "active_days_7d"),
            timestamp_col="observed_ts",
            ttl=timedelta(days=14),
            description="Weekly product-usage rollup.",
        )
    )
    reg.register(
        FeatureView(
            name="support",
            entity_keys=(ENTITY,),
            features=("tickets_30d", "cancel_requested"),
            timestamp_col="observed_ts",
            ttl=timedelta(days=21),
            description="Weekly support rollup; cancel_requested is set by the cancellation flow.",
        )
    )
    reg.register(
        FeatureView(
            name="billing",
            entity_keys=(ENTITY,),
            features=("failed_payments_90d", "monthly_charge", "plan_tier"),
            timestamp_col="invoice_ts",
            created_col="ingested_ts",
            ttl=timedelta(days=45),
            description="Monthly invoice facts; some invoices land in the warehouse weeks late.",
        )
    )
    return reg


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def make_churn_world(config: SyntheticConfig | None = None) -> ChurnWorld:
    """Generate customers, feature feeds and a month-end prediction spine.

    The label is "churns before the next month-end snapshot".
    """
    cfg = config or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_customers
    ids = np.arange(1, n + 1)

    risk = rng.normal(0.0, 1.0, n)  # latent propensity, never exposed as a feature
    contract = rng.choice(["monthly", "annual", "two_year"], size=n, p=[0.55, 0.30, 0.15])
    seats = 1 + rng.poisson(2.0, n)
    plan = rng.choice(["basic", "pro", "team"], size=n, p=[0.5, 0.35, 0.15])
    signup = pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 700, n), unit="D")

    snaps = pd.date_range(cfg.first_snapshot, periods=cfg.n_snapshots, freq="ME")
    churn_date = np.full(n, np.datetime64("NaT", "us"), dtype="datetime64[us]")
    spine_parts: list[pd.DataFrame] = []
    contract_effect = np.select([contract == "monthly", contract == "annual"], [0.7, 0.0], -0.6)
    next_snaps = [*snaps[1:], snaps[-1] + pd.offsets.MonthEnd(1)]
    for snap, nxt in zip(snaps, next_snaps, strict=True):
        alive = np.isnat(churn_date) | (churn_date > np.datetime64(snap, "us"))
        p = _sigmoid(-3.5 + 0.85 * risk + contract_effect)
        leaves = alive & (rng.random(n) < p)
        # Churn lands inside (snap, next snapshot]; a customer who leaves is gone by then.
        offset = rng.integers(1, (nxt - snap).days + 1, n)
        new_dates = (snap + pd.to_timedelta(offset, unit="D")).to_numpy().astype("datetime64[us]")
        churn_date = np.where(leaves, new_dates, churn_date)
        spine_parts.append(
            pd.DataFrame({ENTITY: ids[alive], TS: snap, LABEL: leaves[alive].astype("int64")})
        )
    spine = pd.concat(spine_parts, ignore_index=True)
    spine[TS] = spine[TS].astype("datetime64[us]")

    end = pd.Timestamp(cfg.data_end)
    churn_ts = pd.Series(pd.to_datetime(churn_date), index=ids)

    # Weekly grids keep emitting rows after churn: this is what a live feature table does.
    weeks = pd.date_range("2024-12-01", end, freq="7D")
    w = len(weeks)
    cust = np.repeat(ids, w)
    when = np.tile(weeks.to_numpy().astype("datetime64[us]"), n)
    c_rep = np.repeat(churn_date, w)
    risk_rep = np.repeat(risk, w)
    has_churn = ~np.isnat(c_rep)
    days_to = np.where(has_churn, (c_rep - when) / np.timedelta64(1, "D"), np.inf).astype("float64")
    gone = has_churn & (days_to <= 0)
    pre_ramp = np.clip(1.0 - days_to / 42.0, 0.0, 1.0) * (~gone)  # 0 far away, 1 at churn

    lam = 10.0 * np.exp(-0.30 * risk_rep) * (1.0 - 0.45 * pre_ramp)
    logins = np.where(gone, 0, rng.poisson(lam))
    active = np.where(gone, 0, rng.binomial(7, 1.0 - np.exp(-lam / 5.0)))
    usage = pd.DataFrame(
        {
            ENTITY: cust,
            "observed_ts": when,
            "logins_7d": logins.astype("int64"),
            "active_days_7d": active.astype("int64"),
        }
    )

    t_lam = 0.6 * np.exp(0.25 * risk_rep) * (1.0 + 0.6 * pre_ramp)
    tickets = rng.poisson(t_lam) + np.where(gone, 2, 0)
    support = pd.DataFrame(
        {
            ENTITY: cust,
            "observed_ts": when + np.timedelta64(2, "D"),
            "tickets_30d": tickets.astype("int64"),
            "cancel_requested": gone.astype("int64"),
        }
    )

    months = pd.date_range("2024-12-20", end, freq="MS") + pd.Timedelta(days=19)
    m = len(months)
    b_cust = np.repeat(ids, m)
    b_when = np.tile(months.to_numpy().astype("datetime64[us]"), n)
    b_c = np.repeat(churn_date, m)
    keep = np.isnat(b_c) | (b_c > b_when)  # invoices stop once the customer has left
    b_cust, b_when = b_cust[keep], b_when[keep]
    b_idx = b_cust - 1
    b_days_to = np.where(
        np.isnat(b_c[keep]), np.inf, (b_c[keep] - b_when) / np.timedelta64(1, "D")
    ).astype("float64")
    b_ramp = np.clip(1.0 - b_days_to / 60.0, 0.0, 1.0)
    f_lam = 0.25 * np.exp(0.5 * risk[b_idx]) * (1.0 + 1.2 * b_ramp)
    late = rng.random(len(b_cust)) < 0.20
    lag_days = np.where(late, rng.integers(8, 26, len(b_cust)), rng.integers(0, 3, len(b_cust)))
    billing = pd.DataFrame(
        {
            ENTITY: b_cust,
            "invoice_ts": b_when,
            "ingested_ts": b_when + (lag_days.astype("int64") * np.timedelta64(1, "D")),
            "failed_payments_90d": rng.poisson(f_lam).astype("int64"),
            "monthly_charge": np.round(
                np.array([_PLAN_PRICE[p] for p in plan])[b_idx] * seats[b_idx] * 0.9, 2
            ),
            "plan_tier": plan[b_idx],
        }
    )

    profile = pd.DataFrame(
        {
            ENTITY: ids,
            "signup_ts": signup.to_numpy().astype("datetime64[us]"),
            "contract_type": contract,
            "seats": seats.astype("int64"),
        }
    )
    return ChurnWorld(
        spine=spine,
        sources={"profile": profile, "usage": usage, "support": support, "billing": billing},
        churn_dates=churn_ts,
        config=cfg,
    )


def build_store(world: ChurnWorld) -> OfflineStore:
    """Register the four views and ingest the world's feeds."""
    store = OfflineStore(make_registry())
    for name, frame in world.sources.items():
        store.ingest(name, frame)
    return store
