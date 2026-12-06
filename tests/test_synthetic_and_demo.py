from __future__ import annotations

import json

import pandas as pd
import pytest

from pit_feature_store.cli import main
from pit_feature_store.demo import SERVING_DATES, run_demo, run_skew_demo
from pit_feature_store.modeling import run_experiment
from pit_feature_store.synthetic import (
    FEATURES,
    LABEL,
    SyntheticConfig,
    build_store,
    make_churn_world,
    make_registry,
)
from pit_feature_store.verify import verify_point_in_time


@pytest.fixture(scope="module")
def world():
    return make_churn_world(SyntheticConfig(n_customers=1200, seed=3))


def test_world_is_deterministic_and_well_formed(world) -> None:
    again = make_churn_world(SyntheticConfig(n_customers=1200, seed=3))
    pd.testing.assert_frame_equal(world.spine, again.spine)
    assert world.spine[LABEL].isin([0, 1]).all()
    assert 0.02 < world.spine[LABEL].mean() < 0.12
    assert world.spine["event_timestamp"].nunique() == 12
    # churned customers drop out of later snapshots
    churned = world.spine.loc[world.spine[LABEL] == 1, "customer_id"]
    last = world.spine.groupby("customer_id")["event_timestamp"].max()
    first_churn = (
        world.spine[world.spine[LABEL] == 1].groupby("customer_id")["event_timestamp"].min()
    )
    assert (last.loc[churned.unique()] == first_churn.loc[churned.unique()]).all()


def test_feeds_keep_updating_after_churn(world) -> None:
    usage = world.sources["usage"]
    gone = world.churn_dates.dropna()
    cid, when = gone.index[0], gone.iloc[0]
    rows = usage[(usage["customer_id"] == cid) & (usage["observed_ts"] > when)]
    assert len(rows) > 0 and (rows["logins_7d"] == 0).all()
    support = world.sources["support"]
    after = support[(support["customer_id"] == cid) & (support["observed_ts"] > when)]
    assert (after["cancel_requested"] == 1).all()


def test_registry_and_store_cover_every_model_feature(world) -> None:
    store = build_store(world)
    assert set(store.registry.views) == set(make_registry().views) == set(world.sources)
    cols = store.registry.feature_columns(FEATURES)
    assert len(cols) == len(FEATURES) == 9


def test_point_in_time_training_set_has_no_future_values(world) -> None:
    store = build_store(world)
    joined = store.get_historical_features(world.spine, FEATURES)
    reports = verify_point_in_time(joined, list(store.registry.views))
    assert all(r.ok for r in reports)
    assert (joined["support__cancel_requested"] == 0).all()  # never visible before churn


def test_naive_join_inflates_auc_and_point_in_time_does_not(world) -> None:
    results = {r.name: r for r in run_experiment(world, seed=3)}
    naive, pit = results["naive_latest"], results["point_in_time"]
    assert naive.offline_auc > 0.95
    assert naive.production_auc < 0.65
    assert naive.inflation > 0.3
    assert 0.7 < pit.offline_auc < 0.95
    assert pit.inflation == pytest.approx(0.0)
    assert results["naive_nearest"].offline_auc >= pit.offline_auc - 0.02


def test_skew_demo_catches_every_injected_fault_and_nothing_else(world) -> None:
    out = run_skew_demo(world)
    assert out["healthy_flagged"] == []
    assert out["missed"] == [] and out["false_alarms"] == []
    assert len(out["faulty_flagged"]) == 5
    assert out["serving_dates"] == list(SERVING_DATES)


def test_run_demo_writes_artifacts(tmp_path) -> None:
    results = run_demo(tmp_path, n_customers=600, seeds=(0, 1))
    for name in ("results.json", "auc_inflation.png", "skew_report.md"):
        assert (tmp_path / name).stat().st_size > 0
    on_disk = json.loads((tmp_path / "results.json").read_text())
    assert on_disk["data"] == "synthetic"
    assert on_disk["summary"]["naive_latest"]["inflation_mean"] > 0.2
    assert results["future_values_by_method"]["point_in_time"]["usage"]["from_the_future"] == 0
    assert results["future_values_by_method"]["naive_latest"]["usage"]["share"] == 1.0


def test_cli_demo(tmp_path, capsys) -> None:
    assert main(["demo", "--out", str(tmp_path), "--customers", "500", "--seeds", "1"]) == 0
    out = capsys.readouterr().out
    assert "naive_latest" in out and "point_in_time" in out and "Skew check" in out
