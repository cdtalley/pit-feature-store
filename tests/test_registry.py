from __future__ import annotations

from datetime import timedelta

import pytest

from pit_feature_store import FeatureRegistry, FeatureView, RegistryError


def make(**kw):
    base = {"name": "v", "entity_keys": ("id",), "features": ("a",), "timestamp_col": "ts"}
    return FeatureView(**(base | kw))


def test_valid_view_exposes_source_columns() -> None:
    v = make(created_col="made", features=("a", "b"))
    assert v.source_columns == ("id", "ts", "made", "a", "b")


@pytest.mark.parametrize(
    "kw",
    [
        {"name": "bad name"},
        {"name": "has__sep"},
        {"entity_keys": ()},
        {"features": ()},
        {"features": ("a", "a")},
        {"features": ("ts",)},
        {"ttl": timedelta(0)},
        {"ttl": timedelta(days=-1)},
        {"created_col": "ts"},
    ],
)
def test_invalid_views_are_rejected(kw) -> None:
    with pytest.raises(RegistryError):
        make(**kw)


def test_resolve_groups_by_view_and_expands_bare_view(registry: FeatureRegistry) -> None:
    got = registry.resolve(["billing:plan", "usage:logins", "billing:failed", "billing:plan"])
    assert got == {"billing": ["plan", "failed"], "usage": ["logins"]}
    assert registry.resolve(["billing"]) == {"billing": ["failed", "plan"]}


def test_resolve_errors(registry: FeatureRegistry) -> None:
    with pytest.raises(RegistryError, match="unknown view"):
        registry.resolve(["nope:x"])
    with pytest.raises(RegistryError, match="no feature"):
        registry.resolve(["usage:nope"])
    with pytest.raises(RegistryError, match="no features"):
        registry.resolve([])


def test_duplicate_registration_fails(registry: FeatureRegistry) -> None:
    with pytest.raises(RegistryError, match="already registered"):
        registry.register(make(name="usage"))


def test_json_round_trip(registry: FeatureRegistry, tmp_path) -> None:
    path = tmp_path / "registry.json"
    registry.save(path)
    loaded = FeatureRegistry.load(path)
    assert loaded.views == registry.views
    assert loaded.get("usage").ttl == timedelta(days=10)
    assert loaded.get("billing").created_col == "ingested_ts"
