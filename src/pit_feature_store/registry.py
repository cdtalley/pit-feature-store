"""Entity / event-timestamp feature registry.

A :class:`FeatureView` declares *which entity* a set of features describes, *which column says
when each value became true* (``timestamp_col``), optionally *when the row became available to
the system* (``created_col``) and *how long a value stays valid* (``ttl``). Everything the join
engine does is derived from these declarations, so a view without an event timestamp cannot be
registered at all.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
SEP = "__"


class RegistryError(ValueError):
    """Raised when a feature view or feature reference is invalid."""


def _check_ident(kind: str, value: str) -> None:
    if not _IDENT.match(value):
        raise RegistryError(f"{kind} {value!r} must match [A-Za-z_][A-Za-z0-9_]*")
    if SEP in value:
        raise RegistryError(f"{kind} {value!r} must not contain {SEP!r} (reserved separator)")


@dataclass(frozen=True)
class FeatureView:
    """A group of features that share an entity, an event timestamp and a TTL.

    Attributes:
        name: Unique view name.
        entity_keys: Column(s) that identify the entity (for example ``("customer_id",)``).
        features: Feature column names produced by this view.
        timestamp_col: Column holding the time the value became true in the real world.
        created_col: Optional column holding the time the row became available to the
            pipeline. When set, a row is only visible to a prediction made at ``t`` if
            ``created <= t`` as well as ``event <= t``. This is how late-arriving data is
            handled: a value that was *true* on Monday but *arrived* on Friday does not
            exist for a Wednesday prediction.
        ttl: Maximum age of a value. Older values are returned as null instead of stale.
            ``None`` means values never expire.
    """

    name: str
    entity_keys: tuple[str, ...]
    features: tuple[str, ...]
    timestamp_col: str = "event_timestamp"
    created_col: str | None = None
    ttl: timedelta | None = None
    description: str = ""

    def __post_init__(self) -> None:
        _check_ident("view name", self.name)
        if not self.entity_keys:
            raise RegistryError(f"view {self.name!r} needs at least one entity key")
        if not self.features:
            raise RegistryError(f"view {self.name!r} needs at least one feature")
        for col in (*self.entity_keys, *self.features, self.timestamp_col):
            _check_ident("column", col)
        if self.created_col is not None:
            _check_ident("column", self.created_col)
        names = [*self.entity_keys, *self.features, self.timestamp_col]
        if self.created_col is not None:
            names.append(self.created_col)
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise RegistryError(f"view {self.name!r} reuses column names: {dupes}")
        if self.ttl is not None and self.ttl <= timedelta(0):
            raise RegistryError(f"view {self.name!r} ttl must be positive, got {self.ttl}")

    @property
    def source_columns(self) -> tuple[str, ...]:
        cols = [*self.entity_keys, self.timestamp_col]
        if self.created_col is not None:
            cols.append(self.created_col)
        cols.extend(self.features)
        return tuple(cols)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "entity_keys": list(self.entity_keys),
            "features": list(self.features),
            "timestamp_col": self.timestamp_col,
            "created_col": self.created_col,
            "ttl_seconds": None if self.ttl is None else self.ttl.total_seconds(),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeatureView:
        ttl = data.get("ttl_seconds")
        return cls(
            name=data["name"],
            entity_keys=tuple(data["entity_keys"]),
            features=tuple(data["features"]),
            timestamp_col=data.get("timestamp_col", "event_timestamp"),
            created_col=data.get("created_col"),
            ttl=None if ttl is None else timedelta(seconds=float(ttl)),
            description=data.get("description", ""),
        )


def output_column(view: str, feature: str) -> str:
    """Name of a feature column in a retrieved frame: ``<view>__<feature>``."""
    return f"{view}{SEP}{feature}"


def provenance_column(view: str) -> str:
    """Name of the column that records which event time a retrieved value came from."""
    return f"{view}{SEP}_feature_ts"


@dataclass
class FeatureRegistry:
    """Holds feature views and resolves ``"view:feature"`` references."""

    views: dict[str, FeatureView] = field(default_factory=dict)

    def register(self, view: FeatureView) -> FeatureView:
        if view.name in self.views:
            raise RegistryError(f"view {view.name!r} is already registered")
        self.views[view.name] = view
        return view

    def get(self, name: str) -> FeatureView:
        try:
            return self.views[name]
        except KeyError:
            raise RegistryError(
                f"unknown view {name!r}; registered: {sorted(self.views)}"
            ) from None

    def resolve(self, refs: Iterable[str]) -> dict[str, list[str]]:
        """Group ``"view:feature"`` references by view, preserving request order.

        A bare ``"view"`` selects every feature in that view.
        """
        out: dict[str, list[str]] = {}
        for ref in refs:
            view_name, _, feat = ref.partition(":")
            view = self.get(view_name)
            wanted = [feat] if feat else list(view.features)
            for f in wanted:
                if f not in view.features:
                    raise RegistryError(f"view {view_name!r} has no feature {f!r}")
                bucket = out.setdefault(view_name, [])
                if f not in bucket:
                    bucket.append(f)
        if not out:
            raise RegistryError("no features requested")
        return out

    def feature_columns(self, refs: Sequence[str]) -> list[str]:
        """Output column names for ``refs`` in request order."""
        return [output_column(v, f) for v, fs in self.resolve(refs).items() for f in fs]

    def to_json(self) -> str:
        return json.dumps([v.to_dict() for v in self.views.values()], indent=2)

    @classmethod
    def from_json(cls, text: str) -> FeatureRegistry:
        reg = cls()
        for item in json.loads(text):
            reg.register(FeatureView.from_dict(item))
        return reg

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> FeatureRegistry:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
