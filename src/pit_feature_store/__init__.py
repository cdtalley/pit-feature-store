"""Point-in-time-correct feature pipelines with training/serving skew detection."""

from .baselines import naive_latest_join, naive_nearest_join
from .joins import JoinError, asof_join, prepare_source
from .late import LateArrivalReport, late_arrival_report
from .online import OnlineStore
from .registry import (
    FeatureRegistry,
    FeatureView,
    RegistryError,
    output_column,
    provenance_column,
)
from .skew import FeatureSkew, Severity, SkewReport, SkewThresholds, detect_skew, ks_statistic, psi
from .store import IngestReport, OfflineStore
from .verify import LeakageError, ViolationReport, verify_point_in_time

__version__ = "0.1.0"

__all__ = [
    "FeatureRegistry",
    "FeatureSkew",
    "FeatureView",
    "IngestReport",
    "JoinError",
    "LateArrivalReport",
    "LeakageError",
    "OfflineStore",
    "OnlineStore",
    "RegistryError",
    "Severity",
    "SkewReport",
    "SkewThresholds",
    "ViolationReport",
    "__version__",
    "asof_join",
    "detect_skew",
    "ks_statistic",
    "late_arrival_report",
    "naive_latest_join",
    "naive_nearest_join",
    "output_column",
    "prepare_source",
    "provenance_column",
    "psi",
    "verify_point_in_time",
]
