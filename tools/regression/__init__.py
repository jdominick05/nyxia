"""Nyxia runtime regression infrastructure (Python 3 stdlib-first)."""

from __future__ import annotations

from .bundle import check_bundle_completeness, load_bundle
from .contracts import (
    PRIVACY_MODE_LOCAL,
    PRIVACY_MODE_SANITIZED,
    SCHEMA_VERSION,
    VERDICT_PRECEDENCE,
    BaselineEntry,
    BaselineManifest,
    CaptureBundle,
    CheckResult,
    ComparisonReport,
    MetricDelta,
    Verdict,
    combine_verdicts,
    exit_code_for_verdict,
    normalize_verdict,
    sanitize_text,
    sha256_file,
    write_json_atomic,
)

__all__ = [
    "BaselineEntry",
    "BaselineManifest",
    "CaptureBundle",
    "CheckResult",
    "ComparisonReport",
    "MetricDelta",
    "PRIVACY_MODE_LOCAL",
    "PRIVACY_MODE_SANITIZED",
    "SCHEMA_VERSION",
    "VERDICT_PRECEDENCE",
    "Verdict",
    "check_bundle_completeness",
    "combine_verdicts",
    "exit_code_for_verdict",
    "load_bundle",
    "normalize_verdict",
    "sanitize_text",
    "sha256_file",
    "write_json_atomic",
]
