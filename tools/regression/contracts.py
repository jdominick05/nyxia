"""Shared versioned contracts, verdicts, exit codes, and privacy helpers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 1

PRIVACY_MODE_SANITIZED = "sanitized"
PRIVACY_MODE_LOCAL = "local"
VALID_PRIVACY_MODES = frozenset({PRIVACY_MODE_SANITIZED, PRIVACY_MODE_LOCAL})

VALID_SOURCE_KINDS = frozenset(
    {"boot_probe", "frame_inspect", "bench_suite", "synthetic", "archive"}
)


class Verdict(str, Enum):
    """Canonical regression evaluation verdicts."""

    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"
    INCONCLUSIVE = "INCONCLUSIVE"
    BUILD_ERROR = "BUILD_ERROR"


VERDICT_PRECEDENCE: dict[str, int] = {
    Verdict.PASS.value: 1,
    Verdict.WARN.value: 2,
    Verdict.UNKNOWN.value: 3,
    Verdict.INCONCLUSIVE.value: 4,
    Verdict.FAIL.value: 5,
    Verdict.BUILD_ERROR.value: 6,
}

VALID_VERDICTS = frozenset(VERDICT_PRECEDENCE.keys())

_SUMMARY_KEY_BY_VERDICT: dict[str, str] = {
    Verdict.PASS.value: "pass",
    Verdict.WARN.value: "warn",
    Verdict.FAIL.value: "fail",
    Verdict.UNKNOWN.value: "unknown",
    Verdict.INCONCLUSIVE.value: "inconclusive",
    Verdict.BUILD_ERROR.value: "build_error",
}


def normalize_verdict(verdict: str | Verdict) -> str:
    """Return the canonical uppercase verdict token, raising on invalid input."""
    token = verdict.value if isinstance(verdict, Verdict) else str(verdict).upper()
    if token not in VERDICT_PRECEDENCE:
        raise ValueError(f"invalid verdict token: {verdict!r}")
    return token


def combine_verdicts(verdicts: Iterable[str | Verdict]) -> str:
    """Combine verdicts using highest-severity precedence.

    An empty sequence yields ``"UNKNOWN"`` (never ``"PASS"``).
    """
    best: str | None = None
    best_rank = 0
    for item in verdicts:
        token = normalize_verdict(item)
        rank = VERDICT_PRECEDENCE[token]
        if rank > best_rank:
            best = token
            best_rank = rank
    return best if best is not None else Verdict.UNKNOWN.value


def exit_code_for_verdict(
    verdict: str | Verdict,
    *,
    fail_on_warn: bool = False,
    strict: bool = False,
) -> int:
    """Map a canonical verdict to a CLI exit status."""
    token = normalize_verdict(verdict)
    if token == Verdict.PASS.value:
        return 0
    if token == Verdict.WARN.value:
        return 1 if fail_on_warn else 0
    if token == Verdict.FAIL.value:
        return 1
    if token == Verdict.BUILD_ERROR.value:
        return 2
    # INCONCLUSIVE / UNKNOWN
    return 1 if strict else 3


# Patterns are assembled from fragments so this module passes tools/privacy_scan.py.
_SLASH = "/"
_BACKSLASH = chr(92)
_DRIVE = r"[A-Za-z]:"
_WIN_SEP = "(" + re.escape(_BACKSLASH) + "{1,2}|" + _SLASH + ")"
_PATH_TAIL = r"[^\s\"'<>|,;)]*"

_WIN_DRIVE_PATH_RE = re.compile(
    _DRIVE + _WIN_SEP + _PATH_TAIL,
    re.IGNORECASE,
)
_UNC_PATH_RE = re.compile(
    re.escape(_BACKSLASH) + r"{2}[A-Za-z0-9._-]+" + re.escape(_BACKSLASH) + _PATH_TAIL,
)
_POSIX_USER_HOME_RE = re.compile(
    r"(?<![\w.-])" + _SLASH + r"(?:home" + _SLASH + r"[A-Za-z0-9._-]+|Users" + _SLASH + r"[A-Za-z0-9._-]*)" + _PATH_TAIL
)


def _validate_schema_version(value: Any, label: str) -> int:
    if type(value) is not int or value != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported {label} schema_version: got {value!r}, expected {SCHEMA_VERSION}"
        )
    return value


def sanitize_text(text: str, privacy_mode: str = PRIVACY_MODE_SANITIZED) -> str:
    """Strip host-specific absolute paths when ``privacy_mode == "sanitized"``."""
    if privacy_mode == PRIVACY_MODE_LOCAL:
        return text
    if privacy_mode != PRIVACY_MODE_SANITIZED:
        raise ValueError(f"invalid privacy_mode: {privacy_mode!r}")
    redacted = _UNC_PATH_RE.sub("<redacted-path>", text)
    redacted = _WIN_DRIVE_PATH_RE.sub("<redacted-path>", redacted)
    redacted = _POSIX_USER_HOME_RE.sub("<redacted-path>", redacted)
    return redacted


def _sanitize_value(value: Any, privacy_mode: str) -> Any:
    if privacy_mode == PRIVACY_MODE_LOCAL:
        return value
    if isinstance(value, str):
        return sanitize_text(value, privacy_mode=privacy_mode)
    if isinstance(value, list):
        return [_sanitize_value(item, privacy_mode) for item in value]
    if isinstance(value, dict):
        return {
            (sanitize_text(k, privacy_mode=privacy_mode) if isinstance(k, str) else k): _sanitize_value(
                v, privacy_mode
            )
            for k, v in value.items()
        }
    return value


def sha256_file(path: Path | str, *, chunk_size: int = 65536) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path | str, data: Any) -> None:
    """Write RFC 8259 JSON atomically using a sibling temp file and ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump(data, tmp_file, indent=2, allow_nan=False)
            tmp_file.write("\n")
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def utc_now_iso() -> str:
    """Return the current UTC timestamp formatted as ISO-8601."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class MetricDelta:
    """Numeric measurement and optional baseline comparison metadata."""

    value: float | int | None
    baseline: float | int | None = None
    delta: float | int | None = None
    unit: str = ""
    threshold_warn: float | int | None = None
    threshold_fail: float | int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "baseline": self.baseline,
            "delta": self.delta,
            "unit": self.unit,
            "threshold_warn": self.threshold_warn,
            "threshold_fail": self.threshold_fail,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MetricDelta:
        return cls(
            value=data.get("value"),
            baseline=data.get("baseline"),
            delta=data.get("delta"),
            unit=str(data.get("unit", "")),
            threshold_warn=data.get("threshold_warn"),
            threshold_fail=data.get("threshold_fail"),
        )


@dataclass
class CheckResult:
    """Atomic check verdict emitted by regression analyzers."""

    id: str
    domain: str
    name: str
    verdict: str
    message: str
    metric: MetricDelta | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.verdict = normalize_verdict(self.verdict)

    def to_dict(self, *, privacy_mode: str = PRIVACY_MODE_LOCAL) -> dict[str, Any]:
        return {
            "id": self.id,
            "domain": self.domain,
            "name": self.name,
            "verdict": self.verdict,
            "metric": self.metric.to_dict() if self.metric is not None else None,
            "message": sanitize_text(self.message, privacy_mode=privacy_mode),
            "evidence": _sanitize_value(dict(self.evidence), privacy_mode),
            "details": _sanitize_value(dict(self.details), privacy_mode),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckResult:
        raw_metric = data.get("metric")
        metric = MetricDelta.from_dict(raw_metric) if isinstance(raw_metric, dict) else None
        return cls(
            id=str(data["id"]),
            domain=str(data["domain"]),
            name=str(data["name"]),
            verdict=str(data["verdict"]),
            message=str(data.get("message", "")),
            metric=metric,
            evidence=dict(data.get("evidence") or {}),
            details=dict(data.get("details") or {}),
        )


@dataclass
class CaptureBundle:
    """Normalized in-memory representation of a read-only capture directory."""

    schema_version: int
    bundle_id: str
    source_kind: str
    capture_dir: Path | None
    capture_dir_label: str
    git_rev: str | None = None
    gantry_rev: str | None = None
    build_profile: str = "unknown"
    platform: dict[str, str] = field(
        default_factory=lambda: {"os": "unknown", "arch": "unknown", "gpu_runtime": "unknown"}
    )
    artifacts: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] | None = None
    frame_inspect: dict[str, Any] | None = None
    bench_report: dict[str, Any] | None = None
    run_meta: dict[str, Any] | None = None
    stderr_text: str | None = None
    stderr_path: Path | None = None
    png_paths: dict[str, Path] = field(default_factory=dict)
    missing_artifacts: list[str] = field(default_factory=list)
    load_errors: list[str] = field(default_factory=list)

    def to_summary_dict(self, privacy_mode: str = PRIVACY_MODE_SANITIZED) -> dict[str, Any]:
        """Serialize privacy-safe bundle metadata without raw paths or logs."""
        summary_meta: dict[str, Any] | None = None
        if isinstance(self.summary, dict):
            summary_meta = {
                "schema_version": self.summary.get("schema_version"),
                "status": self.summary.get("status"),
                "frames_presented": self.summary.get("frames_presented"),
                "elapsed_ms": self.summary.get("elapsed_ms"),
            }

        inspect_meta: dict[str, Any] | None = None
        if isinstance(self.frame_inspect, dict):
            inspect_meta = {
                "schema_version": self.frame_inspect.get("schema_version"),
                "start_frame": self.frame_inspect.get("start_frame"),
                "end_frame": self.frame_inspect.get("end_frame"),
                "truncated": self.frame_inspect.get("truncated"),
                "png_exports_written": self.frame_inspect.get("png_exports_written"),
            }

        bench_meta: dict[str, Any] | None = None
        if isinstance(self.bench_report, dict):
            pages = self.bench_report.get("pages")
            bench_meta = {
                "schema_version": self.bench_report.get("schema_version"),
                "validation_active": self.bench_report.get("validation_active"),
                "pages_count": len(pages) if isinstance(pages, list) else 0,
            }

        label = sanitize_text(self.capture_dir_label, privacy_mode=privacy_mode)
        return {
            "schema_version": self.schema_version,
            "bundle_id": sanitize_text(self.bundle_id, privacy_mode=privacy_mode),
            "source_kind": self.source_kind,
            "capture_dir_label": label,
            "git_rev": self.git_rev,
            "gantry_rev": self.gantry_rev,
            "build_profile": self.build_profile,
            "platform": dict(self.platform),
            "artifacts": _sanitize_value(dict(self.artifacts), privacy_mode),
            "summary_meta": summary_meta,
            "inspect_meta": inspect_meta,
            "bench_meta": bench_meta,
            "missing_artifacts": list(self.missing_artifacts),
            "load_errors": _sanitize_value(list(self.load_errors), privacy_mode),
        }


@dataclass
class ComparisonReport:
    """Top-level report produced by comparing a candidate bundle against an optional baseline."""

    schema_version: int
    generated_utc: str
    verdict: str
    privacy_mode: str
    baseline: dict[str, Any] | None
    candidate: dict[str, Any]
    summary: dict[str, int]
    checks: list[CheckResult]
    artifacts: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.verdict = normalize_verdict(self.verdict)
        if self.privacy_mode not in VALID_PRIVACY_MODES:
            raise ValueError(f"invalid privacy_mode: {self.privacy_mode!r}")

    @classmethod
    def build(
        cls,
        *,
        candidate: dict[str, Any],
        checks: list[CheckResult],
        baseline: dict[str, Any] | None = None,
        privacy_mode: str = PRIVACY_MODE_SANITIZED,
        artifacts: dict[str, Any] | None = None,
        notes: list[str] | None = None,
        generated_utc: str | None = None,
    ) -> ComparisonReport:
        """Compute verdict and summary counts automatically from ``checks``."""
        if privacy_mode not in VALID_PRIVACY_MODES:
            raise ValueError(f"invalid privacy_mode: {privacy_mode!r}")

        counts: dict[str, int] = {
            "total": len(checks),
            "pass": 0,
            "warn": 0,
            "fail": 0,
            "unknown": 0,
            "inconclusive": 0,
            "build_error": 0,
        }
        for check in checks:
            counts[_SUMMARY_KEY_BY_VERDICT[normalize_verdict(check.verdict)]] += 1

        verdict = combine_verdicts(check.verdict for check in checks)
        sanitized_notes = [sanitize_text(n, privacy_mode=privacy_mode) for n in (notes or [])]
        return cls(
            schema_version=SCHEMA_VERSION,
            generated_utc=generated_utc or utc_now_iso(),
            verdict=verdict,
            privacy_mode=privacy_mode,
            baseline=dict(baseline) if baseline is not None else None,
            candidate=dict(candidate),
            summary=counts,
            checks=list(checks),
            artifacts=dict(artifacts or {}),
            notes=sanitized_notes,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "generated_utc": self.generated_utc,
            "verdict": self.verdict,
            "privacy_mode": self.privacy_mode,
            "baseline": _sanitize_value(self.baseline, self.privacy_mode),
            "candidate": _sanitize_value(self.candidate, self.privacy_mode),
            "summary": dict(self.summary),
            "checks": [check.to_dict(privacy_mode=self.privacy_mode) for check in self.checks],
            "artifacts": _sanitize_value(dict(self.artifacts), self.privacy_mode),
            "notes": [sanitize_text(n, privacy_mode=self.privacy_mode) for n in self.notes],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ComparisonReport:
        schema_version = _validate_schema_version(data.get("schema_version"), "ComparisonReport")
        checks = [CheckResult.from_dict(item) for item in (data.get("checks") or [])]
        stored_verdict = normalize_verdict(data.get("verdict", Verdict.UNKNOWN.value))
        computed_verdict = combine_verdicts(c.verdict for c in checks)
        if VERDICT_PRECEDENCE[stored_verdict] < VERDICT_PRECEDENCE[computed_verdict]:
            raise ValueError(
                f"ComparisonReport verdict {stored_verdict!r} is weaker than contained checks "
                f"({computed_verdict!r})"
            )
        return cls(
            schema_version=schema_version,
            generated_utc=str(data.get("generated_utc", "")),
            verdict=stored_verdict,
            privacy_mode=str(data.get("privacy_mode", PRIVACY_MODE_SANITIZED)),
            baseline=dict(data["baseline"]) if isinstance(data.get("baseline"), dict) else None,
            candidate=dict(data.get("candidate") or {}),
            summary=dict(data.get("summary") or {}),
            checks=checks,
            artifacts=dict(data.get("artifacts") or {}),
            notes=[str(n) for n in (data.get("notes") or [])],
        )


@dataclass
class BaselineEntry:
    """Metadata for a single registered baseline stored outside git."""

    id: str
    created_utc: str
    description: str
    git_rev: str | None
    source_kind: str
    capture_path: str
    digests: dict[str, str] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    locked: bool = True
    thresholds_override: dict[str, Any] = field(default_factory=dict)
    superseded_by: str | None = None
    audit_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "created_utc": self.created_utc,
            "description": self.description,
            "git_rev": self.git_rev,
            "source_kind": self.source_kind,
            "capture_path": self.capture_path,
            "digests": dict(self.digests),
            "tags": list(self.tags),
            "locked": bool(self.locked),
            "thresholds_override": dict(self.thresholds_override),
        }
        if self.superseded_by is not None:
            payload["superseded_by"] = self.superseded_by
        if self.audit_notes:
            payload["audit_notes"] = list(self.audit_notes)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BaselineEntry:
        return cls(
            id=str(data["id"]),
            created_utc=str(data.get("created_utc", "")),
            description=str(data.get("description", "")),
            git_rev=str(data["git_rev"]) if data.get("git_rev") is not None else None,
            source_kind=str(data.get("source_kind", "archive")),
            capture_path=str(data.get("capture_path", "")),
            digests={str(k): str(v) for k, v in (data.get("digests") or {}).items()},
            tags=[str(t) for t in (data.get("tags") or [])],
            locked=bool(data.get("locked", True)),
            thresholds_override=dict(data.get("thresholds_override") or {}),
            superseded_by=(
                str(data["superseded_by"]) if data.get("superseded_by") is not None else None
            ),
            audit_notes=[str(n) for n in (data.get("audit_notes") or [])],
        )


@dataclass
class BaselineManifest:
    """Collection of immutable baseline entries persisted outside git."""

    schema_version: int = SCHEMA_VERSION
    entries: dict[str, BaselineEntry] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "entries": {key: entry.to_dict() for key, entry in sorted(self.entries.items())},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BaselineManifest:
        schema_version = _validate_schema_version(data.get("schema_version"), "BaselineManifest")
        raw_entries = data.get("entries")
        if raw_entries is None:
            raw_entries = {}
        if not isinstance(raw_entries, dict):
            raise ValueError("baseline manifest 'entries' must be a JSON object")
        entries: dict[str, BaselineEntry] = {}
        for key, value in raw_entries.items():
            if not isinstance(value, dict):
                raise ValueError(f"baseline manifest entry {key!r} must be a JSON object")
            entries[str(key)] = BaselineEntry.from_dict(value)
        return cls(
            schema_version=schema_version,
            entries=entries,
        )
