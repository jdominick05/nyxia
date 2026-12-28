"""Read-only capture directory loader and artifact completeness checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .contracts import (
    SCHEMA_VERSION,
    CaptureBundle,
    CheckResult,
    Verdict,
)

DEFAULT_STDERR_LIMIT_BYTES = 16 * 1024 * 1024
DEFAULT_JSON_LIMIT_BYTES = 64 * 1024 * 1024


def _strict_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _read_json_dict(
    path: Path,
    rel_label: str,
    load_errors: list[str],
    *,
    limit_bytes: int = DEFAULT_JSON_LIMIT_BYTES,
    require_schema_version: bool = False,
    allow_empty: bool = False,
) -> dict[str, Any] | None:
    try:
        file_size = path.stat().st_size
    except OSError as exc:
        load_errors.append(f"failed to stat {rel_label}: {type(exc).__name__}")
        return None
    if limit_bytes > 0 and file_size > limit_bytes:
        load_errors.append(
            f"JSON artifact {rel_label} exceeds size limit ({file_size} > {limit_bytes} bytes)"
        )
        return None
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        load_errors.append(f"failed to read {rel_label}: {type(exc).__name__}")
        return None
    try:
        parsed = json.loads(raw, object_pairs_hook=_strict_object_pairs_hook)
    except json.JSONDecodeError as exc:
        load_errors.append(f"invalid JSON in {rel_label}: line {exc.lineno} col {exc.colno}")
        return None
    except ValueError as exc:
        load_errors.append(f"invalid JSON in {rel_label}: {exc}")
        return None
    if not isinstance(parsed, dict):
        load_errors.append(f"invalid JSON root in {rel_label}: expected object")
        return None
    if not allow_empty and not parsed:
        load_errors.append(f"empty JSON object in {rel_label}")
        return None
    if require_schema_version:
        sv = parsed.get("schema_version")
        if type(sv) is not int or sv != SCHEMA_VERSION:
            load_errors.append(
                f"unsupported schema_version in {rel_label}: got {sv!r}, expected {SCHEMA_VERSION}"
            )
            return None
    elif "schema_version" in parsed:
        sv = parsed.get("schema_version")
        if type(sv) is not int or sv != SCHEMA_VERSION:
            load_errors.append(
                f"unsupported schema_version in {rel_label}: got {sv!r}, expected {SCHEMA_VERSION}"
            )
            return None
    return parsed


def _read_text_bounded(
    path: Path,
    rel_label: str,
    limit_bytes: int,
    load_errors: list[str],
) -> tuple[str | None, bool]:
    try:
        file_size = path.stat().st_size
        with path.open("rb") as handle:
            if limit_bytes <= 0 or file_size <= limit_bytes:
                return handle.read().decode("utf-8", errors="replace"), False
            head_len = limit_bytes // 2
            tail_len = limit_bytes - head_len
            head = handle.read(head_len)
            handle.seek(max(0, file_size - tail_len))
            tail = handle.read(tail_len)
            marker = b"\n...[truncated by regression bundle loader]...\n"
            return (head + marker + tail).decode("utf-8", errors="replace"), True
    except OSError as exc:
        load_errors.append(f"failed to read {rel_label}: {type(exc).__name__}")
        return None, False


def _infer_source_kind(
    *,
    explicit: str | None,
    run_meta: dict[str, Any] | None,
    frame_inspect: dict[str, Any] | None,
    bench_report: dict[str, Any] | None,
    summary: dict[str, Any] | None,
    has_frame_inspect_dir: bool,
) -> str:
    if explicit:
        return explicit
    if isinstance(run_meta, dict) and isinstance(run_meta.get("source_kind"), str):
        return str(run_meta["source_kind"])
    if frame_inspect is not None or has_frame_inspect_dir:
        return "frame_inspect"
    if bench_report is not None:
        return "bench_suite"
    if summary is not None:
        return "boot_probe"
    return "archive"


def _extract_platform(
    run_meta: dict[str, Any] | None,
    summary: dict[str, Any] | None,
    bench_report: dict[str, Any] | None,
) -> dict[str, str]:
    os_name = "unknown"
    arch_name = "unknown"
    gpu_runtime = "unknown"

    if isinstance(bench_report, dict):
        if isinstance(bench_report.get("os"), str):
            os_name = bench_report["os"]
        if isinstance(bench_report.get("arch"), str):
            arch_name = bench_report["arch"]
    if isinstance(summary, dict) and isinstance(summary.get("gpu_runtime"), str):
        gpu_runtime = summary["gpu_runtime"]
    if isinstance(run_meta, dict):
        raw_plat = run_meta.get("platform")
        if isinstance(raw_plat, dict):
            if isinstance(raw_plat.get("os"), str):
                os_name = raw_plat["os"]
            if isinstance(raw_plat.get("arch"), str):
                arch_name = raw_plat["arch"]
            if isinstance(raw_plat.get("gpu_runtime"), str):
                gpu_runtime = raw_plat["gpu_runtime"]
        elif isinstance(run_meta.get("os"), str):
            os_name = run_meta["os"]
        if isinstance(run_meta.get("arch"), str):
            arch_name = run_meta["arch"]
    return {"os": os_name, "arch": arch_name, "gpu_runtime": gpu_runtime}


def load_bundle(
    capture_dir: Path | str,
    *,
    bundle_id: str | None = None,
    source_kind: str | None = None,
    read_stderr_limit_bytes: int = DEFAULT_STDERR_LIMIT_BYTES,
) -> CaptureBundle:
    """Load a capture directory read-only without mutating any file inside it."""
    path = Path(capture_dir)
    label = path.name or "bundle"
    resolved_id = bundle_id or label

    artifacts: dict[str, Any] = {
        "summary_json": None,
        "frame_inspect_json": None,
        "bench_report_json": None,
        "run_meta_json": None,
        "stderr_log": None,
        "stdout_log": None,
        "png_files": [],
    }
    missing_artifacts: list[str] = []
    load_errors: list[str] = []

    if not path.exists():
        load_errors.append(f"capture directory not found: {label}")
        return CaptureBundle(
            schema_version=SCHEMA_VERSION,
            bundle_id=resolved_id,
            source_kind=source_kind or "archive",
            capture_dir=path,
            capture_dir_label=label,
            artifacts=artifacts,
            missing_artifacts=["summary.json", "frame_inspect.json", "stderr.log"],
            load_errors=load_errors,
        )

    if not path.is_dir():
        load_errors.append(f"capture path is not a directory: {label}")
        return CaptureBundle(
            schema_version=SCHEMA_VERSION,
            bundle_id=resolved_id,
            source_kind=source_kind or "archive",
            capture_dir=path,
            capture_dir_label=label,
            artifacts=artifacts,
            missing_artifacts=["summary.json", "frame_inspect.json", "stderr.log"],
            load_errors=load_errors,
        )

    summary: dict[str, Any] | None = None
    summary_path = path / "summary.json"
    if summary_path.is_file():
        artifacts["summary_json"] = "summary.json"
        summary = _read_json_dict(
            summary_path, "summary.json", load_errors, require_schema_version=True
        )
    else:
        missing_artifacts.append("summary.json")

    frame_inspect: dict[str, Any] | None = None
    fi_dir = path / "frame_inspect"
    has_fi_dir = fi_dir.is_dir()
    fi_nested = fi_dir / "frame_inspect.json"
    fi_root = path / "frame_inspect.json"
    if fi_nested.is_file():
        artifacts["frame_inspect_json"] = "frame_inspect/frame_inspect.json"
        frame_inspect = _read_json_dict(
            fi_nested,
            "frame_inspect/frame_inspect.json",
            load_errors,
            require_schema_version=True,
        )
    elif fi_root.is_file():
        artifacts["frame_inspect_json"] = "frame_inspect.json"
        frame_inspect = _read_json_dict(
            fi_root, "frame_inspect.json", load_errors, require_schema_version=True
        )
    else:
        missing_artifacts.append("frame_inspect.json")
        if has_fi_dir and not any(fi_dir.iterdir()):
            missing_artifacts.append("frame_inspect_dir_empty")

    bench_report: dict[str, Any] | None = None
    bench_path = path / "bench_report.json"
    if bench_path.is_file():
        artifacts["bench_report_json"] = "bench_report.json"
        bench_report = _read_json_dict(
            bench_path, "bench_report.json", load_errors, require_schema_version=True
        )

    run_meta: dict[str, Any] | None = None
    run_meta_path = path / "run_meta.json"
    if run_meta_path.is_file():
        artifacts["run_meta_json"] = "run_meta.json"
        run_meta = _read_json_dict(
            run_meta_path, "run_meta.json", load_errors, require_schema_version=False
        )

    stderr_text: str | None = None
    stderr_file = path / "stderr.log"
    stderr_path: Path | None = None
    if stderr_file.is_file():
        artifacts["stderr_log"] = "stderr.log"
        stderr_path = stderr_file
        stderr_text, truncated = _read_text_bounded(
            stderr_file, "stderr.log", read_stderr_limit_bytes, load_errors
        )
        if truncated:
            artifacts["stderr_truncated"] = True
    else:
        missing_artifacts.append("stderr.log")

    stdout_file = path / "stdout.log"
    if stdout_file.is_file():
        artifacts["stdout_log"] = "stdout.log"

    png_paths: dict[str, Path] = {}
    for png in sorted(path.glob("*.png")):
        if png.is_file():
            rel = png.name
            png_paths[rel] = png
    if has_fi_dir:
        for png in sorted(fi_dir.glob("*.png")):
            if png.is_file():
                rel = f"frame_inspect/{png.name}"
                png_paths[rel] = png
    artifacts["png_files"] = sorted(png_paths.keys())

    resolved_kind = _infer_source_kind(
        explicit=source_kind,
        run_meta=run_meta,
        frame_inspect=frame_inspect,
        bench_report=bench_report,
        summary=summary,
        has_frame_inspect_dir=has_fi_dir,
    )

    git_rev: str | None = None
    gantry_rev: str | None = None
    build_profile = "unknown"
    if isinstance(run_meta, dict):
        if isinstance(run_meta.get("git_rev"), str):
            git_rev = run_meta["git_rev"]
        if isinstance(run_meta.get("gantry_rev"), str):
            gantry_rev = run_meta["gantry_rev"]
        if isinstance(run_meta.get("build_profile"), str):
            build_profile = run_meta["build_profile"]
    if git_rev is None and isinstance(summary, dict) and isinstance(summary.get("git_rev"), str):
        git_rev = summary["git_rev"]

    return CaptureBundle(
        schema_version=SCHEMA_VERSION,
        bundle_id=resolved_id,
        source_kind=resolved_kind,
        capture_dir=path,
        capture_dir_label=label,
        git_rev=git_rev,
        gantry_rev=gantry_rev,
        build_profile=build_profile,
        platform=_extract_platform(run_meta, summary, bench_report),
        artifacts=artifacts,
        summary=summary,
        frame_inspect=frame_inspect,
        bench_report=bench_report,
        run_meta=run_meta,
        stderr_text=stderr_text,
        stderr_path=stderr_path,
        png_paths=png_paths,
        missing_artifacts=missing_artifacts,
        load_errors=load_errors,
    )


def check_bundle_completeness(
    bundle: CaptureBundle,
    *,
    require_summary: bool = False,
    require_frame_inspect: bool = False,
    require_stderr: bool = False,
    require_pngs: bool = False,
    check_frame_inspect_dir: bool = True,
) -> list[CheckResult]:
    """Validate artifact presence and integrity for ``bundle``.

    Never returns ``PASS`` when evidence is missing, empty, or corrupt.
    """
    results: list[CheckResult] = []
    evidence_base = {"target": bundle.bundle_id}

    if bundle.load_errors:
        results.append(
            CheckResult(
                id="bundle.completeness.load_errors",
                domain="harness",
                name="Bundle artifact load integrity",
                verdict=Verdict.FAIL.value,
                message=f"failed to load {len(bundle.load_errors)} bundle artifact(s)",
                evidence=evidence_base,
                details={"load_errors": list(bundle.load_errors)},
            )
        )

    has_summary = isinstance(bundle.summary, dict) and bool(bundle.summary)
    has_frame_inspect = isinstance(bundle.frame_inspect, dict) and bool(bundle.frame_inspect)
    has_bench_report = isinstance(bundle.bench_report, dict) and bool(bundle.bench_report)
    has_stderr_nonempty = isinstance(bundle.stderr_text, str) and bool(bundle.stderr_text.strip())

    # Catch programmatically constructed bundles with empty dict or wrong schema_version.
    for label, payload in (
        ("summary.json", bundle.summary),
        ("frame_inspect.json", bundle.frame_inspect),
        ("bench_report.json", bundle.bench_report),
    ):
        if payload is not None:
            if not isinstance(payload, dict) or not payload:
                results.append(
                    CheckResult(
                        id=f"bundle.completeness.empty_{label.replace('.', '_')}",
                        domain="harness",
                        name=f"Non-empty artifact: {label}",
                        verdict=Verdict.FAIL.value,
                        message=f"artifact {label} is empty",
                        evidence=evidence_base,
                    )
                )
            else:
                sv = payload.get("schema_version")
                if type(sv) is not int or sv != SCHEMA_VERSION:
                    results.append(
                        CheckResult(
                            id=f"bundle.completeness.schema_{label.replace('.', '_')}",
                            domain="harness",
                            name=f"Schema version valid: {label}",
                            verdict=Verdict.FAIL.value,
                            message=(
                                f"artifact {label} has unsupported schema_version {sv!r} "
                                f"(expected {SCHEMA_VERSION})"
                            ),
                            evidence=evidence_base,
                        )
                    )

    has_structured_telemetry = has_summary or has_frame_inspect or has_bench_report
    has_any_primary = has_structured_telemetry or has_stderr_nonempty or bool(bundle.png_paths)
    if not has_any_primary:
        results.append(
            CheckResult(
                id="bundle.completeness.empty",
                domain="harness",
                name="Bundle has artifacts",
                verdict=Verdict.INCONCLUSIVE.value,
                message="capture bundle contains no readable primary artifacts",
                evidence=evidence_base,
                details={"missing_artifacts": list(bundle.missing_artifacts)},
            )
        )
    elif not has_structured_telemetry:
        results.append(
            CheckResult(
                id="bundle.completeness.missing_primary_telemetry",
                domain="harness",
                name="Primary structured telemetry present",
                verdict=Verdict.INCONCLUSIVE.value,
                message=(
                    "capture bundle lacks structured telemetry "
                    "(summary.json, frame_inspect.json, or bench_report.json)"
                ),
                evidence=evidence_base,
                details={"missing_artifacts": list(bundle.missing_artifacts)},
            )
        )

    if check_frame_inspect_dir and "frame_inspect_dir_empty" in bundle.missing_artifacts:
        results.append(
            CheckResult(
                id="bundle.completeness.empty_frame_inspect",
                domain="harness",
                name="frame_inspect directory populated",
                verdict=Verdict.INCONCLUSIVE.value,
                message="frame_inspect directory exists but is empty",
                evidence=evidence_base,
            )
        )

    required_checks = [
        ("summary", require_summary, has_summary, "summary.json"),
        ("frame_inspect", require_frame_inspect, has_frame_inspect, "frame_inspect.json"),
        ("stderr", require_stderr, has_stderr_nonempty, "stderr.log"),
        ("pngs", require_pngs, bool(bundle.png_paths), "PNG exports"),
    ]
    for key, required, present, label in required_checks:
        if required and not present:
            results.append(
                CheckResult(
                    id=f"bundle.completeness.missing_{key}",
                    domain="harness",
                    name=f"Required artifact present: {label}",
                    verdict=Verdict.INCONCLUSIVE.value,
                    message=f"required artifact missing or unreadable: {label}",
                    evidence=evidence_base,
                )
            )

    if not results:
        results.append(
            CheckResult(
                id="bundle.completeness",
                domain="harness",
                name="Bundle completeness",
                verdict=Verdict.PASS.value,
                message="all required bundle artifacts are present and readable",
                evidence=evidence_base,
                details={
                    "source_kind": bundle.source_kind,
                    "png_count": len(bundle.png_paths),
                    "missing_optional": list(bundle.missing_artifacts),
                },
            )
        )

    return results
