"""Immutable baseline manifest manager with outside-git and approval guards."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Iterable

from .bundle import check_bundle_completeness, load_bundle
from .contracts import (
    BaselineEntry,
    BaselineManifest,
    CaptureBundle,
    CheckResult,
    Verdict,
    sha256_file,
    utc_now_iso,
    write_json_atomic,
)

MANIFEST_ENV_VAR = "NYXIA_REGRESSION_MANIFEST"
METADATA_KEY = "metadata"

_BASELINE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ARTIFACT_KEYS = (
    "summary_json",
    "frame_inspect_json",
    "stderr_log",
    "bench_report_json",
)
_GIT_OVERRIDE_ENV_KEYS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_COMMON_DIR",
    "GIT_INDEX_FILE",
    "GIT_PREFIX",
)


class BaselineError(ValueError):
    """Raised when a baseline guard, validation check, or manifest operation fails."""


def _strict_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _normalize_string_list(values: Iterable[str] | None) -> list[str]:
    if values is None:
        return []
    seen: set[str] = set()
    result: list[str] = []
    for raw in values:
        item = str(raw).strip()
        if not item or item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def _validate_baseline_id(baseline_id: str) -> str:
    if not isinstance(baseline_id, str) or not _BASELINE_ID_RE.match(baseline_id):
        raise BaselineError(
            f"invalid baseline_id {baseline_id!r}: must match {_BASELINE_ID_RE.pattern}"
        )
    return baseline_id


def _has_git_marker_in_ancestors(start_dir: Path) -> bool:
    """Return True if any ancestor holds a ``.git`` file/dir or cannot be inspected."""
    cur = start_dir
    while True:
        marker = cur / ".git"
        try:
            if marker.exists() or marker.is_symlink():
                return True
        except OSError:
            # Fail closed if filesystem metadata cannot be inspected.
            return True
        parent = cur.parent
        if parent == cur:
            return False
        cur = parent


def _find_existing_dir_ancestor(path: Path) -> Path | None:
    cur = path
    while True:
        try:
            if cur.exists():
                if cur.is_dir():
                    return cur
                return cur.parent
        except OSError:
            return None
        parent = cur.parent
        if parent == cur:
            return None
        cur = parent


def _clean_git_env() -> dict[str, str]:
    env = dict(os.environ)
    for key in _GIT_OVERRIDE_ENV_KEYS:
        env.pop(key, None)
    return env


def resolve_manifest_path(explicit: Path | str | None = None) -> Path:
    """Resolve the baseline manifest path from explicit arg or env var."""
    if explicit is not None:
        text = str(explicit).strip()
        if not text:
            raise BaselineError("explicit baseline manifest path must not be empty")
        return Path(text).expanduser()

    env_val = os.environ.get(MANIFEST_ENV_VAR, "").strip()
    if env_val:
        return Path(env_val).expanduser()

    raise BaselineError(
        f"baseline manifest path not set; pass --manifest or set ${MANIFEST_ENV_VAR}"
    )


def is_inside_git_worktree(path: Path | str) -> bool:
    """Return True if ``path`` lies inside any git working tree.

    Fails closed (returns True) whenever repository membership cannot be
    determined safely.
    """
    try:
        resolved = Path(path).expanduser().resolve(strict=False)
    except OSError:
        return True

    ancestor = _find_existing_dir_ancestor(resolved)
    if ancestor is None:
        return True

    # Direct .git file/dir check catches worktrees, fake test repos, and gitless hosts.
    if _has_git_marker_in_ancestors(ancestor):
        return True

    try:
        proc = subprocess.run(
            ["git", "-C", str(ancestor), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            env=_clean_git_env(),
        )
    except FileNotFoundError:
        # git binary unavailable; rely on the completed ancestor .git marker walk.
        return False
    except (OSError, subprocess.SubprocessError):
        # Fail closed on timeout or unexpected subprocess failure.
        return True

    if proc.returncode == 0 and proc.stdout.strip():
        return True

    stderr_lower = proc.stderr.lower()
    if proc.returncode != 0 and "not a git repository" in stderr_lower:
        return False

    # Any unexpected git return code fails closed.
    return True


def assert_outside_git(
    path: Path | str,
    *,
    allow_synthetic_in_repo: bool = False,
    label: str = "path",
) -> None:
    """Raise ``BaselineError`` if ``path`` is inside any git working tree."""
    if allow_synthetic_in_repo:
        return
    target = Path(path)
    if is_inside_git_worktree(target):
        raise BaselineError(
            f"{label} must reside outside any git working tree: {target.name or label}"
        )


def load_manifest(
    manifest_path: Path | str,
    *,
    allow_missing: bool = False,
    allow_in_repo: bool = False,
) -> BaselineManifest:
    """Load and validate a ``BaselineManifest`` JSON file."""
    path = Path(manifest_path).expanduser()
    assert_outside_git(
        path,
        allow_synthetic_in_repo=allow_in_repo,
        label="baseline manifest",
    )

    if not path.exists():
        if allow_missing:
            return BaselineManifest()
        raise BaselineError(f"baseline manifest not found: {path.name}")

    if not path.is_file():
        raise BaselineError(f"baseline manifest path is not a file: {path.name}")

    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise BaselineError(
            f"failed to read baseline manifest {path.name}: {type(exc).__name__}"
        ) from exc

    try:
        parsed = json.loads(raw, object_pairs_hook=_strict_object_pairs_hook)
    except (json.JSONDecodeError, ValueError) as exc:
        raise BaselineError(f"invalid JSON in baseline manifest {path.name}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise BaselineError(f"baseline manifest {path.name} root must be a JSON object")

    try:
        manifest = BaselineManifest.from_dict(parsed)
    except (KeyError, TypeError, ValueError) as exc:
        raise BaselineError(f"invalid baseline manifest {path.name}: {exc}") from exc

    for key, entry in manifest.entries.items():
        if key != entry.id:
            raise BaselineError(
                f"baseline manifest key {key!r} does not match entry id {entry.id!r}"
            )

    return manifest


def save_manifest(
    manifest_path: Path | str,
    manifest: BaselineManifest,
    *,
    allow_in_repo: bool = False,
) -> None:
    """Atomically write ``manifest`` after verifying it resides outside git."""
    if not isinstance(manifest, BaselineManifest):
        raise BaselineError("manifest must be a BaselineManifest instance")
    path = Path(manifest_path).expanduser()
    assert_outside_git(
        path,
        allow_synthetic_in_repo=allow_in_repo,
        label="baseline manifest",
    )
    try:
        write_json_atomic(path, manifest.to_dict())
    except OSError as exc:
        raise BaselineError(
            f"failed to write baseline manifest {path.name}: {type(exc).__name__}"
        ) from exc


def _digest_map_fingerprint(digests: dict[str, str]) -> str:
    canonical = json.dumps(digests, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _extract_observed_metrics(bundle: CaptureBundle) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    if isinstance(bundle.summary, dict):
        for key in ("status", "elapsed_ms", "frames_presented"):
            if key in bundle.summary:
                metrics[key] = bundle.summary[key]
        milestones = bundle.summary.get("gpu_milestones")
        if isinstance(milestones, dict):
            for key in ("draw_calls", "compute_dispatches"):
                if key in milestones:
                    metrics[key] = milestones[key]
    if isinstance(bundle.frame_inspect, dict):
        for key in ("start_frame", "end_frame", "truncated"):
            if key in bundle.frame_inspect:
                metrics[f"frame_inspect_{key}"] = bundle.frame_inspect[key]
    return metrics


def _compute_bundle_digests(capture_dir: Path, bundle: CaptureBundle) -> dict[str, str]:
    digests: dict[str, str] = {}
    for artifact_key in _ARTIFACT_KEYS:
        rel_value = bundle.artifacts.get(artifact_key)
        if not isinstance(rel_value, str) or not rel_value:
            continue
        norm_rel = rel_value.replace("\\", "/")
        rel_path = Path(norm_rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise BaselineError(f"refusing unsafe artifact path in bundle: {norm_rel!r}")
        file_path = capture_dir / rel_path
        if not file_path.is_file():
            raise BaselineError(f"expected bundle artifact missing during digesting: {norm_rel}")
        try:
            digests[norm_rel] = sha256_file(file_path)
        except OSError as exc:
            raise BaselineError(
                f"failed to digest artifact {norm_rel}: {type(exc).__name__}"
            ) from exc
    for rel_name in sorted(bundle.png_paths.keys()):
        norm_rel = str(rel_name).replace("\\", "/")
        rel_path = Path(norm_rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise BaselineError(f"refusing unsafe PNG path in bundle: {norm_rel!r}")
        file_path = capture_dir / rel_path
        if not file_path.is_file():
            raise BaselineError(f"expected bundle PNG missing during digesting: {norm_rel}")
        try:
            digests[norm_rel] = sha256_file(file_path)
        except OSError as exc:
            raise BaselineError(
                f"failed to digest PNG artifact {norm_rel}: {type(exc).__name__}"
            ) from exc
    return digests


def get_baseline_metadata(entry: BaselineEntry) -> dict[str, Any]:
    """Return the structured metadata dict stored on ``entry``, if present."""
    raw = entry.thresholds_override.get(METADATA_KEY)
    return dict(raw) if isinstance(raw, dict) else {}


def get_baseline_subsystems(entry: BaselineEntry) -> list[str]:
    """Return normalized subsystem tags associated with ``entry``."""
    meta = get_baseline_metadata(entry)
    raw = meta.get("subsystems")
    if not isinstance(raw, list):
        return []
    return _normalize_string_list(str(item) for item in raw)


def get_baseline(manifest: BaselineManifest, baseline_id: str) -> BaselineEntry | None:
    """Look up a single baseline entry by exact ``baseline_id``."""
    return manifest.entries.get(baseline_id)


def list_baselines(
    manifest: BaselineManifest,
    *,
    tag: str | None = None,
    subsystem: str | None = None,
    include_superseded: bool = True,
) -> list[BaselineEntry]:
    """Return baselines filtered by optional tag, subsystem, and supersession state."""
    tag_filter = tag.strip() if isinstance(tag, str) and tag.strip() else None
    sub_filter = subsystem.strip() if isinstance(subsystem, str) and subsystem.strip() else None
    entries: list[BaselineEntry] = []
    for key in sorted(manifest.entries.keys()):
        entry = manifest.entries[key]
        if not include_superseded and entry.superseded_by is not None:
            continue
        if tag_filter is not None and tag_filter not in entry.tags:
            continue
        if sub_filter is not None and sub_filter not in get_baseline_subsystems(entry):
            continue
        entries.append(entry)
    return entries


def find_baselines_for_subsystem(
    manifest: BaselineManifest,
    subsystem: str,
    *,
    include_superseded: bool = False,
) -> list[BaselineEntry]:
    """Return all baselines registered for ``subsystem`` sorted by ID.

    Never assumes the newest baseline is best for every subsystem.
    """
    name = str(subsystem).strip()
    if not name:
        raise BaselineError("subsystem name must not be empty")
    return list_baselines(
        manifest,
        subsystem=name,
        include_superseded=include_superseded,
    )


def subsystem_pointers(manifest: BaselineManifest) -> dict[str, list[str]]:
    """Map each subsystem name to its sorted active (non-superseded) baseline IDs."""
    mapping: dict[str, list[str]] = {}
    for key in sorted(manifest.entries.keys()):
        entry = manifest.entries[key]
        if entry.superseded_by is not None:
            continue
        for sub in get_baseline_subsystems(entry):
            mapping.setdefault(sub, []).append(entry.id)
    return {sub: mapping[sub] for sub in sorted(mapping.keys())}


def register_baseline(
    manifest_path: Path | str,
    baseline_id: str,
    capture_dir: Path | str,
    description: str = "",
    git_rev: str | None = None,
    gantry_rev: str | None = None,
    binary_sha256: str | None = None,
    gpu_name: str | None = None,
    driver_version: str | None = None,
    env_flags: dict[str, str] | None = None,
    shader_word_budget: int | None = None,
    cache_config: dict[str, Any] | None = None,
    milestone: str | dict[str, Any] | None = None,
    subsystems: Iterable[str] | None = None,
    known_limitations: Iterable[str] | None = None,
    tags: Iterable[str] | None = None,
    force: bool = False,
    approve_baseline: bool = False,
    allow_synthetic_in_repo: bool = False,
    *,
    role: str | None = None,
    thresholds_override: dict[str, Any] | None = None,
    audit_note: str | None = None,
) -> BaselineEntry:
    """Validate, digest, and immutably register a capture bundle as a baseline."""
    valid_id = _validate_baseline_id(baseline_id)
    mpath = Path(manifest_path).expanduser()
    cdir = Path(capture_dir).expanduser()

    assert_outside_git(
        mpath,
        allow_synthetic_in_repo=allow_synthetic_in_repo,
        label="baseline manifest",
    )
    assert_outside_git(
        cdir,
        allow_synthetic_in_repo=allow_synthetic_in_repo,
        label="capture directory",
    )

    manifest = load_manifest(
        mpath,
        allow_missing=True,
        allow_in_repo=allow_synthetic_in_repo,
    )

    prior = manifest.entries.get(valid_id)
    if prior is not None and not (force and approve_baseline):
        missing: list[str] = []
        if not force:
            missing.append("force=True")
        if not approve_baseline:
            missing.append("approve_baseline=True")
        raise BaselineError(
            f"refusing to overwrite immutable baseline {valid_id!r}; "
            f"explicit override requires both force=True and approve_baseline=True "
            f"(missing: {', '.join(missing)})"
        )

    bundle = load_bundle(cdir)
    completeness = check_bundle_completeness(bundle)
    if bundle.load_errors:
        raise BaselineError(
            f"refusing to register corrupt or unreadable capture for {valid_id!r}: "
            f"{'; '.join(bundle.load_errors)}"
        )
    failing_checks = [
        check
        for check in completeness
        if check.verdict == Verdict.FAIL.value or check.id == "bundle.completeness.load_errors"
    ]
    if failing_checks:
        reasons = "; ".join(c.message for c in failing_checks)
        raise BaselineError(
            f"refusing to register invalid capture for {valid_id!r}: {reasons}"
        )

    digests = _compute_bundle_digests(cdir, bundle)
    if not digests:
        raise BaselineError(
            f"refusing to register capture with no digestible artifacts for {valid_id!r}"
        )

    resolved_git_rev = git_rev if git_rev is not None else bundle.git_rev
    resolved_gantry_rev = gantry_rev if gantry_rev is not None else bundle.gantry_rev
    norm_subsystems = _normalize_string_list(subsystems)
    norm_limitations = _normalize_string_list(known_limitations)
    norm_tags = _normalize_string_list(tags)

    now_utc = utc_now_iso()
    merged_thresholds: dict[str, Any] = {}
    if thresholds_override is not None:
        if METADATA_KEY in thresholds_override:
            raise BaselineError(
                f"thresholds_override key {METADATA_KEY!r} is reserved for baseline metadata"
            )
        merged_thresholds.update(thresholds_override)

    metadata: dict[str, Any] = {
        "gantry_rev": resolved_gantry_rev,
        "binary": {
            "sha256": binary_sha256,
            "retained": binary_sha256 is not None,
        },
        "environment": {
            "gpu_name": gpu_name,
            "driver_version": driver_version,
            "env_flags": dict(env_flags) if env_flags is not None else {},
            "shader_word_budget": shader_word_budget,
        },
        "cache_config": dict(cache_config) if isinstance(cache_config, dict) else cache_config,
        "milestone": dict(milestone) if isinstance(milestone, dict) else milestone,
        "subsystems": norm_subsystems,
        "known_limitations": norm_limitations,
        "role": role,
        "artifacts": sorted(digests.keys()),
        "observed_metrics": _extract_observed_metrics(bundle),
    }
    merged_thresholds[METADATA_KEY] = metadata

    audit_notes: list[str] = []
    if prior is not None:
        audit_notes.extend(prior.audit_notes)
        prior_fp = _digest_map_fingerprint(prior.digests)
        new_fp = _digest_map_fingerprint(digests)
        note = (
            f"{now_utc}: override approved (force=True, approve_baseline=True); "
            f"prior_created_utc={prior.created_utc or 'unknown'} "
            f"prior_git_rev={prior.git_rev or 'unknown'} "
            f"prior_digests_sha256={prior_fp} "
            f"new_digests_sha256={new_fp}"
        )
        if audit_note and audit_note.strip():
            note = f"{note}; note={audit_note.strip()}"
        audit_notes.append(note)
    elif audit_note and audit_note.strip():
        audit_notes.append(f"{now_utc}: {audit_note.strip()}")

    entry = BaselineEntry(
        id=valid_id,
        created_utc=now_utc,
        description=str(description),
        git_rev=resolved_git_rev,
        source_kind=bundle.source_kind,
        capture_path=str(cdir.resolve(strict=False)),
        digests=digests,
        tags=norm_tags,
        locked=True,
        thresholds_override=merged_thresholds,
        superseded_by=None,
        audit_notes=audit_notes,
    )
    manifest.entries[valid_id] = entry
    save_manifest(mpath, manifest, allow_in_repo=allow_synthetic_in_repo)
    return entry


def mark_baseline_superseded(
    manifest_path: Path | str,
    baseline_id: str,
    superseded_by: str,
    *,
    reason: str = "",
    allow_in_repo: bool = False,
) -> BaselineEntry:
    """Record an append-only supersession pointer on an existing baseline."""
    manifest = load_manifest(
        manifest_path,
        allow_missing=False,
        allow_in_repo=allow_in_repo,
    )
    entry = manifest.entries.get(baseline_id)
    if entry is None:
        raise BaselineError(f"baseline not found: {baseline_id!r}")
    if superseded_by == baseline_id:
        raise BaselineError(f"baseline {baseline_id!r} cannot supersede itself")
    if superseded_by not in manifest.entries:
        raise BaselineError(f"superseding baseline not found: {superseded_by!r}")

    now_utc = utc_now_iso()
    entry.superseded_by = superseded_by
    note = f"{now_utc}: superseded_by={superseded_by}"
    if reason.strip():
        note = f"{note}; reason={reason.strip()}"
    entry.audit_notes.append(note)
    save_manifest(manifest_path, manifest, allow_in_repo=allow_in_repo)
    return entry


def _safe_check_suffix(rel_path: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", rel_path).strip("_") or "artifact"


def verify_baseline_integrity(entry: BaselineEntry) -> list[CheckResult]:
    """Verify stored artifact SHA-256 digests on disk for ``entry``.

    Returns ``CheckResult`` entries with ``PASS``, ``FAIL``, or ``UNKNOWN``.
    """
    evidence_base = {"baseline_id": entry.id}
    if not entry.capture_path:
        return [
            CheckResult(
                id="baseline.integrity.capture_path",
                domain="baseline",
                name="Baseline capture path present",
                verdict=Verdict.UNKNOWN.value,
                message=f"baseline {entry.id!r} has no recorded capture_path",
                evidence=evidence_base,
            )
        ]

    if not entry.digests:
        return [
            CheckResult(
                id="baseline.integrity.digests",
                domain="baseline",
                name="Baseline digests present",
                verdict=Verdict.UNKNOWN.value,
                message=f"baseline {entry.id!r} has no recorded artifact digests",
                evidence=evidence_base,
            )
        ]

    capture_dir = Path(entry.capture_path)
    if not capture_dir.exists() or not capture_dir.is_dir():
        return [
            CheckResult(
                id="baseline.integrity.capture_dir",
                domain="baseline",
                name="Baseline capture directory accessible",
                verdict=Verdict.FAIL.value,
                message=f"baseline capture directory missing or not a directory for {entry.id!r}",
                evidence=evidence_base,
                details={"expected_artifacts": sorted(entry.digests.keys())},
            )
        ]

    results: list[CheckResult] = []
    for rel_name in sorted(entry.digests.keys()):
        expected = str(entry.digests[rel_name]).lower()
        norm_rel = rel_name.replace("\\", "/")
        rel_path = Path(norm_rel)
        suffix = _safe_check_suffix(norm_rel)
        item_evidence = {"baseline_id": entry.id, "artifact": norm_rel}

        if rel_path.is_absolute() or ".." in rel_path.parts:
            results.append(
                CheckResult(
                    id=f"baseline.integrity.{suffix}",
                    domain="baseline",
                    name=f"Baseline artifact integrity: {norm_rel}",
                    verdict=Verdict.FAIL.value,
                    message=f"unsafe relative artifact path recorded: {norm_rel}",
                    evidence=item_evidence,
                    details={"expected_sha256": expected, "actual_sha256": None},
                )
            )
            continue

        artifact_path = capture_dir / rel_path
        if not artifact_path.exists() or not artifact_path.is_file():
            results.append(
                CheckResult(
                    id=f"baseline.integrity.{suffix}",
                    domain="baseline",
                    name=f"Baseline artifact integrity: {norm_rel}",
                    verdict=Verdict.FAIL.value,
                    message=f"baseline artifact deleted or missing: {norm_rel}",
                    evidence=item_evidence,
                    details={"expected_sha256": expected, "actual_sha256": None},
                )
            )
            continue

        try:
            actual = sha256_file(artifact_path).lower()
        except OSError as exc:
            results.append(
                CheckResult(
                    id=f"baseline.integrity.{suffix}",
                    domain="baseline",
                    name=f"Baseline artifact integrity: {norm_rel}",
                    verdict=Verdict.UNKNOWN.value,
                    message=f"unable to read baseline artifact {norm_rel}: {type(exc).__name__}",
                    evidence=item_evidence,
                    details={"expected_sha256": expected, "actual_sha256": None},
                )
            )
            continue

        if actual != expected:
            results.append(
                CheckResult(
                    id=f"baseline.integrity.{suffix}",
                    domain="baseline",
                    name=f"Baseline artifact integrity: {norm_rel}",
                    verdict=Verdict.FAIL.value,
                    message=f"baseline artifact digest mismatch (tampered): {norm_rel}",
                    evidence=item_evidence,
                    details={"expected_sha256": expected, "actual_sha256": actual},
                )
            )
        else:
            results.append(
                CheckResult(
                    id=f"baseline.integrity.{suffix}",
                    domain="baseline",
                    name=f"Baseline artifact integrity: {norm_rel}",
                    verdict=Verdict.PASS.value,
                    message=f"baseline artifact digest verified: {norm_rel}",
                    evidence=item_evidence,
                    details={"expected_sha256": expected, "actual_sha256": actual},
                )
            )

    return results
