"""Automated local regression bisector with worktree and cache isolation.

Clean-room, Python 3 stdlib-only bisection engine for linear first-parent and
general DAG git histories, with optional independent dependency bisection via
ephemeral Cargo ``[patch]`` overrides, strict golden-cache isolation, atomic
resumable state persistence, and sanitized JSON/Markdown reporting.

Direct isolated invocation (supported alongside ``tools/regression.py``):
    python3 -I tools/regression/bisect.py --help
    python3 -I tools/regression/bisect.py --repo <DIR> --good <SHA> --bad <SHA> --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Protocol, Sequence, runtime_checkable

if __package__ in (None, ""):
    _TOOLS_DIR = str(Path(__file__).resolve().parent.parent)
    if _TOOLS_DIR not in sys.path:
        sys.path.insert(0, _TOOLS_DIR)
    from regression.bundle import check_bundle_completeness, load_bundle
    from regression.contracts import (
        PRIVACY_MODE_LOCAL,
        PRIVACY_MODE_SANITIZED,
        SCHEMA_VERSION,
        VALID_PRIVACY_MODES,
        CaptureBundle,
        Verdict,
        _sanitize_value,
        combine_verdicts,
        sanitize_text,
        sha256_file,
        utc_now_iso,
        write_json_atomic,
    )
else:
    from .bundle import check_bundle_completeness, load_bundle
    from .contracts import (
        PRIVACY_MODE_LOCAL,
        PRIVACY_MODE_SANITIZED,
        SCHEMA_VERSION,
        VALID_PRIVACY_MODES,
        CaptureBundle,
        Verdict,
        _sanitize_value,
        combine_verdicts,
        sanitize_text,
        sha256_file,
        utc_now_iso,
        write_json_atomic,
    )

UNTESTED = "UNTESTED"

BISECT_VERDICTS: frozenset[str] = frozenset(
    {
        Verdict.PASS.value,
        Verdict.FAIL.value,
        Verdict.INCONCLUSIVE.value,
        Verdict.BUILD_ERROR.value,
    }
)

VALID_BISECT_MODES: frozenset[str] = frozenset({"repo", "dep"})
VALID_CACHE_MODES: frozenset[str] = frozenset({"cold", "copy-golden"})
VALID_REPORT_STATUSES: frozenset[str] = frozenset(
    {
        "EXACT_CULPRIT",
        "NARROWED_RANGE",
        "INCOMPLETE",
        "DRY_RUN",
        "ENDPOINT_INVALID",
    }
)

CACHE_SUFFIXES: tuple[str, ...] = (
    ".pipeline_usage.bin",
    ".spvcache.wal",
    ".spvcache",
    ".bin",
)

DEFAULT_EXE_NAME = "nyxia-app.exe"

_HEX_REV_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_CMD_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")
_CARGO_LOCK_PKG_SPLIT_RE = re.compile(r"(?m)^\[\[package\]\]\s*$")
_CARGO_LOCK_NAME_RE = re.compile(r'(?m)^name\s*=\s*"([^"]+)"')
_CARGO_LOCK_SOURCE_RE = re.compile(r'(?m)^source\s*=\s*"git\+([^"]+)"')
_CARGO_SRC_REV_HASH_RE = re.compile(r"#([0-9a-fA-F]{7,40})\b")
_CARGO_SRC_REV_PARAM_RE = re.compile(r"[?&]rev=([0-9a-fA-F]{7,40})\b")
_CARGO_TOML_ENTRY_RE = re.compile(
    r'(?m)^\s*([A-Za-z0-9_-]+)\s*=\s*\{([^}\n]*)\}'
)
_CARGO_TOML_GIT_RE = re.compile(r'git\s*=\s*"([^"]+)"')
_CARGO_TOML_REV_RE = re.compile(r'rev\s*=\s*"([0-9a-fA-F]{7,40})"')


class BisectError(RuntimeError):
    """Raised on invalid git ranges, missing inputs, or bisection setup errors."""


class CacheTamperError(BisectError):
    """Raised when a golden cache overlaps a trial dir or mutates across a trial."""


class StateConfigMismatchError(BisectError):
    """Raised when resuming a bisect state whose config fingerprint disagrees."""


def coerce_bisect_verdict(value: str | Verdict | None) -> str:
    """Map any verdict-like token into the 4-outcome bisect verdict model.

    Safety invariant: ``UNKNOWN``, ``WARN``, ``None``, and unrecognized tokens
    ALWAYS map to ``INCONCLUSIVE`` — never ``PASS``.
    """
    if value is None:
        return Verdict.INCONCLUSIVE.value
    token = value.value if isinstance(value, Verdict) else str(value).strip().upper()
    if token in BISECT_VERDICTS:
        return token
    return Verdict.INCONCLUSIVE.value


def _run_git(
    repo: Path | str,
    *args: str,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    cmd = ["git", "-C", str(repo), *args]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
        )
    except FileNotFoundError as exc:
        raise BisectError("git executable not found on PATH") from exc
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        if len(detail) > 600:
            detail = detail[:600] + "..."
        raise BisectError(f"git {' '.join(args[:3])} failed (rc={proc.returncode}): {detail}")
    return proc


def resolve_commit(repo: Path | str, rev: str) -> str:
    """Resolve ``rev`` to a full 40-char commit SHA."""
    if not rev or not rev.strip():
        raise BisectError("commit revision must be non-empty")
    proc = _run_git(repo, "rev-parse", "--verify", f"{rev}^{{commit}}", check=False)
    if proc.returncode != 0:
        raise BisectError(f"unable to resolve commit {rev!r}")
    sha = proc.stdout.strip().lower()
    if len(sha) != 40:
        raise BisectError(f"unexpected commit SHA length for {rev!r}: {sha!r}")
    return sha


def is_ancestor(repo: Path | str, ancestor: str, descendant: str) -> bool:
    """Return True if ``ancestor`` is an ancestor of ``descendant``."""
    proc = _run_git(repo, "merge-base", "--is-ancestor", ancestor, descendant, check=False)
    if proc.returncode == 0:
        return True
    if proc.returncode == 1:
        return False
    detail = (proc.stderr or proc.stdout).strip()
    raise BisectError(f"git merge-base --is-ancestor failed: {detail}")


def _has_parent(repo: Path | str, rev: str) -> bool:
    proc = _run_git(repo, "rev-parse", "--verify", "--quiet", f"{rev}^", check=False)
    return proc.returncode == 0


def commit_subject(repo: Path | str, rev: str) -> str:
    """Return the single-line commit subject for ``rev``."""
    return _run_git(repo, "show", "-s", "--format=%s", rev).stdout.strip()


def commit_changed_files(repo: Path | str, rev: str) -> list[str]:
    """Return the sorted list of files touched by ``rev`` (handles root commits)."""
    out = _run_git(
        repo, "diff-tree", "--no-commit-id", "--name-only", "-r", "--root", rev
    ).stdout
    files = [line.strip() for line in out.splitlines() if line.strip()]
    return sorted(dict.fromkeys(files))


def diff_name_status(repo: Path | str, from_rev: str, to_rev: str) -> list[dict[str, str]]:
    """Return ``[{status, path}]`` entries for ``from_rev..to_rev``."""
    out = _run_git(repo, "diff", "--name-status", f"{from_rev}..{to_rev}").stdout
    entries: list[dict[str, str]] = []
    for raw_line in out.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) >= 3:
            entries.append({"status": parts[0], "path": parts[2]})
        elif len(parts) == 2:
            entries.append({"status": parts[0], "path": parts[1]})
    return entries


def _url_matches_dep(url: str, dep_name: str) -> bool:
    normalized = url.split("?", 1)[0].split("#", 1)[0].rstrip("/")
    if normalized.endswith(".git"):
        normalized = normalized[:-4]
    tail = normalized.rsplit("/", 1)[-1]
    return tail.lower() == dep_name.lower()


def _extract_rev_from_git_source(source_url: str) -> str | None:
    m_hash = _CARGO_SRC_REV_HASH_RE.search(source_url)
    if m_hash:
        return m_hash.group(1).lower()
    m_param = _CARGO_SRC_REV_PARAM_RE.search(source_url)
    if m_param:
        return m_param.group(1).lower()
    return None


def _parse_pin_from_cargo_lock(text: str, dep_name: str) -> str | None:
    for block in _CARGO_LOCK_PKG_SPLIT_RE.split(text):
        m_src = _CARGO_LOCK_SOURCE_RE.search(block)
        if not m_src:
            continue
        source_url = m_src.group(1)
        m_name = _CARGO_LOCK_NAME_RE.search(block)
        pkg_name = m_name.group(1) if m_name else ""
        if _url_matches_dep(source_url, dep_name) or pkg_name.lower() == dep_name.lower():
            rev = _extract_rev_from_git_source(source_url)
            if rev:
                return rev
    return None


def _parse_pin_from_cargo_toml(text: str, dep_name: str) -> str | None:
    dep_lower = dep_name.lower()
    for match in _CARGO_TOML_ENTRY_RE.finditer(text):
        key = match.group(1)
        body = match.group(2)
        m_rev = _CARGO_TOML_REV_RE.search(body)
        if not m_rev:
            continue
        m_git = _CARGO_TOML_GIT_RE.search(body)
        git_url = m_git.group(1) if m_git else ""
        if (
            key.lower() == dep_lower
            or key.lower().startswith(f"{dep_lower}-")
            or (git_url and _url_matches_dep(git_url, dep_name))
        ):
            return m_rev.group(1).lower()
    return None


def extract_dep_pin(repo: Path | str, rev: str, dep_name: str = "gantry") -> str | None:
    """Extract the pinned git revision for ``dep_name`` at ``rev``.

    Inspects ``Cargo.lock`` first, falling back to ``Cargo.toml`` if absent or
    if no matching dependency entry is present in the lockfile.
    """
    if not dep_name or not dep_name.strip():
        return None
    for filename, parser in (
        ("Cargo.lock", _parse_pin_from_cargo_lock),
        ("Cargo.toml", _parse_pin_from_cargo_toml),
    ):
        proc = _run_git(repo, "show", f"{rev}:{filename}", check=False)
        if proc.returncode == 0 and proc.stdout:
            pin = parser(proc.stdout, dep_name)
            if pin is not None:
                return pin
    return None


@dataclass
class CommitInfo:
    """Metadata for a single commit in a bisection candidate sequence."""

    index: int
    sha: str
    short_sha: str
    subject: str
    dep_sha: str | None = None
    changed_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "sha": self.sha,
            "short_sha": self.short_sha,
            "subject": self.subject,
            "dep_sha": self.dep_sha,
            "changed_files": list(self.changed_files),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CommitInfo:
        sha = str(data["sha"]).lower()
        return cls(
            index=int(data["index"]),
            sha=sha,
            short_sha=str(data.get("short_sha") or sha[:7]),
            subject=str(data.get("subject", "")),
            dep_sha=str(data["dep_sha"]).lower() if data.get("dep_sha") is not None else None,
            changed_files=[str(p) for p in (data.get("changed_files") or [])],
        )


def enumerate_commits(
    repo: Path | str,
    good: str,
    bad: str,
    *,
    first_parent: bool = True,
    pathspec: str | None = None,
    dep_name: str = "gantry",
    include_files: bool = True,
    include_dep_pin: bool = True,
) -> list[CommitInfo]:
    """Enumerate ordered candidate commits from ``good`` (index 0) to ``bad``.

    Validates that ``good`` is a strict ancestor of ``bad`` (rejecting inverted
    or unrelated ranges with ``BisectError``). Uses ``--first-parent`` by
    default, with root-commit fallback when ``good`` has no parent.

    Note: when ``first_parent=False``, candidates are ordered with
    ``--ancestry-path --topo-order``. Binary search assumes monotonicity along
    that linear order, which may not hold across parallel branches in general
    merge DAGs.
    """
    repo_path = Path(repo)
    if not repo_path.is_dir():
        raise BisectError(f"repository directory not found: {repo_path}")

    good_sha = resolve_commit(repo_path, good)
    bad_sha = resolve_commit(repo_path, bad)
    if good_sha == bad_sha:
        raise BisectError("good and bad resolve to the same commit")

    if not is_ancestor(repo_path, good_sha, bad_sha):
        if is_ancestor(repo_path, bad_sha, good_sha):
            raise BisectError("inverted commit range: bad is an ancestor of good")
        raise BisectError("unrelated commit range: good is not an ancestor of bad")

    shas: list[str]
    if first_parent:
        rev_args: list[str] = ["rev-list", "--reverse", "--first-parent"]
        if _has_parent(repo_path, good_sha):
            rev_args.append(f"{good_sha}^..{bad_sha}")
        else:
            # Root commit fallback: good_sha has no parent commit.
            rev_args.append(bad_sha)
        if pathspec:
            rev_args.extend(["--", pathspec])
        out = _run_git(repo_path, *rev_args).stdout
        raw_shas = [line.strip().lower() for line in out.splitlines() if line.strip()]
        if pathspec:
            # Keep endpoints explicit even when pathspec excludes them.
            if good_sha not in raw_shas:
                full_check = _run_git(
                    repo_path,
                    "rev-list",
                    "--reverse",
                    "--first-parent",
                    f"{good_sha}^..{bad_sha}" if _has_parent(repo_path, good_sha) else bad_sha,
                ).stdout
                full_chain = [line.strip().lower() for line in full_check.splitlines() if line.strip()]
                if good_sha not in full_chain:
                    raise BisectError(
                        "good commit is not on the first-parent chain of bad; "
                        "retry with first_parent=False"
                    )
            shas = [good_sha] + [s for s in raw_shas if s not in (good_sha, bad_sha)] + [bad_sha]
        else:
            if good_sha not in raw_shas:
                raise BisectError(
                    "good commit is not on the first-parent chain of bad; "
                    "retry with first_parent=False"
                )
            start_idx = raw_shas.index(good_sha)
            shas = raw_shas[start_idx:]
            if not shas or shas[-1] != bad_sha:
                raise BisectError("failed to bound first-parent commit range cleanly")
    else:
        rev_args = [
            "rev-list",
            "--reverse",
            "--ancestry-path",
            "--topo-order",
            f"{good_sha}..{bad_sha}",
        ]
        if pathspec:
            rev_args.extend(["--", pathspec])
        out = _run_git(repo_path, *rev_args).stdout
        interior = [line.strip().lower() for line in out.splitlines() if line.strip()]
        shas = [good_sha] + [s for s in interior if s not in (good_sha, bad_sha)] + [bad_sha]

    commits: list[CommitInfo] = []
    for idx, sha in enumerate(shas):
        commits.append(
            CommitInfo(
                index=idx,
                sha=sha,
                short_sha=sha[:7],
                subject=commit_subject(repo_path, sha),
                dep_sha=extract_dep_pin(repo_path, sha, dep_name) if include_dep_pin else None,
                changed_files=commit_changed_files(repo_path, sha) if include_files else [],
            )
        )
    return commits


@dataclass
class TrialOutcome:
    """Result returned by a ``TrialExecutor`` for one candidate evaluation."""

    verdict: str
    reason: str = ""
    exit_code: int | None = None
    duration_secs: float = 0.0
    build_source: str = "none"
    cache_warmth: str = "unknown"
    metrics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.verdict = coerce_bisect_verdict(self.verdict)


@dataclass
class TrialAttempt:
    """Persisted record of one execution attempt for a candidate commit."""

    attempt: int
    verdict: str
    build_source: str = "none"
    cache_warmth: str = "unknown"
    exit_code: int | None = None
    duration_secs: float = 0.0
    reason: str = ""
    timestamp_utc: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.verdict = coerce_bisect_verdict(self.verdict)
        if not self.timestamp_utc:
            self.timestamp_utc = utc_now_iso()

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "verdict": self.verdict,
            "build_source": self.build_source,
            "cache_warmth": self.cache_warmth,
            "exit_code": self.exit_code,
            "duration_secs": round(float(self.duration_secs), 4),
            "reason": self.reason,
            "timestamp_utc": self.timestamp_utc,
            "metrics": dict(self.metrics),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrialAttempt:
        return cls(
            attempt=int(data.get("attempt", 1)),
            verdict=str(data.get("verdict", Verdict.INCONCLUSIVE.value)),
            build_source=str(data.get("build_source", "none")),
            cache_warmth=str(data.get("cache_warmth", "unknown")),
            exit_code=int(data["exit_code"]) if data.get("exit_code") is not None else None,
            duration_secs=float(data.get("duration_secs", 0.0)),
            reason=str(data.get("reason", "")),
            timestamp_utc=str(data.get("timestamp_utc", "")),
            metrics=dict(data.get("metrics") or {}),
        )


@dataclass
class CandidateState:
    """Mutable bisection state for one commit in the candidate sequence."""

    commit: CommitInfo
    verdict: str = UNTESTED
    reason: str = ""
    attempts: list[TrialAttempt] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.verdict != UNTESTED:
            self.verdict = coerce_bisect_verdict(self.verdict)

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.commit.to_dict(),
            "verdict": self.verdict,
            "reason": self.reason,
            "attempts": [a.to_dict() for a in self.attempts],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidateState:
        return cls(
            commit=CommitInfo.from_dict(data),
            verdict=str(data.get("verdict", UNTESTED)),
            reason=str(data.get("reason", "")),
            attempts=[TrialAttempt.from_dict(a) for a in (data.get("attempts") or [])],
        )


def _paths_overlap(path_a: Path, path_b: Path) -> bool:
    ra = path_a.resolve(strict=False)
    rb = path_b.resolve(strict=False)
    return ra == rb or ra in rb.parents or rb in ra.parents


def _is_cache_file(path: Path) -> bool:
    name = path.name.lower()
    return path.is_file() and any(name.endswith(suffix) for suffix in CACHE_SUFFIXES)


class CacheSandbox:
    """Strict read-only golden cache isolation for per-trial execution.

    Only ``"cold"`` and ``"copy-golden"`` modes are permitted. In-place cache
    reuse is explicitly forbidden to prevent destructive compaction/checkpoint
    writes from corrupting golden caches.
    """

    def __init__(
        self,
        cache_mode: str = "cold",
        *,
        golden_cache_dir: Path | str | None = None,
    ) -> None:
        if cache_mode not in VALID_CACHE_MODES:
            raise ValueError(
                f"unsupported cache_mode {cache_mode!r}; allowed: {sorted(VALID_CACHE_MODES)}"
            )
        self.cache_mode = cache_mode
        self.golden_cache_dir = Path(golden_cache_dir) if golden_cache_dir is not None else None
        self.golden_manifest: dict[str, dict[str, Any]] = {}
        if self.cache_mode == "copy-golden":
            if self.golden_cache_dir is None:
                raise BisectError("golden_cache_dir is required for cache_mode='copy-golden'")
            if not self.golden_cache_dir.is_dir():
                raise BisectError(f"golden cache directory not found: {self.golden_cache_dir}")
            self.golden_manifest = self.snapshot_golden()

    def snapshot_golden(self) -> dict[str, dict[str, Any]]:
        """Hash every matching cache file in ``golden_cache_dir``."""
        if self.golden_cache_dir is None or not self.golden_cache_dir.is_dir():
            return {}
        manifest: dict[str, dict[str, Any]] = {}
        for entry in sorted(self.golden_cache_dir.iterdir()):
            if _is_cache_file(entry):
                manifest[entry.name] = {
                    "bytes": entry.stat().st_size,
                    "sha256": sha256_file(entry),
                }
        return manifest

    def verify_golden(self, expected: Mapping[str, Mapping[str, Any]] | None = None) -> bool:
        """Verify golden cache files match ``expected`` (or the initial snapshot)."""
        if self.cache_mode != "copy-golden" or self.golden_cache_dir is None:
            return True
        baseline = dict(self.golden_manifest if expected is None else expected)
        if not self.golden_cache_dir.is_dir():
            raise CacheTamperError(
                f"golden cache directory disappeared: {self.golden_cache_dir.name}"
            )
        current = self.snapshot_golden()
        if set(current.keys()) != set(baseline.keys()):
            added = sorted(set(current.keys()) - set(baseline.keys()))
            removed = sorted(set(baseline.keys()) - set(current.keys()))
            raise CacheTamperError(
                f"golden cache file set changed (added={added}, removed={removed})"
            )
        for name, exp_meta in sorted(baseline.items()):
            cur_meta = current[name]
            if cur_meta["sha256"] != exp_meta["sha256"] or cur_meta["bytes"] != exp_meta["bytes"]:
                raise CacheTamperError(f"golden cache file mutated: {name}")
        return True

    @contextmanager
    def prepare_trial(self, trial_dir: Path | str) -> Iterator[Path]:
        """Prepare an isolated per-trial cache directory and verify integrity on exit."""
        trial_path = Path(trial_dir)
        if self.golden_cache_dir is not None and _paths_overlap(trial_path, self.golden_cache_dir):
            raise CacheTamperError("trial directory overlaps golden cache directory")

        cache_dir = trial_path / "cache"
        if self.golden_cache_dir is not None and _paths_overlap(cache_dir, self.golden_cache_dir):
            raise CacheTamperError("trial cache directory overlaps golden cache directory")

        if cache_dir.exists():
            shutil.rmtree(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

        if self.cache_mode == "copy-golden":
            assert self.golden_cache_dir is not None
            self.verify_golden()
            for name in sorted(self.golden_manifest.keys()):
                src = self.golden_cache_dir / name
                dst = cache_dir / name
                shutil.copy2(src, dst)

        try:
            yield cache_dir
        finally:
            if cache_dir.exists():
                shutil.rmtree(cache_dir, ignore_errors=True)
            if self.cache_mode == "copy-golden":
                self.verify_golden()


@dataclass
class BuildResult:
    """Outcome of a single ``WorktreeBuilder.build`` invocation."""

    success: bool
    binary_path: Path | None
    build_source: str
    error: str = ""
    exit_code: int | None = None
    stderr_tail: str = ""


def _toml_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def write_dep_patch_config(
    consumer_wt: Path | str,
    dep_url: str,
    dep_crate_paths: Mapping[str, Path | str],
) -> Path:
    """Write ``[patch."<dep_url>"]`` inside ``<consumer_wt>/.cargo/config.toml`` only."""
    if not dep_url or not dep_url.strip():
        raise BisectError("dep_url must be non-empty when injecting Cargo [patch]")
    if not dep_crate_paths:
        raise BisectError("dep_crate_paths must be non-empty when injecting Cargo [patch]")
    cargo_dir = Path(consumer_wt) / ".cargo"
    cargo_dir.mkdir(parents=True, exist_ok=True)
    config_path = cargo_dir / "config.toml"
    lines = [f'[patch."{_toml_escape(dep_url)}"]']
    for crate_name, crate_path in sorted(dep_crate_paths.items()):
        posix_path = Path(crate_path).resolve(strict=False).as_posix()
        lines.append(f'{crate_name} = {{ path = "{_toml_escape(posix_path)}" }}')
    config_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return config_path


def _copy_file_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        tmp = None
    finally:
        if tmp is not None and tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


class WorktreeBuilder:
    """Builds candidate commits in isolated detached git worktrees.

    Preserves exact lowercase executable basenames (e.g. ``nyxia-app.exe``)
    inside ``<immutable_dir>/<host_sha>-<dep_sha>/<exe_name>`` subdirectories
    (keyed by full lowercase SHAs to prevent prefix collisions) and guarantees
    worktree removal and ``git worktree prune`` in ``finally``.
    """

    def __init__(
        self,
        repo: Path | str,
        work_dir: Path | str,
        *,
        target_dir: Path | str | None = None,
        immutable_dir: Path | str | None = None,
        exe_name: str = DEFAULT_EXE_NAME,
        dep_name: str = "gantry",
        package: str = "nyxia-app",
        populate_immutable: bool = False,
        no_immutable_cache: bool = False,
        allow_fetch: bool = False,
        build_fn: Callable[[Path, Path | None, dict[str, str], list[str]], BuildResult] | None = None,
    ) -> None:
        if Path(exe_name).name != exe_name or exe_name != exe_name.lower() or not exe_name:
            raise BisectError(
                f"exe_name must be an exact lowercase basename (got {exe_name!r})"
            )
        self.repo = Path(repo)
        self.work_dir = Path(work_dir)
        self.target_dir = Path(target_dir) if target_dir is not None else (self.work_dir / "cargo-target")
        self.immutable_dir = Path(immutable_dir) if immutable_dir is not None else None
        self.exe_name = exe_name
        self.dep_name = dep_name
        self.package = package
        self.populate_immutable = populate_immutable
        self.no_immutable_cache = no_immutable_cache
        self.allow_fetch = allow_fetch
        self.build_fn = build_fn

    def immutable_binary_path(self, host_sha: str, dep_sha: str | None = None) -> Path | None:
        if self.immutable_dir is None:
            return None
        host_key = host_sha.strip().lower()
        dep_key = dep_sha.strip().lower() if dep_sha else "nodep"
        return self.immutable_dir / f"{host_key}-{dep_key}" / self.exe_name

    def check_immutable_cache(self, host_sha: str, dep_sha: str | None = None) -> Path | None:
        if self.no_immutable_cache:
            return None
        path = self.immutable_binary_path(host_sha, dep_sha)
        if path is not None and path.is_file():
            return path
        return None

    def create_detached_worktree(self, repo: Path | str, wt_path: Path, rev: str) -> Path:
        wt_path.parent.mkdir(parents=True, exist_ok=True)
        _run_git(repo, "worktree", "add", "--detach", str(wt_path), rev)
        return wt_path

    def remove_worktree(self, repo: Path | str, wt_path: Path) -> None:
        _run_git(repo, "worktree", "remove", "--force", str(wt_path), check=False)
        if wt_path.exists():
            shutil.rmtree(wt_path, ignore_errors=True)
        _run_git(repo, "worktree", "prune", check=False)

    @contextmanager
    def detached_worktree(
        self,
        repo: Path | str,
        rev: str,
        *,
        label: str = "wt",
    ) -> Iterator[Path]:
        """Create a detached ephemeral worktree and guarantee cleanup on exit."""
        wt_path = self.work_dir / f"bisect-{label}-{rev[:7]}-{uuid.uuid4().hex[:8]}"
        self.create_detached_worktree(repo, wt_path, rev)
        try:
            yield wt_path
        finally:
            self.remove_worktree(repo, wt_path)

    def _default_cargo_build(
        self,
        host_wt: Path,
        env: dict[str, str],
        cmd: list[str],
    ) -> BuildResult:
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(host_wt),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
            )
        except FileNotFoundError as exc:
            return BuildResult(
                success=False,
                binary_path=None,
                build_source="worktree_build",
                error="cargo executable not found on PATH",
                exit_code=None,
                stderr_tail=str(exc),
            )
        stderr_tail = "\n".join((proc.stderr or "").splitlines()[-40:])
        if proc.returncode != 0:
            return BuildResult(
                success=False,
                binary_path=None,
                build_source="worktree_build",
                error=f"build failed with exit code {proc.returncode}",
                exit_code=proc.returncode,
                stderr_tail=stderr_tail,
            )
        built = self.target_dir / "release" / self.exe_name
        if not built.is_file():
            return BuildResult(
                success=False,
                binary_path=None,
                build_source="worktree_build",
                error=f"expected built binary missing: {self.exe_name}",
                exit_code=proc.returncode,
                stderr_tail=stderr_tail,
            )
        return BuildResult(
            success=True,
            binary_path=built,
            build_source="worktree_build",
            exit_code=0,
            stderr_tail=stderr_tail,
        )

    def build(
        self,
        host_sha: str,
        dep_sha: str | None = None,
        *,
        bisect_dep: bool = False,
        host_rev: str | None = None,
        dep_repo: Path | str | None = None,
        dep_url: str | None = None,
        dep_crates: Mapping[str, str] | Sequence[str] | None = None,
    ) -> BuildResult:
        """Return cached binary path or build inside isolated detached worktree(s)."""
        effective_host = (host_rev or host_sha or "").strip()
        if bisect_dep and not effective_host:
            raise BisectError("bisect_dep=True requires host_rev or host_sha")
        if effective_host and len(effective_host) != 40 and self.repo.is_dir():
            effective_host = resolve_commit(self.repo, effective_host)
        else:
            effective_host = effective_host.lower()

        effective_dep = dep_sha.strip() if dep_sha is not None else None
        if not bisect_dep and effective_dep is None:
            effective_dep = extract_dep_pin(self.repo, effective_host, self.dep_name)
        if effective_dep is not None:
            if bisect_dep and dep_repo is not None and len(effective_dep) != 40 and Path(dep_repo).is_dir():
                effective_dep = resolve_commit(dep_repo, effective_dep)
            else:
                effective_dep = effective_dep.lower()

        cached = self.check_immutable_cache(effective_host, effective_dep)
        if cached is not None:
            return BuildResult(success=True, binary_path=cached, build_source="immutable_cache")

        env = dict(os.environ)
        env["CARGO_TARGET_DIR"] = str(self.target_dir)

        if bisect_dep:
            if dep_repo is None or effective_dep is None or not dep_url or not dep_crates:
                raise BisectError(
                    "bisect_dep=True requires dep_repo, dep_sha, dep_url, and dep_crates"
                )
            with self.detached_worktree(self.repo, effective_host, label="host") as host_wt:
                with self.detached_worktree(dep_repo, effective_dep, label="dep") as dep_wt:
                    crate_map: dict[str, Path] = {}
                    if isinstance(dep_crates, Mapping):
                        for name, rel in dep_crates.items():
                            crate_map[name] = dep_wt / rel
                    else:
                        for name in dep_crates:
                            crate_map[name] = dep_wt / "crates" / name
                    write_dep_patch_config(host_wt, dep_url, crate_map)
                    cmd = ["cargo", "build", "--release", "-p", self.package]
                    if not self.allow_fetch:
                        cmd.append("--offline")
                    if self.build_fn is not None:
                        result = self.build_fn(host_wt, dep_wt, env, cmd)
                    else:
                        result = self._default_cargo_build(host_wt, env, cmd)
        else:
            with self.detached_worktree(self.repo, effective_host, label="host") as host_wt:
                cmd = ["cargo", "build", "--release", "--locked", "-p", self.package]
                if not self.allow_fetch:
                    cmd.append("--offline")
                if self.build_fn is not None:
                    result = self.build_fn(host_wt, None, env, cmd)
                else:
                    result = self._default_cargo_build(host_wt, env, cmd)

        if result.success and result.binary_path is not None and self.populate_immutable:
            dest = self.immutable_binary_path(effective_host, effective_dep)
            if dest is not None and result.binary_path.resolve(strict=False) != dest.resolve(strict=False):
                _copy_file_atomic(result.binary_path, dest)
                result = BuildResult(
                    success=True,
                    binary_path=dest,
                    build_source=result.build_source,
                    exit_code=result.exit_code,
                    stderr_tail=result.stderr_tail,
                )
        return result


@runtime_checkable
class TrialExecutor(Protocol):
    """Protocol implemented by all regression bisection executors."""

    def run_trial(self, commit: CommitInfo) -> TrialOutcome:
        """Evaluate ``commit`` and return a 4-outcome ``TrialOutcome``."""


class DryRunExecutor:
    """Planning executor that never builds worktrees or runs subprocesses."""

    def __init__(
        self,
        *,
        builder: WorktreeBuilder | None = None,
        host_rev: str | None = None,
    ) -> None:
        self.builder = builder
        self.host_rev = host_rev

    def run_trial(self, commit: CommitInfo) -> TrialOutcome:
        cached_hit = False
        if self.builder is not None:
            host_sha = self.host_rev or commit.sha
            dep_sha = commit.sha if self.host_rev is not None else commit.dep_sha
            cached_hit = self.builder.check_immutable_cache(host_sha, dep_sha) is not None
        return TrialOutcome(
            verdict=Verdict.INCONCLUSIVE.value,
            reason="dry-run plan only",
            build_source="immutable_cache" if cached_hit else "dry_run",
            cache_warmth="not_applicable",
            metrics={
                "cached_binary": cached_hit,
                "changed_files_count": len(commit.changed_files),
            },
        )


def map_command_exit_code(exit_code: int) -> str:
    """Map predicate command exit codes into the 4-outcome bisect model.

    ``0 -> PASS``, ``1 -> FAIL``, ``2 -> BUILD_ERROR``,
    ``3 / 125 / any other code -> INCONCLUSIVE`` (never coerced to ``PASS``).
    """
    if exit_code == 0:
        return Verdict.PASS.value
    if exit_code == 1:
        return Verdict.FAIL.value
    if exit_code == 2:
        return Verdict.BUILD_ERROR.value
    return Verdict.INCONCLUSIVE.value


class CommandExecutor:
    """Runs a local CPU-only command/predicate per candidate commit."""

    def __init__(
        self,
        command: Sequence[str] | str,
        *,
        timeout_secs: float = 180.0,
        cwd: Path | str | None = None,
        env: Mapping[str, str] | None = None,
        builder: WorktreeBuilder | None = None,
        cache_sandbox: CacheSandbox | None = None,
        trial_root: Path | str | None = None,
        verdict_json_name: str | None = None,
        bisect_dep: bool = False,
        host_rev: str | None = None,
        dep_repo: Path | str | None = None,
        dep_url: str | None = None,
        dep_crates: Mapping[str, str] | Sequence[str] | None = None,
    ) -> None:
        if bisect_dep and builder is not None and not (host_rev and host_rev.strip()):
            raise BisectError("CommandExecutor with bisect_dep=True and builder requires host_rev")
        self.command = command
        self.timeout_secs = float(timeout_secs)
        self.cwd = Path(cwd) if cwd is not None else None
        self.env = dict(env) if env is not None else None
        self.builder = builder
        self.cache_sandbox = cache_sandbox
        self.trial_root = Path(trial_root) if trial_root is not None else None
        self.verdict_json_name = verdict_json_name
        self.bisect_dep = bool(bisect_dep)
        self.host_rev = host_rev
        self.dep_repo = Path(dep_repo) if dep_repo is not None else None
        self.dep_url = dep_url
        if isinstance(dep_crates, Mapping):
            self.dep_crates: dict[str, str] | list[str] | None = dict(dep_crates)
        elif dep_crates is not None:
            self.dep_crates = list(dep_crates)
        else:
            self.dep_crates = None

    def _format_cmd(self, mapping: dict[str, str]) -> list[str]:
        parts = shlex.split(self.command) if isinstance(self.command, str) else list(self.command)

        def _replace(match: re.Match[str]) -> str:
            key = match.group(1)
            return mapping[key] if key in mapping else match.group(0)

        return [_CMD_PLACEHOLDER_RE.sub(_replace, part) for part in parts]

    def _read_verdict_json(self, path: Path) -> tuple[str, str, dict[str, Any]] | None:
        if not path.is_file():
            return (Verdict.INCONCLUSIVE.value, "missing verdict JSON file", {})
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return (Verdict.INCONCLUSIVE.value, "corrupt verdict JSON file", {})
        if not isinstance(payload, dict) or "verdict" not in payload:
            return (Verdict.INCONCLUSIVE.value, "invalid verdict JSON schema", {})
        raw = str(payload.get("verdict", "")).strip().upper()
        if raw not in BISECT_VERDICTS:
            return (Verdict.INCONCLUSIVE.value, f"unknown verdict token {raw!r} in JSON", {})
        reason = str(payload.get("reason", ""))
        metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}
        return (raw, reason, dict(metrics))

    def _run_subprocess(
        self,
        cmd: list[str],
        *,
        build_source: str,
        cache_warmth: str,
        verdict_json_path: Path | None,
    ) -> TrialOutcome:
        run_env = dict(os.environ)
        if self.env:
            run_env.update(self.env)
        start = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.cwd) if self.cwd is not None else None,
                env=run_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_secs,
                shell=False,
            )
        except subprocess.TimeoutExpired:
            elapsed = time.monotonic() - start
            return TrialOutcome(
                verdict=Verdict.INCONCLUSIVE.value,
                reason=f"command timed out after {self.timeout_secs}s",
                exit_code=None,
                duration_secs=elapsed,
                build_source=build_source,
                cache_warmth=cache_warmth,
            )
        except OSError as exc:
            elapsed = time.monotonic() - start
            return TrialOutcome(
                verdict=Verdict.INCONCLUSIVE.value,
                reason=f"command failed to launch: {type(exc).__name__}",
                exit_code=None,
                duration_secs=elapsed,
                build_source=build_source,
                cache_warmth=cache_warmth,
            )
        elapsed = time.monotonic() - start
        exit_verdict = map_command_exit_code(proc.returncode)
        if verdict_json_path is not None:
            parsed = self._read_verdict_json(verdict_json_path)
            if parsed is not None:
                v, reason, metrics = parsed
                if v != exit_verdict:
                    return TrialOutcome(
                        verdict=Verdict.INCONCLUSIVE.value,
                        reason=(
                            f"verdict mismatch: json={v} vs exit={exit_verdict} "
                            f"(rc={proc.returncode})"
                        ),
                        exit_code=proc.returncode,
                        duration_secs=elapsed,
                        build_source=build_source,
                        cache_warmth=cache_warmth,
                        metrics=metrics,
                    )
                return TrialOutcome(
                    verdict=v,
                    reason=reason or f"verdict JSON ({v})",
                    exit_code=proc.returncode,
                    duration_secs=elapsed,
                    build_source=build_source,
                    cache_warmth=cache_warmth,
                    metrics=metrics,
                )
        return TrialOutcome(
            verdict=exit_verdict,
            reason=f"command exit code {proc.returncode}",
            exit_code=proc.returncode,
            duration_secs=elapsed,
            build_source=build_source,
            cache_warmth=cache_warmth,
        )

    def run_trial(self, commit: CommitInfo) -> TrialOutcome:
        build_source = "command"
        exe_path = ""
        if self.builder is not None:
            if self.bisect_dep:
                build_res = self.builder.build(
                    self.host_rev or "",
                    commit.sha,
                    bisect_dep=True,
                    host_rev=self.host_rev,
                    dep_repo=self.dep_repo,
                    dep_url=self.dep_url,
                    dep_crates=self.dep_crates,
                )
            else:
                build_res = self.builder.build(commit.sha, commit.dep_sha)
            if not build_res.success or build_res.binary_path is None:
                return TrialOutcome(
                    verdict=Verdict.BUILD_ERROR.value,
                    reason=build_res.error or "build failed",
                    exit_code=build_res.exit_code,
                    build_source=build_res.build_source,
                    cache_warmth="not_applicable",
                )
            exe_path = str(build_res.binary_path)
            build_source = build_res.build_source

        base_root = self.trial_root if self.trial_root is not None else (
            Path(self.cwd) if self.cwd is not None else Path.cwd()
        )
        trial_dir = base_root / f"trial-{commit.index}-{commit.short_sha}-{uuid.uuid4().hex[:6]}"
        verdict_json_path = (
            trial_dir / self.verdict_json_name if self.verdict_json_name else None
        )
        effective_dep_sha = commit.sha if self.bisect_dep else (commit.dep_sha or "")

        if self.cache_sandbox is not None:
            cache_warmth = self.cache_sandbox.cache_mode
            with self.cache_sandbox.prepare_trial(trial_dir) as cache_dir:
                mapping = {
                    "sha": commit.sha,
                    "short_sha": commit.short_sha,
                    "dep_sha": effective_dep_sha,
                    "host_rev": self.host_rev or "",
                    "index": str(commit.index),
                    "exe": exe_path,
                    "trial_dir": str(trial_dir),
                    "cache_dir": str(cache_dir),
                    "verdict_json": str(verdict_json_path or ""),
                }
                cmd = self._format_cmd(mapping)
                return self._run_subprocess(
                    cmd,
                    build_source=build_source,
                    cache_warmth=cache_warmth,
                    verdict_json_path=verdict_json_path,
                )

        trial_dir.mkdir(parents=True, exist_ok=True)
        mapping = {
            "sha": commit.sha,
            "short_sha": commit.short_sha,
            "dep_sha": effective_dep_sha,
            "host_rev": self.host_rev or "",
            "index": str(commit.index),
            "exe": exe_path,
            "trial_dir": str(trial_dir),
            "cache_dir": "",
            "verdict_json": str(verdict_json_path or ""),
        }
        try:
            cmd = self._format_cmd(mapping)
            return self._run_subprocess(
                cmd,
                build_source=build_source,
                cache_warmth="not_applicable",
                verdict_json_path=verdict_json_path,
            )
        finally:
            if verdict_json_path is None:
                shutil.rmtree(trial_dir, ignore_errors=True)


class ArchiveExecutor:
    """Evaluates a predicate function against pre-mapped capture bundle dirs."""

    def __init__(
        self,
        archive_map: Mapping[str, Path | str],
        predicate: Callable[[CaptureBundle, CommitInfo], str | Verdict | TrialOutcome | None],
        *,
        require_summary: bool = False,
        require_frame_inspect: bool = False,
        require_stderr: bool = False,
        require_pngs: bool = False,
    ) -> None:
        self.archive_map = {str(k).lower(): Path(v) for k, v in archive_map.items()}
        self.predicate = predicate
        self.require_summary = require_summary
        self.require_frame_inspect = require_frame_inspect
        self.require_stderr = require_stderr
        self.require_pngs = require_pngs

    def _lookup_dir(self, commit: CommitInfo) -> Path | None:
        if commit.sha in self.archive_map:
            return self.archive_map[commit.sha]
        if commit.short_sha in self.archive_map:
            return self.archive_map[commit.short_sha]
        matches = [
            path
            for key, path in self.archive_map.items()
            if commit.sha.startswith(key) or key.startswith(commit.short_sha)
        ]
        if len(matches) == 1:
            return matches[0]
        return None

    def run_trial(self, commit: CommitInfo) -> TrialOutcome:
        capture_dir = self._lookup_dir(commit)
        if capture_dir is None:
            return TrialOutcome(
                verdict=Verdict.INCONCLUSIVE.value,
                reason=f"no archived capture mapped for {commit.short_sha}",
                build_source="archive",
                cache_warmth="not_applicable",
            )
        start = time.monotonic()
        bundle = load_bundle(capture_dir, bundle_id=commit.short_sha)
        completeness = check_bundle_completeness(
            bundle,
            require_summary=self.require_summary,
            require_frame_inspect=self.require_frame_inspect,
            require_stderr=self.require_stderr,
            require_pngs=self.require_pngs,
        )
        comp_verdict = combine_verdicts(c.verdict for c in completeness)
        if comp_verdict != Verdict.PASS.value:
            return TrialOutcome(
                verdict=Verdict.INCONCLUSIVE.value,
                reason=f"archived telemetry incomplete or corrupt ({comp_verdict})",
                duration_secs=time.monotonic() - start,
                build_source="archive",
                cache_warmth="not_applicable",
            )
        try:
            raw = self.predicate(bundle, commit)
        except Exception as exc:
            return TrialOutcome(
                verdict=Verdict.INCONCLUSIVE.value,
                reason=f"archive predicate raised {type(exc).__name__}",
                duration_secs=time.monotonic() - start,
                build_source="archive",
                cache_warmth="not_applicable",
            )
        elapsed = time.monotonic() - start
        if isinstance(raw, TrialOutcome):
            return TrialOutcome(
                verdict=coerce_bisect_verdict(raw.verdict),
                reason=raw.reason,
                exit_code=raw.exit_code,
                duration_secs=raw.duration_secs or elapsed,
                build_source="archive",
                cache_warmth=raw.cache_warmth,
                metrics=dict(raw.metrics),
            )
        verdict = coerce_bisect_verdict(raw)
        return TrialOutcome(
            verdict=verdict,
            reason=f"archive predicate returned {verdict}",
            duration_secs=elapsed,
            build_source="archive",
            cache_warmth="not_applicable",
        )


class MockExecutor:
    """Deterministic in-memory executor for CPU-only unit and integration tests."""

    def __init__(
        self,
        verdicts: Mapping[str, str | Verdict | TrialOutcome | Sequence[str | Verdict | TrialOutcome]],
        *,
        default: str | Verdict = Verdict.INCONCLUSIVE.value,
    ) -> None:
        self._verdicts: dict[str, Any] = {str(k).lower(): v for k, v in verdicts.items()}
        self._default = coerce_bisect_verdict(default)
        self._cursors: dict[str, int] = {}
        self.calls: list[str] = []

    def _lookup_key(self, commit: CommitInfo) -> str | None:
        if commit.sha in self._verdicts:
            return commit.sha
        if commit.short_sha in self._verdicts:
            return commit.short_sha
        matches = [
            key
            for key in self._verdicts
            if commit.sha.startswith(key) or key.startswith(commit.short_sha)
        ]
        if len(matches) == 1:
            return matches[0]
        return None

    def run_trial(self, commit: CommitInfo) -> TrialOutcome:
        self.calls.append(commit.sha)
        key = self._lookup_key(commit)
        if key is None:
            return TrialOutcome(
                verdict=self._default,
                reason=f"mock default ({self._default})",
                build_source="mock",
                cache_warmth="not_applicable",
            )
        entry = self._verdicts[key]
        if isinstance(entry, (list, tuple)):
            idx = self._cursors.get(key, 0)
            chosen = entry[idx] if idx < len(entry) else entry[-1]
            self._cursors[key] = idx + 1
        else:
            chosen = entry
        if isinstance(chosen, TrialOutcome):
            return TrialOutcome(
                verdict=coerce_bisect_verdict(chosen.verdict),
                reason=chosen.reason,
                exit_code=chosen.exit_code,
                duration_secs=chosen.duration_secs,
                build_source=chosen.build_source or "mock",
                cache_warmth=chosen.cache_warmth,
                metrics=dict(chosen.metrics),
            )
        verdict = coerce_bisect_verdict(chosen)
        return TrialOutcome(
            verdict=verdict,
            reason=f"mock verdict ({verdict})",
            build_source="mock",
            cache_warmth="not_applicable",
        )


@dataclass
class BisectConfig:
    """Configuration defining a regression bisection session."""

    repo: Path | str
    good: str
    bad: str
    mode: str = "repo"
    first_parent: bool = True
    pathspec: str | None = None
    dep_repo: Path | str | None = None
    dep_name: str = "gantry"
    dep_url: str | None = None
    dep_crates: list[str] = field(default_factory=list)
    host_rev: str | None = None
    assume_endpoints: bool = False
    dry_run: bool = False
    retries_inconclusive: int = 0
    confirm_transitions: int = 1
    max_trials: int | None = None
    cache_mode: str = "cold"
    golden_cache_dir: Path | str | None = None
    immutable_dir: Path | str | None = None
    exe_name: str = DEFAULT_EXE_NAME
    privacy_mode: str = PRIVACY_MODE_SANITIZED
    predicate_id: str = ""
    output_dir: Path | str | None = None

    def __post_init__(self) -> None:
        self.repo = Path(self.repo)
        if self.dep_repo is not None:
            self.dep_repo = Path(self.dep_repo)
        if self.golden_cache_dir is not None:
            self.golden_cache_dir = Path(self.golden_cache_dir)
        if self.immutable_dir is not None:
            self.immutable_dir = Path(self.immutable_dir)
        if self.output_dir is not None:
            self.output_dir = Path(self.output_dir)
        if self.mode not in VALID_BISECT_MODES:
            raise ValueError(f"invalid bisect mode: {self.mode!r}")
        if self.cache_mode not in VALID_CACHE_MODES:
            raise ValueError(f"invalid cache_mode: {self.cache_mode!r}")
        if self.privacy_mode not in VALID_PRIVACY_MODES:
            raise ValueError(f"invalid privacy_mode: {self.privacy_mode!r}")
        if self.retries_inconclusive < 0:
            raise ValueError("retries_inconclusive must be >= 0")
        if self.confirm_transitions < 1:
            raise ValueError("confirm_transitions must be >= 1")
        if self.max_trials is not None and self.max_trials < 1:
            raise ValueError("max_trials must be >= 1 when specified")

    def compute_fingerprint(
        self,
        resolved_good: str,
        resolved_bad: str,
        golden_manifest: Mapping[str, Any] | None = None,
    ) -> str:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "mode": self.mode,
            "repo": self.repo.resolve(strict=False).as_posix(),
            "dep_repo": self.dep_repo.resolve(strict=False).as_posix() if self.dep_repo else None,
            "host_rev": self.host_rev,
            "good": resolved_good.lower(),
            "bad": resolved_bad.lower(),
            "first_parent": bool(self.first_parent),
            "pathspec": self.pathspec,
            "dep_name": self.dep_name,
            "dep_url": self.dep_url,
            "dep_crates": sorted(self.dep_crates),
            "cache_mode": self.cache_mode,
            "golden_manifest": dict(sorted((golden_manifest or {}).items())),
            "exe_name": self.exe_name,
            "predicate_id": self.predicate_id,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class BisectSession:
    """Stateful binary search engine with atomic resumable persistence."""

    def __init__(
        self,
        config: BisectConfig,
        commits: Sequence[CommitInfo],
        executor: TrialExecutor,
        *,
        run_id: str | None = None,
        state_path: Path | str | None = None,
        cache_sandbox: CacheSandbox | None = None,
        lo_index: int = 0,
        hi_index: int | None = None,
        states: list[CandidateState] | None = None,
        config_fingerprint: str | None = None,
        golden_cache_manifest: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        if len(commits) < 2:
            raise BisectError("bisection requires at least 2 commits (good and bad)")
        self.config = config
        self.executor = executor
        self.cache_sandbox = cache_sandbox
        self.run_id = run_id or f"{utc_now_iso().replace(':', '').replace('-', '')}-{uuid.uuid4().hex[:8]}"
        if state_path is not None:
            self.state_path: Path | None = Path(state_path)
        elif config.output_dir is not None:
            self.state_path = config.output_dir / "bisect-state.json"
        else:
            self.state_path = None

        self.states = (
            list(states)
            if states is not None
            else [CandidateState(commit=c) for c in commits]
        )
        self.lo_index = lo_index
        self.hi_index = (len(self.states) - 1) if hi_index is None else hi_index
        self.golden_cache_manifest = (
            dict(golden_cache_manifest)
            if golden_cache_manifest is not None
            else (dict(cache_sandbox.golden_manifest) if cache_sandbox is not None else {})
        )
        self.config_fingerprint = config_fingerprint or config.compute_fingerprint(
            self.states[0].commit.sha,
            self.states[-1].commit.sha,
            self.golden_cache_manifest,
        )
        self.status = "in_progress"
        self.golden_verified_before = bool(cache_sandbox is not None)
        self.golden_verified_after = False
        self.tamper_detected = False

    @classmethod
    def from_config(
        cls,
        config: BisectConfig,
        executor: TrialExecutor,
        *,
        state_path: Path | str | None = None,
        cache_sandbox: CacheSandbox | None = None,
    ) -> BisectSession:
        """Enumerate commits from ``config`` and construct a fresh session."""
        target_repo = config.dep_repo if (config.mode == "dep" and config.dep_repo is not None) else config.repo
        commits = enumerate_commits(
            target_repo,
            config.good,
            config.bad,
            first_parent=config.first_parent,
            pathspec=config.pathspec,
            dep_name=config.dep_name,
            include_files=True,
            include_dep_pin=(config.mode == "repo"),
        )
        return cls(
            config,
            commits,
            executor,
            state_path=state_path,
            cache_sandbox=cache_sandbox,
        )

    @classmethod
    def resume(
        cls,
        state_path: Path | str,
        config: BisectConfig,
        executor: TrialExecutor,
        *,
        cache_sandbox: CacheSandbox | None = None,
    ) -> BisectSession:
        """Load and validate an existing ``bisect-state.json`` for resumption."""
        path = Path(state_path)
        if not path.is_file():
            raise BisectError(f"bisect state file not found: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BisectError(f"failed to parse bisect state file: {type(exc).__name__}") from exc
        if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
            raise BisectError(
                f"unsupported bisect state schema_version: {data.get('schema_version')!r}"
            )
        raw_candidates = data.get("candidates")
        if not isinstance(raw_candidates, list) or len(raw_candidates) < 2:
            raise BisectError("bisect state contains fewer than 2 candidates")
        states = [CandidateState.from_dict(item) for item in raw_candidates]
        stored_manifest = dict(data.get("golden_cache_manifest") or {})
        target_repo = (
            config.dep_repo
            if (config.mode == "dep" and config.dep_repo is not None)
            else config.repo
        )
        resolved_good = resolve_commit(target_repo, config.good)
        resolved_bad = resolve_commit(target_repo, config.bad)
        expected_fp = config.compute_fingerprint(
            resolved_good,
            resolved_bad,
            stored_manifest,
        )
        stored_fp = str(data.get("config_fingerprint", ""))
        if (
            stored_fp != expected_fp
            or resolved_good != states[0].commit.sha
            or resolved_bad != states[-1].commit.sha
        ):
            raise StateConfigMismatchError(
                "config_fingerprint mismatch on resume; refusing to continue stale state"
            )
        if cache_sandbox is not None and stored_manifest:
            cache_sandbox.verify_golden(stored_manifest)
        return cls(
            config,
            [s.commit for s in states],
            executor,
            run_id=str(data.get("run_id", "")),
            state_path=path,
            cache_sandbox=cache_sandbox,
            lo_index=int(data.get("lo_index", 0)),
            hi_index=int(data.get("hi_index", len(states) - 1)),
            states=states,
            config_fingerprint=stored_fp,
            golden_cache_manifest=stored_manifest,
        )

    def persist_state(self) -> None:
        """Atomically persist current session state to ``self.state_path``."""
        if self.state_path is None:
            return
        repo_label = (
            self.config.repo.name
            if self.config.privacy_mode == PRIVACY_MODE_SANITIZED
            else self.config.repo.as_posix()
        )
        dep_repo_label: str | None = None
        if self.config.dep_repo is not None:
            dep_repo_label = (
                self.config.dep_repo.name
                if self.config.privacy_mode == PRIVACY_MODE_SANITIZED
                else self.config.dep_repo.as_posix()
            )
        payload = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "config_fingerprint": self.config_fingerprint,
            "mode": self.config.mode,
            "repo": repo_label,
            "dep_repo": dep_repo_label,
            "host_rev": self.config.host_rev,
            "first_parent": bool(self.config.first_parent),
            "status": self.status,
            "lo_index": self.lo_index,
            "hi_index": self.hi_index,
            "golden_cache_manifest": dict(self.golden_cache_manifest),
            "candidates": [s.to_dict() for s in self.states],
            "updated_at_utc": utc_now_iso(),
        }
        write_json_atomic(self.state_path, _sanitize_value(payload, self.config.privacy_mode))

    def _run_with_retries(self, state: CandidateState) -> TrialOutcome:
        """Run one logical evaluation with retry-on-INCONCLUSIVE and confirmation."""
        confirm_n = self.config.confirm_transitions
        max_retries = self.config.retries_inconclusive
        confirm_verdicts: list[str] = []
        last_outcome: TrialOutcome | None = None

        for _ in range(confirm_n):
            attempt_outcome: TrialOutcome | None = None
            for retry_idx in range(max_retries + 1):
                try:
                    raw = self.executor.run_trial(state.commit)
                except CacheTamperError:
                    self.tamper_detected = True
                    raise
                except Exception as exc:
                    raw = TrialOutcome(
                        verdict=Verdict.INCONCLUSIVE.value,
                        reason=f"executor error: {type(exc).__name__}",
                        build_source="none",
                        cache_warmth="unknown",
                    )
                attempt_outcome = TrialOutcome(
                    verdict=coerce_bisect_verdict(raw.verdict),
                    reason=raw.reason,
                    exit_code=raw.exit_code,
                    duration_secs=raw.duration_secs,
                    build_source=raw.build_source,
                    cache_warmth=raw.cache_warmth,
                    metrics=dict(raw.metrics),
                )
                state.attempts.append(
                    TrialAttempt(
                        attempt=len(state.attempts) + 1,
                        verdict=attempt_outcome.verdict,
                        build_source=attempt_outcome.build_source,
                        cache_warmth=attempt_outcome.cache_warmth,
                        exit_code=attempt_outcome.exit_code,
                        duration_secs=attempt_outcome.duration_secs,
                        reason=attempt_outcome.reason,
                        metrics=dict(attempt_outcome.metrics),
                    )
                )
                # Only retry INCONCLUSIVE — NEVER auto-retry FAIL or BUILD_ERROR.
                if attempt_outcome.verdict != Verdict.INCONCLUSIVE.value:
                    break
                if retry_idx == max_retries:
                    break

            assert attempt_outcome is not None
            last_outcome = attempt_outcome
            confirm_verdicts.append(attempt_outcome.verdict)
            if attempt_outcome.verdict == Verdict.BUILD_ERROR.value:
                return attempt_outcome

        assert last_outcome is not None
        if confirm_n == 1:
            return last_outcome
        if all(v == Verdict.PASS.value for v in confirm_verdicts):
            return TrialOutcome(
                verdict=Verdict.PASS.value,
                reason=f"confirmed PASS ({confirm_n}/{confirm_n})",
                exit_code=last_outcome.exit_code,
                duration_secs=last_outcome.duration_secs,
                build_source=last_outcome.build_source,
                cache_warmth=last_outcome.cache_warmth,
                metrics=dict(last_outcome.metrics),
            )
        if all(v == Verdict.FAIL.value for v in confirm_verdicts):
            return TrialOutcome(
                verdict=Verdict.FAIL.value,
                reason=f"confirmed FAIL ({confirm_n}/{confirm_n})",
                exit_code=last_outcome.exit_code,
                duration_secs=last_outcome.duration_secs,
                build_source=last_outcome.build_source,
                cache_warmth=last_outcome.cache_warmth,
                metrics=dict(last_outcome.metrics),
            )
        return TrialOutcome(
            verdict=Verdict.INCONCLUSIVE.value,
            reason=f"mixed confirmation verdicts: {confirm_verdicts}",
            exit_code=last_outcome.exit_code,
            duration_secs=last_outcome.duration_secs,
            build_source=last_outcome.build_source,
            cache_warmth=last_outcome.cache_warmth,
            metrics=dict(last_outcome.metrics),
        )

    def _select_midpoint(self) -> int | None:
        candidates = [
            i for i in range(self.lo_index + 1, self.hi_index) if self.states[i].verdict == UNTESTED
        ]
        if not candidates:
            return None
        center = (self.lo_index + self.hi_index) // 2
        return min(candidates, key=lambda i: (abs(i - center), i))

    def _dry_run_cache_hit(self, commit: CommitInfo) -> bool:
        """Check immutable binary cache for a dry-run candidate without executing trials."""
        builder = getattr(self.executor, "builder", None)
        if self.config.mode == "dep":
            raw_host = self.config.host_rev or getattr(self.executor, "host_rev", None)
            if not raw_host:
                return False
            host_sha = raw_host.strip()
            if len(host_sha) != 40 and self.config.repo.is_dir():
                try:
                    host_sha = resolve_commit(self.config.repo, host_sha)
                except BisectError:
                    host_sha = host_sha.lower()
            else:
                host_sha = host_sha.lower()
            dep_sha: str | None = commit.sha
        else:
            host_sha = commit.sha
            dep_sha = commit.dep_sha

        if isinstance(builder, WorktreeBuilder):
            return builder.check_immutable_cache(host_sha, dep_sha) is not None
        if self.config.immutable_dir is not None:
            dep_key = dep_sha.strip().lower() if dep_sha else "nodep"
            candidate = (
                self.config.immutable_dir
                / f"{host_sha.strip().lower()}-{dep_key}"
                / self.config.exe_name
            )
            return candidate.is_file()
        return False

    def run(self) -> dict[str, Any]:
        """Execute bisection (or dry-run plan) and return a v1 ``bisect-report.json`` dict."""
        if self.config.dry_run:
            self.status = "DRY_RUN"
            for state in self.states:
                cached_hit = self._dry_run_cache_hit(state.commit)
                state.attempts.append(
                    TrialAttempt(
                        attempt=1,
                        verdict=Verdict.INCONCLUSIVE.value,
                        build_source="immutable_cache" if cached_hit else "dry_run",
                        cache_warmth="not_applicable",
                        reason="dry-run plan only",
                        metrics={
                            "cached_binary": cached_hit,
                            "changed_files_count": len(state.commit.changed_files),
                        },
                    )
                )
                state.reason = "dry-run plan only"
            self.persist_state()
            return self.build_report()

        if self.cache_sandbox is not None and self.golden_cache_manifest:
            try:
                self.cache_sandbox.verify_golden(self.golden_cache_manifest)
                self.golden_verified_before = True
            except CacheTamperError:
                self.tamper_detected = True
                raise

        trials_this_run = 0
        max_trials = self.config.max_trials

        # 1. Endpoint validation (unless assume_endpoints=True)
        good_state = self.states[0]
        bad_state = self.states[-1]
        if self.config.assume_endpoints:
            if good_state.verdict == UNTESTED:
                good_state.verdict = Verdict.PASS.value
                good_state.reason = "assumed good endpoint"
            if bad_state.verdict == UNTESTED:
                bad_state.verdict = Verdict.FAIL.value
                bad_state.reason = "assumed bad endpoint"
            self.persist_state()
        else:
            if good_state.verdict == UNTESTED:
                outcome = self._run_with_retries(good_state)
                good_state.verdict = outcome.verdict
                good_state.reason = outcome.reason
                trials_this_run += 1
                self.persist_state()
            if good_state.verdict != Verdict.PASS.value:
                self.status = "ENDPOINT_INVALID"
                self.persist_state()
                return self.build_report()

            if bad_state.verdict == UNTESTED:
                if max_trials is not None and trials_this_run >= max_trials:
                    self.status = "INCOMPLETE"
                    self.persist_state()
                    return self.build_report()
                outcome = self._run_with_retries(bad_state)
                bad_state.verdict = outcome.verdict
                bad_state.reason = outcome.reason
                trials_this_run += 1
                self.persist_state()
            if bad_state.verdict != Verdict.FAIL.value:
                self.status = "ENDPOINT_INVALID"
                self.persist_state()
                return self.build_report()

        # 2. Binary search narrowing loop
        while self.hi_index > self.lo_index + 1:
            if max_trials is not None and trials_this_run >= max_trials:
                self.status = "INCOMPLETE"
                self.persist_state()
                return self.build_report()
            mid = self._select_midpoint()
            if mid is None:
                break
            state = self.states[mid]
            outcome = self._run_with_retries(state)
            state.verdict = outcome.verdict
            state.reason = outcome.reason
            trials_this_run += 1

            if outcome.verdict == Verdict.PASS.value:
                self.lo_index = mid
            elif outcome.verdict == Verdict.FAIL.value:
                self.hi_index = mid
            # INCONCLUSIVE / BUILD_ERROR: neither lo_index nor hi_index moves.

            self.persist_state()

        if self.hi_index == self.lo_index + 1:
            self.status = "EXACT_CULPRIT"
        elif self._select_midpoint() is None:
            self.status = "NARROWED_RANGE"
        else:
            self.status = "INCOMPLETE"

        if self.cache_sandbox is not None and self.golden_cache_manifest:
            try:
                self.cache_sandbox.verify_golden(self.golden_cache_manifest)
                self.golden_verified_after = True
            except CacheTamperError:
                self.tamper_detected = True
                raise
        else:
            self.golden_verified_after = self.golden_verified_before

        self.persist_state()
        return self.build_report()

    def build_report(self) -> dict[str, Any]:
        """Build the machine-readable ``bisect-report.json`` (schema v1) dictionary."""
        privacy_mode = self.config.privacy_mode
        good_state = self.states[self.lo_index]
        bad_state = self.states[self.hi_index]
        endpoints_valid = (
            self.states[0].verdict == Verdict.PASS.value
            and self.states[-1].verdict == Verdict.FAIL.value
        )

        suspect_range: list[dict[str, Any]] = []
        skipped_in_range: list[dict[str, Any]] = []
        changed_files_range: list[dict[str, str]] = []
        changed_files_culprit: list[str] = []
        culprit: dict[str, Any] | None = None

        if endpoints_valid and self.status != "DRY_RUN":
            suspect_range = [
                s.commit.to_dict() for s in self.states[self.lo_index + 1 : self.hi_index + 1]
            ]
            skipped_in_range = [
                {
                    "index": s.commit.index,
                    "sha": s.commit.sha,
                    "short_sha": s.commit.short_sha,
                    "verdict": s.verdict,
                    "reason": s.reason,
                }
                for s in self.states[self.lo_index + 1 : self.hi_index]
                if s.verdict in (Verdict.INCONCLUSIVE.value, Verdict.BUILD_ERROR.value)
            ]
            if self.status == "EXACT_CULPRIT":
                culprit = bad_state.commit.to_dict()
                changed_files_culprit = list(bad_state.commit.changed_files)
            target_repo = (
                self.config.dep_repo
                if (self.config.mode == "dep" and self.config.dep_repo is not None)
                else self.config.repo
            )
            if target_repo.is_dir():
                try:
                    changed_files_range = diff_name_status(
                        target_repo, good_state.commit.sha, bad_state.commit.sha
                    )
                except BisectError:
                    changed_files_range = []

        pass_count = sum(1 for s in self.states if s.verdict == Verdict.PASS.value)
        fail_count = sum(1 for s in self.states if s.verdict == Verdict.FAIL.value)
        inc_count = sum(1 for s in self.states if s.verdict == Verdict.INCONCLUSIVE.value)
        build_err_count = sum(1 for s in self.states if s.verdict == Verdict.BUILD_ERROR.value)
        immutable_hits = sum(
            1
            for s in self.states
            if any(a.build_source == "immutable_cache" for a in s.attempts)
        )
        fresh_builds = sum(
            1
            for s in self.states
            if any(a.build_source == "worktree_build" for a in s.attempts)
        )
        trials_run = sum(len(s.attempts) for s in self.states)
        total_duration = sum(a.duration_secs for s in self.states for a in s.attempts)

        report: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "generated_utc": utc_now_iso(),
            "status": self.status,
            "mode": self.config.mode,
            "privacy_mode": privacy_mode,
            "range": {
                "good": self.states[0].commit.sha,
                "bad": self.states[-1].commit.sha,
                "candidate_count": len(self.states),
                "first_parent": bool(self.config.first_parent),
                "pathspec": self.config.pathspec,
            },
            "result": {
                "culprit": culprit,
                "last_confirmed_good": (
                    good_state.commit.to_dict() if endpoints_valid else None
                ),
                "first_confirmed_bad": (
                    bad_state.commit.to_dict() if endpoints_valid else None
                ),
                "suspect_range": suspect_range,
                "skipped_in_range": skipped_in_range,
                "changed_files_culprit": changed_files_culprit,
                "changed_files_range": changed_files_range,
            },
            "stats": {
                "total_candidates": len(self.states),
                "trials_run": trials_run,
                "immutable_hits": immutable_hits,
                "fresh_builds": fresh_builds,
                "pass_count": pass_count,
                "fail_count": fail_count,
                "inconclusive_count": inc_count,
                "build_error_count": build_err_count,
                "total_duration_secs": round(total_duration, 4),
            },
            "cache_integrity": {
                "mode": self.config.cache_mode,
                "golden_verified_before": self.golden_verified_before,
                "golden_verified_after": self.golden_verified_after,
                "tamper_detected": self.tamper_detected,
            },
            "trials": [s.to_dict() for s in self.states],
        }
        return _sanitize_value(report, privacy_mode)


def run_bisect(
    config: BisectConfig,
    executor: TrialExecutor,
    *,
    cache_sandbox: CacheSandbox | None = None,
    state_path: Path | str | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Convenience entry point to create or resume a ``BisectSession`` and run it."""
    if resume:
        resolved_state = (
            Path(state_path)
            if state_path is not None
            else (
                config.output_dir / "bisect-state.json"
                if config.output_dir is not None
                else None
            )
        )
        if resolved_state is None:
            raise BisectError("state_path or config.output_dir is required when resume=True")
        session = BisectSession.resume(
            resolved_state,
            config,
            executor,
            cache_sandbox=cache_sandbox,
        )
    else:
        session = BisectSession.from_config(
            config,
            executor,
            state_path=state_path,
            cache_sandbox=cache_sandbox,
        )
    return session.run()


def render_bisect_markdown(
    report: Mapping[str, Any],
    privacy_mode: str = PRIVACY_MODE_SANITIZED,
) -> str:
    """Render a human-readable Markdown summary from a ``bisect-report.json`` dict."""
    if privacy_mode not in VALID_PRIVACY_MODES:
        raise ValueError(f"invalid privacy_mode: {privacy_mode!r}")

    status = str(report.get("status", "UNKNOWN"))
    result = report.get("result") or {}
    stats = report.get("stats") or {}
    cache = report.get("cache_integrity") or {}
    trials = report.get("trials") or []
    lines: list[str] = ["# Regression Bisect Report", ""]

    if status == "EXACT_CULPRIT" and isinstance(result.get("culprit"), dict):
        c = result["culprit"]
        lines.append(f"**Result:** EXACT_CULPRIT — `{c.get('short_sha', '?')}` {c.get('subject', '')}")
    elif status == "NARROWED_RANGE":
        lg = (result.get("last_confirmed_good") or {}).get("short_sha", "?")
        fb = (result.get("first_confirmed_bad") or {}).get("short_sha", "?")
        skipped = result.get("skipped_in_range") or []
        lines.append(
            f"**Result:** NARROWED_RANGE — `{lg}..{fb}` ({len(skipped)} skipped commit(s) in range)"
        )
    elif status == "DRY_RUN":
        lines.append(f"**Result:** DRY_RUN — {stats.get('total_candidates', len(trials))} candidate(s) planned")
    elif status == "ENDPOINT_INVALID":
        lines.append("**Result:** ENDPOINT_INVALID — endpoint verification failed before searching")
    else:
        lines.append(f"**Result:** {status}")

    lines.append("")
    lines.append(
        f"- Candidates: {stats.get('total_candidates', len(trials))} | "
        f"Trials run: {stats.get('trials_run', 0)} | "
        f"PASS: {stats.get('pass_count', 0)} | "
        f"FAIL: {stats.get('fail_count', 0)} | "
        f"INCONCLUSIVE: {stats.get('inconclusive_count', 0)} | "
        f"BUILD_ERROR: {stats.get('build_error_count', 0)}"
    )
    lines.append(
        f"- Cache mode: `{cache.get('mode', 'cold')}` | "
        f"Golden verified after: `{cache.get('golden_verified_after', False)}` | "
        f"Tamper detected: `{cache.get('tamper_detected', False)}`"
    )
    lines.append("")

    lines.append("## Commits")
    lines.append("")
    lines.append("| # | SHA | Dep Pin | Verdict | Build | Duration | Subject / Reason |")
    lines.append("|---|---|---|---|---|---|---|")
    for entry in trials:
        verdict = str(entry.get("verdict", UNTESTED))
        attempts = entry.get("attempts") or []
        if status != "DRY_RUN" and verdict == UNTESTED and not attempts:
            continue
        dep_pin = str(entry.get("dep_sha") or "-")[:7] if entry.get("dep_sha") else "-"
        build_src = attempts[-1].get("build_source", "-") if attempts else "-"
        dur = f"{sum(float(a.get('duration_secs', 0.0)) for a in attempts):.2f}s" if attempts else "-"
        subj = str(entry.get("subject", "")).replace("|", "\\|")
        reason = str(entry.get("reason", "")).replace("|", "\\|")
        detail = f"{subj} ({reason})" if reason else subj
        lines.append(
            f"| {entry.get('index', '?')} | `{entry.get('short_sha', '?')}` | `{dep_pin}` | "
            f"{verdict} | {build_src} | {dur} | {detail} |"
        )
    lines.append("")

    skipped_in_range = result.get("skipped_in_range") or []
    if skipped_in_range:
        lines.append("## Skipped Commits in Suspect Range")
        lines.append("")
        for item in skipped_in_range:
            lines.append(
                f"- `{item.get('short_sha', '?')}` — **{item.get('verdict', '?')}**: {item.get('reason', '')}"
            )
        lines.append("")

    culprit_files = result.get("changed_files_culprit") or []
    range_files = result.get("changed_files_range") or []
    if culprit_files:
        lines.append("## Changed Files (Culprit)")
        lines.append("")
        for fpath in culprit_files:
            lines.append(f"- `{fpath}`")
        lines.append("")
    elif range_files:
        lines.append("## Changed Files (Suspect Range)")
        lines.append("")
        for entry in range_files:
            lines.append(f"- `{entry.get('status', '?')}` `{entry.get('path', '?')}`")
        lines.append("")

    rendered = "\n".join(lines)
    if privacy_mode == PRIVACY_MODE_LOCAL:
        return rendered
    return sanitize_text(rendered, privacy_mode=privacy_mode)


def add_bisect_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach bisection CLI arguments to ``parser`` (reusable by Stage 3 CLI)."""
    parser.add_argument("--repo", default=".", help="Path to the host git repository.")
    parser.add_argument("--good", required=True, help="Known-good commit revision.")
    parser.add_argument("--bad", required=True, help="Known-bad commit revision.")
    parser.add_argument(
        "--mode",
        choices=sorted(VALID_BISECT_MODES),
        default="repo",
        help="Bisection mode: 'repo' (host repo) or 'dep' (dependency repo).",
    )
    parser.add_argument(
        "--bisect-dep",
        action="store_true",
        help="Shorthand for --mode dep.",
    )
    order_group = parser.add_mutually_exclusive_group()
    order_group.add_argument(
        "--first-parent",
        dest="first_parent",
        action="store_true",
        default=True,
        help="Enumerate commits along --first-parent (default).",
    )
    order_group.add_argument(
        "--dag",
        dest="first_parent",
        action="store_false",
        help="Enumerate full ancestry-path DAG in topo order.",
    )
    parser.add_argument("--pathspec", default=None, help="Optional git pathspec filter.")
    parser.add_argument("--dep-repo", default=None, help="Path to dependency git repository.")
    parser.add_argument("--dep-name", default="gantry", help="Dependency name for pin extraction.")
    parser.add_argument("--dep-url", default=None, help="Dependency git URL for Cargo [patch].")
    parser.add_argument(
        "--dep-crate",
        dest="dep_crates",
        action="append",
        default=[],
        help="Dependency crate to patch (repeatable).",
    )
    parser.add_argument("--host-rev", default=None, help="Pinned host revision in dep mode.")
    parser.add_argument(
        "--assume-endpoints",
        action="store_true",
        help="Skip live verification of good/bad endpoint commits.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan candidates and check immutable cache hits without executing trials.",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from persisted state file.")
    parser.add_argument("--state-path", default=None, help="Override path to bisect-state.json.")
    parser.add_argument("--output-dir", default=None, help="Directory for state and reports.")
    parser.add_argument("--work-dir", default=None, help="Scratch directory for worktrees/trials.")
    parser.add_argument("--target-dir", default=None, help="Shared CARGO_TARGET_DIR for builds.")
    parser.add_argument("--immutable-dir", default=None, help="Immutable binary cache directory.")
    parser.add_argument(
        "--populate-immutable",
        action="store_true",
        help="Copy built binaries into --immutable-dir atomically.",
    )
    parser.add_argument(
        "--no-immutable-cache",
        action="store_true",
        help="Bypass immutable binary cache lookups.",
    )
    parser.add_argument(
        "--allow-fetch",
        action="store_true",
        help="Omit --offline when running cargo build.",
    )
    parser.add_argument("--exe-name", default=DEFAULT_EXE_NAME, help="Built executable basename.")
    parser.add_argument("--package", default="nyxia-app", help="Cargo package name to build.")
    parser.add_argument(
        "--cache-mode",
        choices=sorted(VALID_CACHE_MODES),
        default="cold",
        help="Per-trial cache isolation mode.",
    )
    parser.add_argument(
        "--golden-cache-dir",
        default=None,
        help="Read-only golden cache directory for --cache-mode copy-golden.",
    )
    parser.add_argument(
        "--retries-inconclusive",
        type=int,
        default=0,
        help="Number of retries for INCONCLUSIVE verdicts only.",
    )
    parser.add_argument(
        "--confirm-transitions",
        type=int,
        default=1,
        help="Number of confirmation runs per candidate.",
    )
    parser.add_argument(
        "--max-trials",
        type=int,
        default=None,
        help="Stop with INCOMPLETE after this many trials.",
    )
    parser.add_argument(
        "--privacy-mode",
        choices=sorted(VALID_PRIVACY_MODES),
        default=PRIVACY_MODE_SANITIZED,
        help="Output redaction mode (default: sanitized).",
    )
    parser.add_argument("--predicate-id", default="", help="Identifier stored in state fingerprint.")
    parser.add_argument(
        "--timeout-secs",
        type=float,
        default=180.0,
        help="Per-trial predicate subprocess timeout in seconds.",
    )
    parser.add_argument(
        "--verdict-json-name",
        default=None,
        help="Expected verdict JSON filename inside each trial directory.",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Build each candidate in an isolated detached worktree before running the command.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full report JSON to stdout.",
    )
    parser.add_argument(
        "--cmd",
        default=None,
        help="Predicate command string (alternative to trailing -- <cmd...>).",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Predicate command arguments after '--'.",
    )
    return parser


def build_bisect_parser() -> argparse.ArgumentParser:
    """Build a standalone ``ArgumentParser`` for local regression bisection."""
    parser = argparse.ArgumentParser(
        prog="bisect",
        description="Run automated local regression bisection with worktree and cache isolation.",
    )
    return add_bisect_arguments(parser)


def run_bisect_from_args(
    args: argparse.Namespace,
    *,
    build_fn: Callable[[Path, Path | None, dict[str, str], list[str]], BuildResult] | None = None,
) -> dict[str, Any]:
    """Build config/builder/executor from parsed CLI args and run bisection."""
    mode = "dep" if getattr(args, "bisect_dep", False) else args.mode
    if mode == "dep" and not args.dep_repo:
        raise BisectError("--dep-repo is required in dep mode")

    trailing = list(args.command or [])
    if trailing and trailing[0] == "--":
        trailing = trailing[1:]
    if trailing and args.cmd:
        raise BisectError("specify either --cmd or trailing -- <command...>, not both")
    cmd: Sequence[str] | str | None = trailing if trailing else args.cmd
    if not args.dry_run and not cmd:
        raise BisectError("predicate command is required unless --dry-run is set")

    output_dir = Path(args.output_dir) if args.output_dir else None
    work_dir = Path(args.work_dir) if args.work_dir else (
        (output_dir / "work")
        if output_dir is not None
        else (Path(tempfile.gettempdir()) / "nyxia-bisect-work")
    )

    config = BisectConfig(
        repo=args.repo,
        good=args.good,
        bad=args.bad,
        mode=mode,
        first_parent=bool(args.first_parent),
        pathspec=args.pathspec,
        dep_repo=args.dep_repo,
        dep_name=args.dep_name,
        dep_url=args.dep_url,
        dep_crates=list(args.dep_crates or []),
        host_rev=args.host_rev,
        assume_endpoints=bool(args.assume_endpoints),
        dry_run=bool(args.dry_run),
        retries_inconclusive=args.retries_inconclusive,
        confirm_transitions=args.confirm_transitions,
        max_trials=args.max_trials,
        cache_mode=args.cache_mode,
        golden_cache_dir=args.golden_cache_dir,
        immutable_dir=args.immutable_dir,
        exe_name=args.exe_name,
        privacy_mode=args.privacy_mode,
        predicate_id=args.predicate_id,
        output_dir=output_dir,
    )

    use_builder = bool(args.build or args.immutable_dir or (mode == "dep" and args.dep_url))
    builder: WorktreeBuilder | None = None
    if use_builder:
        builder = WorktreeBuilder(
            config.repo,
            work_dir,
            target_dir=args.target_dir,
            immutable_dir=config.immutable_dir,
            exe_name=config.exe_name,
            dep_name=config.dep_name,
            package=args.package,
            populate_immutable=bool(args.populate_immutable),
            no_immutable_cache=bool(args.no_immutable_cache),
            allow_fetch=bool(args.allow_fetch),
            build_fn=build_fn,
        )

    cache_sandbox: CacheSandbox | None = None
    if not config.dry_run and (config.cache_mode == "copy-golden" or config.golden_cache_dir is not None):
        cache_sandbox = CacheSandbox(
            cache_mode=config.cache_mode,
            golden_cache_dir=config.golden_cache_dir,
        )

    executor: TrialExecutor
    if config.dry_run:
        executor = DryRunExecutor(
            builder=builder,
            host_rev=config.host_rev if mode == "dep" else None,
        )
    else:
        assert cmd is not None
        if mode == "dep":
            if builder is None:
                raise BisectError(
                    "dep mode execution requires a builder (--build, --immutable-dir, or --dep-url)"
                )
            if not config.host_rev or not config.dep_url or not config.dep_crates:
                raise BisectError(
                    "dep mode with builder requires --host-rev, --dep-url, and --dep-crate"
                )
        executor = CommandExecutor(
            cmd,
            timeout_secs=args.timeout_secs,
            builder=builder,
            cache_sandbox=cache_sandbox,
            trial_root=work_dir / "trials",
            verdict_json_name=args.verdict_json_name,
            bisect_dep=(mode == "dep"),
            host_rev=config.host_rev if mode == "dep" else None,
            dep_repo=config.dep_repo if mode == "dep" else None,
            dep_url=config.dep_url if mode == "dep" else None,
            dep_crates=config.dep_crates if mode == "dep" else None,
        )

    report = run_bisect(
        config,
        executor,
        cache_sandbox=cache_sandbox,
        state_path=args.state_path,
        resume=bool(args.resume),
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(output_dir / "bisect-report.json", report)
        md = render_bisect_markdown(report, privacy_mode=config.privacy_mode)
        (output_dir / "bisect-report.md").write_text(md, encoding="utf-8", newline="\n")

    return report


def main(
    argv: Sequence[str] | None = None,
    *,
    build_fn: Callable[[Path, Path | None, dict[str, str], list[str]], BuildResult] | None = None,
) -> int:
    """CLI entry point for repo-mode and dep-mode regression bisection.

    Exit codes: ``0`` for ``EXACT_CULPRIT`` / ``DRY_RUN``, ``3`` for
    ``NARROWED_RANGE`` / ``INCOMPLETE``, ``2`` for ``ENDPOINT_INVALID`` or
    configuration/runtime errors.
    """
    import sys

    parser = build_bisect_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        report = run_bisect_from_args(args, build_fn=build_fn)
    except (BisectError, ValueError) as exc:
        print(f"bisect: error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render_bisect_markdown(report, privacy_mode=report.get("privacy_mode", PRIVACY_MODE_SANITIZED)))

    status = str(report.get("status", ""))
    if status in ("EXACT_CULPRIT", "DRY_RUN"):
        return 0
    if status in ("NARROWED_RANGE", "INCOMPLETE"):
        return 3
    return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "BISECT_VERDICTS",
    "BisectConfig",
    "BisectError",
    "BisectSession",
    "BuildResult",
    "CACHE_SUFFIXES",
    "CacheSandbox",
    "CacheTamperError",
    "CandidateState",
    "CommitInfo",
    "CommandExecutor",
    "DEFAULT_EXE_NAME",
    "DryRunExecutor",
    "MockExecutor",
    "StateConfigMismatchError",
    "TrialAttempt",
    "TrialExecutor",
    "TrialOutcome",
    "UNTESTED",
    "VALID_BISECT_MODES",
    "VALID_CACHE_MODES",
    "WorktreeBuilder",
    "ArchiveExecutor",
    "add_bisect_arguments",
    "build_bisect_parser",
    "coerce_bisect_verdict",
    "commit_changed_files",
    "commit_subject",
    "diff_name_status",
    "enumerate_commits",
    "extract_dep_pin",
    "is_ancestor",
    "main",
    "map_command_exit_code",
    "render_bisect_markdown",
    "resolve_commit",
    "run_bisect",
    "run_bisect_from_args",
    "write_dep_patch_config",
]
