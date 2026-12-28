"""Unified argparse CLI for Nyxia's runtime regression infrastructure."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from . import baselines, bisect, report as report_mod, runner
from .contracts import (
    PRIVACY_MODE_LOCAL,
    PRIVACY_MODE_SANITIZED,
    VALID_PRIVACY_MODES,
    ComparisonReport,
    exit_code_for_verdict,
)


def _parse_domains(raw: str | None) -> tuple[str, ...]:
    if raw is None or not raw.strip():
        return runner.DEFAULT_DOMAINS
    return tuple(part.strip().lower() for part in raw.split(",") if part.strip())


def _load_thresholds_json(path_str: str | None) -> dict[str, object] | None:
    if not path_str:
        return None
    path = Path(path_str)
    parsed = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("thresholds JSON root must be an object")
    return parsed


def _parse_env_pairs(pairs: Sequence[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in pairs or ():
        if "=" not in item:
            raise ValueError(f"invalid --env-flag entry (expected KEY=VALUE): {item!r}")
        key, value = item.split("=", 1)
        out[key.strip()] = value
    return out


def _handle_baseline_register(args: argparse.Namespace) -> int:
    manifest_path = baselines.resolve_manifest_path(args.manifest)
    env_flags = _parse_env_pairs(args.env_flags) if args.env_flags else None
    entry = baselines.register_baseline(
        manifest_path,
        args.id,
        args.capture,
        description=args.description,
        git_rev=args.git_rev,
        gantry_rev=args.gantry_rev,
        binary_sha256=args.binary_sha256,
        gpu_name=args.gpu_name,
        driver_version=args.driver_version,
        env_flags=env_flags,
        shader_word_budget=args.shader_word_budget,
        role=args.role,
        subsystems=args.subsystems or None,
        known_limitations=args.known_limitations or None,
        tags=args.tags or None,
        force=bool(args.force),
        approve_baseline=bool(args.approve_baseline),
        allow_synthetic_in_repo=bool(args.allow_synthetic_in_repo),
        audit_note=args.audit_note,
    )
    if args.json:
        print(json.dumps(entry.to_dict(), indent=2))
    else:
        print(
            f"registered baseline {entry.id} ({len(entry.digests)} artifact(s), "
            f"source_kind={entry.source_kind})"
        )
    return 0


def _handle_baseline_list(args: argparse.Namespace) -> int:
    manifest_path = baselines.resolve_manifest_path(args.manifest)
    manifest = baselines.load_manifest(manifest_path)
    entries = baselines.list_baselines(
        manifest,
        tag=args.tag,
        subsystem=args.subsystem,
        include_superseded=not args.exclude_superseded,
    )
    if args.json:
        print(json.dumps([entry.to_dict() for entry in entries], indent=2))
        return 0
    if not entries:
        print("no baselines registered")
        return 0
    for entry in entries:
        tags = ",".join(entry.tags) if entry.tags else "-"
        status = f"superseded->{entry.superseded_by}" if entry.superseded_by else "active"
        print(f"{entry.id}\t{entry.source_kind}\t{status}\t{entry.git_rev or '-'}\t{tags}")
    return 0


def _handle_baseline_show(args: argparse.Namespace) -> int:
    manifest_path = baselines.resolve_manifest_path(args.manifest)
    manifest = baselines.load_manifest(manifest_path)
    entry = baselines.get_baseline(manifest, args.id)
    if entry is None:
        print(f"baseline: error: baseline not found: {args.id!r}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(entry.to_dict(), indent=2))
        return 0
    print(f"id: {entry.id}")
    print(f"created_utc: {entry.created_utc}")
    print(f"description: {entry.description or '-'}")
    print(f"source_kind: {entry.source_kind}")
    print(f"git_rev: {entry.git_rev or '-'}")
    print(f"locked: {entry.locked}")
    print(f"tags: {', '.join(entry.tags) if entry.tags else '-'}")
    print(f"artifacts: {', '.join(sorted(entry.digests.keys())) or '-'}")
    if entry.superseded_by:
        print(f"superseded_by: {entry.superseded_by}")
    return 0


def _handle_baseline_verify(args: argparse.Namespace) -> int:
    manifest_path = baselines.resolve_manifest_path(args.manifest)
    manifest = baselines.load_manifest(manifest_path)
    if args.id:
        entry = baselines.get_baseline(manifest, args.id)
        if entry is None:
            print(f"baseline: error: baseline not found: {args.id!r}", file=sys.stderr)
            return 2
        entries = [entry]
    else:
        entries = baselines.list_baselines(manifest, include_superseded=True)
    if not entries:
        print("baseline: error: no baselines available to verify", file=sys.stderr)
        return 2

    all_checks = []
    for entry in entries:
        all_checks.extend(baselines.verify_baseline_integrity(entry))

    comp = ComparisonReport.build(
        baseline={"id": args.id or "all", "bundle_id": args.id or "all", "source_kind": "archive"},
        candidate={"id": None, "bundle_id": "manifest-verify", "source_kind": "archive"},
        checks=all_checks,
        privacy_mode=PRIVACY_MODE_LOCAL if args.local_paths else PRIVACY_MODE_SANITIZED,
    )
    if args.json:
        print(json.dumps(comp.to_dict(), indent=2))
    else:
        print(report_mod.render_markdown(comp, privacy_mode=comp.privacy_mode), end="")
    return exit_code_for_verdict(comp.verdict, fail_on_warn=args.fail_on_warn, strict=args.strict)


def _emit_comparison_report(
    comp: ComparisonReport,
    args: argparse.Namespace,
    *,
    privacy_mode: str,
) -> None:
    report_mod.write_report_files(
        comp,
        out_json=Path(args.out_json) if args.out_json else None,
        out_md=Path(args.out_md) if args.out_md else None,
        out_html=Path(args.out_html) if args.out_html else None,
        privacy_mode=privacy_mode,
        diff_dir=Path(args.diff_dir) if getattr(args, "diff_dir", None) else None,
        embed_thumbnails=bool(getattr(args, "thumbnails", False)),
    )
    if getattr(args, "json", False):
        print(json.dumps(comp.to_dict(), indent=2))
    else:
        print(report_mod.render_markdown(comp, privacy_mode=privacy_mode), end="")


def _handle_compare(args: argparse.Namespace) -> int:
    privacy_mode = PRIVACY_MODE_LOCAL if args.local_paths else PRIVACY_MODE_SANITIZED
    domains = _parse_domains(args.domains)
    thresholds = _load_thresholds_json(args.thresholds)
    comp = runner.run_compare(
        args.candidate_dir,
        baseline_dir=args.baseline_dir,
        baseline_id=args.baseline,
        manifest_path=args.manifest,
        domains=domains,
        thresholds=thresholds,
        diff_dir=args.diff_dir,
        privacy_mode=privacy_mode,
        require_summary=bool(args.require_summary),
        require_frame_inspect=bool(args.require_frame_inspect),
        require_stderr=bool(args.require_stderr),
        require_pngs=bool(args.require_pngs),
    )
    _emit_comparison_report(comp, args, privacy_mode=privacy_mode)
    return exit_code_for_verdict(
        comp.verdict,
        fail_on_warn=bool(args.fail_on_warn),
        strict=bool(args.strict),
    )


def _handle_run(args: argparse.Namespace) -> int:
    privacy_mode = PRIVACY_MODE_LOCAL if args.local_paths else PRIVACY_MODE_SANITIZED
    domains = _parse_domains(args.domains)
    thresholds = _load_thresholds_json(args.thresholds)
    comp = runner.run_regression(
        mode=args.mode,
        config_path=args.config,
        out_dir=args.out_dir,
        capture_dir=args.capture_dir,
        baseline_id=args.baseline,
        baseline_dir=args.baseline_dir,
        manifest_path=args.manifest,
        domains=domains,
        thresholds=thresholds,
        diff_dir=args.diff_dir,
        timeout_s=args.timeout_s,
        max_bytes=args.max_bytes,
        png_targets=args.png_targets,
        trigger=args.trigger,
        trigger_frames=args.trigger_frames,
        trigger_file=args.trigger_file,
        lock_path=args.lock_path,
        approve_local_run=bool(args.approve_local_run),
        dry_run=bool(args.dry_run),
        privacy_mode=privacy_mode,
    )
    _emit_comparison_report(comp, args, privacy_mode=privacy_mode)
    if args.dry_run and comp.verdict == "UNKNOWN":
        return 0
    return exit_code_for_verdict(
        comp.verdict,
        fail_on_warn=bool(args.fail_on_warn),
        strict=bool(args.strict),
    )


def _handle_bisect(args: argparse.Namespace) -> int:
    rep = bisect.run_bisect_from_args(args)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(
            bisect.render_bisect_markdown(
                rep, privacy_mode=rep.get("privacy_mode", PRIVACY_MODE_SANITIZED)
            )
        )
    status = str(rep.get("status", ""))
    if status in ("EXACT_CULPRIT", "DRY_RUN"):
        return 0
    if status in ("NARROWED_RANGE", "INCOMPLETE"):
        return 3
    return 2


def _handle_report(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    raw = json.loads(input_path.read_text(encoding="utf-8"))
    comp = ComparisonReport.from_dict(raw)
    written = report_mod.write_report_files(
        comp,
        out_json=Path(args.out_json) if args.out_json else None,
        out_md=Path(args.out_md) if args.out_md else None,
        out_html=Path(args.out_html) if args.out_html else None,
        privacy_mode=args.privacy_mode,
        diff_dir=Path(args.diff_dir) if args.diff_dir else None,
        embed_thumbnails=bool(args.thumbnails),
    )
    if not written:
        print(report_mod.render_markdown(comp, privacy_mode=args.privacy_mode), end="")
    else:
        for kind, path_str in sorted(written.items()):
            print(f"wrote {kind}: {path_str}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the unified regression CLI parser."""
    parser = argparse.ArgumentParser(
        prog="regression.py",
        description="Nyxia runtime regression suite CLI (stdlib-only, isolated-mode safe).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- baseline ---
    p_base = sub.add_parser("baseline", help="Manage immutable baselines stored outside git.")
    base_sub = p_base.add_subparsers(dest="baseline_cmd", required=True)

    p_reg = base_sub.add_parser("register", help="Validate and register a baseline capture.")
    p_reg.add_argument("--id", required=True, help="Immutable baseline identifier.")
    p_reg.add_argument("--capture", required=True, help="Capture directory path.")
    p_reg.add_argument("--manifest", default=None, help="Baseline manifest JSON path.")
    p_reg.add_argument("--description", default="", help="Generic human-readable description.")
    p_reg.add_argument("--git-rev", default=None, help="Host git commit SHA.")
    p_reg.add_argument("--gantry-rev", default=None, help="Dependency git commit SHA.")
    p_reg.add_argument("--binary-sha256", default=None, help="Retained binary SHA-256.")
    p_reg.add_argument("--gpu-name", default=None, help="Adapter label.")
    p_reg.add_argument("--driver-version", default=None, help="Driver version string.")
    p_reg.add_argument(
        "--env-flag",
        dest="env_flags",
        action="append",
        default=[],
        help="Recorded env flag KEY=VALUE (repeatable).",
    )
    p_reg.add_argument("--shader-word-budget", type=int, default=None, help="Shader word budget.")
    p_reg.add_argument("--role", default=None, help="Baseline role label.")
    p_reg.add_argument("--tag", dest="tags", action="append", default=[], help="Tag (repeatable).")
    p_reg.add_argument(
        "--subsystem",
        dest="subsystems",
        action="append",
        default=[],
        help="Subsystem tag (repeatable).",
    )
    p_reg.add_argument(
        "--known-limitation",
        dest="known_limitations",
        action="append",
        default=[],
        help="Known limitation note (repeatable).",
    )
    p_reg.add_argument("--audit-note", default=None, help="Append-only audit note.")
    p_reg.add_argument("--force", action="store_true", help="Allow overwrite with --approve-baseline.")
    p_reg.add_argument(
        "--approve-baseline",
        action="store_true",
        help="Explicit approval to replace an existing baseline.",
    )
    p_reg.add_argument(
        "--allow-synthetic-in-repo",
        action="store_true",
        help="Allow public synthetic fixtures inside a git working tree.",
    )
    p_reg.add_argument("--json", action="store_true", help="Print registered entry as JSON.")
    p_reg.set_defaults(func=_handle_baseline_register)

    p_list = base_sub.add_parser("list", help="List registered baselines.")
    p_list.add_argument("--manifest", default=None, help="Baseline manifest JSON path.")
    p_list.add_argument("--tag", default=None, help="Filter by tag.")
    p_list.add_argument("--subsystem", default=None, help="Filter by subsystem.")
    p_list.add_argument(
        "--exclude-superseded", action="store_true", help="Hide superseded entries."
    )
    p_list.add_argument("--json", action="store_true", help="Output JSON.")
    p_list.set_defaults(func=_handle_baseline_list)

    p_show = base_sub.add_parser("show", help="Show a single baseline entry.")
    p_show.add_argument("--id", required=True, help="Baseline identifier.")
    p_show.add_argument("--manifest", default=None, help="Baseline manifest JSON path.")
    p_show.add_argument("--json", action="store_true", help="Output JSON.")
    p_show.set_defaults(func=_handle_baseline_show)

    p_ver = base_sub.add_parser("verify", help="Verify baseline SHA-256 digests on disk.")
    p_ver.add_argument("--id", default=None, help="Verify a single baseline ID (default: all).")
    p_ver.add_argument("--manifest", default=None, help="Baseline manifest JSON path.")
    p_ver.add_argument("--fail-on-warn", action="store_true", help="Exit 1 on WARN.")
    p_ver.add_argument("--strict", action="store_true", help="Exit 1 on UNKNOWN/INCONCLUSIVE.")
    p_ver.add_argument("--local-paths", action="store_true", help="Disable path redaction.")
    p_ver.add_argument("--json", action="store_true", help="Output JSON.")
    p_ver.set_defaults(func=_handle_baseline_verify)

    # --- compare ---
    p_cmp = sub.add_parser("compare", help="Compare a candidate capture against a baseline.")
    cmp_mode = p_cmp.add_mutually_exclusive_group(required=True)
    cmp_mode.add_argument("--baseline", default=None, help="Registered baseline ID.")
    cmp_mode.add_argument("--baseline-dir", default=None, help="Baseline capture directory.")
    cmp_mode.add_argument(
        "--standalone",
        action="store_true",
        help="Evaluate candidate without a baseline.",
    )
    p_cmp.add_argument("--candidate-dir", required=True, help="Candidate capture directory.")
    p_cmp.add_argument("--manifest", default=None, help="Baseline manifest JSON path.")
    p_cmp.add_argument(
        "--domains",
        default=",".join(runner.DEFAULT_DOMAINS),
        help="Comma-separated domains: visual,correctness,perf,memory.",
    )
    p_cmp.add_argument("--thresholds", default=None, help="Optional thresholds override JSON.")
    p_cmp.add_argument("--diff-dir", default=None, help="Optional diff artifacts directory.")
    p_cmp.add_argument("--out-json", default=None, help="Write JSON report atomically.")
    p_cmp.add_argument("--out-md", default=None, help="Write Markdown report atomically.")
    p_cmp.add_argument("--out-html", default=None, help="Write self-contained HTML report.")
    p_cmp.add_argument("--thumbnails", action="store_true", help="Embed small PNG thumbnails in HTML.")
    p_cmp.add_argument("--require-summary", action="store_true", help="Require summary.json.")
    p_cmp.add_argument(
        "--require-frame-inspect", action="store_true", help="Require frame_inspect.json."
    )
    p_cmp.add_argument("--require-stderr", action="store_true", help="Require stderr.log.")
    p_cmp.add_argument("--require-pngs", action="store_true", help="Require exported PNGs.")
    p_cmp.add_argument("--fail-on-warn", action="store_true", help="Exit 1 on WARN.")
    p_cmp.add_argument("--strict", action="store_true", help="Exit 1 on UNKNOWN/INCONCLUSIVE.")
    p_cmp.add_argument("--local-paths", action="store_true", help="Disable path redaction.")
    p_cmp.add_argument("--json", action="store_true", help="Print JSON report to stdout.")
    p_cmp.set_defaults(func=_handle_compare)

    # --- run ---
    p_run = sub.add_parser("run", help="Run regression suite in cpu, synthetic, archive, or local mode.")
    p_run.add_argument(
        "--mode",
        required=True,
        choices=sorted(runner.VALID_MODES),
        help="Execution mode.",
    )
    p_run.add_argument("--config", default=None, help="External JSON config for local/archive runs.")
    p_run.add_argument("--out-dir", default=None, help="Output directory for run artifacts.")
    p_run.add_argument("--capture-dir", default=None, help="Existing capture directory (archive/cpu).")
    p_run.add_argument("--baseline", default=None, help="Registered baseline ID.")
    p_run.add_argument("--baseline-dir", default=None, help="Baseline capture directory.")
    p_run.add_argument("--manifest", default=None, help="Baseline manifest JSON path.")
    p_run.add_argument(
        "--domains",
        default=",".join(runner.DEFAULT_DOMAINS),
        help="Comma-separated domains: visual,correctness,perf,memory.",
    )
    p_run.add_argument("--thresholds", default=None, help="Optional thresholds override JSON.")
    p_run.add_argument("--diff-dir", default=None, help="Optional diff artifacts directory.")
    p_run.add_argument("--timeout-s", type=float, default=runner.DEFAULT_TIMEOUT_S)
    p_run.add_argument("--max-bytes", type=int, default=runner.DEFAULT_MAX_BYTES)
    p_run.add_argument("--png-targets", type=int, default=runner.DEFAULT_PNG_TARGETS)
    p_run.add_argument(
        "--trigger",
        choices=sorted(runner.MILESTONE_TRIGGER_ENV.keys()),
        default=runner.DEFAULT_TRIGGER,
    )
    p_run.add_argument("--trigger-frames", type=int, default=runner.DEFAULT_TRIGGER_FRAMES)
    p_run.add_argument("--trigger-file", default=None)
    p_run.add_argument("--lock-path", default=None, help="Atomic lock file path.")
    p_run.add_argument(
        "--approve-local-run",
        action="store_true",
        help="Required explicit approval to launch a supervised-local binary.",
    )
    p_run.add_argument("--dry-run", action="store_true", help="Plan run without spawning.")
    p_run.add_argument("--out-json", default=None, help="Write JSON report atomically.")
    p_run.add_argument("--out-md", default=None, help="Write Markdown report atomically.")
    p_run.add_argument("--out-html", default=None, help="Write self-contained HTML report.")
    p_run.add_argument("--thumbnails", action="store_true", help="Embed small PNG thumbnails in HTML.")
    p_run.add_argument("--fail-on-warn", action="store_true", help="Exit 1 on WARN.")
    p_run.add_argument("--strict", action="store_true", help="Exit 1 on UNKNOWN/INCONCLUSIVE.")
    p_run.add_argument("--local-paths", action="store_true", help="Disable path redaction.")
    p_run.add_argument("--json", action="store_true", help="Print JSON report to stdout.")
    p_run.set_defaults(func=_handle_run)

    # --- bisect ---
    p_bis = sub.add_parser(
        "bisect",
        help="Automate local regression bisection with worktree and cache isolation.",
    )
    bisect.add_bisect_arguments(p_bis)
    p_bis.set_defaults(func=_handle_bisect)

    # --- report ---
    p_rep = sub.add_parser("report", help="Render Markdown/HTML/JSON from a ComparisonReport JSON.")
    p_rep.add_argument("--input", required=True, help="Input ComparisonReport JSON path.")
    p_rep.add_argument("--out-md", default=None, help="Output Markdown path.")
    p_rep.add_argument("--out-html", default=None, help="Output HTML path.")
    p_rep.add_argument("--out-json", default=None, help="Output JSON path.")
    p_rep.add_argument("--diff-dir", default=None, help="Optional diff directory for thumbnails.")
    p_rep.add_argument("--thumbnails", action="store_true", help="Embed small PNG thumbnails.")
    p_rep.add_argument(
        "--privacy-mode",
        choices=sorted(VALID_PRIVACY_MODES),
        default=PRIVACY_MODE_SANITIZED,
        help="Redaction mode (default: sanitized).",
    )
    p_rep.set_defaults(func=_handle_report)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and execute the requested regression subcommand."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except (baselines.BaselineError, bisect.BisectError, runner.LockError) as exc:
        print(f"regression: error: {exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"regression: error: {exc}", file=sys.stderr)
        return 2


__all__ = ["build_parser", "main"]
