"""Markdown, self-contained HTML, and atomic JSON report generator.

Defaults to ``privacy_mode="sanitized"`` so host absolute paths and raw log
excerpts never leak into public or CI reports. All dynamic HTML content is
escaped with ``html.escape(..., quote=True)``.
"""

from __future__ import annotations

import base64
import html
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .contracts import (
    PRIVACY_MODE_LOCAL,
    PRIVACY_MODE_SANITIZED,
    VALID_PRIVACY_MODES,
    VERDICT_PRECEDENCE,
    ComparisonReport,
    _sanitize_value,
    normalize_verdict,
    sanitize_text,
    write_json_atomic,
)

_DOMAIN_ORDER: tuple[str, ...] = (
    "harness",
    "baseline",
    "visual",
    "correctness",
    "perf",
    "memory",
)

_SENSITIVE_DETAIL_KEYS = frozenset(
    {
        "raw_stderr",
        "stderr",
        "stderr_text",
        "stderr_excerpt",
        "stderr_lines",
        "stdout",
        "stdout_text",
    }
)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DEFAULT_MAX_THUMBNAIL_BYTES = 512 * 1024


def _validate_privacy_mode(privacy_mode: str) -> str:
    if privacy_mode not in VALID_PRIVACY_MODES:
        raise ValueError(f"invalid privacy_mode: {privacy_mode!r}")
    return privacy_mode


def _strip_sensitive_details(value: Any, privacy_mode: str) -> Any:
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if privacy_mode == PRIVACY_MODE_SANITIZED and key_str.lower() in _SENSITIVE_DETAIL_KEYS:
                continue
            out_key = sanitize_text(key_str, privacy_mode=privacy_mode)
            cleaned[out_key] = _strip_sensitive_details(item, privacy_mode)
        return cleaned
    if isinstance(value, list):
        return [_strip_sensitive_details(item, privacy_mode) for item in value]
    if isinstance(value, str):
        return sanitize_text(value, privacy_mode=privacy_mode)
    return value


def _normalize_report_dict(
    report: ComparisonReport | dict[str, Any],
    privacy_mode: str,
) -> dict[str, Any]:
    mode = _validate_privacy_mode(privacy_mode)
    if isinstance(report, ComparisonReport):
        raw = report.to_dict()
    elif isinstance(report, dict):
        raw = dict(report)
    else:
        raise TypeError(f"expected ComparisonReport or dict, got {type(report).__name__}")

    checks_raw = raw.get("checks") or []
    sanitized_checks: list[dict[str, Any]] = []
    for item in checks_raw:
        if hasattr(item, "to_dict"):
            chk = item.to_dict(privacy_mode=mode)
        elif isinstance(item, dict):
            chk = dict(item)
        else:
            continue
        chk["verdict"] = normalize_verdict(chk.get("verdict", "UNKNOWN"))
        chk["id"] = sanitize_text(str(chk.get("id", "")), privacy_mode=mode)
        chk["domain"] = sanitize_text(str(chk.get("domain", "other")), privacy_mode=mode)
        chk["name"] = sanitize_text(str(chk.get("name", chk["id"])), privacy_mode=mode)
        chk["message"] = sanitize_text(str(chk.get("message", "")), privacy_mode=mode)
        chk["evidence"] = _strip_sensitive_details(dict(chk.get("evidence") or {}), mode)
        chk["details"] = _strip_sensitive_details(dict(chk.get("details") or {}), mode)
        sanitized_checks.append(chk)

    summary_raw = dict(raw.get("summary") or {})
    if not summary_raw:
        counts = {
            "total": len(sanitized_checks),
            "pass": 0,
            "warn": 0,
            "fail": 0,
            "unknown": 0,
            "inconclusive": 0,
            "build_error": 0,
        }
        key_map = {
            "PASS": "pass",
            "WARN": "warn",
            "FAIL": "fail",
            "UNKNOWN": "unknown",
            "INCONCLUSIVE": "inconclusive",
            "BUILD_ERROR": "build_error",
        }
        for chk in sanitized_checks:
            counts[key_map[chk["verdict"]]] += 1
        summary_raw = counts

    verdict = normalize_verdict(raw.get("verdict", "UNKNOWN"))
    baseline = _sanitize_value(raw.get("baseline"), mode) if isinstance(raw.get("baseline"), dict) else None
    candidate = _sanitize_value(dict(raw.get("candidate") or {}), mode)
    artifacts = _sanitize_value(dict(raw.get("artifacts") or {}), mode)
    notes = [sanitize_text(str(n), privacy_mode=mode) for n in (raw.get("notes") or [])]

    return {
        "schema_version": raw.get("schema_version", 1),
        "generated_utc": sanitize_text(str(raw.get("generated_utc", "")), privacy_mode=mode),
        "verdict": verdict,
        "privacy_mode": mode,
        "baseline": baseline,
        "candidate": candidate,
        "summary": summary_raw,
        "checks": sanitized_checks,
        "artifacts": artifacts,
        "notes": notes,
    }


def _display_domain(check: dict[str, Any]) -> str:
    domain = str(check.get("domain") or "other")
    check_id = str(check.get("id") or "")
    if domain == "perf" and check_id.startswith("perf.memory."):
        return "memory"
    return domain


def _group_checks_by_domain(checks: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for chk in checks:
        dom = _display_domain(chk)
        buckets.setdefault(dom, []).append(chk)

    ordered: list[tuple[str, list[dict[str, Any]]]] = []
    seen: set[str] = set()
    for dom in _DOMAIN_ORDER:
        if dom in buckets:
            ordered.append((dom, buckets[dom]))
            seen.add(dom)
    for dom in sorted(buckets.keys()):
        if dom not in seen:
            ordered.append((dom, buckets[dom]))
    return ordered


def _format_number(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return "-"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if abs(value) >= 1000.0:
            return f"{value:.1f}"
        if abs(value) >= 1.0:
            return f"{value:.3f}"
        return f"{value:.4f}"
    return str(value)


def _format_metric_tuple(metric: dict[str, Any] | None) -> tuple[str, str, str]:
    if not isinstance(metric, dict):
        return ("-", "-", "-")
    unit = str(metric.get("unit") or "").strip()
    suffix = f" {unit}" if unit else ""
    val = f"{_format_number(metric.get('value'))}{suffix}" if metric.get("value") is not None else "-"
    base = f"{_format_number(metric.get('baseline'))}{suffix}" if metric.get("baseline") is not None else "-"
    delta_raw = metric.get("delta")
    if isinstance(delta_raw, (int, float)) and not isinstance(delta_raw, bool):
        sign = "+" if delta_raw > 0 else ""
        delta = f"{sign}{_format_number(delta_raw)}{suffix}"
    else:
        delta = "-"
    return (val, base, delta)


def _md_cell(value: Any) -> str:
    text = str(value if value is not None else "-")
    text = text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    text = text.replace("|", "\\|")
    return text.strip() or "-"


def _bundle_summary_row(label: str, info: dict[str, Any] | None) -> list[str]:
    if not isinstance(info, dict):
        return [label, "-", "-", "-", "-", "-"]
    plat = info.get("platform") if isinstance(info.get("platform"), dict) else {}
    plat_text = (
        f"{plat.get('os', 'unknown')}/{plat.get('arch', 'unknown')} "
        f"({plat.get('gpu_runtime', 'unknown')})"
        if plat
        else "-"
    )
    return [
        label,
        str(info.get("id") or info.get("bundle_id") or "-"),
        str(info.get("source_kind") or "-"),
        str(info.get("git_rev") or "-"),
        str(info.get("build_profile") or "-"),
        plat_text,
    ]


def _is_safe_relative_path(rel_value: str) -> bool:
    if not rel_value:
        return False
    lower = rel_value.strip().lower()
    if lower.startswith(("http://", "https://", "javascript:", "data:", "file://")):
        return False
    norm = rel_value.replace("\\", "/")
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        return False
    parts = Path(norm).parts
    if ".." in parts:
        return False
    return True


def _resolve_thumbnail_data_uri(
    rel_path: str,
    diff_dir: Path | None,
    *,
    max_bytes: int = DEFAULT_MAX_THUMBNAIL_BYTES,
) -> str | None:
    if diff_dir is None or not _is_safe_relative_path(rel_path):
        return None
    try:
        base_dir = diff_dir.resolve(strict=True)
        candidate = (base_dir / rel_path.replace("\\", "/")).resolve(strict=True)
        candidate.relative_to(base_dir)
    except (OSError, ValueError):
        return None
    if not candidate.is_file() or candidate.suffix.lower() != ".png":
        return None
    try:
        size = candidate.stat().st_size
        if size <= 0 or size > max_bytes:
            return None
        payload = candidate.read_bytes()
    except OSError:
        return None
    if not payload.startswith(_PNG_SIGNATURE):
        return None
    encoded = base64.b64encode(payload).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def render_markdown(
    report: ComparisonReport | dict[str, Any],
    *,
    privacy_mode: str = PRIVACY_MODE_SANITIZED,
) -> str:
    """Render a sanitized or local Markdown regression comparison report."""
    data = _normalize_report_dict(report, privacy_mode)
    verdict = data["verdict"]
    summary = data["summary"]
    checks: list[dict[str, Any]] = data["checks"]

    lines: list[str] = [
        "# Nyxia Regression Comparison Report",
        "",
        f"- **Verdict:** `{verdict}`",
        f"- **Generated (UTC):** {data['generated_utc'] or '-'}",
        f"- **Privacy Mode:** `{data['privacy_mode']}`",
        "",
        "## Run Summary",
        "",
        "| Role | ID / Bundle | Source | Git Rev | Profile | Platform |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    base_row = _bundle_summary_row("Baseline", data["baseline"])
    cand_row = _bundle_summary_row("Candidate", data["candidate"])
    lines.append("| " + " | ".join(_md_cell(c) for c in base_row) + " |")
    lines.append("| " + " | ".join(_md_cell(c) for c in cand_row) + " |")
    lines.extend(
        [
            "",
            "## Verdict Counts",
            "",
            "| Total | PASS | WARN | FAIL | UNKNOWN | INCONCLUSIVE | BUILD_ERROR |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            (
                f"| {summary.get('total', len(checks))} "
                f"| {summary.get('pass', 0)} "
                f"| {summary.get('warn', 0)} "
                f"| {summary.get('fail', 0)} "
                f"| {summary.get('unknown', 0)} "
                f"| {summary.get('inconclusive', 0)} "
                f"| {summary.get('build_error', 0)} |"
            ),
            "",
        ]
    )

    highlighted = [chk for chk in checks if chk["verdict"] != "PASS"]
    if highlighted:
        highlighted.sort(
            key=lambda c: (-VERDICT_PRECEDENCE.get(c["verdict"], 0), c["domain"], c["id"])
        )
        lines.extend(
            [
                "## Attention Required",
                "",
                "| Verdict | Domain | Check | Metric | Message |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for chk in highlighted:
            val, _, delta = _format_metric_tuple(chk.get("metric"))
            metric_text = val if delta == "-" else f"{val} ({delta})"
            lines.append(
                f"| `{_md_cell(chk['verdict'])}` "
                f"| {_md_cell(_display_domain(chk))} "
                f"| `{_md_cell(chk['id'])}` "
                f"| {_md_cell(metric_text)} "
                f"| {_md_cell(chk['message'])} |"
            )
        lines.append("")

    for domain, domain_checks in _group_checks_by_domain(checks):
        lines.extend(
            [
                f"## Domain: {domain}",
                "",
                "| Verdict | Check | Value | Baseline | Delta | Message | Target |",
                "| --- | --- | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for chk in domain_checks:
            val, base, delta = _format_metric_tuple(chk.get("metric"))
            target = "-"
            ev = chk.get("evidence")
            if isinstance(ev, dict):
                target = str(ev.get("target") or ev.get("artifact") or ev.get("baseline_id") or "-")
            lines.append(
                f"| `{_md_cell(chk['verdict'])}` "
                f"| `{_md_cell(chk['id'])}` "
                f"| {_md_cell(val)} "
                f"| {_md_cell(base)} "
                f"| {_md_cell(delta)} "
                f"| {_md_cell(chk['message'])} "
                f"| {_md_cell(target)} |"
            )
        lines.append("")

    artifacts = data.get("artifacts") or {}
    diff_pngs = [
        str(p) for p in (artifacts.get("diff_pngs") or []) if _is_safe_relative_path(str(p))
    ]
    if diff_pngs:
        lines.extend(["## Diff Artifacts", ""])
        for rel in diff_pngs:
            lines.append(f"- `{_md_cell(rel)}`")
        lines.append("")

    notes = data.get("notes") or []
    if notes:
        lines.extend(["## Notes", ""])
        for note in notes:
            lines.append(f"- {_md_cell(note)}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def _render_bundle_card_html(title: str, info: dict[str, Any] | None) -> str:
    if not isinstance(info, dict):
        return (
            f'<div class="card"><h3>{_esc(title)}</h3>'
            '<p class="muted">None (standalone run)</p></div>'
        )
    plat = info.get("platform") if isinstance(info.get("platform"), dict) else {}
    plat_text = (
        f"{plat.get('os', 'unknown')}/{plat.get('arch', 'unknown')} "
        f"({plat.get('gpu_runtime', 'unknown')})"
        if plat
        else "-"
    )
    rows = [
        ("ID / Bundle", info.get("id") or info.get("bundle_id") or "-"),
        ("Source", info.get("source_kind") or "-"),
        ("Git Rev", info.get("git_rev") or "-"),
        ("Profile", info.get("build_profile") or "-"),
        ("Platform", plat_text),
    ]
    dl_items = "".join(
        f"<dt>{_esc(k)}</dt><dd>{_esc(v)}</dd>" for k, v in rows
    )
    return f'<div class="card"><h3>{_esc(title)}</h3><dl>{dl_items}</dl></div>'


def render_html(
    report: ComparisonReport | dict[str, Any],
    *,
    privacy_mode: str = PRIVACY_MODE_SANITIZED,
    diff_dir: Path | None = None,
    embed_thumbnails: bool = False,
    max_thumbnail_bytes: int = DEFAULT_MAX_THUMBNAIL_BYTES,
) -> str:
    """Render a self-contained single-file HTML report with strict escaping."""
    data = _normalize_report_dict(report, privacy_mode)
    verdict = data["verdict"]
    verdict_cls = verdict.lower()
    summary = data["summary"]
    checks: list[dict[str, Any]] = data["checks"]
    groups = _group_checks_by_domain(checks)

    count_cards_html = "".join(
        f'<div class="stat stat-{_esc(cls)}"><span class="stat-label">{_esc(label)}</span>'
        f'<span class="stat-value">{_esc(summary.get(key, 0))}</span></div>'
        for label, key, cls in (
            ("Total", "total", "total"),
            ("PASS", "pass", "pass"),
            ("WARN", "warn", "warn"),
            ("FAIL", "fail", "fail"),
            ("UNKNOWN", "unknown", "unknown"),
            ("INCONCLUSIVE", "inconclusive", "inconclusive"),
            ("BUILD_ERROR", "build_error", "build_error"),
        )
    )

    domain_options_html = '<option value="all">All domains</option>' + "".join(
        f'<option value="{_esc(dom)}">{_esc(dom)}</option>' for dom, _ in groups
    )

    sections_html: list[str] = []
    for dom, dom_checks in groups:
        rows_html: list[str] = []
        for chk in dom_checks:
            chk_verdict = chk["verdict"]
            chk_cls = chk_verdict.lower()
            val, base, delta = _format_metric_tuple(chk.get("metric"))
            ev = chk.get("evidence") if isinstance(chk.get("evidence"), dict) else {}
            details = chk.get("details") if isinstance(chk.get("details"), dict) else {}
            target = ev.get("target") or ev.get("artifact") or ev.get("baseline_id") or "-"
            extra_html_parts: list[str] = []
            diff_art = ev.get("diff_artifact")
            if isinstance(diff_art, str) and _is_safe_relative_path(diff_art):
                safe_rel = diff_art.replace("\\", "/")
                if embed_thumbnails:
                    data_uri = _resolve_thumbnail_data_uri(
                        safe_rel, diff_dir, max_bytes=max_thumbnail_bytes
                    )
                    if data_uri is not None:
                        extra_html_parts.append(
                            f'<img class="thumb" src="{_esc(data_uri)}" alt="{_esc(safe_rel)}">'
                        )
                extra_html_parts.append(
                    f'<a href="{_esc(safe_rel)}">{_esc(safe_rel)}</a>'
                )
            if ev or details:
                payload = json.dumps(
                    {"evidence": ev, "details": details},
                    indent=2,
                    sort_keys=True,
                )
                extra_html_parts.append(f"<pre>{_esc(payload)}</pre>")

            details_cell = (
                f"<details><summary>Inspect</summary>{''.join(extra_html_parts)}</details>"
                if extra_html_parts
                else "-"
            )
            search_blob = f"{chk['id']} {chk['name']} {chk['message']} {target}".lower()
            rows_html.append(
                f'<tr class="check-row" data-verdict="{_esc(chk_verdict)}" '
                f'data-domain="{_esc(dom)}" data-search="{_esc(search_blob)}">'
                f'<td><span class="badge badge-{_esc(chk_cls)}">{_esc(chk_verdict)}</span></td>'
                f'<td><code>{_esc(chk["id"])}</code><div class="sub">{_esc(chk["name"])}</div></td>'
                f'<td class="num">{_esc(val)}</td>'
                f'<td class="num">{_esc(base)}</td>'
                f'<td class="num">{_esc(delta)}</td>'
                f'<td>{_esc(chk["message"])}</td>'
                f'<td>{_esc(target)}</td>'
                f"<td>{details_cell}</td>"
                "</tr>"
            )

        sections_html.append(
            f'<section class="domain-section" data-domain="{_esc(dom)}">'
            f"<h2>Domain: {_esc(dom)} <span class=\"count\">({len(dom_checks)})</span></h2>"
            '<div class="table-wrap"><table>'
            "<thead><tr><th>Verdict</th><th>Check</th><th class=\"num\">Value</th>"
            '<th class="num">Baseline</th><th class="num">Delta</th>'
            "<th>Message</th><th>Target</th><th>Evidence</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table></div></section>"
        )

    artifacts = data.get("artifacts") or {}
    diff_pngs = [
        str(p).replace("\\", "/")
        for p in (artifacts.get("diff_pngs") or [])
        if _is_safe_relative_path(str(p))
    ]
    visual_gallery_html = ""
    if diff_pngs:
        thumbs: list[str] = []
        for rel in diff_pngs:
            img_tag = ""
            if embed_thumbnails:
                uri = _resolve_thumbnail_data_uri(
                    rel, diff_dir, max_bytes=max_thumbnail_bytes
                )
                if uri is not None:
                    img_tag = f'<img class="thumb-lg" src="{_esc(uri)}" alt="{_esc(rel)}">'
            thumbs.append(
                f'<figure class="thumb-card">{img_tag}'
                f'<figcaption><a href="{_esc(rel)}">{_esc(rel)}</a></figcaption></figure>'
            )
        visual_gallery_html = (
            '<section class="gallery"><h2>Diff Artifacts</h2>'
            f'<div class="thumb-grid">{"".join(thumbs)}</div></section>'
        )

    notes = data.get("notes") or []
    notes_html = ""
    if notes:
        items = "".join(f"<li>{_esc(note)}</li>" for note in notes)
        notes_html = f'<section class="notes"><h2>Notes</h2><ul>{items}</ul></section>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Nyxia Regression Report — {_esc(verdict)}</title>
<style>
:root {{
  color-scheme: light dark;
  --bg: #f6f7f9;
  --surface: #ffffff;
  --border: #d8dee4;
  --text: #1f2328;
  --muted: #59636e;
  --pass: #1a7f37;
  --warn: #9a6700;
  --fail: #cf222e;
  --unknown: #57606a;
  --inconclusive: #6639ba;
  --build_error: #a40e26;
  --accent: #0969da;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: #0d1117;
    --surface: #161b22;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --pass: #3fb950;
    --warn: #d29922;
    --fail: #f85149;
    --unknown: #8b949e;
    --inconclusive: #a371f7;
    --build_error: #ff7b72;
    --accent: #58a6ff;
  }}
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: var(--bg); color: var(--text); line-height: 1.45; }}
main {{ max-width: 1280px; margin: 0 auto; padding: 1.25rem; }}
header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 1rem; margin-bottom: 1rem; padding-bottom: 0.75rem; border-bottom: 1px solid var(--border); }}
h1 {{ margin: 0; font-size: 1.35rem; }}
h2 {{ margin: 1.25rem 0 0.5rem; font-size: 1.05rem; }}
h3 {{ margin: 0 0 0.5rem; font-size: 0.95rem; }}
.meta {{ color: var(--muted); font-size: 0.85rem; }}
.badge {{ display: inline-block; padding: 0.15rem 0.5rem; border-radius: 999px; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.02em; border: 1px solid currentColor; }}
.badge-lg {{ font-size: 0.95rem; padding: 0.3rem 0.8rem; }}
.badge-pass {{ color: var(--pass); }}
.badge-warn {{ color: var(--warn); }}
.badge-fail {{ color: var(--fail); }}
.badge-unknown {{ color: var(--unknown); }}
.badge-inconclusive {{ color: var(--inconclusive); }}
.badge-build_error {{ color: var(--build_error); }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 0.75rem; margin-bottom: 1rem; }}
.card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 0.85rem; }}
dl {{ display: grid; grid-template-columns: auto 1fr; gap: 0.25rem 0.75rem; margin: 0; font-size: 0.85rem; }}
dt {{ color: var(--muted); }}
dd {{ margin: 0; word-break: break-word; }}
.stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(110px, 1fr)); gap: 0.5rem; margin-bottom: 1rem; }}
.stat {{ background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 0.6rem; display: flex; flex-direction: column; }}
.stat-label {{ font-size: 0.72rem; color: var(--muted); }}
.stat-value {{ font-size: 1.25rem; font-weight: 700; }}
.stat-pass .stat-value {{ color: var(--pass); }}
.stat-warn .stat-value {{ color: var(--warn); }}
.stat-fail .stat-value {{ color: var(--fail); }}
.stat-inconclusive .stat-value {{ color: var(--inconclusive); }}
.stat-build_error .stat-value {{ color: var(--build_error); }}
.filters {{ display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center; margin: 1rem 0; background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 0.6rem; }}
.filters input, .filters select, .filters button {{ font: inherit; font-size: 0.82rem; padding: 0.3rem 0.55rem; border: 1px solid var(--border); border-radius: 6px; background: var(--bg); color: var(--text); }}
.filters button {{ cursor: pointer; }}
.filters button.active {{ border-color: var(--accent); color: var(--accent); font-weight: 600; }}
.table-wrap {{ overflow-x: auto; background: var(--surface); border: 1px solid var(--border); border-radius: 8px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; }}
th, td {{ padding: 0.45rem 0.6rem; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }}
th {{ font-weight: 600; color: var(--muted); white-space: nowrap; }}
.num {{ text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }}
.sub {{ color: var(--muted); font-size: 0.75rem; }}
code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.8rem; }}
pre {{ max-width: 420px; max-height: 220px; overflow: auto; font-size: 0.72rem; background: var(--bg); padding: 0.45rem; border-radius: 6px; border: 1px solid var(--border); margin: 0.35rem 0 0; }}
details summary {{ cursor: pointer; color: var(--accent); }}
.thumb {{ max-width: 140px; max-height: 140px; display: block; margin-bottom: 0.35rem; border: 1px solid var(--border); border-radius: 4px; }}
.thumb-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 0.75rem; }}
.thumb-card {{ margin: 0; background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 0.5rem; font-size: 0.78rem; }}
.thumb-lg {{ width: 100%; height: auto; display: block; margin-bottom: 0.4rem; border-radius: 4px; }}
.muted {{ color: var(--muted); }}
.count {{ color: var(--muted); font-weight: 400; font-size: 0.88rem; }}
.hidden {{ display: none !important; }}
a {{ color: var(--accent); }}
</style>
</head>
<body>
<main>
<header>
  <div>
    <h1>Nyxia Regression Comparison Report</h1>
    <div class="meta">Generated: {_esc(data["generated_utc"] or "-")} | Privacy: <code>{_esc(data["privacy_mode"])}</code></div>
  </div>
  <span class="badge badge-lg badge-{_esc(verdict_cls)}">{_esc(verdict)}</span>
</header>
<section class="cards">
  {_render_bundle_card_html("Baseline", data["baseline"])}
  {_render_bundle_card_html("Candidate", data["candidate"])}
</section>
<section class="stats">{count_cards_html}</section>
<div class="filters">
  <button type="button" class="chip active" data-verdict="ALL">All</button>
  <button type="button" class="chip" data-verdict="FAIL">FAIL</button>
  <button type="button" class="chip" data-verdict="WARN">WARN</button>
  <button type="button" class="chip" data-verdict="INCONCLUSIVE">INCONCLUSIVE</button>
  <button type="button" class="chip" data-verdict="UNKNOWN">UNKNOWN</button>
  <button type="button" class="chip" data-verdict="BUILD_ERROR">BUILD_ERROR</button>
  <button type="button" class="chip" data-verdict="PASS">PASS</button>
  <select id="domain-filter">{domain_options_html}</select>
  <input id="search-filter" type="search" placeholder="Filter checks...">
</div>
{''.join(sections_html)}
{visual_gallery_html}
{notes_html}
</main>
<script>
(function() {{
  var activeVerdict = "ALL";
  var domainSel = document.getElementById("domain-filter");
  var searchInput = document.getElementById("search-filter");
  var chips = document.querySelectorAll(".filters .chip");
  function applyFilters() {{
    var domVal = domainSel ? domainSel.value : "all";
    var q = (searchInput ? searchInput.value : "").trim().toLowerCase();
    var sections = document.querySelectorAll(".domain-section");
    sections.forEach(function(sec) {{
      var secDom = sec.getAttribute("data-domain");
      var visible = 0;
      sec.querySelectorAll("tr.check-row").forEach(function(row) {{
        var rv = row.getAttribute("data-verdict");
        var rs = row.getAttribute("data-search") || "";
        var okV = activeVerdict === "ALL" || rv === activeVerdict;
        var okD = domVal === "all" || secDom === domVal;
        var okQ = !q || rs.indexOf(q) !== -1;
        var show = okV && okD && okQ;
        row.classList.toggle("hidden", !show);
        if (show) visible += 1;
      }});
      sec.classList.toggle("hidden", visible === 0);
    }});
  }}
  chips.forEach(function(chip) {{
    chip.addEventListener("click", function() {{
      chips.forEach(function(c) {{ c.classList.remove("active"); }});
      chip.classList.add("active");
      activeVerdict = chip.getAttribute("data-verdict") || "ALL";
      applyFilters();
    }});
  }});
  if (domainSel) domainSel.addEventListener("change", applyFilters);
  if (searchInput) searchInput.addEventListener("input", applyFilters);
}})();
</script>
</body>
</html>
"""


def write_text_atomic(path: Path | str, content: str) -> None:
    """Write UTF-8 text atomically using a sibling temp file and ``os.replace``."""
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
            tmp_file.write(content)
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


def write_report_files(
    report: ComparisonReport,
    *,
    out_json: Path | None = None,
    out_md: Path | None = None,
    out_html: Path | None = None,
    privacy_mode: str = PRIVACY_MODE_SANITIZED,
    diff_dir: Path | None = None,
    embed_thumbnails: bool = False,
) -> dict[str, str]:
    """Atomically write any requested JSON, Markdown, and HTML report files."""
    mode = _validate_privacy_mode(privacy_mode)
    written: dict[str, str] = {}

    effective_report = report
    if report.privacy_mode != mode:
        effective_report = ComparisonReport(
            schema_version=report.schema_version,
            generated_utc=report.generated_utc,
            verdict=report.verdict,
            privacy_mode=mode,
            baseline=report.baseline,
            candidate=report.candidate,
            summary=report.summary,
            checks=report.checks,
            artifacts=report.artifacts,
            notes=report.notes,
        )

    if out_json is not None:
        json_path = Path(out_json)
        write_json_atomic(json_path, effective_report.to_dict())
        written["json"] = str(json_path)

    if out_md is not None:
        md_path = Path(out_md)
        write_text_atomic(md_path, render_markdown(effective_report, privacy_mode=mode))
        written["md"] = str(md_path)

    if out_html is not None:
        html_path = Path(out_html)
        write_text_atomic(
            html_path,
            render_html(
                effective_report,
                privacy_mode=mode,
                diff_dir=diff_dir,
                embed_thumbnails=embed_thumbnails,
            ),
        )
        written["html"] = str(html_path)

    return written


__all__ = [
    "DEFAULT_MAX_THUMBNAIL_BYTES",
    "render_html",
    "render_markdown",
    "write_report_files",
    "write_text_atomic",
]
