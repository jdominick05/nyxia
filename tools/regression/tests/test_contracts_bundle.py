"""Tests for regression contracts, bundle loading, completeness, and fixtures."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from regression import (
    SCHEMA_VERSION,
    VERDICT_PRECEDENCE,
    BaselineEntry,
    BaselineManifest,
    CheckResult,
    ComparisonReport,
    MetricDelta,
    Verdict,
    check_bundle_completeness,
    combine_verdicts,
    exit_code_for_verdict,
    load_bundle,
    sanitize_text,
    sha256_file,
    write_json_atomic,
)
from regression.fixtures import (
    make_rgba_png,
    make_synthetic_bundle,
    make_synthetic_frame_inspect,
    make_synthetic_summary,
)
from visual_check import decode_rgba_png

_BS = chr(92)
_SL = "/"


class TestContracts(unittest.TestCase):
    def test_empty_verdicts_never_pass(self) -> None:
        self.assertEqual(combine_verdicts([]), Verdict.UNKNOWN.value)

    def test_verdict_precedence_all_pairs(self) -> None:
        ordered = sorted(VERDICT_PRECEDENCE.keys(), key=lambda v: VERDICT_PRECEDENCE[v])
        self.assertEqual(
            ordered,
            ["PASS", "WARN", "UNKNOWN", "INCONCLUSIVE", "FAIL", "BUILD_ERROR"],
        )
        for i, lower in enumerate(ordered):
            for higher in ordered[i:]:
                self.assertEqual(combine_verdicts([lower, higher]), higher)
                self.assertEqual(combine_verdicts([higher, lower]), higher)

    def test_exit_codes_default_fail_on_warn_and_strict(self) -> None:
        self.assertEqual(exit_code_for_verdict("PASS"), 0)
        self.assertEqual(exit_code_for_verdict("PASS", fail_on_warn=True, strict=True), 0)

        self.assertEqual(exit_code_for_verdict("WARN"), 0)
        self.assertEqual(exit_code_for_verdict("WARN", fail_on_warn=True), 1)
        self.assertEqual(exit_code_for_verdict("WARN", strict=True), 0)

        self.assertEqual(exit_code_for_verdict("FAIL"), 1)
        self.assertEqual(exit_code_for_verdict("BUILD_ERROR"), 2)

        self.assertEqual(exit_code_for_verdict("UNKNOWN"), 3)
        self.assertEqual(exit_code_for_verdict("INCONCLUSIVE"), 3)
        self.assertEqual(exit_code_for_verdict("UNKNOWN", strict=True), 1)
        self.assertEqual(exit_code_for_verdict("INCONCLUSIVE", strict=True), 1)

    def test_sanitize_text_strips_host_paths(self) -> None:
        win_user = "C:" + _BS + "Users" + _BS + "alice" + _BS + "builds" + _BS + "out.json"
        win_games = "D:" + _SL + "Games" + _SL + "repo" + _SL + "summary.json"
        win_json = "C:" + _BS * 2 + "Users" + _BS * 2 + "alice" + _BS * 2 + "cap"
        posix_home = _SL + "home" + _SL + "alice" + _SL + "captures" + _SL + "run1"
        mac_home = _SL + "Users" + _SL + "alice" + _SL + "captures" + _SL + "run1"

        for sample in (win_user, win_games, win_json, posix_home, mac_home):
            cleaned = sanitize_text(f"loaded from {sample}", privacy_mode="sanitized")
            self.assertNotIn("alice", cleaned)
            self.assertIn("<redacted-path>", cleaned)
            self.assertEqual(
                sanitize_text(f"loaded from {sample}", privacy_mode="local"),
                f"loaded from {sample}",
            )

        self.assertEqual(
            sanitize_text("relative/summary.json passed (delta=0.5 ms)"),
            "relative/summary.json passed (delta=0.5 ms)",
        )

    def test_write_json_atomic_and_sha256_file(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-atomic-") as tmp:
            target = Path(tmp) / "nested" / "report.json"
            payload = {"schema_version": SCHEMA_VERSION, "ok": True, "count": 7}
            write_json_atomic(target, payload)
            loaded = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(loaded, payload)
            digest1 = sha256_file(target)
            self.assertEqual(len(digest1), 64)

            payload["count"] = 8
            write_json_atomic(target, payload)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), payload)
            self.assertNotEqual(sha256_file(target), digest1)
            leftovers = [p for p in target.parent.iterdir() if p.suffix == ".tmp"]
            self.assertEqual(leftovers, [])

    def test_comparison_report_and_manifest_roundtrip(self) -> None:
        checks = [
            CheckResult(
                id="perf.sample",
                domain="perf",
                name="Frame time",
                verdict=Verdict.WARN.value,
                message="slight drift",
                metric=MetricDelta(
                    value=16.9,
                    baseline=16.2,
                    delta=0.7,
                    unit="ms",
                    threshold_warn=0.5,
                    threshold_fail=2.0,
                ),
            ),
            CheckResult(
                id="visual.sample",
                domain="visual",
                name="Presented frame",
                verdict=Verdict.PASS.value,
                message="matched",
            ),
        ]
        report = ComparisonReport.build(
            candidate={"bundle_id": "cand-1", "source_kind": "synthetic"},
            baseline={"id": "base-1", "bundle_id": "base-1", "source_kind": "synthetic"},
            checks=checks,
            notes=["note with " + "C:" + _BS + "Users" + _BS + "bob" + _BS + "x.json"],
        )
        self.assertEqual(report.verdict, Verdict.WARN.value)
        self.assertEqual(report.summary["total"], 2)
        self.assertEqual(report.summary["warn"], 1)
        self.assertEqual(report.summary["pass"], 1)
        self.assertNotIn("bob", report.notes[0])

        restored = ComparisonReport.from_dict(report.to_dict())
        self.assertEqual(restored.verdict, report.verdict)
        self.assertEqual(len(restored.checks), 2)

        empty_report = ComparisonReport.build(
            candidate={"bundle_id": "empty", "source_kind": "archive"},
            checks=[],
        )
        self.assertEqual(empty_report.verdict, Verdict.UNKNOWN.value)

        entry = BaselineEntry(
            id="b1",
            created_utc="2026-01-01T00:00:00Z",
            description="synthetic baseline",
            git_rev="abc1234",
            source_kind="synthetic",
            capture_path="relative-placeholder",
            digests={"summary_json": "0" * 64},
            tags=["smoke"],
        )
        manifest = BaselineManifest(entries={"b1": entry})
        manifest_rt = BaselineManifest.from_dict(manifest.to_dict())
        self.assertEqual(manifest_rt.entries["b1"].id, "b1")
        self.assertEqual(manifest_rt.entries["b1"].tags, ["smoke"])


class TestBundleAndFixtures(unittest.TestCase):
    def test_synthetic_png_helper_roundtrips_with_visual_check(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-png-") as tmp:
            out = Path(tmp) / "test.png"
            make_rgba_png(out, 8, 6, lambda x, y: (x * 30, y * 40, 120, 255))
            w, h, rgba = decode_rgba_png(out.read_bytes())
            self.assertEqual((w, h), (8, 6))
            self.assertEqual(len(rgba), 8 * 6 * 4)

    def test_complete_synthetic_bundle_passes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-ok-") as tmp:
            bundle_dir = make_synthetic_bundle(Path(tmp) / "run_ok")
            bundle = load_bundle(bundle_dir)
            self.assertEqual(bundle.source_kind, "synthetic")
            self.assertIsNotNone(bundle.summary)
            self.assertIsNotNone(bundle.frame_inspect)
            self.assertIsNotNone(bundle.stderr_text)
            self.assertEqual(len(bundle.png_paths), 5)
            self.assertEqual(bundle.load_errors, [])
            self.assertEqual(bundle.missing_artifacts, [])

            checks = check_bundle_completeness(
                bundle,
                require_summary=True,
                require_frame_inspect=True,
                require_stderr=True,
                require_pngs=True,
            )
            self.assertEqual(combine_verdicts(c.verdict for c in checks), Verdict.PASS.value)

            summary_dict = bundle.to_summary_dict(privacy_mode="sanitized")
            self.assertEqual(summary_dict["schema_version"], SCHEMA_VERSION)
            self.assertNotIn("capture_dir", summary_dict)
            self.assertNotIn("stderr_text", summary_dict)

    def test_missing_directory_never_passes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-missing-") as tmp:
            missing = Path(tmp) / "does_not_exist"
            bundle = load_bundle(missing)
            self.assertTrue(bundle.load_errors)
            checks = check_bundle_completeness(bundle)
            self.assertEqual(combine_verdicts(c.verdict for c in checks), Verdict.FAIL.value)

    def test_empty_directory_never_passes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-empty-") as tmp:
            empty = Path(tmp) / "empty_run"
            empty.mkdir()
            bundle = load_bundle(empty)
            checks = check_bundle_completeness(bundle)
            verdict = combine_verdicts(c.verdict for c in checks)
            self.assertNotEqual(verdict, Verdict.PASS.value)
            self.assertEqual(verdict, Verdict.INCONCLUSIVE.value)

    def test_corrupt_json_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-corrupt-") as tmp:
            bundle_dir = make_synthetic_bundle(Path(tmp) / "corrupt")
            (bundle_dir / "summary.json").write_text("{truncated", encoding="utf-8")
            bundle = load_bundle(bundle_dir)
            self.assertIsNone(bundle.summary)
            self.assertTrue(bundle.load_errors)
            checks = check_bundle_completeness(bundle, require_summary=True)
            self.assertEqual(combine_verdicts(c.verdict for c in checks), Verdict.FAIL.value)

    def test_missing_summary_and_stderr_never_pass_when_required(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-partial-") as tmp:
            no_summary_dir = make_synthetic_bundle(Path(tmp) / "no_summary", summary=None)
            b1 = load_bundle(no_summary_dir)
            self.assertIn("summary.json", b1.missing_artifacts)
            c1 = check_bundle_completeness(b1, require_summary=True)
            self.assertEqual(combine_verdicts(c.verdict for c in c1), Verdict.INCONCLUSIVE.value)

            no_stderr_dir = make_synthetic_bundle(Path(tmp) / "no_stderr", stderr_text=None)
            b2 = load_bundle(no_stderr_dir)
            self.assertIn("stderr.log", b2.missing_artifacts)
            c2 = check_bundle_completeness(b2, require_stderr=True)
            self.assertEqual(combine_verdicts(c.verdict for c in c2), Verdict.INCONCLUSIVE.value)

    def test_empty_frame_inspect_dir_never_passes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-empty-fi-") as tmp:
            bundle_dir = make_synthetic_bundle(
                Path(tmp) / "empty_fi",
                frame_inspect=None,
                pngs={},
            )
            (bundle_dir / "frame_inspect").mkdir()
            bundle = load_bundle(bundle_dir)
            self.assertIn("frame_inspect_dir_empty", bundle.missing_artifacts)
            checks = check_bundle_completeness(bundle)
            self.assertEqual(combine_verdicts(c.verdict for c in checks), Verdict.INCONCLUSIVE.value)
            checks_scoped = check_bundle_completeness(bundle, check_frame_inspect_dir=False)
            self.assertEqual(combine_verdicts(c.verdict for c in checks_scoped), Verdict.PASS.value)

    def test_fixture_overrides_do_not_mutate_defaults(self) -> None:
        s1 = make_synthetic_summary(faults={"guest_faults": 3})
        s2 = make_synthetic_summary()
        self.assertEqual(s1["faults"]["guest_faults"], 3)
        self.assertEqual(s1["faults"]["host_fault_logs"], 0)
        self.assertEqual(s2["faults"]["guest_faults"], 0)

        fi = make_synthetic_frame_inspect(truncated=True)
        self.assertTrue(fi["truncated"])
        self.assertFalse(make_synthetic_frame_inspect()["truncated"])

    def test_stderr_only_bundle_never_passes_by_default(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-stderr-only-") as tmp:
            bundle_dir = Path(tmp) / "stderr_only"
            bundle_dir.mkdir()
            (bundle_dir / "stderr.log").write_text("[nyxia-app] boot ok\n", encoding="utf-8")
            bundle = load_bundle(bundle_dir)
            checks = check_bundle_completeness(bundle)
            self.assertEqual(combine_verdicts(c.verdict for c in checks), Verdict.INCONCLUSIVE.value)

    def test_empty_json_object_and_empty_stderr_never_pass(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-empty-content-") as tmp:
            bundle_dir = Path(tmp) / "empty_content"
            bundle_dir.mkdir()
            (bundle_dir / "summary.json").write_text("{}", encoding="utf-8")
            (bundle_dir / "stderr.log").write_text("", encoding="utf-8")
            bundle = load_bundle(bundle_dir)
            self.assertIsNone(bundle.summary)
            self.assertTrue(bundle.load_errors)
            checks = check_bundle_completeness(bundle, require_summary=True, require_stderr=True)
            self.assertEqual(combine_verdicts(c.verdict for c in checks), Verdict.FAIL.value)

            # Empty stderr alone with valid summary fails require_stderr.
            valid_dir = make_synthetic_bundle(Path(tmp) / "empty_stderr", stderr_text="   \n")
            b2 = load_bundle(valid_dir)
            c2 = check_bundle_completeness(b2, require_summary=True, require_stderr=True)
            self.assertEqual(combine_verdicts(c.verdict for c in c2), Verdict.INCONCLUSIVE.value)

    def test_wrong_schema_version_artifacts_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-bad-schema-") as tmp:
            for bad_sv in (999, "1", True, None):
                sub = Path(tmp) / f"sv_{type(bad_sv).__name__}_{bad_sv}"
                bad_summary = make_synthetic_summary()
                if bad_sv is None:
                    bad_summary.pop("schema_version", None)
                else:
                    bad_summary["schema_version"] = bad_sv
                make_synthetic_bundle(sub, summary=bad_summary, frame_inspect=None, pngs={})
                bundle = load_bundle(sub)
                self.assertIsNone(bundle.summary)
                self.assertTrue(bundle.load_errors)
                checks = check_bundle_completeness(bundle)
                self.assertEqual(combine_verdicts(c.verdict for c in checks), Verdict.FAIL.value)

    def test_duplicate_json_keys_and_strict_from_dict(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-dup-") as tmp:
            sub = Path(tmp) / "dup_json"
            sub.mkdir()
            (sub / "summary.json").write_text(
                '{"schema_version": 1, "status": "EXITED", "status": "FAULTED"}',
                encoding="utf-8",
            )
            bundle = load_bundle(sub)
            self.assertIsNone(bundle.summary)
            self.assertTrue(any("duplicate JSON key" in e for e in bundle.load_errors))

        with self.assertRaises(ValueError):
            ComparisonReport.from_dict({"schema_version": 999, "verdict": "PASS", "checks": []})
        with self.assertRaises(ValueError):
            ComparisonReport.from_dict(
                {
                    "schema_version": 1,
                    "verdict": "PASS",
                    "checks": [
                        {
                            "id": "x",
                            "domain": "correctness",
                            "name": "x",
                            "verdict": "FAIL",
                            "message": "bad",
                        }
                    ],
                }
            )
        with self.assertRaises(ValueError):
            BaselineManifest.from_dict({"schema_version": "1", "entries": {}})
        with self.assertRaises(ValueError):
            BaselineManifest.from_dict({"schema_version": 1, "entries": {"bad": "not-a-dict"}})

    def test_sanitize_unc_path_and_dict_keys(self) -> None:
        unc = chr(92) * 2 + "fileserver" + chr(92) + "share" + chr(92) + "dir"
        self.assertEqual(sanitize_text(unc), "<redacted-path>")
        report = ComparisonReport.build(
            candidate={"bundle_id": "c"},
            checks=[
                CheckResult(
                    id="c1",
                    domain="harness",
                    name="c1",
                    verdict=Verdict.PASS.value,
                    message="ok",
                    details={unc: "val"},
                )
            ],
        )
        serialized = report.to_dict()
        self.assertIn("<redacted-path>", serialized["checks"][0]["details"])


if __name__ == "__main__":
    unittest.main()
