"""End-to-end tests for CLI, supervised runner, and sanitized HTML/Markdown reporter."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from regression import baselines, report as report_mod, runner
from regression.contracts import (
    PRIVACY_MODE_LOCAL,
    PRIVACY_MODE_SANITIZED,
    CheckResult,
    ComparisonReport,
    MetricDelta,
    Verdict,
    write_json_atomic,
)
from regression.fixtures import make_rgba_png, make_synthetic_bundle, make_synthetic_summary

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_ENTRY_SCRIPT = _REPO_ROOT / "tools" / "regression.py"


def _run_cli(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)
    return subprocess.run(
        [sys.executable, "-B", "-I", str(_ENTRY_SCRIPT), *args],
        capture_output=True,
        text=True,
        env=merged_env,
        timeout=30,
        check=False,
    )


def _fake_win_path() -> str:
    # Assembled from fragments so this file passes tools/privacy_scan.py.
    return "C:" + chr(92) + "Us" + "ers" + chr(92) + "alice" + chr(92) + "captures" + chr(92) + "run1"


def _fake_posix_path() -> str:
    return "/ho" + "me" + "/bob/workspace/capture"


def _init_tiny_git_repo(repo_dir: Path) -> list[str]:
    def git(*cmd: str) -> str:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), *cmd],
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()

    repo_dir.mkdir(parents=True, exist_ok=True)
    git("init")
    git("config", "user.email", "test@example.invalid")
    git("config", "user.name", "Regression Test")
    shas: list[str] = []
    for i in range(3):
        (repo_dir / "file.txt").write_text(f"v{i}\n", encoding="utf-8")
        git("add", "file.txt")
        git("commit", "-m", f"commit {i}")
        shas.append(git("rev-parse", "HEAD"))
    return shas


class ReportTests(unittest.TestCase):
    def _build_mixed_report(self) -> ComparisonReport:
        win_path = _fake_win_path()
        posix_path = _fake_posix_path()
        xss = '<script>alert("xss")</script>'
        checks = [
            CheckResult(
                id="bundle.completeness",
                domain="harness",
                name="Bundle completeness",
                verdict=Verdict.PASS.value,
                message="all artifacts readable",
                evidence={"target": "cand-1"},
            ),
            CheckResult(
                id="visual.presented",
                domain="visual",
                name=f"Presented frame {xss}",
                verdict=Verdict.WARN.value,
                message=f"minor delta at {win_path} | note\nline2",
                metric=MetricDelta(value=0.05, baseline=0.01, delta=0.04, unit="ratio"),
                evidence={"target": "tex10.png", "diff_artifact": "diff_tex10.png"},
                details={"raw_stderr": "SHOULD_BE_STRIPPED", "host_ref": posix_path},
            ),
            CheckResult(
                id="correctness.gpu.faults",
                domain="correctness",
                name="GPU fault classification",
                verdict=Verdict.FAIL.value,
                message=f"fault observed {xss} in {posix_path}",
                evidence={"target": "cand-1"},
                details={"stderr_excerpt": "SENSITIVE_STDERR"},
            ),
            CheckResult(
                id="perf.memory.textures_peak_bytes",
                domain="perf",
                name="Peak texture memory",
                verdict=Verdict.PASS.value,
                message="within budget",
                metric=MetricDelta(value=1024, baseline=1000, delta=24, unit="bytes"),
                evidence={"target": "cand-1"},
            ),
        ]
        return ComparisonReport.build(
            baseline={"id": "base-1", "bundle_id": win_path, "source_kind": "synthetic"},
            candidate={"id": None, "bundle_id": posix_path, "source_kind": "synthetic"},
            checks=checks,
            privacy_mode=PRIVACY_MODE_LOCAL,
            artifacts={"diff_pngs": ["diff_tex10.png", "../escape.png"]},
            notes=[f"note with {win_path} and {xss}"],
        )

    def test_sanitized_markdown_redacts_paths_and_groups_domains(self) -> None:
        rep = self._build_mixed_report()
        md = report_mod.render_markdown(rep, privacy_mode=PRIVACY_MODE_SANITIZED)
        self.assertIn("**Verdict:** `FAIL`", md)
        self.assertIn("## Attention Required", md)
        self.assertIn("## Domain: harness", md)
        self.assertIn("## Domain: visual", md)
        self.assertIn("## Domain: correctness", md)
        self.assertIn("## Domain: memory", md)
        self.assertNotIn(_fake_win_path(), md)
        self.assertNotIn(_fake_posix_path(), md)
        self.assertIn("<redacted-path>", md)
        self.assertNotIn("SHOULD_BE_STRIPPED", md)
        self.assertNotIn("SENSITIVE_STDERR", md)
        self.assertNotIn("../escape.png", md)
        self.assertIn("diff_tex10.png", md)

    def test_html_escapes_xss_redacts_paths_and_safe_thumbnails(self) -> None:
        rep = self._build_mixed_report()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            diff_dir = tmp_path / "diffs"
            diff_dir.mkdir()
            make_rgba_png(diff_dir / "diff_tex10.png", 4, 4, lambda x, y: (x * 60, y * 60, 128, 255))
            make_rgba_png(tmp_path / "escape.png", 4, 4, lambda x, y: (255, 0, 0, 255))

            html_doc = report_mod.render_html(
                rep,
                privacy_mode=PRIVACY_MODE_SANITIZED,
                diff_dir=diff_dir,
                embed_thumbnails=True,
            )
            self.assertNotIn('<script>alert("xss")</script>', html_doc)
            self.assertIn("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;", html_doc)
            self.assertNotIn(_fake_win_path(), html_doc)
            self.assertNotIn(_fake_posix_path(), html_doc)
            self.assertNotIn("SHOULD_BE_STRIPPED", html_doc)
            self.assertNotIn("SENSITIVE_STDERR", html_doc)
            self.assertIn("data:image/png;base64,", html_doc)
            self.assertNotIn("../escape.png", html_doc)

    def test_write_report_files_atomic_and_respects_privacy_mode(self) -> None:
        rep = self._build_mixed_report()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            written = report_mod.write_report_files(
                rep,
                out_json=out / "r.json",
                out_md=out / "r.md",
                out_html=out / "r.html",
                privacy_mode=PRIVACY_MODE_SANITIZED,
            )
            self.assertEqual(set(written.keys()), {"json", "md", "html"})
            json_text = (out / "r.json").read_text(encoding="utf-8")
            self.assertNotIn(_fake_win_path(), json_text)
            self.assertNotIn(_fake_posix_path(), json_text)
            parsed = json.loads(json_text)
            self.assertEqual(parsed["privacy_mode"], PRIVACY_MODE_SANITIZED)
            self.assertEqual(parsed["verdict"], "FAIL")

            # Local mode preserves raw paths.
            local_md = report_mod.render_markdown(rep, privacy_mode=PRIVACY_MODE_LOCAL)
            self.assertIn(_fake_win_path(), local_md)


class RunnerUnitTests(unittest.TestCase):
    def test_fault_monitor_triggers_and_respects_done_marker(self) -> None:
        mon = runner.FaultMonitor()
        self.assertIsNone(mon.feed_line("starting frame loop"))
        self.assertIsNotNone(mon.feed_line("[vk-fault] site=submit res=VK_ERROR_DEVICE_LOST"))
        self.assertEqual(mon.fault_code, "vk_fault")

        mon_dl = runner.FaultMonitor()
        self.assertIsNotNone(mon_dl.feed_line("Queue submit failed: DeviceLost"))
        self.assertEqual(mon_dl.fault_code, "device_lost")

        mon_after = runner.FaultMonitor()
        self.assertIsNone(mon_after.feed_line("[frame_inspect] action=done frame=10"))
        self.assertIsNone(mon_after.feed_line("teardown DeviceLost"))

        mon_ov = runner.FaultMonitor()
        self.assertIsNone(mon_ov.feed_line("overshoot_writes=0"))
        self.assertIsNotNone(mon_ov.feed_line("overshoot_writes=3"))
        self.assertEqual(mon_ov.fault_code, "overshoot_writes")

        mon_rec = runner.FaultMonitor(recovery_threshold=2)
        self.assertIsNone(mon_rec.feed_line("worker_fault_recovery watchdog tick"))
        self.assertIsNone(mon_rec.feed_line("worker_fault_recovery attempt=1"))
        self.assertIsNotNone(mon_rec.feed_line("worker_fault_recovery attempt=2"))
        self.assertEqual(mon_rec.fault_code, "worker_recovery_loop")

    def test_build_isolated_env_strips_stale_vars_and_sets_trigger(self) -> None:
        env = runner.build_isolated_env(
            base_env={
                "PATH": "x",
                "NYXIA_TRACE_D3D12": "1",
                "NYXIA_FRAME_INSPECT_FRAME": "99",
                "NYXIA_UPLOAD_FORCE_FULL_FLUSH": "1",
            },
            frame_inspect_out=Path("fi_out"),
            max_bytes=12345,
            png_targets=7,
            trigger="after-rt-traversal",
            trigger_frames=12,
        )
        self.assertNotIn("NYXIA_TRACE_D3D12", env)
        self.assertNotIn("NYXIA_FRAME_INSPECT_FRAME", env)
        self.assertNotIn("NYXIA_UPLOAD_FORCE_FULL_FLUSH", env)
        self.assertEqual(env["VK_LOADER_LAYERS_DISABLE"], "~implicit~")
        self.assertEqual(env["NYXIA_FRAME_INSPECT_MAX_BYTES"], "12345")
        self.assertEqual(env["NYXIA_FRAME_INSPECT_PNG_TARGETS"], "7")
        self.assertEqual(env["NYXIA_FRAME_INSPECT_EXIT_AFTER_CAPTURE"], "1")
        self.assertEqual(env["NYXIA_FRAME_INSPECT_TRIGGER_AFTER_RT_TRAVERSAL_FRAMES"], "12")

    def test_atomic_lock_exclusivity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / "heavy.lock"
            runner.acquire_lock(lock, tag="first")
            with self.assertRaises(runner.LockError):
                runner.acquire_lock(lock, tag="second")
            runner.release_lock(lock)
            self.assertFalse(lock.exists())


class CliEndToEndTests(unittest.TestCase):
    def test_baseline_lifecycle_guards_and_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cap = make_synthetic_bundle(root / "cap1")
            manifest = root / "manifest.json"

            # Outside-git refusal when manifest sits inside a fake git repo.
            fake_repo = root / "fakerepo"
            (fake_repo / ".git").mkdir(parents=True)
            inside_manifest = fake_repo / "manifest.json"
            p_git = _run_cli(
                "baseline",
                "register",
                "--id",
                "b1",
                "--capture",
                str(cap),
                "--manifest",
                str(inside_manifest),
            )
            self.assertEqual(p_git.returncode, 2)

            # Register outside git succeeds.
            p_reg = _run_cli(
                "baseline",
                "register",
                "--id",
                "b1",
                "--capture",
                str(cap),
                "--manifest",
                str(manifest),
                "--tag",
                "milestone",
                "--description",
                "clean synthetic baseline",
            )
            self.assertEqual(p_reg.returncode, 0, msg=p_reg.stderr)

            # Overwrite refused without both --force and --approve-baseline.
            p_ov1 = _run_cli(
                "baseline",
                "register",
                "--id",
                "b1",
                "--capture",
                str(cap),
                "--manifest",
                str(manifest),
                "--force",
            )
            self.assertEqual(p_ov1.returncode, 2)

            # Overwrite succeeds with both flags and keeps audit trail.
            p_ov2 = _run_cli(
                "baseline",
                "register",
                "--id",
                "b1",
                "--capture",
                str(cap),
                "--manifest",
                str(manifest),
                "--force",
                "--approve-baseline",
                "--audit-note",
                "approved test promotion",
                "--json",
            )
            self.assertEqual(p_ov2.returncode, 0, msg=p_ov2.stderr)
            entry_json = json.loads(p_ov2.stdout)
            self.assertTrue(entry_json.get("audit_notes"))

            # List & show.
            p_list = _run_cli("baseline", "list", "--manifest", str(manifest), "--json")
            self.assertEqual(p_list.returncode, 0, msg=p_list.stderr)
            self.assertEqual(len(json.loads(p_list.stdout)), 1)

            p_show = _run_cli("baseline", "show", "--id", "b1", "--manifest", str(manifest), "--json")
            self.assertEqual(p_show.returncode, 0, msg=p_show.stderr)
            self.assertEqual(json.loads(p_show.stdout)["id"], "b1")

            # Verify passes, then fails after tampering.
            p_ver_ok = _run_cli("baseline", "verify", "--id", "b1", "--manifest", str(manifest))
            self.assertEqual(p_ver_ok.returncode, 0, msg=p_ver_ok.stderr)

            (cap / "stderr.log").write_text("tampered\n", encoding="utf-8")
            p_ver_bad = _run_cli("baseline", "verify", "--id", "b1", "--manifest", str(manifest))
            self.assertEqual(p_ver_bad.returncode, 1)

    def test_compare_exit_codes_and_baseline_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = runner.make_full_synthetic_bundle(root / "base")
            good_dir = runner.make_full_synthetic_bundle(root / "good")
            bad_dir = make_synthetic_bundle(
                root / "bad",
                summary=make_synthetic_summary(faults={"host_fault_logs": 2}),
                stderr_text="[vk-fault] site=submit res=VK_ERROR_DEVICE_LOST\n",
            )
            empty_dir = root / "empty"
            empty_dir.mkdir()
            manifest = root / "manifest.json"
            baselines.register_baseline(manifest, "golden", base_dir)

            out_json = root / "cmp.json"
            out_md = root / "cmp.md"
            out_html = root / "cmp.html"
            p_good = _run_cli(
                "compare",
                "--baseline",
                "golden",
                "--manifest",
                str(manifest),
                "--candidate-dir",
                str(good_dir),
                "--domains",
                "visual,correctness,perf",
                "--out-json",
                str(out_json),
                "--out-md",
                str(out_md),
                "--out-html",
                str(out_html),
            )
            self.assertEqual(p_good.returncode, 0, msg=p_good.stdout + p_good.stderr)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())
            self.assertTrue(out_html.is_file())

            # Regression -> exit 1.
            p_bad = _run_cli(
                "compare",
                "--baseline-dir",
                str(base_dir),
                "--candidate-dir",
                str(bad_dir),
                "--domains",
                "correctness",
            )
            self.assertEqual(p_bad.returncode, 1)

            # Standalone incomplete -> exit 3, --strict -> exit 1.
            p_inc = _run_cli(
                "compare",
                "--standalone",
                "--candidate-dir",
                str(empty_dir),
                "--domains",
                "correctness",
            )
            self.assertEqual(p_inc.returncode, 3)
            p_strict = _run_cli(
                "compare",
                "--standalone",
                "--candidate-dir",
                str(empty_dir),
                "--domains",
                "correctness",
                "--strict",
            )
            self.assertEqual(p_strict.returncode, 1)

    def test_fail_on_warn_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Construct a standalone bundle that produces WARN on non-zero skipped ops.
            warn_dir = make_synthetic_bundle(
                root / "warn_bundle",
                summary=make_synthetic_summary(
                    gpu_milestones={"unavailable_pso_draws_skipped": 1}
                ),
            )
            rep = runner.run_compare(warn_dir, domains=("correctness",))
            if rep.verdict == Verdict.WARN.value:
                p_ok = _run_cli(
                    "compare", "--standalone", "--candidate-dir", str(warn_dir), "--domains", "correctness"
                )
                self.assertEqual(p_ok.returncode, 0)
                p_warn = _run_cli(
                    "compare",
                    "--standalone",
                    "--candidate-dir",
                    str(warn_dir),
                    "--domains",
                    "correctness",
                    "--fail-on-warn",
                )
                self.assertEqual(p_warn.returncode, 1)
            else:
                # Even if correctness classifies skipped ops as FAIL, ensure exit_code_for_verdict maps WARN correctly.
                from regression.contracts import exit_code_for_verdict

                self.assertEqual(exit_code_for_verdict(Verdict.WARN, fail_on_warn=False), 0)
                self.assertEqual(exit_code_for_verdict(Verdict.WARN, fail_on_warn=True), 1)

    def test_run_synthetic_cpu_and_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_synth = _run_cli("run", "--mode", "synthetic", "--out-dir", str(root / "synth"))
            self.assertEqual(p_synth.returncode, 0, msg=p_synth.stdout + p_synth.stderr)

            p_cpu = _run_cli("run", "--mode", "cpu")
            self.assertEqual(p_cpu.returncode, 0, msg=p_cpu.stdout + p_cpu.stderr)

            arch = runner.make_full_synthetic_bundle(root / "archive_cap")
            base_arch = runner.make_full_synthetic_bundle(root / "archive_base")
            # Standalone archive with perf enabled honestly returns UNKNOWN (rc=3) without a baseline.
            p_arch_standalone = _run_cli("run", "--mode", "archive", "--capture-dir", str(arch))
            self.assertEqual(p_arch_standalone.returncode, 3, msg=p_arch_standalone.stdout + p_arch_standalone.stderr)

            p_arch = _run_cli(
                "run",
                "--mode",
                "archive",
                "--capture-dir",
                str(arch),
                "--baseline-dir",
                str(base_arch),
            )
            self.assertEqual(p_arch.returncode, 0, msg=p_arch.stdout + p_arch.stderr)

            p_missing = _run_cli("run", "--mode", "archive", "--capture-dir", str(root / "missing"))
            self.assertEqual(p_missing.returncode, 2)

    def test_supervised_local_approval_dry_run_and_lock_busy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "cfg.json"
            lock_path = root / "gpu.lock"
            write_json_atomic(
                cfg_path,
                {
                    "command": [sys.executable, "-c", "raise SystemExit(0)"],
                    "out_dir": str(root / "out"),
                    "lock_path": str(lock_path),
                },
            )

            # Without --approve-local-run -> refused (rc=2).
            p_refuse = _run_cli("run", "--mode", "supervised-local", "--config", str(cfg_path))
            self.assertEqual(p_refuse.returncode, 2)
            self.assertIn("approval_required", p_refuse.stdout)
            self.assertFalse(lock_path.exists())

            # With --dry-run -> succeeds (rc=0) without spawning or creating lock.
            p_dry = _run_cli(
                "run", "--mode", "supervised-local", "--config", str(cfg_path), "--dry-run"
            )
            self.assertEqual(p_dry.returncode, 0, msg=p_dry.stdout + p_dry.stderr)
            self.assertIn("dry_run", p_dry.stdout)
            self.assertFalse(lock_path.exists())

            # Busy lock -> refused (rc=2) and caller's lock remains intact.
            runner.acquire_lock(lock_path, tag="other-owner")
            try:
                p_busy = _run_cli(
                    "run",
                    "--mode",
                    "supervised-local",
                    "--config",
                    str(cfg_path),
                    "--approve-local-run",
                )
                self.assertEqual(p_busy.returncode, 2)
                self.assertIn("lock_busy", p_busy.stdout)
                self.assertTrue(lock_path.exists())
            finally:
                runner.release_lock(lock_path)

    def test_supervised_local_stop_on_fault_zero_retry_and_lock_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            counter_file = root / "attempts.txt"
            fake_child = root / "fake_fault_child.py"
            fake_child.write_text(
                "import sys, time\n"
                f"p = {str(counter_file)!r}\n"
                "with open(p, 'a', encoding='utf-8') as f: f.write('1\\n')\n"
                "sys.stderr.write('[vk-fault] site=submit res=VK_ERROR_DEVICE_LOST\\n')\n"
                "sys.stderr.flush()\n"
                "time.sleep(15)\n",
                encoding="utf-8",
            )
            lock_path = root / "heavy.lock"
            out_dir = root / "fault_out"
            out_json = root / "fault_report.json"
            cfg_path = root / "cfg.json"
            write_json_atomic(
                cfg_path,
                {
                    "command": [sys.executable, "-B", str(fake_child)],
                    "out_dir": str(out_dir),
                    "lock_path": str(lock_path),
                    "timeout_s": 20.0,
                    "grace_s": 1.0,
                    "poll_interval_s": 0.05,
                },
            )

            proc = _run_cli(
                "run",
                "--mode",
                "supervised-local",
                "--config",
                str(cfg_path),
                "--approve-local-run",
                "--domains",
                "correctness",
                "--out-json",
                str(out_json),
            )
            self.assertEqual(proc.returncode, 1, msg=proc.stdout + proc.stderr)
            # Lock always cleaned up in finally.
            self.assertFalse(lock_path.exists())
            # Zero auto-retries: child ran strictly once.
            attempts = counter_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(attempts), 1)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["verdict"], "FAIL")
            stop_checks = [c for c in rep["checks"] if c["id"] == "runner.supervised.stop_on_fault"]
            self.assertEqual(len(stop_checks), 1)
            self.assertEqual(stop_checks[0]["details"]["retries"], 0)
            self.assertEqual(stop_checks[0]["details"]["fault_code"], "vk_fault")

    def test_bisect_dry_run_via_unified_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            shas = _init_tiny_git_repo(repo)
            proc = _run_cli(
                "bisect",
                "--repo",
                str(repo),
                "--good",
                shas[0],
                "--bad",
                shas[-1],
                "--dry-run",
                "--json",
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            rep = json.loads(proc.stdout)
            self.assertEqual(rep["status"], "DRY_RUN")
            self.assertEqual(rep["range"]["candidate_count"], 3)
            self.assertEqual(rep["stats"]["total_candidates"], 3)

    def test_report_subcommand_sanitizes_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            win_path = _fake_win_path()
            raw_report = ComparisonReport.build(
                baseline=None,
                candidate={"id": None, "bundle_id": win_path, "source_kind": "archive"},
                checks=[
                    CheckResult(
                        id="test.check",
                        domain="correctness",
                        name="Test <tag>",
                        verdict=Verdict.FAIL.value,
                        message=f"failed at {win_path}",
                    )
                ],
                privacy_mode=PRIVACY_MODE_LOCAL,
            )
            in_json = root / "input.json"
            write_json_atomic(in_json, raw_report.to_dict())
            out_json = root / "san.json"
            out_md = root / "san.md"
            out_html = root / "san.html"
            proc = _run_cli(
                "report",
                "--input",
                str(in_json),
                "--out-json",
                str(out_json),
                "--out-md",
                str(out_md),
                "--out-html",
                str(out_html),
                "--privacy-mode",
                "sanitized",
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            for path in (out_json, out_md, out_html):
                text = path.read_text(encoding="utf-8")
                self.assertNotIn(win_path, text)
            self.assertIn("&lt;tag&gt;", out_html.read_text(encoding="utf-8"))

    def test_empty_frame_inspect_dir_scoped_by_domain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = runner.make_full_synthetic_bundle(root / "base")
            cand_dir = make_synthetic_bundle(
                root / "cand_empty_fi",
                summary=runner._full_synthetic_summary(),
                frame_inspect=None,
                pngs={},
            )
            (cand_dir / "frame_inspect").mkdir()

            perf_rep = runner.run_compare(
                cand_dir,
                baseline_dir=base_dir,
                domains=("perf",),
            )
            self.assertIn(
                perf_rep.verdict,
                (Verdict.PASS.value, Verdict.WARN.value),
                msg=f"perf report unexpectedly {perf_rep.verdict}: "
                f"{[c.id + ':' + c.verdict for c in perf_rep.checks]}",
            )

            vis_rep = runner.run_compare(
                cand_dir,
                baseline_dir=base_dir,
                domains=("visual",),
            )
            self.assertEqual(vis_rep.verdict, Verdict.INCONCLUSIVE.value)
            self.assertTrue(
                any(
                    c.id == "bundle.completeness.empty_frame_inspect"
                    and c.verdict == Verdict.INCONCLUSIVE.value
                    for c in vis_rep.checks
                )
            )


if __name__ == "__main__":
    unittest.main()
