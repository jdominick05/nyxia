"""Deterministic CPU-only unit and integration tests for regression bisection."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from regression.bisect import (
    ArchiveExecutor,
    BisectConfig,
    BisectError,
    BisectSession,
    BuildResult,
    CacheSandbox,
    CacheTamperError,
    CommandExecutor,
    DryRunExecutor,
    MockExecutor,
    StateConfigMismatchError,
    TrialOutcome,
    UNTESTED,
    WorktreeBuilder,
    coerce_bisect_verdict,
    enumerate_commits,
    extract_dep_pin,
    main as bisect_main,
    map_command_exit_code,
    render_bisect_markdown,
    run_bisect,
)
from regression.contracts import SCHEMA_VERSION, Verdict, sha256_file
from regression.fixtures import make_synthetic_bundle

_BS = chr(92)
_SL = "/"


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        shell=False,
    )
    return proc.stdout.strip()


def _init_temp_repo(root: Path, *, name: str = "repo") -> Path:
    repo = root / name
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test User")
    return repo


def _commit_file(
    repo: Path,
    rel_path: str,
    content: str,
    message: str,
) -> str:
    target = repo / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8", newline="\n")
    _git(repo, "add", rel_path)
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _make_linear_repo(root: Path, count: int = 9, *, dep_pins: dict[int, str] | None = None) -> tuple[Path, list[str]]:
    repo = _init_temp_repo(root)
    shas: list[str] = []
    current_pin = "1111111111111111111111111111111111111111"
    for i in range(count):
        if dep_pins and i in dep_pins:
            current_pin = dep_pins[i]
        toml = (
            "[package]\n"
            'name = "sample-app"\n'
            'version = "0.1.0"\n\n'
            "[dependencies]\n"
            f'sampledep = {{ git = "https://example.invalid/sampledep", rev = "{current_pin}" }}\n'
        )
        lock = (
            "version = 3\n\n"
            "[[package]]\n"
            'name = "sampledep"\n'
            'version = "0.1.0"\n'
            f'source = "git+https://example.invalid/sampledep?rev={current_pin}#{current_pin}"\n'
        )
        (repo / "Cargo.toml").write_text(toml, encoding="utf-8", newline="\n")
        (repo / "Cargo.lock").write_text(lock, encoding="utf-8", newline="\n")
        (repo / f"file_{i}.txt").write_text(f"step {i}\n", encoding="utf-8", newline="\n")
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", f"commit {i}")
        shas.append(_git(repo, "rev-parse", "HEAD"))
    return repo, shas


class TestBisectEnumeration(unittest.TestCase):
    def test_first_parent_excludes_side_branch_and_parses_dep_pins(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-bisect-enum-") as tmp:
            root = Path(tmp)
            repo = _init_temp_repo(root)
            pin_a = "aaaaaaa000000000000000000000000000000001"
            pin_b = "bbbbbbb000000000000000000000000000000002"
            c0 = _commit_file(
                repo,
                "Cargo.toml",
                f'[dependencies]\nsampledep = {{ git = "https://example.invalid/sampledep", rev = "{pin_a}" }}\n',
                "root commit",
            )
            _git(repo, "checkout", "-b", "side")
            c_side = _commit_file(repo, "side.txt", "side\n", "side branch work")
            _git(repo, "checkout", "main")
            _commit_file(repo, "main1.txt", "main1\n", "main step 1")
            _git(repo, "merge", "--no-ff", "side", "-m", "merge side")
            c_bad = _commit_file(
                repo,
                "Cargo.toml",
                f'[dependencies]\nsampledep = {{ git = "https://example.invalid/sampledep", rev = "{pin_b}" }}\n',
                "bump sampledep",
            )

            fp_commits = enumerate_commits(repo, c0, c_bad, first_parent=True, dep_name="sampledep")
            fp_shas = [c.sha for c in fp_commits]
            self.assertEqual(fp_shas[0], c0)
            self.assertEqual(fp_shas[-1], c_bad)
            self.assertNotIn(c_side, fp_shas)
            self.assertEqual(fp_commits[0].dep_sha, pin_a)
            self.assertEqual(fp_commits[-1].dep_sha, pin_b)
            self.assertEqual(extract_dep_pin(repo, c0, "sampledep"), pin_a)
            self.assertIn("Cargo.toml", fp_commits[-1].changed_files)

            dag_commits = enumerate_commits(repo, c0, c_bad, first_parent=False, dep_name="sampledep")
            self.assertIn(c_side, [c.sha for c in dag_commits])

    def test_inverted_and_unrelated_ranges_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-bisect-range-") as tmp:
            root = Path(tmp)
            repo, shas = _make_linear_repo(root, count=4)
            with self.assertRaises(BisectError):
                enumerate_commits(repo, shas[3], shas[0])

            other = _init_temp_repo(root, name="other")
            other_sha = _commit_file(other, "a.txt", "hello\n", "other root")
            with self.assertRaises(BisectError):
                enumerate_commits(repo, shas[0], other_sha)

            with self.assertRaises(BisectError):
                enumerate_commits(repo, shas[1], shas[1])


class TestBisectEngine(unittest.TestCase):
    def test_exact_culprit_in_linear_history(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-bisect-exact-") as tmp:
            root = Path(tmp)
            repo, shas = _make_linear_repo(root, count=9, dep_pins={6: "2222222222222222222222222222222222222222"})
            culprit_idx = 6
            verdicts = {
                sha: (Verdict.PASS if i < culprit_idx else Verdict.FAIL)
                for i, sha in enumerate(shas)
            }
            executor = MockExecutor(verdicts)
            cfg = BisectConfig(
                repo=repo,
                good=shas[0],
                bad=shas[-1],
                dep_name="sampledep",
                output_dir=root / "out",
            )
            report = run_bisect(cfg, executor)
            self.assertEqual(report["schema_version"], SCHEMA_VERSION)
            self.assertEqual(report["status"], "EXACT_CULPRIT")
            self.assertEqual(report["result"]["culprit"]["sha"], shas[culprit_idx])
            self.assertEqual(report["result"]["last_confirmed_good"]["sha"], shas[culprit_idx - 1])
            self.assertEqual(report["result"]["skipped_in_range"], [])
            # 2 endpoint checks + at most ceil(log2(8)) = 3 interior checks
            self.assertLessEqual(len(executor.calls), 6)

    def test_build_error_skip_exact_and_narrowed_range(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-bisect-skip-") as tmp:
            root = Path(tmp)
            repo, shas = _make_linear_repo(root, count=9)

            # Non-adjacent BUILD_ERROR at midpoint (4), culprit at 6 -> exact culprit still found.
            verdicts_exact = {
                sha: (Verdict.PASS if i < 6 else Verdict.FAIL)
                for i, sha in enumerate(shas)
            }
            verdicts_exact[shas[4]] = Verdict.BUILD_ERROR
            cfg = BisectConfig(repo=repo, good=shas[0], bad=shas[-1], dep_name="sampledep")
            report_exact = run_bisect(cfg, MockExecutor(verdicts_exact))
            self.assertEqual(report_exact["status"], "EXACT_CULPRIT")
            self.assertEqual(report_exact["result"]["culprit"]["sha"], shas[6])

            # BUILD_ERROR at boundary (5) immediately before culprit (6) -> NARROWED_RANGE.
            verdicts_narrow = {
                sha: (Verdict.PASS if i < 6 else Verdict.FAIL)
                for i, sha in enumerate(shas)
            }
            verdicts_narrow[shas[5]] = Verdict.BUILD_ERROR
            report_narrow = run_bisect(cfg, MockExecutor(verdicts_narrow))
            self.assertEqual(report_narrow["status"], "NARROWED_RANGE")
            suspect_shas = [c["sha"] for c in report_narrow["result"]["suspect_range"]]
            self.assertEqual(suspect_shas, [shas[5], shas[6]])
            skipped = report_narrow["result"]["skipped_in_range"]
            self.assertEqual(len(skipped), 1)
            self.assertEqual(skipped[0]["sha"], shas[5])
            self.assertEqual(skipped[0]["verdict"], Verdict.BUILD_ERROR.value)

            # Two consecutive BUILD_ERROR commits (4, 5) before culprit (6).
            verdicts_two = dict(verdicts_narrow)
            verdicts_two[shas[4]] = Verdict.BUILD_ERROR
            report_two = run_bisect(cfg, MockExecutor(verdicts_two))
            self.assertEqual(report_two["status"], "NARROWED_RANGE")
            self.assertEqual(
                [c["sha"] for c in report_two["result"]["suspect_range"]],
                [shas[4], shas[5], shas[6]],
            )
            self.assertEqual(len(report_two["result"]["skipped_in_range"]), 2)

    def test_inconclusive_and_unknown_never_coerced_to_pass(self) -> None:
        for raw in (None, "", "UNKNOWN", "WARN", "SOMETHING_ELSE", "INCONCLUSIVE"):
            self.assertNotEqual(coerce_bisect_verdict(raw), Verdict.PASS.value)
            self.assertEqual(coerce_bisect_verdict(raw), Verdict.INCONCLUSIVE.value)

        with tempfile.TemporaryDirectory(prefix="nyxia-bisect-inc-") as tmp:
            root = Path(tmp)
            repo, shas = _make_linear_repo(root, count=5)
            verdicts = {
                shas[0]: Verdict.PASS,
                shas[1]: Verdict.PASS,
                shas[2]: "UNKNOWN",
                shas[3]: Verdict.FAIL,
                shas[4]: Verdict.FAIL,
            }
            cfg = BisectConfig(repo=repo, good=shas[0], bad=shas[-1], dep_name="sampledep")
            report = run_bisect(cfg, MockExecutor(verdicts))
            self.assertEqual(report["status"], "NARROWED_RANGE")
            self.assertEqual(report["result"]["last_confirmed_good"]["sha"], shas[1])
            self.assertEqual(report["result"]["first_confirmed_bad"]["sha"], shas[3])
            self.assertEqual(report["result"]["skipped_in_range"][0]["verdict"], Verdict.INCONCLUSIVE.value)

    def test_retries_inconclusive_without_retrying_fail_or_build_error(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-bisect-retry-") as tmp:
            root = Path(tmp)
            repo, shas = _make_linear_repo(root, count=5)
            verdicts = {
                shas[0]: Verdict.PASS,
                shas[1]: Verdict.PASS,
                shas[2]: [Verdict.INCONCLUSIVE, Verdict.PASS],
                shas[3]: [Verdict.FAIL],
                shas[4]: Verdict.FAIL,
            }
            executor = MockExecutor(verdicts)
            cfg = BisectConfig(
                repo=repo,
                good=shas[0],
                bad=shas[-1],
                dep_name="sampledep",
                retries_inconclusive=2,
            )
            report = run_bisect(cfg, executor)
            self.assertEqual(report["status"], "EXACT_CULPRIT")
            self.assertEqual(report["result"]["culprit"]["sha"], shas[3])
            self.assertEqual(executor.calls.count(shas[2]), 2)
            self.assertEqual(executor.calls.count(shas[3]), 1)

            # BUILD_ERROR must never be retried even when retries_inconclusive > 0.
            exec_be = MockExecutor(
                {
                    shas[0]: Verdict.PASS,
                    shas[1]: Verdict.PASS,
                    shas[2]: Verdict.BUILD_ERROR,
                    shas[3]: Verdict.FAIL,
                    shas[4]: Verdict.FAIL,
                }
            )
            run_bisect(cfg, exec_be)
            self.assertEqual(exec_be.calls.count(shas[2]), 1)

    def test_endpoint_validation_rejects_bad_endpoints(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-bisect-ep-") as tmp:
            root = Path(tmp)
            repo, shas = _make_linear_repo(root, count=5)
            cfg = BisectConfig(repo=repo, good=shas[0], bad=shas[-1], dep_name="sampledep")

            exec_good_fail = MockExecutor({shas[0]: Verdict.FAIL, shas[-1]: Verdict.FAIL})
            r1 = run_bisect(cfg, exec_good_fail)
            self.assertEqual(r1["status"], "ENDPOINT_INVALID")
            self.assertEqual(exec_good_fail.calls, [shas[0]])

            exec_bad_pass = MockExecutor({shas[0]: Verdict.PASS, shas[-1]: Verdict.PASS})
            r2 = run_bisect(cfg, exec_bad_pass)
            self.assertEqual(r2["status"], "ENDPOINT_INVALID")
            self.assertEqual(exec_bad_pass.calls, [shas[0], shas[-1]])

    def test_dry_run_plans_without_building_or_running(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-bisect-dry-") as tmp:
            root = Path(tmp)
            pin = "3333333333333333333333333333333333333333"
            repo, shas = _make_linear_repo(root, count=4, dep_pins={2: pin})
            immutable = root / "immutable"
            cached_exe = immutable / f"{shas[2]}-{pin}" / "nyxia-app.exe"
            cached_exe.parent.mkdir(parents=True, exist_ok=True)
            cached_exe.write_bytes(b"fake")

            builder = WorktreeBuilder(
                repo,
                root / "work",
                immutable_dir=immutable,
                dep_name="sampledep",
                build_fn=lambda *_a: (_ for _ in ()).throw(AssertionError("build must not run")),
            )
            cfg = BisectConfig(
                repo=repo,
                good=shas[0],
                bad=shas[-1],
                dep_name="sampledep",
                dry_run=True,
                immutable_dir=immutable,
            )
            report = run_bisect(cfg, DryRunExecutor(builder=builder))
            self.assertEqual(report["status"], "DRY_RUN")
            self.assertEqual(len(report["trials"]), 4)
            self.assertEqual(report["trials"][2]["dep_sha"], pin)
            self.assertEqual(report["stats"]["immutable_hits"], 1)
            self.assertTrue(report["trials"][2]["changed_files"])

            # Pairing dry_run=True with a live MockExecutor must perform zero run_trial calls.
            mock_exec = MockExecutor({sha: Verdict.FAIL for sha in shas})
            report_mock = run_bisect(cfg, mock_exec)
            self.assertEqual(report_mock["status"], "DRY_RUN")
            self.assertEqual(mock_exec.calls, [])
            self.assertEqual(report_mock["stats"]["immutable_hits"], 1)

            # Pairing dry_run=True with CommandExecutor + builder must never build or spawn.
            cmd_exec = CommandExecutor(
                [sys.executable, "-I", "-c", "raise SystemExit(1)"],
                builder=builder,
                trial_root=root / "trials",
            )
            report_cmd = run_bisect(cfg, cmd_exec)
            self.assertEqual(report_cmd["status"], "DRY_RUN")
            self.assertEqual(report_cmd["stats"]["immutable_hits"], 1)
            self.assertTrue(all(t["verdict"] == UNTESTED for t in report_cmd["trials"]))

    def test_resumable_state_and_fingerprint_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-bisect-resume-") as tmp:
            root = Path(tmp)
            repo, shas = _make_linear_repo(root, count=9)
            out_dir = root / "out"
            state_path = out_dir / "bisect-state.json"
            verdicts = {sha: (Verdict.PASS if i < 6 else Verdict.FAIL) for i, sha in enumerate(shas)}

            cfg_step = BisectConfig(
                repo=repo,
                good=shas[0],
                bad=shas[-1],
                dep_name="sampledep",
                output_dir=out_dir,
                max_trials=3,
                predicate_id="pred-v1",
            )
            exec1 = MockExecutor(verdicts)
            r_partial = run_bisect(cfg_step, exec1, state_path=state_path)
            self.assertEqual(r_partial["status"], "INCOMPLETE")
            self.assertTrue(state_path.is_file())
            self.assertEqual(len(exec1.calls), 3)

            cfg_resume = BisectConfig(
                repo=repo,
                good=shas[0],
                bad=shas[-1],
                dep_name="sampledep",
                output_dir=out_dir,
                predicate_id="pred-v1",
            )
            exec2 = MockExecutor(verdicts)
            r_done = run_bisect(cfg_resume, exec2, state_path=state_path, resume=True)
            self.assertEqual(r_done["status"], "EXACT_CULPRIT")
            self.assertEqual(r_done["result"]["culprit"]["sha"], shas[6])
            # Previously tested commits must not be re-executed.
            self.assertFalse(set(exec1.calls) & set(exec2.calls))

            cfg_mismatch = BisectConfig(
                repo=repo,
                good=shas[0],
                bad=shas[-1],
                dep_name="sampledep",
                output_dir=out_dir,
                predicate_id="pred-DIFFERENT",
            )
            with self.assertRaises(StateConfigMismatchError):
                run_bisect(cfg_mismatch, MockExecutor(verdicts), state_path=state_path, resume=True)

            # Resuming with a different good/bad commit range must fail closed.
            cfg_diff_range = BisectConfig(
                repo=repo,
                good=shas[2],
                bad=shas[7],
                dep_name="sampledep",
                output_dir=out_dir,
                predicate_id="pred-v1",
            )
            with self.assertRaises(StateConfigMismatchError):
                run_bisect(cfg_diff_range, MockExecutor(verdicts), state_path=state_path, resume=True)


class TestCacheIsolationAndExecutors(unittest.TestCase):
    def test_cache_sandbox_copy_golden_rejects_overlap_and_detects_tamper(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-bisect-cache-") as tmp:
            root = Path(tmp)
            golden = root / "golden"
            golden.mkdir()
            names = [
                "vk_pipeline_cache.bin",
                "vk_pipeline_cache.bin.spvcache",
                "vk_pipeline_cache.bin.spvcache.wal",
                "vk_pipeline_cache.bin.pipeline_usage.bin",
            ]
            for idx, name in enumerate(names):
                (golden / name).write_bytes(f"golden-{idx}".encode("utf-8"))
            before = {name: sha256_file(golden / name) for name in names}

            with self.assertRaises(ValueError):
                CacheSandbox(cache_mode="in-place", golden_cache_dir=golden)

            sandbox = CacheSandbox(cache_mode="copy-golden", golden_cache_dir=golden)
            with self.assertRaises(CacheTamperError):
                with sandbox.prepare_trial(golden / "nested"):
                    pass

            trial_dir = root / "trial1"
            with sandbox.prepare_trial(trial_dir) as cache_dir:
                for name in names:
                    copied = cache_dir / name
                    self.assertTrue(copied.is_file())
                    copied.write_bytes(b"mutated-scratch")
            self.assertFalse((trial_dir / "cache").exists())
            self.assertEqual({name: sha256_file(golden / name) for name in names}, before)

            # Simulate unexpected external tamper to golden cache.
            with self.assertRaises(CacheTamperError):
                with sandbox.prepare_trial(root / "trial2"):
                    (golden / names[0]).write_bytes(b"tampered!")

    def test_command_executor_exit_codes_and_timeout(self) -> None:
        self.assertEqual(map_command_exit_code(0), Verdict.PASS.value)
        self.assertEqual(map_command_exit_code(1), Verdict.FAIL.value)
        self.assertEqual(map_command_exit_code(2), Verdict.BUILD_ERROR.value)
        self.assertEqual(map_command_exit_code(3), Verdict.INCONCLUSIVE.value)
        self.assertEqual(map_command_exit_code(125), Verdict.INCONCLUSIVE.value)
        self.assertEqual(map_command_exit_code(99), Verdict.INCONCLUSIVE.value)

        with tempfile.TemporaryDirectory(prefix="nyxia-bisect-cmd-") as tmp:
            root = Path(tmp)
            repo, shas = _make_linear_repo(root, count=2)
            commits = enumerate_commits(repo, shas[0], shas[1], dep_name="sampledep")
            for rc, expected in (
                (0, Verdict.PASS.value),
                (1, Verdict.FAIL.value),
                (2, Verdict.BUILD_ERROR.value),
                (3, Verdict.INCONCLUSIVE.value),
            ):
                ex = CommandExecutor(
                    [sys.executable, "-I", "-c", f"import sys; sys.exit({rc})"],
                    trial_root=root / "trials",
                )
                self.assertEqual(ex.run_trial(commits[0]).verdict, expected)

            timeout_ex = CommandExecutor(
                [sys.executable, "-I", "-c", "import time; time.sleep(5)"],
                timeout_secs=0.2,
                trial_root=root / "trials",
            )
            self.assertEqual(timeout_ex.run_trial(commits[0]).verdict, Verdict.INCONCLUSIVE.value)

    def test_command_executor_verdict_json_mismatch_and_literal_braces(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-bisect-vjson-") as tmp:
            root = Path(tmp)
            repo, shas = _make_linear_repo(root, count=2)
            commit = enumerate_commits(repo, shas[0], shas[1], dep_name="sampledep")[0]

            # Literal braces in command must not trigger format_map KeyError.
            braces_ex = CommandExecutor(
                [sys.executable, "-I", "-c", "d = {'a': 1}; raise SystemExit(0 if d['a'] == 1 else 1)"],
                trial_root=root / "trials",
            )
            self.assertEqual(braces_ex.run_trial(commit).verdict, Verdict.PASS.value)

            # JSON PASS + exit 1 -> INCONCLUSIVE (disagreement never yields PASS).
            script_mismatch_pass = (
                "import json, pathlib, sys; "
                "pathlib.Path(sys.argv[1]).write_text(json.dumps({'verdict': 'PASS'}), encoding='utf-8'); "
                "raise SystemExit(1)"
            )
            ex_mm1 = CommandExecutor(
                [sys.executable, "-I", "-c", script_mismatch_pass, "{verdict_json}"],
                trial_root=root / "trials",
                verdict_json_name="verdict.json",
            )
            self.assertEqual(ex_mm1.run_trial(commit).verdict, Verdict.INCONCLUSIVE.value)

            # JSON FAIL + exit 0 -> INCONCLUSIVE.
            script_mismatch_fail = (
                "import json, pathlib, sys; "
                "pathlib.Path(sys.argv[1]).write_text(json.dumps({'verdict': 'FAIL'}), encoding='utf-8'); "
                "raise SystemExit(0)"
            )
            ex_mm2 = CommandExecutor(
                [sys.executable, "-I", "-c", script_mismatch_fail, "{verdict_json}"],
                trial_root=root / "trials",
                verdict_json_name="verdict.json",
            )
            self.assertEqual(ex_mm2.run_trial(commit).verdict, Verdict.INCONCLUSIVE.value)

            # Missing verdict JSON + exit 0 -> INCONCLUSIVE.
            ex_missing = CommandExecutor(
                [sys.executable, "-I", "-c", "raise SystemExit(0)"],
                trial_root=root / "trials",
                verdict_json_name="verdict.json",
            )
            self.assertEqual(ex_missing.run_trial(commit).verdict, Verdict.INCONCLUSIVE.value)

            # Matching JSON PASS + exit 0 -> PASS.
            script_agree = (
                "import json, pathlib, sys; "
                "pathlib.Path(sys.argv[1]).write_text(json.dumps({'verdict': 'PASS', 'reason': 'ok'}), encoding='utf-8'); "
                "raise SystemExit(0)"
            )
            ex_ok = CommandExecutor(
                [sys.executable, "-I", "-c", script_agree, "{verdict_json}"],
                trial_root=root / "trials",
                verdict_json_name="verdict.json",
            )
            res_ok = ex_ok.run_trial(commit)
            self.assertEqual(res_ok.verdict, Verdict.PASS.value)
            self.assertEqual(res_ok.reason, "ok")

    def test_archive_executor_missing_and_corrupt_never_pass(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-bisect-arch-") as tmp:
            root = Path(tmp)
            repo, shas = _make_linear_repo(root, count=3)
            commits = enumerate_commits(repo, shas[0], shas[2], dep_name="sampledep")
            good_bundle = make_synthetic_bundle(root / "cap_good")
            corrupt_dir = root / "cap_corrupt"
            corrupt_dir.mkdir()
            (corrupt_dir / "summary.json").write_text("{corrupt", encoding="utf-8")

            ex = ArchiveExecutor(
                {shas[0]: good_bundle, shas[1]: corrupt_dir},
                predicate=lambda _bundle, _commit: Verdict.PASS.value,
                require_summary=True,
            )
            self.assertEqual(ex.run_trial(commits[0]).verdict, Verdict.PASS.value)
            self.assertEqual(ex.run_trial(commits[1]).verdict, Verdict.INCONCLUSIVE.value)
            self.assertEqual(ex.run_trial(commits[2]).verdict, Verdict.INCONCLUSIVE.value)


class TestWorktreeAndReporting(unittest.TestCase):
    def test_worktree_builder_isolation_patch_injection_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-bisect-wt-") as tmp:
            root = Path(tmp)
            host_repo, host_shas = _make_linear_repo(root, count=2)
            dep_repo = _init_temp_repo(root, name="dep-repo")
            dep_sha = _commit_file(dep_repo, "crates/sampledep/src/lib.rs", "pub fn f() {}\n", "dep init")
            immutable = root / "immutable"
            observed: dict[str, object] = {}

            def fake_build(host_wt: Path, dep_wt: Path | None, env: dict[str, str], cmd: list[str]) -> BuildResult:
                cfg_file = host_wt / ".cargo" / "config.toml"
                observed["patch_exists"] = cfg_file.is_file()
                observed["patch_text"] = cfg_file.read_text(encoding="utf-8") if cfg_file.is_file() else ""
                observed["dep_wt_exists"] = dep_wt is not None and dep_wt.is_dir()
                observed["has_target_dir"] = "CARGO_TARGET_DIR" in env
                observed["locked_in_cmd"] = "--locked" in cmd
                fake_out = Path(env["CARGO_TARGET_DIR"]) / "release" / "nyxia-app.exe"
                fake_out.parent.mkdir(parents=True, exist_ok=True)
                fake_out.write_bytes(b"built-binary")
                return BuildResult(success=True, binary_path=fake_out, build_source="worktree_build")

            builder = WorktreeBuilder(
                host_repo,
                root / "work",
                target_dir=root / "cargo-target",
                immutable_dir=immutable,
                dep_name="sampledep",
                populate_immutable=True,
                build_fn=fake_build,
            )
            res = builder.build(
                host_shas[-1],
                dep_sha,
                bisect_dep=True,
                host_rev=host_shas[-1],
                dep_repo=dep_repo,
                dep_url="https://example.invalid/sampledep",
                dep_crates=["sampledep"],
            )
            self.assertTrue(res.success)
            self.assertEqual(res.binary_path.name, "nyxia-app.exe")
            self.assertTrue(observed["patch_exists"])
            self.assertIn('[patch."https://example.invalid/sampledep"]', str(observed["patch_text"]))
            self.assertTrue(observed["dep_wt_exists"])
            self.assertTrue(observed["has_target_dir"])
            self.assertFalse(observed["locked_in_cmd"])

            # Main repos must remain untouched and have zero leftover ephemeral worktrees.
            self.assertEqual(_git(host_repo, "status", "--porcelain"), "")
            self.assertEqual(_git(dep_repo, "status", "--porcelain"), "")
            self.assertFalse((host_repo / ".cargo" / "config.toml").exists())
            host_wts = _git(host_repo, "worktree", "list").splitlines()
            dep_wts = _git(dep_repo, "worktree", "list").splitlines()
            self.assertEqual(len(host_wts), 1)
            self.assertEqual(len(dep_wts), 1)

            # Second lookup hits immutable cache without rebuilding.
            cached_res = builder.build(host_shas[-1], dep_sha, bisect_dep=True, host_rev=host_shas[-1])
            self.assertTrue(cached_res.success)
            self.assertEqual(cached_res.build_source, "immutable_cache")

    def test_immutable_cache_uses_full_sha_no_prefix_collision(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-bisect-fullsha-") as tmp:
            root = Path(tmp)
            immutable = root / "immutable"
            host_a = "abcdef1" + "0" * 33
            host_b = "abcdef1" + "9" * 33
            dep_a = "1234567" + "0" * 33
            dep_b = "1234567" + "8" * 33
            builder = WorktreeBuilder(root, root / "work", immutable_dir=immutable)
            path_a = builder.immutable_binary_path(host_a, dep_a)
            assert path_a is not None
            path_a.parent.mkdir(parents=True, exist_ok=True)
            path_a.write_bytes(b"bin-a")
            self.assertEqual(builder.check_immutable_cache(host_a, dep_a), path_a)
            self.assertIsNone(builder.check_immutable_cache(host_b, dep_a))
            self.assertIsNone(builder.check_immutable_cache(host_a, dep_b))

    def test_command_executor_dep_mode_calls_worktree_builder_patch_path(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-bisect-cmddep-") as tmp:
            root = Path(tmp)
            host_repo, host_shas = _make_linear_repo(root, count=2)
            dep_repo = _init_temp_repo(root, name="dep-repo")
            dep_shas = [
                _commit_file(dep_repo, "crates/sampledep/src/lib.rs", f"pub const V: u32 = {i};\n", f"dep {i}")
                for i in range(4)
            ]
            seen_patches: list[str] = []

            def fake_build(host_wt: Path, dep_wt: Path | None, env: dict[str, str], cmd: list[str]) -> BuildResult:
                self.assertIsNotNone(dep_wt)
                assert dep_wt is not None
                cfg_file = host_wt / ".cargo" / "config.toml"
                self.assertTrue(cfg_file.is_file())
                seen_patches.append(cfg_file.read_text(encoding="utf-8"))
                lib_rs = dep_wt / "crates" / "sampledep" / "src" / "lib.rs"
                exe = Path(env["CARGO_TARGET_DIR"]) / "release" / "nyxia-app.exe"
                exe.parent.mkdir(parents=True, exist_ok=True)
                exe.write_text(lib_rs.read_text(encoding="utf-8"), encoding="utf-8")
                return BuildResult(success=True, binary_path=exe, build_source="worktree_build")

            builder = WorktreeBuilder(
                host_repo,
                root / "work",
                target_dir=root / "cargo-target",
                immutable_dir=root / "immutable",
                dep_name="sampledep",
                populate_immutable=True,
                build_fn=fake_build,
            )
            pred = (
                "import pathlib, sys; "
                "text = pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'); "
                "raise SystemExit(0 if ('V: u32 = 0' in text or 'V: u32 = 1' in text) else 1)"
            )
            executor = CommandExecutor(
                [sys.executable, "-I", "-c", pred, "{exe}", "{dep_sha}", "{host_rev}"],
                builder=builder,
                trial_root=root / "trials",
                bisect_dep=True,
                host_rev=host_shas[-1],
                dep_repo=dep_repo,
                dep_url="https://example.invalid/sampledep",
                dep_crates=["sampledep"],
            )
            cfg = BisectConfig(
                repo=host_repo,
                good=dep_shas[0],
                bad=dep_shas[-1],
                mode="dep",
                dep_repo=dep_repo,
                dep_name="sampledep",
                dep_url="https://example.invalid/sampledep",
                dep_crates=["sampledep"],
                host_rev=host_shas[-1],
                output_dir=root / "out",
            )
            report = run_bisect(cfg, executor)
            self.assertEqual(report["status"], "EXACT_CULPRIT")
            self.assertEqual(report["result"]["culprit"]["sha"], dep_shas[2])
            self.assertTrue(seen_patches)
            self.assertTrue(
                all('[patch."https://example.invalid/sampledep"]' in text for text in seen_patches)
            )
            self.assertEqual(_git(host_repo, "status", "--porcelain"), "")
            self.assertEqual(_git(dep_repo, "status", "--porcelain"), "")

    def test_bisect_cli_main_repo_dry_run_and_dep_mode(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-bisect-cli-") as tmp:
            root = Path(tmp)
            host_repo, host_shas = _make_linear_repo(root, count=4)
            out_dry = root / "out-dry"
            rc_dry = bisect_main(
                [
                    "--repo", str(host_repo),
                    "--good", host_shas[0],
                    "--bad", host_shas[-1],
                    "--dry-run",
                    "--output-dir", str(out_dry),
                ]
            )
            self.assertEqual(rc_dry, 0)
            dry_report = json.loads((out_dry / "bisect-report.json").read_text(encoding="utf-8"))
            self.assertEqual(dry_report["status"], "DRY_RUN")
            self.assertTrue((out_dry / "bisect-report.md").is_file())
            self.assertTrue((out_dry / "bisect-state.json").is_file())

            # Missing --dep-repo in dep mode and missing command in live mode fail closed with rc=2.
            rc_nodep = bisect_main(
                [
                    "--repo", str(host_repo),
                    "--good", host_shas[0],
                    "--bad", host_shas[-1],
                    "--bisect-dep",
                    "--dry-run",
                ]
            )
            self.assertEqual(rc_nodep, 2)
            rc_nocmd = bisect_main(
                [
                    "--repo", str(host_repo),
                    "--good", host_shas[0],
                    "--bad", host_shas[-1],
                ]
            )
            self.assertEqual(rc_nocmd, 2)

            # Live dep-mode CLI run via injected build_fn.
            dep_repo = _init_temp_repo(root, name="dep-cli")
            dep_shas = [
                _commit_file(dep_repo, "crates/sampledep/src/lib.rs", f"pub const N: u32 = {i};\n", f"dep {i}")
                for i in range(4)
            ]

            def fake_build(host_wt: Path, dep_wt: Path | None, env: dict[str, str], _cmd: list[str]) -> BuildResult:
                assert dep_wt is not None
                self.assertTrue((host_wt / ".cargo" / "config.toml").is_file())
                exe = Path(env["CARGO_TARGET_DIR"]) / "release" / "nyxia-app.exe"
                exe.parent.mkdir(parents=True, exist_ok=True)
                exe.write_text((dep_wt / "crates" / "sampledep" / "src" / "lib.rs").read_text(encoding="utf-8"), encoding="utf-8")
                return BuildResult(success=True, binary_path=exe, build_source="worktree_build")

            out_dep = root / "out-dep"
            pred = (
                "import pathlib, sys; "
                "text = pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'); "
                "raise SystemExit(0 if ('N: u32 = 0' in text or 'N: u32 = 1' in text) else 1)"
            )
            rc_dep = bisect_main(
                [
                    "--repo", str(host_repo),
                    "--good", dep_shas[0],
                    "--bad", dep_shas[-1],
                    "--bisect-dep",
                    "--dep-repo", str(dep_repo),
                    "--dep-name", "sampledep",
                    "--dep-url", "https://example.invalid/sampledep",
                    "--dep-crate", "sampledep",
                    "--host-rev", host_shas[-1],
                    "--output-dir", str(out_dep),
                    "--",
                    sys.executable, "-I", "-c", pred, "{exe}",
                ],
                build_fn=fake_build,
            )
            self.assertEqual(rc_dep, 0)
            dep_report = json.loads((out_dep / "bisect-report.json").read_text(encoding="utf-8"))
            self.assertEqual(dep_report["status"], "EXACT_CULPRIT")
            self.assertEqual(dep_report["result"]["culprit"]["sha"], dep_shas[2])

    def test_report_json_and_sanitized_markdown_strip_host_paths(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-bisect-md-") as tmp:
            root = Path(tmp)
            repo, shas = _make_linear_repo(root, count=5)
            out_san = root / "out-san"
            out_loc = root / "out-loc"
            leaked_win = "C:" + _BS + "Users" + _BS + "alice" + _BS + "build.log"
            leaked_posix = _SL + "home" + _SL + "alice" + _SL + "cap"
            verdicts = {
                shas[0]: Verdict.PASS,
                shas[1]: Verdict.PASS,
                shas[2]: TrialOutcome(Verdict.BUILD_ERROR.value, reason=f"failed at {leaked_win}"),
                shas[3]: TrialOutcome(Verdict.FAIL.value, reason=f"regressed in {leaked_posix}"),
                shas[4]: Verdict.FAIL,
            }
            cfg = BisectConfig(
                repo=repo,
                good=shas[0],
                bad=shas[-1],
                dep_name="sampledep",
                privacy_mode="sanitized",
                output_dir=out_san,
            )
            report = run_bisect(cfg, MockExecutor(verdicts))
            report_json = json.dumps(report)
            state_text = (out_san / "bisect-state.json").read_text(encoding="utf-8")
            md = render_bisect_markdown(report, privacy_mode="sanitized")
            self.assertEqual(report["status"], "NARROWED_RANGE")
            self.assertNotIn("alice", report_json)
            self.assertNotIn("alice", state_text)
            self.assertNotIn("alice", md)
            self.assertIn("<redacted-path>", state_text)
            self.assertIn("<redacted-path>", md)
            self.assertIn("NARROWED_RANGE", md)
            self.assertIn("Skipped Commits in Suspect Range", md)
            self.assertIn(shas[2][:7], md)

            # Local privacy mode keeps original paths untouched in state file.
            cfg_local = BisectConfig(
                repo=repo,
                good=shas[0],
                bad=shas[-1],
                dep_name="sampledep",
                privacy_mode="local",
                output_dir=out_loc,
            )
            run_bisect(cfg_local, MockExecutor(verdicts))
            local_state_text = (out_loc / "bisect-state.json").read_text(encoding="utf-8")
            self.assertIn("alice", local_state_text)

    def test_direct_isolated_script_entrypoint_and_dep_builder_guard(self) -> None:
        bisect_script = Path(__file__).resolve().parent.parent / "bisect.py"
        help_proc = subprocess.run(
            [sys.executable, "-B", "-I", str(bisect_script), "--help"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(help_proc.returncode, 0, msg=help_proc.stderr)
        self.assertIn("--bisect-dep", help_proc.stdout)

        with tempfile.TemporaryDirectory(prefix="nyxia-bisect-subproc-") as tmp:
            root = Path(tmp)
            repo, shas = _make_linear_repo(root, count=3)
            out_dir = root / "out-dry"
            dry_proc = subprocess.run(
                [
                    sys.executable, "-B", "-I", str(bisect_script),
                    "--repo", str(repo),
                    "--good", shas[0],
                    "--bad", shas[-1],
                    "--dry-run",
                    "--output-dir", str(out_dir),
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(dry_proc.returncode, 0, msg=dry_proc.stderr)
            report = json.loads((out_dir / "bisect-report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "DRY_RUN")
            self.assertEqual(len(report["trials"]), 3)
            # Default work_dir never pollutes the repo checkout.
            self.assertFalse((repo / ".bisect-work").exists())

            # Dep-mode execution without a builder fails closed (rc=2).
            dep_repo = _init_temp_repo(root, name="dep-nobuilder")
            dep_shas = [
                _commit_file(dep_repo, "lib.rs", f"const X: u32 = {i};\n", f"d{i}")
                for i in range(2)
            ]
            rc_err = bisect_main(
                [
                    "--repo", str(repo),
                    "--good", dep_shas[0],
                    "--bad", dep_shas[-1],
                    "--bisect-dep",
                    "--dep-repo", str(dep_repo),
                    "--",
                    sys.executable, "-I", "-c", "raise SystemExit(0)",
                ]
            )
            self.assertEqual(rc_err, 2)


if __name__ == "__main__":
    unittest.main()
