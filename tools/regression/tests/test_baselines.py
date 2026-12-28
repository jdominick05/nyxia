"""Tests for immutable baseline manifest management and integrity guards."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from regression.baselines import (
    MANIFEST_ENV_VAR,
    METADATA_KEY,
    BaselineError,
    assert_outside_git,
    find_baselines_for_subsystem,
    get_baseline,
    get_baseline_metadata,
    get_baseline_subsystems,
    is_inside_git_worktree,
    list_baselines,
    load_manifest,
    mark_baseline_superseded,
    register_baseline,
    resolve_manifest_path,
    save_manifest,
    subsystem_pointers,
    verify_baseline_integrity,
)
from regression.contracts import (
    BaselineManifest,
    Verdict,
    combine_verdicts,
    sha256_file,
)
from regression.fixtures import make_synthetic_bundle

_REPO_ROOT = Path(__file__).resolve().parents[3]


class TestOutsideGitGuards(unittest.TestCase):
    def test_resolve_manifest_path_precedence_and_errors(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(MANIFEST_ENV_VAR, None)
            with self.assertRaises(BaselineError):
                resolve_manifest_path()
            with self.assertRaises(BaselineError):
                resolve_manifest_path("   ")

            with tempfile.TemporaryDirectory(prefix="nyxia-reg-base-res-") as tmp:
                env_path = Path(tmp) / "env_manifest.json"
                arg_path = Path(tmp) / "arg_manifest.json"
                os.environ[MANIFEST_ENV_VAR] = str(env_path)
                self.assertEqual(resolve_manifest_path(), env_path)
                self.assertEqual(resolve_manifest_path(arg_path), arg_path)

    def test_detects_real_repo_and_tempdir(self) -> None:
        self.assertTrue(is_inside_git_worktree(_REPO_ROOT))
        self.assertTrue(is_inside_git_worktree(_REPO_ROOT / "nonexistent" / "manifest.json"))
        with self.assertRaises(BaselineError):
            assert_outside_git(_REPO_ROOT / "manifest.json", label="manifest")

        # Explicit synthetic opt-in bypasses guard for repo-local tests.
        assert_outside_git(
            _REPO_ROOT / "manifest.json",
            allow_synthetic_in_repo=True,
            label="manifest",
        )

        with tempfile.TemporaryDirectory(prefix="nyxia-reg-base-out-") as tmp:
            outside = Path(tmp) / "deep" / "nested" / "manifest.json"
            self.assertFalse(is_inside_git_worktree(outside))
            assert_outside_git(outside, label="manifest")

    def test_detects_git_file_and_fails_closed_when_git_uncertain(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-base-wt-") as tmp:
            fake_wt = Path(tmp) / "worktree"
            fake_wt.mkdir()
            (fake_wt / ".git").write_text("gitdir: nowhere\n", encoding="utf-8")
            self.assertTrue(is_inside_git_worktree(fake_wt / "sub" / "manifest.json"))

        with tempfile.TemporaryDirectory(prefix="nyxia-reg-base-err-") as tmp:
            target = Path(tmp) / "manifest.json"
            fake_proc = subprocess.CompletedProcess(
                args=["git"],
                returncode=128,
                stdout="",
                stderr="fatal: dubious ownership in repository",
            )
            with mock.patch("regression.baselines.subprocess.run", return_value=fake_proc):
                self.assertTrue(is_inside_git_worktree(target))

            with mock.patch(
                "regression.baselines.subprocess.run",
                side_effect=subprocess.TimeoutExpired(cmd="git", timeout=10),
            ):
                self.assertTrue(is_inside_git_worktree(target))

            with mock.patch(
                "regression.baselines.subprocess.run",
                side_effect=FileNotFoundError("git"),
            ):
                self.assertFalse(is_inside_git_worktree(target))

    def test_register_refuses_manifest_or_capture_inside_git(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-base-guard-") as tmp:
            tmp_path = Path(tmp)
            cap = make_synthetic_bundle(tmp_path / "cap")
            manifest = tmp_path / "manifest.json"

            with self.assertRaises(BaselineError):
                register_baseline(_REPO_ROOT / "manifest.json", "b1", cap)
            with self.assertRaises(BaselineError):
                register_baseline(manifest, "b1", _REPO_ROOT / "tools")
            with self.assertRaises(BaselineError):
                save_manifest(_REPO_ROOT / "manifest.json", BaselineManifest())
            with self.assertRaises(BaselineError):
                load_manifest(_REPO_ROOT / "manifest.json", allow_missing=True)


class TestBaselineLifecycleAndGuards(unittest.TestCase):
    def test_register_roundtrip_digests_and_atomic_persistence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-base-life-") as tmp:
            root = Path(tmp)
            cap = make_synthetic_bundle(
                root / "cap1",
                bench_report={"schema_version": 1, "pages": [], "validation_active": True},
            )
            manifest_path = root / "manifests" / "baselines.json"

            entry = register_baseline(
                manifest_path,
                "lkg-2026-01",
                cap,
                description="Clean synthetic baseline",
                git_rev="abc1234",
                gantry_rev="def5678",
                binary_sha256="a" * 64,
                gpu_name="Synthetic GPU",
                driver_version="1.2.3",
                env_flags={"NYXIA_FRAME_INSPECT": "1"},
                shader_word_budget=2048,
                cache_config={"mode": "cold"},
                milestone={"name": "frame_100", "frame_index": 100},
                subsystems=["presented_3d", "depth", "presented_3d"],
                known_limitations=["synthetic only"],
                tags=["lkg", "synthetic", "lkg"],
                role="last_known_good",
            )

            self.assertEqual(entry.id, "lkg-2026-01")
            self.assertTrue(entry.locked)
            self.assertEqual(entry.git_rev, "abc1234")
            self.assertEqual(entry.tags, ["lkg", "synthetic"])
            self.assertEqual(get_baseline_subsystems(entry), ["presented_3d", "depth"])

            expected_files = [
                "summary.json",
                "frame_inspect/frame_inspect.json",
                "stderr.log",
                "bench_report.json",
                "frame_inspect/tex10_presented.png",
                "frame_inspect/tex20_depth.png",
                "frame_inspect/tex30_gbuffer.png",
                "frame_inspect/tex40_hdr_scene.png",
                "frame_inspect/tex50_compositor.png",
            ]
            self.assertEqual(sorted(entry.digests.keys()), sorted(expected_files))
            for rel in expected_files:
                self.assertEqual(entry.digests[rel], sha256_file(cap / rel))

            loaded = load_manifest(manifest_path)
            self.assertEqual(loaded.to_dict(), BaselineManifest.from_dict(loaded.to_dict()).to_dict())
            got = get_baseline(loaded, "lkg-2026-01")
            self.assertIsNotNone(got)
            assert got is not None
            meta = get_baseline_metadata(got)
            self.assertEqual(meta["gantry_rev"], "def5678")
            self.assertEqual(meta["binary"]["sha256"], "a" * 64)
            self.assertTrue(meta["binary"]["retained"])
            self.assertEqual(meta["environment"]["gpu_name"], "Synthetic GPU")
            self.assertEqual(meta["environment"]["driver_version"], "1.2.3")
            self.assertEqual(meta["environment"]["shader_word_budget"], 2048)
            self.assertEqual(meta["cache_config"], {"mode": "cold"})
            self.assertEqual(meta["milestone"], {"name": "frame_100", "frame_index": 100})
            self.assertEqual(meta["known_limitations"], ["synthetic only"])
            self.assertEqual(meta["role"], "last_known_good")
            self.assertEqual(meta["observed_metrics"]["frames_presented"], 120)
            self.assertEqual(meta["observed_metrics"]["draw_calls"], 1800)

            leftovers = [p for p in manifest_path.parent.iterdir() if p.suffix == ".tmp"]
            self.assertEqual(leftovers, [])

            integrity = verify_baseline_integrity(got)
            self.assertEqual(combine_verdicts(c.verdict for c in integrity), Verdict.PASS.value)
            self.assertEqual(len(integrity), 9)

    def test_immutability_requires_both_force_and_approve(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-base-imm-") as tmp:
            root = Path(tmp)
            cap1 = make_synthetic_bundle(root / "cap1", stderr_text="run-1\n")
            cap2 = make_synthetic_bundle(root / "cap2", stderr_text="run-2\n")
            manifest_path = root / "baselines.json"

            first = register_baseline(
                manifest_path,
                "stable-1",
                cap1,
                description="Initial",
                git_rev="1111111",
            )
            first_stderr_digest = first.digests["stderr.log"]

            for kwargs in (
                {},
                {"force": True},
                {"approve_baseline": True},
                {"force": True, "approve_baseline": False},
                {"force": False, "approve_baseline": True},
            ):
                with self.assertRaises(BaselineError):
                    register_baseline(
                        manifest_path,
                        "stable-1",
                        cap2,
                        description="Unauthorized overwrite",
                        git_rev="2222222",
                        **kwargs,
                    )

            # Original entry remains intact.
            unchanged = get_baseline(load_manifest(manifest_path), "stable-1")
            assert unchanged is not None
            self.assertEqual(unchanged.digests["stderr.log"], first_stderr_digest)
            self.assertEqual(unchanged.audit_notes, [])

            # Both flags together permit overwrite and record append-only audit trail.
            overwritten = register_baseline(
                manifest_path,
                "stable-1",
                cap2,
                description="Approved replacement",
                git_rev="2222222",
                force=True,
                approve_baseline=True,
                audit_note="owner approved rebaseline",
            )
            self.assertNotEqual(overwritten.digests["stderr.log"], first_stderr_digest)
            self.assertEqual(len(overwritten.audit_notes), 1)
            self.assertIn("override approved", overwritten.audit_notes[0])
            self.assertIn("prior_git_rev=1111111", overwritten.audit_notes[0])
            self.assertIn("prior_digests_sha256=", overwritten.audit_notes[0])
            self.assertIn("owner approved rebaseline", overwritten.audit_notes[0])

            # Second override appends rather than replacing prior audit notes.
            overwritten2 = register_baseline(
                manifest_path,
                "stable-1",
                cap1,
                git_rev="3333333",
                force=True,
                approve_baseline=True,
            )
            self.assertEqual(len(overwritten2.audit_notes), 2)

    def test_multi_subsystem_registration_query_and_supersession(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-base-sub-") as tmp:
            root = Path(tmp)
            cap_a = make_synthetic_bundle(root / "cap_a", stderr_text="a\n")
            cap_b = make_synthetic_bundle(root / "cap_b", stderr_text="b\n")
            cap_c = make_synthetic_bundle(root / "cap_c", stderr_text="c\n")
            manifest_path = root / "baselines.json"

            register_baseline(
                manifest_path,
                "base-render",
                cap_a,
                subsystems=["presented_3d", "depth"],
                tags=["lkg"],
            )
            register_baseline(
                manifest_path,
                "base-rt",
                cap_b,
                subsystems=["rt_bvh"],
                tags=["rt", "lkg"],
            )
            register_baseline(
                manifest_path,
                "base-prewarm-v2",
                cap_c,
                subsystems=["prewarm", "depth"],
                tags=["perf"],
            )

            manifest = load_manifest(manifest_path)
            self.assertEqual(
                [e.id for e in find_baselines_for_subsystem(manifest, "rt_bvh")],
                ["base-rt"],
            )
            self.assertEqual(
                [e.id for e in find_baselines_for_subsystem(manifest, "depth")],
                ["base-prewarm-v2", "base-render"],
            )
            self.assertEqual(
                [e.id for e in list_baselines(manifest, tag="lkg")],
                ["base-render", "base-rt"],
            )
            self.assertEqual(
                [e.id for e in list_baselines(manifest, tag="lkg", subsystem="rt_bvh")],
                ["base-rt"],
            )
            self.assertEqual(
                subsystem_pointers(manifest),
                {
                    "depth": ["base-prewarm-v2", "base-render"],
                    "presented_3d": ["base-render"],
                    "prewarm": ["base-prewarm-v2"],
                    "rt_bvh": ["base-rt"],
                },
            )

            # Supersede only base-render; base-rt stays active for rt_bvh.
            superseded = mark_baseline_superseded(
                manifest_path,
                "base-render",
                "base-prewarm-v2",
                reason="replaced depth reference",
            )
            self.assertEqual(superseded.superseded_by, "base-prewarm-v2")
            self.assertEqual(len(superseded.audit_notes), 1)

            reloaded = load_manifest(manifest_path)
            self.assertEqual(
                [e.id for e in find_baselines_for_subsystem(reloaded, "depth")],
                ["base-prewarm-v2"],
            )
            self.assertEqual(
                [
                    e.id
                    for e in find_baselines_for_subsystem(
                        reloaded, "depth", include_superseded=True
                    )
                ],
                ["base-prewarm-v2", "base-render"],
            )
            self.assertEqual(
                [e.id for e in find_baselines_for_subsystem(reloaded, "presented_3d")],
                [],
            )
            self.assertEqual(
                [e.id for e in find_baselines_for_subsystem(reloaded, "rt_bvh")],
                ["base-rt"],
            )

    def test_verify_integrity_detects_tamper_deletion_and_unknown(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-base-int-") as tmp:
            root = Path(tmp)
            cap = make_synthetic_bundle(root / "cap")
            manifest_path = root / "baselines.json"
            entry = register_baseline(manifest_path, "integrity-1", cap)

            # Tamper with summary.json and delete stderr.log.
            (cap / "summary.json").write_text(
                json.dumps({"schema_version": 1, "status": "TAMPERED"}),
                encoding="utf-8",
            )
            (cap / "stderr.log").unlink()

            results = {c.evidence["artifact"]: c for c in verify_baseline_integrity(entry)}
            self.assertEqual(results["summary.json"].verdict, Verdict.FAIL.value)
            self.assertIn("tampered", results["summary.json"].message)
            self.assertEqual(results["stderr.log"].verdict, Verdict.FAIL.value)
            self.assertIn("missing", results["stderr.log"].message)
            self.assertEqual(
                results["frame_inspect/frame_inspect.json"].verdict,
                Verdict.PASS.value,
            )

            # Empty digests yields UNKNOWN (never PASS).
            empty_entry = get_baseline(load_manifest(manifest_path), "integrity-1")
            assert empty_entry is not None
            empty_entry.digests = {}
            unknown_res = verify_baseline_integrity(empty_entry)
            self.assertEqual(
                combine_verdicts(c.verdict for c in unknown_res),
                Verdict.UNKNOWN.value,
            )

            # Deleted capture directory yields FAIL.
            missing_dir_entry = get_baseline(load_manifest(manifest_path), "integrity-1")
            assert missing_dir_entry is not None
            missing_dir_entry.capture_path = str(root / "does-not-exist")
            missing_res = verify_baseline_integrity(missing_dir_entry)
            self.assertEqual(
                combine_verdicts(c.verdict for c in missing_res),
                Verdict.FAIL.value,
            )

    def test_verify_integrity_detects_tampered_and_deleted_pngs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-base-png-") as tmp:
            root = Path(tmp)
            cap = make_synthetic_bundle(root / "cap_png")
            # Include a root-level PNG alongside frame_inspect/*.png exports.
            root_png = cap / "last_frame.png"
            root_png.write_bytes(b"\x89PNG\r\n\x1a\nroot-golden")
            manifest_path = root / "baselines.json"
            entry = register_baseline(manifest_path, "png-integrity-1", cap)

            self.assertIn("last_frame.png", entry.digests)
            self.assertIn("frame_inspect/tex10_presented.png", entry.digests)
            self.assertEqual(
                entry.digests["last_frame.png"],
                sha256_file(root_png),
            )
            self.assertEqual(
                entry.digests["frame_inspect/tex10_presented.png"],
                sha256_file(cap / "frame_inspect/tex10_presented.png"),
            )

            # Tamper with a golden frame_inspect PNG and delete the root PNG.
            (cap / "frame_inspect/tex10_presented.png").write_bytes(b"\x89PNG\r\n\x1a\ntampered")
            root_png.unlink()

            results = {c.evidence["artifact"]: c for c in verify_baseline_integrity(entry)}
            self.assertEqual(
                results["frame_inspect/tex10_presented.png"].verdict,
                Verdict.FAIL.value,
            )
            self.assertIn(
                "tampered",
                results["frame_inspect/tex10_presented.png"].message,
            )
            self.assertEqual(results["last_frame.png"].verdict, Verdict.FAIL.value)
            self.assertIn("missing", results["last_frame.png"].message)
            self.assertEqual(
                results["frame_inspect/tex20_depth.png"].verdict,
                Verdict.PASS.value,
            )

    def test_rejects_missing_corrupt_empty_and_invalid_inputs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-base-bad-") as tmp:
            root = Path(tmp)
            manifest_path = root / "baselines.json"

            # Nonexistent capture dir.
            with self.assertRaises(BaselineError):
                register_baseline(manifest_path, "bad-missing", root / "missing")

            # Corrupt JSON capture dir.
            corrupt = root / "corrupt"
            corrupt.mkdir()
            (corrupt / "summary.json").write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(BaselineError):
                register_baseline(manifest_path, "bad-corrupt", corrupt)

            # Empty capture dir.
            empty = root / "empty"
            empty.mkdir()
            with self.assertRaises(BaselineError):
                register_baseline(manifest_path, "bad-empty", empty)

            # Reserved metadata key in thresholds_override.
            valid = make_synthetic_bundle(root / "valid")
            with self.assertRaises(BaselineError):
                register_baseline(
                    manifest_path,
                    "bad-meta-key",
                    valid,
                    thresholds_override={METADATA_KEY: {}},
                )

            # Invalid baseline ID.
            with self.assertRaises(BaselineError):
                register_baseline(manifest_path, "../escape", valid)

            # Manifest was never written on failed registrations.
            self.assertFalse(manifest_path.exists())

            # Corrupt manifest JSON fails loudly.
            manifest_path.write_text("{bad json", encoding="utf-8")
            with self.assertRaises(BaselineError):
                load_manifest(manifest_path)

            # Invalid supersession targets rejected.
            manifest_path.unlink()
            register_baseline(manifest_path, "only-one", valid)
            with self.assertRaises(BaselineError):
                mark_baseline_superseded(manifest_path, "only-one", "only-one")
            with self.assertRaises(BaselineError):
                mark_baseline_superseded(manifest_path, "only-one", "nonexistent")


if __name__ == "__main__":
    unittest.main()
