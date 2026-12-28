"""Clean-room synthetic unit tests for regression correctness checks."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from typing import Any

from regression.bundle import load_bundle
from regression.contracts import CaptureBundle, CheckResult, Verdict
from regression.correctness import classify_gpu_faults, evaluate, parse_stderr_log
from regression.fixtures import (
    make_synthetic_bundle,
    make_synthetic_frame_inspect,
    make_synthetic_summary,
)


def _full_healthy_summary(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "status": "EXITED",
        "elapsed_ms": 10000,
        "gpu_milestones": {
            "command_list_submissions": 200,
            "completed_gpu_submissions": 200,
            "cmdlist_close_errors": 0,
            "cmdlist_reset_errors": 0,
            "draw_calls_rejected": 0,
            "compute_dispatches_rejected": 0,
            "unavailable_psos_created": 0,
            "unavailable_pso_draws_skipped": 0,
            "unavailable_pso_dispatches_skipped": 0,
            "inline_va_draws_skipped": 0,
            "inline_va_dispatches_skipped": 0,
            "unbounded_psb_bitcast_draws_skipped": 0,
            "unbounded_psb_bitcast_dispatches_skipped": 0,
            "rt_stage_gated_dispatches_skipped": 0,
            "pso_deferred_create_errors": 0,
            "diag_psb_uma_gpu_faults": 0,
            "diag_shadow_overshoot_writes": 0,
            "diag_shadow_copy_src_shadow_hits": 42,
            "diag_shadow_copy_src_guest_fallbacks": 0,
            "diag_shadow_copy_hybrid_splits": 0,
        },
        "shadow_ownership": {
            "promotions": 8,
            "gap_copies": 2,
            "cpu_invalidations": 0,
            "coherent_page_invalidations": 1,
            "pre_submit_flushes": 8,
            "pre_submit_copy_bytes": 4096,
        },
        "bvh_telemetry": {
            "box16_tests": 1000,
            "box32_tests": 2000,
            "tri_tests": 5000,
            "tri_hits": 1200,
            "box_hits": 800,
            "invalid_nodes": 0,
            "tri_bad_or_degenerate": 0,
            "translate_invalid_nodes": 0,
            "box_inverted_bounds_rejected": 0,
            "box_hit_child_box": 500,
            "box_hit_child_tri": 300,
            "box_hit_child_instance": 10,
            "box_hit_child_other": 0,
            "box_nan_bounds_rejected": 0,
            "box_ray_bad_rejected": 0,
            "box_miss_slab": 0,
            "fva_all_read_misses": 0,
            "fva_read_misses_non_bvh": 0,
            "fva_wp_dropped_writes": 0,
            "fva_write_misses_unmapped": 0,
        },
        "bvh_traversal_validate": {
            "tlas_roots_inspected": 4,
            "tlas_root_unmapped": 0,
            "tlas_root_zeroed": 0,
            "tlas_root_inverted_aabb": 0,
            "tlas_box16_nodes": 2,
            "tlas_box32_nodes": 6,
            "tlas_box_inverted_aabb": 0,
            "tlas_child_unmapped": 0,
            "tlas_child_zeroed": 0,
            "instance_nodes_inspected": 12,
            "instance_node_unmapped": 0,
            "instance_node_zeroed": 0,
            "instance_xform_invalid": 0,
            "instance_mask_zero": 0,
            "instance_blas_sentinel": 0,
            "instance_blas_unmapped": 0,
            "instance_blas_zeroed": 0,
            "unique_blas_reached": 4,
            "blas_root_inverted_aabb": 0,
            "blas_box_inverted_aabb": 0,
            "blas_child_unmapped": 0,
            "blas_child_zeroed": 0,
            "blas_reachable_tri_nodes": 64,
            "blas_tri_zeroed": 0,
            "blas_tri_degenerate": 0,
        },
        "bvh_validation": {
            "subranges_checked": 10,
            "subranges_unchecked": 0,
            "mutated_bytes": 128,
            "populated_granules": 4,
            "nonzero_after_bytes": 128,
            "box16_child_ptrs": 2,
            "box32_child_ptrs": 6,
            "tri_child_ptrs": 64,
            "valid_child_ptrs": 72,
            "valid_box16_child_ptrs": 2,
            "valid_box32_child_ptrs": 6,
            "valid_tri_child_ptrs": 64,
            "invalid_child_ptrs": 0,
            "invalid_unsupported_tag": 0,
            "invalid_outside_sampled_window": 0,
            "invalid_arithmetic_overflow": 0,
            "invalid_outside_allocation": 0,
        },
    }
    summary = make_synthetic_summary(**base)
    if overrides:
        for k, v in overrides.items():
            if isinstance(v, dict) and isinstance(summary.get(k), dict):
                summary[k] = {**summary[k], **v}
            else:
                summary[k] = v
    return summary


_HEALTHY_STDERR = (
    "[nyxia-d3d12] frame_inspect action=init trigger_frame=Some(100) trigger_file=false "
    "trigger_after_3d_frames=None trigger_after_rt_frames=None "
    "trigger_after_rt_traversal_frames=None max_bytes=67108864 png_targets=8 "
    "exit_after_capture=true watch_tex_ids=0 watch_desc_slots=0 watch_psos=0\n"
    "[nyxia-d3d12] frame_inspect action=start frame_index=100\n"
    "[nyxia-rt-validate] tlas_builder_overlap overlap=0 outside=0 builder_subranges=4\n"
    "[nyxia-d3d12] frame_inspect action=done start_frame=100 end_frame=100 passes=4 "
    "targets=5 pngs=5 bytes_used=4096 max_bytes=67108864 truncated=false\n"
)


def _by_id(results: list[CheckResult]) -> dict[str, CheckResult]:
    return {r.id: r for r in results}


def _make_loaded_bundle(
    tmp: str,
    name: str,
    *,
    summary: dict[str, Any] | None = None,
    frame_inspect: dict[str, Any] | None = None,
    stderr_text: str | None = _HEALTHY_STDERR,
) -> CaptureBundle:
    path = make_synthetic_bundle(
        Path(tmp) / name,
        summary=summary,
        frame_inspect=frame_inspect,
        stderr_text=stderr_text,
        pngs={},
    )
    return load_bundle(path)


class TestStderrParser(unittest.TestCase):
    def test_parse_stderr_structured_records(self) -> None:
        log = (
            "[nyxia-d3d12] frame_inspect action=init trigger_frame=Some(10) "
            "exit_after_capture=true max_bytes=1024 png_targets=4\n"
            "[nyxia-d3d12] frame_inspect action=start frame_index=10\n"
            "[nyxia-rt-validate] tlas_builder_overlap overlap=1 outside=2 builder_subranges=5\n"
            "[nyxia-kernel] worker_fault_recovery t_ms=4210 tid=99 code=0x80000003 rva=0x1000\n"
            '[vk-fault] site=submit res=ERROR_DEVICE_LOST desc="GPU page fault detected" '
            "addrs=1 vendors=0 vendor_bin=0\n"
            "[vk-fault]   addr[0]: type=READ_INVALID reported=0x0000000000000000 precision=0x1000\n"
            "[nyxia-d3d12] device_lost_shadow_diag diag_shadow_copy_src_shadow_hits=10 "
            "diag_shadow_copy_src_guest_fallbacks=2 diag_shadow_copy_hybrid_splits=1 "
            "ownership={promotions=3,gap_copies=1,cpu_invalidations=0,"
            "coherent_page_invalidations=0,pre_submit_flushes=3,pre_submit_copy_bytes=512} "
            "bvh=(none) rt_dispatches=[] shadow_copies=[]\n"
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists reaper_failed failed: "
            "queue={type=0, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, "
            "segments=2, resubmitted=true, error=DeviceLost (device lost)\n"
            "[nyxia-d3d12] frame_inspect action=done start_frame=10 end_frame=10 passes=2 "
            "targets=2 pngs=1 bytes_used=512 max_bytes=1024 truncated=false\n"
            "[nyxia-d3d12] ID3D12CommandQueue diagnostics: further submit failure warnings "
            "suppressed (cap=8 per process)\n"
        )
        parsed = parse_stderr_log(log)
        self.assertTrue(parsed["present"])
        self.assertTrue(parsed["has_vk_fault"])
        self.assertTrue(parsed["has_vk_fault_addr"])
        self.assertEqual(parsed["vk_faults"][0]["site"], "submit")
        self.assertEqual(parsed["vk_fault_addrs"][0]["type"], "READ_INVALID")
        self.assertEqual(parsed["vk_fault_addrs"][0]["reported"], "0x0000000000000000")
        self.assertTrue(parsed["reaper_failed"])
        self.assertTrue(parsed["resubmitted_failure"])
        self.assertEqual(parsed["device_lost_events"][0]["last_t_ms_before"], 4210)
        self.assertEqual(parsed["device_lost_events"][0]["queue_type"], 0)
        self.assertEqual(parsed["device_lost_shadow_diag"]["diag_shadow_copy_src_guest_fallbacks"], 2)
        self.assertEqual(parsed["device_lost_shadow_diag"]["diag_shadow_copy_hybrid_splits"], 1)
        self.assertEqual(parsed["device_lost_shadow_diag"]["ownership"]["promotions"], 3)
        self.assertEqual(parsed["frame_inspect"]["exit_after_capture"], True)
        self.assertEqual(parsed["frame_inspect"]["done_line_idx"], 8)
        self.assertEqual(parsed["worker_fault_recovery"][0]["code"], "0x80000003")
        self.assertEqual(parsed["tlas_builder_overlap"][0]["overlap"], 1)
        self.assertEqual(parsed["tlas_builder_overlap"][0]["outside"], 2)
        self.assertEqual(parsed["tlas_builder_overlap"][0]["builder_subranges"], 5)
        self.assertEqual(len(parsed["suppressed_notices"]), 1)

    def test_frame_inspect_action_finish_is_not_treated_as_done(self) -> None:
        log = "[nyxia-d3d12] frame_inspect action=finish start_frame=1 end_frame=1\n"
        parsed = parse_stderr_log(log)
        self.assertIsNone(parsed["frame_inspect"]["done_line_idx"])


class TestCorrectnessChecks(unittest.TestCase):
    def test_01_clean_healthy_bundle_all_pass(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-ok-") as tmp:
            bundle = _make_loaded_bundle(
                tmp,
                "healthy",
                summary=_full_healthy_summary(),
                frame_inspect=make_synthetic_frame_inspect(),
                stderr_text=_HEALTHY_STDERR,
            )
            results = evaluate(bundle)
            self.assertEqual(len(results), 18)
            for check in results:
                self.assertEqual(
                    check.verdict,
                    Verdict.PASS.value,
                    f"{check.id} expected PASS, got {check.verdict}: {check.message}",
                )

    def test_02_genuine_vk_fault_with_exited_summary_fails(self) -> None:
        # Mirrors historical case where summary.json says EXITED and completed==submitted,
        # yet stderr.log contains [vk-fault].
        stderr = (
            '[vk-fault] site=submit res=ERROR_DEVICE_LOST desc="Device lost detected" '
            "addrs=0 vendors=0 vendor_bin=0\n"
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists flush_uploads failed: "
            "queue={type=0, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, "
            "segments=0, error=DeviceLost (device lost)\n"
        )
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-vkf-") as tmp:
            bundle = _make_loaded_bundle(
                tmp,
                "vk_fault_exited",
                summary=_full_healthy_summary(),
                stderr_text=stderr,
            )
            checks = _by_id(evaluate(bundle))
            fc = checks["correctness.gpu.fault_classification"]
            self.assertEqual(fc.verdict, Verdict.FAIL.value)
            self.assertEqual(fc.details["classification"], "genuine_vk_fault")
            self.assertEqual(fc.details["sub_class"], "runtime_vk_fault")
            self.assertEqual(checks["correctness.gpu.submissions_completed"].verdict, Verdict.PASS.value)

    def test_03_read_invalid_page_fault_with_missing_summary_fails(self) -> None:
        stderr = (
            '[vk-fault] site=submit res=ERROR_DEVICE_LOST desc="GPU page fault detected" '
            "addrs=1 vendors=0 vendor_bin=0\n"
            "[vk-fault]   addr[0]: type=READ_INVALID reported=0x0000000000000000 precision=0x1000\n"
            "[nyxia-d3d12] ID3D12CommandQueue::Signal submit failed: "
            "queue={type=0, priority=0, flags=0x0, node_mask=0x1}, fence_value=9, "
            "command_lists=0, segments=0, error=DeviceLost (device lost)\n"
        )
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-pf-") as tmp:
            bundle = _make_loaded_bundle(tmp, "page_fault_no_sum", summary=None, stderr_text=stderr)
            checks = _by_id(evaluate(bundle))
            fc = checks["correctness.gpu.fault_classification"]
            self.assertEqual(fc.verdict, Verdict.FAIL.value)
            self.assertEqual(fc.details["classification"], "genuine_vk_fault")
            self.assertEqual(fc.details["sub_class"], "runtime_gpu_page_fault")
            self.assertEqual(checks["correctness.gpu.submissions_completed"].verdict, Verdict.UNKNOWN.value)

    def test_04_missing_both_summary_and_stderr_is_unknown(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-empty-") as tmp:
            bundle = _make_loaded_bundle(tmp, "empty", summary=None, stderr_text=None)
            checks = _by_id(evaluate(bundle))
            self.assertEqual(checks["correctness.gpu.fault_classification"].verdict, Verdict.UNKNOWN.value)
            self.assertEqual(checks["correctness.log.integrity"].verdict, Verdict.UNKNOWN.value)

    def test_05_missing_stderr_with_clean_summary_is_unknown(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-nostderr-") as tmp:
            bundle = _make_loaded_bundle(
                tmp,
                "no_stderr",
                summary=_full_healthy_summary(),
                stderr_text=None,
            )
            checks = _by_id(evaluate(bundle))
            fc = checks["correctness.gpu.fault_classification"]
            self.assertEqual(fc.verdict, Verdict.UNKNOWN.value)
            self.assertEqual(fc.details["classification"], "missing_stderr_log")
            self.assertEqual(checks["correctness.log.integrity"].verdict, Verdict.UNKNOWN.value)

    def test_06_reaper_failed_and_psb_uma_fault_fail(self) -> None:
        stderr = (
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists reaper_failed failed: "
            "queue={type=0, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, "
            "segments=1, resubmitted=true, error=DeviceLost (device lost)\n"
        )
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-reaper-") as tmp:
            b1 = _make_loaded_bundle(tmp, "reaper", summary=None, stderr_text=stderr)
            self.assertEqual(
                _by_id(evaluate(b1))["correctness.gpu.fault_classification"].verdict,
                Verdict.FAIL.value,
            )

            b2 = _make_loaded_bundle(
                tmp,
                "psb_fault",
                summary=_full_healthy_summary(
                    gpu_milestones={"diag_psb_uma_gpu_faults": 1, "completed_gpu_submissions": 197}
                ),
                stderr_text=_HEALTHY_STDERR,
            )
            c2 = _by_id(evaluate(b2))
            self.assertEqual(c2["correctness.gpu.fault_classification"].verdict, Verdict.FAIL.value)
            self.assertEqual(c2["correctness.gpu.submissions_completed"].verdict, Verdict.FAIL.value)

    def test_07_incomplete_submissions_and_non_dl_queue_error_fail(self) -> None:
        stderr = (
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists submit failed: "
            "queue={type=0, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, "
            "segments=1, error=InvalidHandle (invalid handle)\n"
        )
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-incomp-") as tmp:
            bundle = _make_loaded_bundle(
                tmp,
                "incomplete",
                summary=_full_healthy_summary(gpu_milestones={"completed_gpu_submissions": 199}),
                stderr_text=stderr,
            )
            checks = _by_id(evaluate(bundle))
            self.assertEqual(checks["correctness.gpu.fault_classification"].verdict, Verdict.FAIL.value)
            self.assertEqual(checks["correctness.gpu.submissions_completed"].verdict, Verdict.FAIL.value)

            # Even with completed==submitted, non-DeviceLost queue error fails fault_classification.
            b2 = _make_loaded_bundle(
                tmp,
                "invalid_handle",
                summary=_full_healthy_summary(),
                stderr_text=stderr,
            )
            fc2 = _by_id(evaluate(b2))["correctness.gpu.fault_classification"]
            self.assertEqual(fc2.verdict, Verdict.FAIL.value)
            self.assertEqual(fc2.details["classification"], "queue_non_device_lost_error")

    def test_08_teardown_device_lost_post_done_warns(self) -> None:
        stderr = (
            "[nyxia-d3d12] frame_inspect action=init trigger_frame=Some(100) "
            "exit_after_capture=true max_bytes=4096 png_targets=8\n"
            "[nyxia-d3d12] frame_inspect action=start frame_index=100\n"
            "[nyxia-d3d12] frame_inspect action=done start_frame=100 end_frame=100 "
            "passes=4 targets=5 pngs=5 bytes_used=4096 max_bytes=67108864 truncated=false\n"
            "[nyxia-d3d12] device_lost_shadow_diag diag_shadow_copy_src_shadow_hits=10 "
            "diag_shadow_copy_src_guest_fallbacks=0 diag_shadow_copy_hybrid_splits=0 "
            "ownership={promotions=1,gap_copies=0,cpu_invalidations=0,"
            "coherent_page_invalidations=0,pre_submit_flushes=1,pre_submit_copy_bytes=64}\n"
            "[nyxia-d3d12] ID3D12CommandQueue::Signal begin_command_list failed: "
            "queue={type=2, priority=0, flags=0x0, node_mask=0x1}, fence_value=201, "
            "command_lists=0, segments=0, error=DeviceLost (device lost)\n"
        )
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-td-") as tmp:
            bundle = _make_loaded_bundle(
                tmp,
                "teardown_post_done",
                summary=_full_healthy_summary(),
                stderr_text=stderr,
            )
            fc = _by_id(evaluate(bundle))["correctness.gpu.fault_classification"]
            self.assertEqual(fc.verdict, Verdict.WARN.value)
            self.assertEqual(fc.details["classification"], "teardown_device_lost")
            self.assertTrue(fc.details["shadow_diag_seen"])

    def test_09_device_lost_pre_done_fails(self) -> None:
        stderr = (
            "[nyxia-d3d12] frame_inspect action=init trigger_frame=Some(100) "
            "exit_after_capture=true max_bytes=4096 png_targets=8\n"
            "[nyxia-d3d12] ID3D12CommandQueue::Signal begin_command_list failed: "
            "queue={type=2, priority=0, flags=0x0, node_mask=0x1}, fence_value=99, "
            "command_lists=0, segments=0, error=DeviceLost (device lost)\n"
            "[nyxia-d3d12] frame_inspect action=done start_frame=100 end_frame=100 "
            "passes=4 targets=5 pngs=5 bytes_used=4096 max_bytes=67108864 truncated=false\n"
        )
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-pre-") as tmp:
            bundle = _make_loaded_bundle(
                tmp,
                "pre_done",
                summary=_full_healthy_summary(),
                stderr_text=stderr,
            )
            fc = _by_id(evaluate(bundle))["correctness.gpu.fault_classification"]
            self.assertEqual(fc.verdict, Verdict.FAIL.value)
            self.assertEqual(fc.details["sub_class"], "runtime_device_lost_pre_done")

    def test_10_shutdown_window_device_lost_warns_and_direct_queue_fails(self) -> None:
        tail_stderr = (
            "[nyxia-kernel] worker_fault_recovery t_ms=98500 tid=42 code=0x80000003 rva=unknown\n"
            "[nyxia-d3d12] ID3D12CommandQueue::Signal begin_command_list failed: "
            "queue={type=2, priority=0, flags=0x0, node_mask=0x1}, fence_value=200, "
            "command_lists=0, segments=0, error=DeviceLost (device lost)\n"
            "[nyxia-kernel] worker_fault_recovery t_ms=98650 tid=42 code=0x80000003 rva=unknown\n"
        )
        direct_queue_stderr = (
            "[nyxia-kernel] worker_fault_recovery t_ms=98500 tid=42 code=0x80000003 rva=unknown\n"
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists flush_uploads failed: "
            "queue={type=0, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, "
            "segments=0, error=DeviceLost (device lost)\n"
        )
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-sw-") as tmp:
            b_ok = _make_loaded_bundle(
                tmp,
                "tail_shutdown",
                summary=_full_healthy_summary(elapsed_ms=100000),
                stderr_text=tail_stderr,
            )
            fc_ok = _by_id(evaluate(b_ok))["correctness.gpu.fault_classification"]
            self.assertEqual(fc_ok.verdict, Verdict.WARN.value)
            self.assertEqual(fc_ok.details["classification"], "shutdown_window_device_lost")

            b_bad = _make_loaded_bundle(
                tmp,
                "direct_tail",
                summary=_full_healthy_summary(elapsed_ms=100000),
                stderr_text=direct_queue_stderr,
            )
            fc_bad = _by_id(evaluate(b_bad))["correctness.gpu.fault_classification"]
            self.assertEqual(fc_bad.verdict, Verdict.FAIL.value)
            self.assertEqual(fc_bad.details["classification"], "runtime_device_lost")

    def test_11_cmdlist_errors_and_rejected_ops_fail(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-err-") as tmp:
            bundle = _make_loaded_bundle(
                tmp,
                "cmdlist_reject",
                summary=_full_healthy_summary(
                    gpu_milestones={
                        "cmdlist_close_errors": 1,
                        "cmdlist_reset_errors": 2,
                        "draw_calls_rejected": 3,
                        "compute_dispatches_rejected": 1,
                    }
                ),
            )
            checks = _by_id(evaluate(bundle))
            self.assertEqual(checks["correctness.gpu.cmdlist_errors"].verdict, Verdict.FAIL.value)
            self.assertEqual(checks["correctness.gpu.rejected_ops"].verdict, Verdict.FAIL.value)

    def test_12_skipped_ops_warn_without_baseline_and_fail_on_regression(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-skip-") as tmp:
            base = _make_loaded_bundle(
                tmp,
                "skip_base",
                summary=_full_healthy_summary(
                    gpu_milestones={"inline_va_draws_skipped": 2}
                ),
                frame_inspect=make_synthetic_frame_inspect(
                    skip_counter_deltas={"inline_va_draws": 2}
                ),
            )
            # Without baseline -> WARN (known non-zero skips).
            no_base_check = _by_id(evaluate(base))["correctness.gpu.skipped_ops"]
            self.assertEqual(no_base_check.verdict, Verdict.WARN.value)

            # Equal to baseline -> PASS.
            same_check = _by_id(evaluate(base, baseline=base))["correctness.gpu.skipped_ops"]
            self.assertEqual(same_check.verdict, Verdict.PASS.value)

            # Increased vs baseline -> FAIL.
            cand = _make_loaded_bundle(
                tmp,
                "skip_cand",
                summary=_full_healthy_summary(
                    gpu_milestones={"inline_va_draws_skipped": 3, "pso_deferred_create_errors": 1}
                ),
                frame_inspect=make_synthetic_frame_inspect(
                    skip_counter_deltas={"inline_va_draws": 3}
                ),
            )
            reg_check = _by_id(evaluate(cand, baseline=base))["correctness.gpu.skipped_ops"]
            self.assertEqual(reg_check.verdict, Verdict.FAIL.value)
            self.assertIn("inline_va_draws_skipped: 2 -> 3", reg_check.message)
            self.assertIn("pso_deferred_create_errors: 0 -> 1", reg_check.message)
            self.assertIn("frame_inspect.inline_va_draws: 2 -> 3", reg_check.message)

    def test_13_shadow_overshoot_writes_and_coherence_fail(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-shadow-") as tmp:
            bundle = _make_loaded_bundle(
                tmp,
                "shadow_bad",
                summary=_full_healthy_summary(
                    gpu_milestones={
                        "diag_shadow_overshoot_writes": 1,
                        "diag_shadow_copy_src_guest_fallbacks": 2,
                        "diag_shadow_copy_hybrid_splits": 1,
                    },
                    shadow_ownership={"cpu_invalidations": 4},
                ),
            )
            checks = _by_id(evaluate(bundle))
            self.assertEqual(checks["correctness.shadow.overshoot_writes"].verdict, Verdict.FAIL.value)
            self.assertEqual(checks["correctness.shadow.descriptor_coherence"].verdict, Verdict.FAIL.value)
            self.assertEqual(checks["correctness.shadow.ownership_transitions"].verdict, Verdict.WARN.value)

    def test_14_shadow_ownership_regression_vs_baseline_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-own-") as tmp:
            base = _make_loaded_bundle(tmp, "own_base", summary=_full_healthy_summary())
            cand_inv = _make_loaded_bundle(
                tmp,
                "own_inv",
                summary=_full_healthy_summary(shadow_ownership={"cpu_invalidations": 2}),
            )
            self.assertEqual(
                _by_id(evaluate(cand_inv, baseline=base))["correctness.shadow.ownership_transitions"].verdict,
                Verdict.FAIL.value,
            )

            cand_collapse = _make_loaded_bundle(
                tmp,
                "own_collapse",
                summary=_full_healthy_summary(
                    shadow_ownership={"promotions": 0, "pre_submit_flushes": 0}
                ),
            )
            self.assertEqual(
                _by_id(evaluate(cand_collapse, baseline=base))["correctness.shadow.ownership_transitions"].verdict,
                Verdict.FAIL.value,
            )

            cand_no_flush = _make_loaded_bundle(
                tmp,
                "own_no_flush",
                summary=_full_healthy_summary(
                    shadow_ownership={"promotions": 5, "pre_submit_flushes": 0}
                ),
            )
            self.assertEqual(
                _by_id(evaluate(cand_no_flush))["correctness.shadow.ownership_transitions"].verdict,
                Verdict.FAIL.value,
            )

    def test_15_va_translation_misses_hard_fail(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-va-") as tmp:
            bundle = _make_loaded_bundle(
                tmp,
                "va_misses",
                summary=_full_healthy_summary(
                    bvh_telemetry={
                        "fva_all_read_misses": 5,
                        "fva_read_misses_non_bvh": 3,
                        "translate_invalid_nodes": 2,
                        "fva_wp_dropped_writes": 1,
                        "fva_write_misses_unmapped": 4,
                    }
                ),
            )
            checks = _by_id(evaluate(bundle))
            self.assertEqual(checks["correctness.va.translation_misses"].verdict, Verdict.FAIL.value)
            self.assertEqual(checks["correctness.rt.bvh.inverted_aabb_guard"].verdict, Verdict.FAIL.value)

    def test_16_box_hits_without_triangle_hits_fails(self) -> None:
        # Critical anti-false-positive test: box_hits=11600, box_hit_child_tri=11600, tri_tests=0.
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-boxfp-") as tmp:
            bundle = _make_loaded_bundle(
                tmp,
                "box_hits_only",
                summary=_full_healthy_summary(
                    bvh_telemetry={
                        "box_hits": 11600,
                        "box_hit_child_tri": 11600,
                        "tri_tests": 0,
                        "tri_hits": 0,
                        "box_inverted_bounds_rejected": 0,
                    }
                ),
            )
            checks = _by_id(evaluate(bundle))
            guard = checks["correctness.rt.bvh.box_hits_not_sufficient_guard"]
            self.assertEqual(guard.verdict, Verdict.FAIL.value)
            self.assertEqual(guard.details["reason"], "box_hits_without_triangle_hits")
            self.assertEqual(checks["correctness.rt.bvh.triangle_intersections"].verdict, Verdict.FAIL.value)

    def test_17_inverted_aabb_false_positive_regression_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-inv-") as tmp:
            # Case A: high box_hits with box_inverted_bounds_rejected=None + invalid_nodes/tlas_root_inverted_aabb > 0.
            b_null_rej = _make_loaded_bundle(
                tmp,
                "inv_null_rej",
                summary=_full_healthy_summary(
                    bvh_telemetry={
                        "box_hits": 6454,
                        "box_hit_child_tri": 4,
                        "tri_tests": 0,
                        "tri_hits": 0,
                        "box_inverted_bounds_rejected": None,
                        "invalid_nodes": 3,
                    },
                    bvh_traversal_validate={
                        "tlas_root_inverted_aabb": 21,
                        "instance_xform_invalid": 2,
                        "instance_mask_zero": 20,
                        "instance_blas_unmapped": 2,
                        "unique_blas_reached": 0,
                        "blas_reachable_tri_nodes": 0,
                    },
                ),
            )
            checks = _by_id(evaluate(b_null_rej))
            inv = checks["correctness.rt.bvh.inverted_aabb_guard"]
            self.assertEqual(inv.verdict, Verdict.FAIL.value)
            self.assertTrue(inv.details["inverted_aabb_false_positive_risk"])
            self.assertEqual(checks["correctness.rt.bvh.tlas_roots"].verdict, Verdict.FAIL.value)
            self.assertEqual(checks["correctness.rt.bvh.instance_validity"].verdict, Verdict.FAIL.value)
            self.assertEqual(checks["correctness.rt.bvh.blas_reachability"].verdict, Verdict.FAIL.value)

            # Case B: high box_inverted_bounds_rejected with tri_tests=0.
            b_high_rej = _make_loaded_bundle(
                tmp,
                "inv_high_rej",
                summary=_full_healthy_summary(
                    bvh_telemetry={
                        "box_hits": 11600,
                        "box_hit_child_tri": 11600,
                        "tri_tests": 0,
                        "tri_hits": 0,
                        "box_inverted_bounds_rejected": 100000,
                    }
                ),
            )
            inv_b = _by_id(evaluate(b_high_rej))["correctness.rt.bvh.inverted_aabb_guard"]
            self.assertEqual(inv_b.verdict, Verdict.FAIL.value)
            self.assertTrue(inv_b.details["inverted_aabb_false_positive_risk"])
            self.assertEqual(inv_b.details["defect_total"], 0)
            self.assertEqual(inv_b.details["box_inverted_bounds_rejected"], 100000)

            # Case C: rising defensive box_inverted_bounds_rejected alone with healthy tri_tests
            # and zero actual defects must PASS and keep defect_total=0.
            b_base_def = _make_loaded_bundle(
                tmp,
                "inv_def_base",
                summary=_full_healthy_summary(
                    bvh_telemetry={"box_inverted_bounds_rejected": 10}
                ),
            )
            b_def_only = _make_loaded_bundle(
                tmp,
                "inv_def_only",
                summary=_full_healthy_summary(
                    bvh_telemetry={"box_inverted_bounds_rejected": 5000}
                ),
            )
            inv_c = _by_id(evaluate(b_def_only, baseline=b_base_def))[
                "correctness.rt.bvh.inverted_aabb_guard"
            ]
            self.assertEqual(inv_c.verdict, Verdict.PASS.value)
            self.assertFalse(inv_c.details["inverted_aabb_false_positive_risk"])
            self.assertEqual(inv_c.details["defect_total"], 0)
            self.assertEqual(inv_c.details["box_inverted_bounds_rejected"], 5000)
            self.assertEqual(inv_c.metric.value, 0)

            # Case D: genuine tlas_box_inverted_aabb defect still FAILs without inflating
            # defect_total by box_inverted_bounds_rejected.
            b_real_defect = _make_loaded_bundle(
                tmp,
                "inv_real_defect",
                summary=_full_healthy_summary(
                    bvh_telemetry={
                        "box_inverted_bounds_rejected": 50,
                        "invalid_nodes": 1,
                    },
                    bvh_traversal_validate={"tlas_box_inverted_aabb": 2},
                ),
            )
            inv_d = _by_id(evaluate(b_real_defect))["correctness.rt.bvh.inverted_aabb_guard"]
            self.assertEqual(inv_d.verdict, Verdict.FAIL.value)
            self.assertEqual(inv_d.details["defect_total"], 3)
            self.assertEqual(inv_d.details["box_inverted_bounds_rejected"], 50)
            self.assertEqual(inv_d.metric.value, 3)

            # Case E: pre-f7dea24 risk (box_hits > 0, box_inverted_bounds_rejected == 0,
            # invalid_nodes > 0) still FAILs with inverted_aabb_false_positive_risk.
            b_pre_fix = _make_loaded_bundle(
                tmp,
                "inv_pre_fix",
                summary=_full_healthy_summary(
                    bvh_telemetry={
                        "box_hits": 100,
                        "box_inverted_bounds_rejected": 0,
                        "invalid_nodes": 1,
                    }
                ),
            )
            inv_e = _by_id(evaluate(b_pre_fix))["correctness.rt.bvh.inverted_aabb_guard"]
            self.assertEqual(inv_e.verdict, Verdict.FAIL.value)
            self.assertTrue(inv_e.details["inverted_aabb_false_positive_risk"])
            self.assertEqual(inv_e.details["defect_total"], 1)

    def test_18_missing_optional_rt_and_shadow_sections_return_unknown(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-optmiss-") as tmp:
            summary = make_synthetic_summary()
            # Default synthetic summary omits optional RT and shadow_ownership sections.
            bundle = _make_loaded_bundle(tmp, "opt_missing", summary=summary, stderr_text=_HEALTHY_STDERR)
            checks = _by_id(evaluate(bundle))
            for check_id in (
                "correctness.shadow.overshoot_writes",
                "correctness.shadow.descriptor_coherence",
                "correctness.shadow.ownership_transitions",
                "correctness.va.translation_misses",
                "correctness.rt.bvh.tlas_roots",
                "correctness.rt.bvh.instance_validity",
                "correctness.rt.bvh.blas_reachability",
                "correctness.rt.bvh.box_hits_not_sufficient_guard",
                "correctness.rt.bvh.triangle_intersections",
                "correctness.rt.bvh.inverted_aabb_guard",
                "correctness.rt.bvh.child_ptr_validation",
            ):
                self.assertEqual(
                    checks[check_id].verdict,
                    Verdict.UNKNOWN.value,
                    f"{check_id} must be UNKNOWN when optional telemetry is omitted",
                )

    def test_19_rt_baseline_delta_and_child_ptr_bucket_mismatch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-rtbase-") as tmp:
            base = _make_loaded_bundle(tmp, "rt_base", summary=_full_healthy_summary())
            cand = _make_loaded_bundle(
                tmp,
                "rt_cand",
                summary=_full_healthy_summary(
                    bvh_telemetry={
                        "tri_tests": 5000,
                        "tri_hits": 200,
                        "tri_bad_or_degenerate": 10,
                    },
                    bvh_validation={
                        "invalid_child_ptrs": 5,
                        "invalid_unsupported_tag": 1,
                        "invalid_outside_sampled_window": 1,
                        "invalid_arithmetic_overflow": 0,
                        "invalid_outside_allocation": 0,
                    },
                ),
                stderr_text=(
                    "[nyxia-rt-validate] tlas_builder_overlap overlap=2 outside=1 builder_subranges=4\n"
                ),
            )
            checks = _by_id(evaluate(cand, baseline=base))
            self.assertEqual(checks["correctness.rt.bvh.triangle_intersections"].verdict, Verdict.FAIL.value)
            self.assertEqual(checks["correctness.rt.bvh.child_ptr_validation"].verdict, Verdict.FAIL.value)
            self.assertEqual(checks["correctness.rt.bvh.tlas_builder_overlap"].verdict, Verdict.FAIL.value)

    def test_20_log_integrity_suppression_and_truncation_warn(self) -> None:
        stderr = (
            "[nyxia-d3d12] ID3D12CommandQueue diagnostics: further submit failure warnings "
            "suppressed (cap=8 per process)\n"
            "[nyxia-d3d12] ID3D12CommandQueue::Signal submit failed: queue={type=2"
        )
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-logwarn-") as tmp:
            bundle = _make_loaded_bundle(
                tmp,
                "log_warn",
                summary=_full_healthy_summary(),
                stderr_text=stderr,
            )
            log_check = _by_id(evaluate(bundle))["correctness.log.integrity"]
            self.assertEqual(log_check.verdict, Verdict.WARN.value)
            self.assertTrue(log_check.details["truncated_tail"])
            self.assertEqual(log_check.details["suppressed_notice_count"], 1)

    def test_21_classify_gpu_faults_informational_vk_fault_with_dl_fails(self) -> None:
        stderr = (
            "[vk-fault] site=submit: VK_EXT_device_fault not enabled\n"
            "[nyxia-d3d12] frame_inspect action=init trigger_frame=Some(10) exit_after_capture=true\n"
            "[nyxia-d3d12] frame_inspect action=done start_frame=10 end_frame=10\n"
            "[nyxia-d3d12] ID3D12CommandQueue::Signal begin_command_list failed: "
            "queue={type=2, priority=0, flags=0x0, node_mask=0x1}, fence_value=11, "
            "command_lists=0, segments=0, error=DeviceLost (device lost)\n"
        )
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-info-") as tmp:
            bundle = _make_loaded_bundle(
                tmp,
                "info_only_dl",
                summary=_full_healthy_summary(),
                stderr_text=stderr,
            )
            parsed = parse_stderr_log(bundle.stderr_text)
            fc = classify_gpu_faults(bundle, parsed)
            self.assertEqual(fc.verdict, Verdict.FAIL.value)
            self.assertEqual(fc.details["sub_class"], "runtime_vk_fault_unconfirmed")

    def test_22_tlas_builder_overlap_early_defect_not_masked_by_later_clean_snapshot(self) -> None:
        stderr = (
            "[nyxia-rt-validate] tlas_builder_overlap overlap=3 outside=0 builder_subranges=4\n"
            "[nyxia-rt-validate] tlas_builder_overlap overlap=0 outside=2 builder_subranges=4\n"
        )
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-ovmask-") as tmp:
            bundle = _make_loaded_bundle(
                tmp,
                "ov_masked",
                summary=_full_healthy_summary(),
                stderr_text=stderr,
            )
            ov = _by_id(evaluate(bundle))["correctness.rt.bvh.tlas_builder_overlap"]
            self.assertEqual(ov.verdict, Verdict.FAIL.value)
            self.assertEqual(ov.details["total_overlap"], 3)
            self.assertEqual(ov.details["max_overlap"], 3)
            self.assertEqual(ov.details["overlap_snapshot_count"], 1)
            self.assertEqual(ov.details["snapshot_count"], 2)
            self.assertEqual(ov.details["total_outside"], 2)

            # Baseline delta compares aggregated outside counts, not unrelated last snapshots.
            base = _make_loaded_bundle(
                tmp,
                "ov_base",
                summary=_full_healthy_summary(),
                stderr_text=(
                    "[nyxia-rt-validate] tlas_builder_overlap overlap=0 outside=1 builder_subranges=4\n"
                ),
            )
            cand = _make_loaded_bundle(
                tmp,
                "ov_cand_outside",
                summary=_full_healthy_summary(),
                stderr_text=(
                    "[nyxia-rt-validate] tlas_builder_overlap overlap=0 outside=2 builder_subranges=4\n"
                    "[nyxia-rt-validate] tlas_builder_overlap overlap=0 outside=0 builder_subranges=4\n"
                ),
            )
            ov_delta = _by_id(evaluate(cand, baseline=base))["correctness.rt.bvh.tlas_builder_overlap"]
            self.assertEqual(ov_delta.verdict, Verdict.FAIL.value)
            self.assertEqual(ov_delta.details["baseline_outside"], 1)
            self.assertEqual(ov_delta.details["total_outside"], 2)

    def test_23_vk_fault_addr_redacted_in_sanitized_output(self) -> None:
        addr_stderr = (
            '[vk-fault] site=submit res=ERROR_DEVICE_LOST desc="GPU page fault detected" '
            "addrs=1 vendors=0 vendor_bin=0\n"
            "[vk-fault]   addr[0]: type=READ_INVALID reported=0x0000007ff8123450 precision=0x1000\n"
        )
        desc_stderr = (
            '[vk-fault] site=submit res=ERROR_DEVICE_LOST desc="fault near 0xdeadbeef1234" '
            "addrs=0 vendors=0 vendor_bin=0\n"
        )
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-priv-") as tmp:
            b_addr = _make_loaded_bundle(
                tmp, "vk_fault_addr_priv", summary=_full_healthy_summary(), stderr_text=addr_stderr
            )
            fc_addr = _by_id(evaluate(b_addr))["correctness.gpu.fault_classification"]
            self.assertEqual(fc_addr.verdict, Verdict.FAIL.value)
            self.assertEqual(fc_addr.details["vk_fault_addr_count"], 1)
            self.assertEqual(fc_addr.details["first_vk_fault_addr"]["type"], "READ_INVALID")
            self.assertTrue(fc_addr.details["first_vk_fault_addr"]["has_reported"])
            self.assertTrue(fc_addr.details["first_vk_fault_addr"]["has_precision"])
            sanitized_addr = json.dumps(fc_addr.to_dict(privacy_mode="sanitized"))
            self.assertIsNone(re.search(r"0x[0-9a-fA-F]+", sanitized_addr), sanitized_addr)

            b_desc = _make_loaded_bundle(
                tmp, "vk_fault_desc_priv", summary=_full_healthy_summary(), stderr_text=desc_stderr
            )
            fc_desc = _by_id(evaluate(b_desc))["correctness.gpu.fault_classification"]
            self.assertEqual(fc_desc.verdict, Verdict.FAIL.value)
            sanitized_desc = json.dumps(fc_desc.to_dict(privacy_mode="sanitized"))
            self.assertIsNone(re.search(r"0x[0-9a-fA-F]+", sanitized_desc), sanitized_desc)

    def test_24_timeout_and_post_done_non_teardown_device_lost_fail(self) -> None:
        copy_submit_stderr = (
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists submit failed: "
            "queue={type=2, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, "
            "segments=1, error=DeviceLost (device lost)\n"
        )
        copy_begin_stderr = (
            "[nyxia-d3d12] ID3D12CommandQueue::Signal begin_command_list failed: "
            "queue={type=2, priority=0, flags=0x0, node_mask=0x1}, fence_value=200, "
            "command_lists=0, segments=0, error=DeviceLost (device lost)\n"
        )
        post_done_compute_submit = (
            "[nyxia-d3d12] frame_inspect action=init trigger_frame=Some(100) exit_after_capture=true\n"
            "[nyxia-d3d12] frame_inspect action=done start_frame=100 end_frame=100\n"
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists submit failed: "
            "queue={type=3, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, "
            "segments=1, error=DeviceLost (device lost)\n"
        )
        post_done_direct_submit = (
            "[nyxia-d3d12] frame_inspect action=init trigger_frame=Some(100) exit_after_capture=true\n"
            "[nyxia-d3d12] frame_inspect action=done start_frame=100 end_frame=100\n"
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists submit failed: "
            "queue={type=0, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, "
            "segments=1, error=DeviceLost (device lost)\n"
        )
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-to-") as tmp:
            for name, status, stderr in (
                ("to_copy_submit", "TIMEOUT", copy_submit_stderr),
                ("to_copy_begin", "TIMEOUT", copy_begin_stderr),
                ("pd_compute_submit", "EXITED", post_done_compute_submit),
                ("pd_direct_submit", "EXITED", post_done_direct_submit),
            ):
                b = _make_loaded_bundle(
                    tmp,
                    name,
                    summary=_full_healthy_summary(status=status),
                    stderr_text=stderr,
                )
                fc = _by_id(evaluate(b))["correctness.gpu.fault_classification"]
                self.assertEqual(fc.verdict, Verdict.FAIL.value, f"{name} must FAIL, got {fc.verdict}")

    def test_25_missing_and_negative_telemetry_never_pass(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-failclosed-") as tmp:
            # Missing gpu_milestones counters -> fault_classification UNKNOWN (not PASS).
            s_no_ms = make_synthetic_summary(status="EXITED", elapsed_ms=1000)
            s_no_ms["gpu_milestones"] = {}
            b_no_ms = _make_loaded_bundle(
                tmp,
                "no_ms",
                summary=s_no_ms,
                stderr_text=_HEALTHY_STDERR,
            )
            fc = _by_id(evaluate(b_no_ms))["correctness.gpu.fault_classification"]
            self.assertEqual(fc.verdict, Verdict.UNKNOWN.value)
            self.assertEqual(fc.details["classification"], "missing_telemetry")

            # Empty bvh_telemetry and bvh_traversal_validate -> inverted_aabb_guard UNKNOWN.
            s_empty_bvh = _full_healthy_summary()
            s_empty_bvh["bvh_telemetry"] = {}
            s_empty_bvh["bvh_traversal_validate"] = {}
            b_empty_bvh = _make_loaded_bundle(
                tmp,
                "empty_bvh",
                summary=s_empty_bvh,
                stderr_text=_HEALTHY_STDERR,
            )
            inv = _by_id(evaluate(b_empty_bvh))["correctness.rt.bvh.inverted_aabb_guard"]
            self.assertEqual(inv.verdict, Verdict.UNKNOWN.value)

            # bvh_telemetry all zero with bvh_traversal_validate missing -> inverted_aabb_guard UNKNOWN.
            s_no_tv = _full_healthy_summary()
            s_no_tv.pop("bvh_traversal_validate", None)
            b_no_tv = _make_loaded_bundle(
                tmp,
                "no_tv",
                summary=s_no_tv,
                stderr_text=_HEALTHY_STDERR,
            )
            inv_no_tv = _by_id(evaluate(b_no_tv))["correctness.rt.bvh.inverted_aabb_guard"]
            self.assertEqual(inv_no_tv.verdict, Verdict.UNKNOWN.value)

            # Negative counter alone -> UNKNOWN (never PASS).
            b_neg = _make_loaded_bundle(
                tmp,
                "neg_counter",
                summary=_full_healthy_summary(
                    gpu_milestones={
                        "cmdlist_close_errors": -1,
                        "cmdlist_reset_errors": 0,
                        "diag_psb_uma_gpu_faults": -1,
                    }
                ),
                stderr_text=_HEALTHY_STDERR,
            )
            c_neg = _by_id(evaluate(b_neg))
            self.assertEqual(c_neg["correctness.gpu.cmdlist_errors"].verdict, Verdict.UNKNOWN.value)
            self.assertEqual(c_neg["correctness.gpu.fault_classification"].verdict, Verdict.UNKNOWN.value)

            # Negative sibling must never mask a positive defect.
            b_neg_pos = _make_loaded_bundle(
                tmp,
                "neg_plus_pos",
                summary=_full_healthy_summary(
                    gpu_milestones={"cmdlist_close_errors": -1, "cmdlist_reset_errors": 1}
                ),
                stderr_text=_HEALTHY_STDERR,
            )
            c_np = _by_id(evaluate(b_neg_pos))
            self.assertEqual(c_np["correctness.gpu.cmdlist_errors"].verdict, Verdict.FAIL.value)

    def test_26_config_coercion_safe_and_bool_string_parsed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-cfg-") as tmp:
            base = _make_loaded_bundle(
                tmp,
                "cfg_base",
                summary=_full_healthy_summary(bvh_traversal_validate={"tlas_roots_inspected": 0}),
                stderr_text=_HEALTHY_STDERR,
            )
            # Non-numeric config values must not raise ValueError.
            bad_cfg = {
                "shutdown_bp_window_ms": "not-an-int",
                "skip_allow_delta": "oops",
                "ownership_warn_ratio": "nan",
                "min_tri_hit_ratio": "bad",
                "tri_bad_fail_pct": "invalid",
                "require_rt": "false",
            }
            checks_false = _by_id(evaluate(base, baseline=base, config=bad_cfg))
            self.assertEqual(checks_false["correctness.rt.bvh.tlas_roots"].verdict, Verdict.UNKNOWN.value)

            checks_true = _by_id(evaluate(base, baseline=base, config={"require_rt": "true"}))
            self.assertEqual(checks_true["correctness.rt.bvh.tlas_roots"].verdict, Verdict.FAIL.value)

    def test_27_post_done_direct_queue_teardown_warns_and_preserves_guards(self) -> None:
        pd_flush_and_signal = (
            "[nyxia-d3d12] frame_inspect action=init trigger_frame=Some(100) exit_after_capture=true\n"
            "[nyxia-d3d12] frame_inspect action=done start_frame=100 end_frame=100\n"
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists flush_uploads failed: "
            "queue={type=0, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, "
            "segments=0, error=DeviceLost (device lost)\n"
            "[nyxia-d3d12] ID3D12CommandQueue::Signal submit failed: "
            "queue={type=0, priority=0, flags=0x0, node_mask=0x1}, fence_value=201, "
            "command_lists=1, segments=1, error=DeviceLost (device lost)\n"
        )
        pd_flush_only = (
            "[nyxia-d3d12] frame_inspect action=init trigger_frame=Some(100) exit_after_capture=true\n"
            "[nyxia-d3d12] frame_inspect action=done start_frame=100 end_frame=100\n"
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists flush_uploads failed: "
            "queue={type=0, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, "
            "segments=0, error=DeviceLost (device lost)\n"
        )
        pd_signal_submit = (
            "[nyxia-d3d12] frame_inspect action=init trigger_frame=Some(100) exit_after_capture=true\n"
            "[nyxia-d3d12] frame_inspect action=done start_frame=100 end_frame=100\n"
            "[nyxia-d3d12] ID3D12CommandQueue::Signal submit failed: "
            "queue={type=0, priority=0, flags=0x0, node_mask=0x1}, fence_value=201, "
            "command_lists=1, segments=1, error=DeviceLost (device lost)\n"
        )
        pd_signal_end = (
            "[nyxia-d3d12] frame_inspect action=init trigger_frame=Some(100) exit_after_capture=true\n"
            "[nyxia-d3d12] frame_inspect action=done start_frame=100 end_frame=100\n"
            "[nyxia-d3d12] ID3D12CommandQueue::Signal end_command_list failed: "
            "queue={type=0, priority=0, flags=0x0, node_mask=0x1}, fence_value=201, "
            "command_lists=1, segments=1, error=DeviceLost (device lost)\n"
        )
        pd_copy_submit = (
            "[nyxia-d3d12] frame_inspect action=init trigger_frame=Some(100) exit_after_capture=true\n"
            "[nyxia-d3d12] frame_inspect action=done start_frame=100 end_frame=100\n"
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists submit failed: "
            "queue={type=2, priority=0, flags=0x1, node_mask=0x0}, command_lists=1, "
            "segments=1, resubmitted=false, error=DeviceLost (device lost)\n"
        )
        pd_exec_submit = (
            "[nyxia-d3d12] frame_inspect action=init trigger_frame=Some(100) exit_after_capture=true\n"
            "[nyxia-d3d12] frame_inspect action=done start_frame=100 end_frame=100\n"
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists submit failed: "
            "queue={type=0, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, "
            "segments=1, error=DeviceLost (device lost)\n"
        )
        pd_q1_flush = (
            "[nyxia-d3d12] frame_inspect action=init trigger_frame=Some(100) exit_after_capture=true\n"
            "[nyxia-d3d12] frame_inspect action=done start_frame=100 end_frame=100\n"
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists flush_uploads failed: "
            "queue={type=1, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, "
            "segments=0, error=DeviceLost (device lost)\n"
        )
        pre_done_flush = (
            "[nyxia-d3d12] frame_inspect action=init trigger_frame=Some(100) exit_after_capture=true\n"
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists flush_uploads failed: "
            "queue={type=0, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, "
            "segments=0, error=DeviceLost (device lost)\n"
            "[nyxia-d3d12] frame_inspect action=done start_frame=100 end_frame=100\n"
        )
        pd_replay = (
            "[nyxia-d3d12] frame_inspect action=init trigger_frame=Some(100) exit_after_capture=true\n"
            "[nyxia-d3d12] frame_inspect action=done start_frame=100 end_frame=100\n"
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists replay failed: "
            "queue={type=0, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, "
            "segments=1, error=DeviceLost (device lost)\n"
        )
        pd_reaper = (
            "[nyxia-d3d12] frame_inspect action=init trigger_frame=Some(100) exit_after_capture=true\n"
            "[nyxia-d3d12] frame_inspect action=done start_frame=100 end_frame=100\n"
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists reaper_failed failed: "
            "queue={type=0, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, "
            "segments=1, error=DeviceLost (device lost)\n"
        )
        pd_resubmitted = (
            "[nyxia-d3d12] frame_inspect action=init trigger_frame=Some(100) exit_after_capture=true\n"
            "[nyxia-d3d12] frame_inspect action=done start_frame=100 end_frame=100\n"
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists flush_uploads failed: "
            "queue={type=0, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, "
            "segments=0, resubmitted=true, error=DeviceLost (device lost)\n"
        )
        pd_no_exit = (
            "[nyxia-d3d12] frame_inspect action=init trigger_frame=Some(100) exit_after_capture=false\n"
            "[nyxia-d3d12] frame_inspect action=done start_frame=100 end_frame=100\n"
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists flush_uploads failed: "
            "queue={type=0, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, "
            "segments=0, error=DeviceLost (device lost)\n"
        )
        tail_direct_flush = (
            "[nyxia-kernel] worker_fault_recovery t_ms=98500 tid=42 code=0x80000003 rva=unknown\n"
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists flush_uploads failed: "
            "queue={type=0, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, "
            "segments=0, error=DeviceLost (device lost)\n"
        )
        with tempfile.TemporaryDirectory(prefix="nyxia-corr-pdq0-") as tmp:
            for name, stderr in (
                ("pd_q0_both", pd_flush_and_signal),
                ("pd_q0_flush", pd_flush_only),
                ("pd_q0_signal_submit", pd_signal_submit),
                ("pd_q0_signal_end", pd_signal_end),
                ("pd_q2_exec_submit", pd_copy_submit),
            ):
                b = _make_loaded_bundle(tmp, name, summary=_full_healthy_summary(), stderr_text=stderr)
                fc = _by_id(evaluate(b))["correctness.gpu.fault_classification"]
                self.assertEqual(fc.verdict, Verdict.WARN.value, f"{name}: {fc.message}")
                self.assertEqual(fc.details["classification"], "teardown_device_lost", name)

            for name, status, elapsed_ms, stderr, expected_sub in (
                ("pre_q0_flush", "EXITED", 10000, pre_done_flush, "runtime_device_lost_pre_done"),
                ("pd_q0_exec_submit", "EXITED", 10000, pd_exec_submit, "runtime_device_lost_post_done_unverified"),
                ("pd_q1_flush", "EXITED", 10000, pd_q1_flush, "runtime_device_lost_post_done_unverified"),
                ("pd_q0_replay", "EXITED", 10000, pd_replay, "runtime_device_lost_post_done_unverified"),
                ("pd_q0_reaper", "EXITED", 10000, pd_reaper, "reaper_or_resubmit_failed"),
                ("pd_q0_resubmit", "EXITED", 10000, pd_resubmitted, "reaper_or_resubmit_failed"),
                ("pd_q0_no_exit", "EXITED", 10000, pd_no_exit, "runtime_device_lost_post_done_unverified"),
                ("tail_q0_flush", "EXITED", 100000, tail_direct_flush, "runtime_device_lost_active"),
            ):
                b = _make_loaded_bundle(
                    tmp,
                    name,
                    summary=_full_healthy_summary(status=status, elapsed_ms=elapsed_ms),
                    stderr_text=stderr,
                )
                fc = _by_id(evaluate(b))["correctness.gpu.fault_classification"]
                self.assertEqual(fc.verdict, Verdict.FAIL.value, f"{name}: {fc.message}")
                self.assertEqual(fc.details["sub_class"], expected_sub, name)

            incomplete_summary = _full_healthy_summary()
            incomplete_summary["gpu_milestones"]["completed_gpu_submissions"] = 199
            for name, stderr in (
                ("pd_q0_incomplete", pd_flush_only),
                ("pd_q2_exec_submit_incomplete", pd_copy_submit),
            ):
                b_inc = _make_loaded_bundle(tmp, name, summary=incomplete_summary, stderr_text=stderr)
                fc_inc = _by_id(evaluate(b_inc))["correctness.gpu.fault_classification"]
                self.assertEqual(fc_inc.verdict, Verdict.FAIL.value, f"{name}: {fc_inc.message}")
                self.assertEqual(fc_inc.details["sub_class"], "runtime_submission_lost", name)


if __name__ == "__main__":
    unittest.main()
