//! Sampler lifecycle, `unexplained` accounting and line format.

use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use gantry_host_api::device::MemoryBudgetUsage;
use gantry_host_api::{HostMemoryStats, MemoryKindStats};

use super::MemLedger;
use super::fields::{LedgerInputs, build_sample};

#[test]
fn default_ledger_is_disabled_and_has_no_thread() {
    let ledger = MemLedger::default();
    assert!(!ledger.is_running());
    ledger.stop();
    assert_eq!(ledger.summary(), None);
    // The variable is not set by the test suite, so the environment constructor is disabled too.
    if std::env::var_os("NYXIA_MEM_LEDGER").is_none() {
        assert!(!MemLedger::from_env(Instant::now()).is_running());
    }
}

#[test]
fn sampler_emits_at_start_takes_a_final_sample_and_stops_promptly() {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let (first_tx, first_rx) = mpsc::channel();
    let sink = Arc::clone(&lines);
    // An interval far longer than the test: only the start and stop samples can happen.
    let ledger = MemLedger::start(Instant::now(), Duration::from_secs(3600), move |line| {
        sink.lock().unwrap().push(line.to_owned());
        let _ = first_tx.send(());
    });
    first_rx
        .recv_timeout(Duration::from_secs(60))
        .expect("first sample");
    let stopping = Instant::now();
    ledger.stop();
    ledger.stop();
    assert!(stopping.elapsed() < Duration::from_secs(60));
    assert!(!ledger.is_running());

    let lines = lines.lock().unwrap();
    assert_eq!(lines.len(), 2);
    assert!(
        lines
            .iter()
            .all(|line| line.starts_with("[nyxia-mem] t_ms="))
    );
    assert!(lines.iter().all(|line| line.contains(" ledger_sample_us=")));
    // Walking the heaps stalls every allocation: the final sample does it, no other one.
    assert!(!lines[0].contains("process_heap_"), "{}", lines[0]);
    #[cfg(windows)]
    assert!(
        lines[1].contains(" process_heap_allocated_"),
        "{}",
        lines[1]
    );
    let summary = ledger.summary().expect("summary");
    assert_eq!(summary.samples, 2);
    assert!(summary.peak_private.t_ms <= summary.final_sample.t_ms);
}

#[test]
fn stop_abandons_a_blocked_sample() {
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let release_rx = Mutex::new(release_rx);
    // The sink blocks like a walk waiting on a lock that a hung thread never releases.
    let ledger = MemLedger::start(Instant::now(), Duration::from_secs(3600), move |_| {
        let _ = release_rx.lock().unwrap().recv();
    });
    ledger.stop();
    assert!(!ledger.is_running());
    drop(release_tx);
}

#[test]
fn unexplained_uses_host_allocations_instead_of_estimates_when_reported() {
    const MIB: u64 = 1 << 20;
    let mut inputs = LedgerInputs::default();
    inputs.process.private_bytes = Some(100 * MIB);
    inputs.host.live_texture_estimated_bytes = 20 * MIB;
    let line = build_sample(0, &inputs).line();
    assert!(line.contains(" unexplained_mb=80 "), "{line}");
    assert!(!line.contains("gpu_"), "{line}");

    inputs.gpu = Some(HostMemoryStats {
        device: MemoryKindStats {
            live_allocations: 3,
            bytes_requested: 25 * MIB,
            block_count: 1,
            block_bytes: 32 * MIB,
            used_bytes: 28 * MIB,
        },
        dedicated_or_placed_heap_bytes: 8 * MIB,
        live_image_requirements_bytes: 24 * MIB,
        imported_host_bytes: 1000 * MIB,
        cached_shader_modules: 5,
        ..HostMemoryStats::default()
    });
    let sample = build_sample(0, &inputs);
    // 32 MiB of blocks plus 8 MiB of placed heaps; image sizes and imports are not added.
    assert_eq!(sample.unexplained_bytes, Some(60 * MIB as i64));
    let values = sample.to_summary().values;
    assert_eq!(values["gpu_allocated_bytes"], 40 * MIB);
    assert_eq!(values["gpu_device_used_bytes"], 28 * MIB);
    assert_eq!(values["gpu_shader_module_count"], 5);
}

#[test]
fn line_names_commit_and_ram_and_lists_driver_and_process_figures() {
    const MIB: u64 = 1 << 20;
    let mut inputs = LedgerInputs::default();
    inputs.process.private_bytes = Some(100 * MIB);
    inputs.process.working_set_bytes = Some(60 * MIB);
    inputs.vram = Some(MemoryBudgetUsage {
        device_local_usage: 50 * MIB,
        device_local_budget: 200 * MIB,
    });
    inputs.gpu = Some(HostMemoryStats {
        device: MemoryKindStats {
            block_bytes: 32 * MIB,
            ..MemoryKindStats::default()
        },
        upload: MemoryKindStats {
            block_bytes: 16 * MIB,
            ..MemoryKindStats::default()
        },
        dedicated_or_placed_heap_bytes: 8 * MIB,
        ..HostMemoryStats::default()
    });
    inputs.extras.thread_count = Some(12);
    inputs.extras.heap_allocated_bytes = Some(3 * MIB);
    inputs.extras.heap_committed_bytes = Some(4 * MIB);
    inputs.d3d12.live_objects.pipeline_states = 7;
    inputs.d3d12.live_objects.command_lists = 2;
    inputs.d3d12.live_objects.command_allocators = 3;
    let line = build_sample(0, &inputs).line();
    assert!(
        line.starts_with("[nyxia-mem] t_ms=0 commit_mb=100 ram_mb=60 "),
        "{line}"
    );
    // 50 MiB of video memory less the device-local block and the placed heaps.
    for field in [
        " vram_outside_allocations_mb=10",
        " process_thread_count=12",
        " process_heap_allocated_mb=3",
        " process_heap_committed_mb=4",
        " pipeline_state_count=7",
        " command_list_count=2",
        " command_allocator_count=3",
    ] {
        assert!(line.contains(field), "{field}: {line}");
    }
}

#[test]
fn unexplained_subtracts_only_commit_counted_categories() {
    const MIB: u64 = 1 << 20;
    let mut inputs = LedgerInputs::default();
    assert_eq!(build_sample(0, &inputs).unexplained_bytes, None);

    inputs.process.private_bytes = Some(100 * MIB);
    inputs.guest.private_committed_bytes = 10 * MIB;
    inputs.host.allocated_buffers_live_bytes = 20 * MIB;
    inputs.host.live_texture_estimated_bytes = 8 * MIB;
    inputs.host.live_heap_bytes = 4 * MIB;
    inputs.host.descriptor_heaps_live_bytes = MIB;
    inputs.d3d12.resource_textures.reserved_bytes = 3 * MIB;
    inputs.d3d12.texture_baseline_linear_bytes = MIB;
    inputs.d3d12.texture_baseline_tiled_bytes = 2 * MIB;
    inputs.d3d12.pending_blob_unique_bytes = MIB;
    inputs.d3d12.resolved_spirv_bytes = MIB;
    inputs.d3d12.spirv_release.private_compressed_bytes = 6 * MIB;
    // Counters, not memory.
    inputs.d3d12.spirv_release.released_words = 1000 * MIB;
    inputs.d3d12.spirv_release.reloaded_words = 1000 * MIB;
    inputs.buffer_cpu_shadow_bytes = 5 * MIB;
    // Compressed modules and unshared raw words are extra memory; shared raw words are not.
    inputs.d3d12.shader_cache.compressed_bytes = 2 * MIB;
    inputs.d3d12.shader_cache.raw_bytes = 5 * MIB;
    inputs.d3d12.shader_cache.raw_in_resolved_spirv_bytes = 4 * MIB;
    // Already covered elsewhere or not private commit: none of these may be subtracted.
    inputs.d3d12.pending_free.buffer_bytes = 1000 * MIB;
    inputs.d3d12.pending_free.texture_bytes = 1000 * MIB;
    inputs.d3d12.pending_free.inline_texture_bytes = 1000 * MIB;
    inputs.d3d12.pending_free.staging_inflight_bytes = 1000 * MIB;
    inputs.d3d12.pending_free.staging_pooled_bytes = 1000 * MIB;
    inputs.d3d12.imported_guest_bytes = 1000 * MIB;
    inputs.d3d12.pending_blob_bytes = 1000 * MIB;
    inputs.guest.mem_physical_committed_bytes = 1000 * MIB;
    inputs.sections.committed_bytes = 1000 * MIB;
    inputs.d3d12.shadow_arena.unknown.allocated_bytes = 1000 * MIB;

    let sample = build_sample(7, &inputs);
    assert_eq!(sample.unexplained_bytes, Some(41 * MIB as i64));
    let line = sample.line();
    assert!(
        line.starts_with("[nyxia-mem] t_ms=7 commit_mb=100 unexplained_mb=41 private_mb=100 "),
        "{line}"
    );
    assert!(line.contains(" shadow_unknown_allocated_mb=1000"), "{line}");
    assert!(line.contains(" spirv_private_compressed_mb=6"), "{line}");
    assert!(line.contains(" spirv_released_words="), "{line}");
    assert!(!line.contains("ws_mb"), "{line}");
    let summary = sample.to_summary();
    assert_eq!(summary.values["imported_guest_bytes"], 1000 * MIB);
    assert_eq!(summary.values["res_tex_count"], 0);
}

#[test]
fn imported_guest_breakdown_fields_emit_mb_without_affecting_unexplained() {
    const MIB: u64 = 1 << 20;
    let mut inputs = LedgerInputs::default();
    inputs.process.private_bytes = Some(100 * MIB);
    inputs.d3d12.imported_guest.placed_bytes = 2 * MIB;
    inputs.d3d12.imported_guest.uma_bytes = 3 * MIB;
    inputs.d3d12.imported_guest.other_use_bytes = 4 * MIB;
    inputs.d3d12.imported_guest.origin_xmem_va_bytes = 5 * MIB;
    inputs.d3d12.imported_guest.origin_mem_phys_bytes = 6 * MIB;
    inputs.d3d12.imported_guest.origin_xmem_def_bytes = 7 * MIB;
    inputs.d3d12.imported_guest.origin_valloc_bytes = 8 * MIB;
    inputs.d3d12.imported_guest.origin_other_bytes = 9 * MIB;

    let sample = build_sample(0, &inputs);
    assert_eq!(sample.unexplained_bytes, Some(100 * MIB as i64));
    let line = sample.line();
    for expected in [
        "imported_placed_mb=2",
        "imported_uma_mb=3",
        "imported_other_use_mb=4",
        "imported_origin_xmem_va_mb=5",
        "imported_origin_mem_phys_mb=6",
        "imported_origin_xmem_def_mb=7",
        "imported_origin_valloc_mb=8",
        "imported_origin_other_mb=9",
    ] {
        assert!(line.contains(expected), "missing {expected} in {line}");
    }
}

#[test]
fn rust_allocations_are_listed_by_size_class() {
    let mut inputs = LedgerInputs::default();
    inputs.rust_heap.bytes[7] = 200;
    inputs.rust_heap.blocks[7] = 2;
    inputs.rust_heap.bytes[13] = 5000;
    inputs.rust_heap.blocks[13] = 1;
    let summary = build_sample(0, &inputs).to_summary();
    assert_eq!(summary.values["rust_live_bytes"], 5200);
    assert_eq!(summary.values["rust_live_count"], 3);
    assert_eq!(summary.values["rust_c07_bytes"], 200);
    assert_eq!(summary.values["rust_c07_count"], 2);
    assert_eq!(summary.values["rust_c13_count"], 1);
    assert!(!summary.values.contains_key("rust_c08_count"));
}

#[test]
fn remap_pin_counters_report_without_affecting_unexplained() {
    const MIB: u64 = 1 << 20;
    let mut inputs = LedgerInputs::default();
    inputs.process.private_bytes = Some(100 * MIB);
    inputs.guest.remap_pinned_calls = 3;
    inputs.guest.remap_released_imports = 5;
    inputs.guest.remap_released_bytes = 64 * MIB;
    inputs.guest.remap_pin_refusals = 1;

    let sample = build_sample(0, &inputs);
    assert_eq!(sample.unexplained_bytes, Some(100 * MIB as i64));
    let line = sample.line();
    for field in [
        " remap_pinned_calls_count=3",
        " remap_released_imports_count=5",
        " remap_released_mb=64",
        " remap_pin_refusals_count=1",
    ] {
        assert!(line.contains(field), "{field}: {line}");
    }
    let values = sample.to_summary().values;
    assert_eq!(values["remap_pinned_calls_count"], 3);
    assert_eq!(values["remap_released_imports_count"], 5);
    assert_eq!(values["remap_released_bytes"], 64 * MIB);
    assert_eq!(values["remap_pin_refusals_count"], 1);
}
