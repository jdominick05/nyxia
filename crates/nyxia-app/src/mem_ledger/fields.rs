//! Turning the raw counters into named ledger values, `unexplained_bytes` and the stderr line.

use std::fmt::Write as _;

use gantry_host_api::HostMemoryStats;
use gantry_host_api::device::MemoryBudgetUsage;
use nyxia_d3d12::SessionHostResourceStats;
use nyxia_d3d12::mem_ledger::{D3d12MemorySnapshot, ShadowOriginWalk};
use nyxia_hle::GuestMemoryLedgerSnapshot;
use nyxia_os::SectionLedgerSnapshot;

use crate::boot_summary::MemoryLedgerSample;
use crate::perf_hud::{ProcessExtras, ProcessMemoryDetail};

/// Everything one sample is built from.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct LedgerInputs {
    pub(super) process: ProcessMemoryDetail,
    pub(super) extras: ProcessExtras,
    pub(super) vram: Option<MemoryBudgetUsage>,
    /// Allocations tracked by the host itself, when it reports them.
    pub(super) gpu: Option<HostMemoryStats>,
    pub(super) host: SessionHostResourceStats,
    pub(super) d3d12: D3d12MemorySnapshot,
    pub(super) guest: GuestMemoryLedgerSnapshot,
    pub(super) sections: SectionLedgerSnapshot,
    /// Live CPU shadow bytes of mapped buffers.
    pub(super) buffer_cpu_shadow_bytes: u64,
    /// What reading all of the above took.
    pub(super) sample_us: u64,
    /// Live Rust allocations by size class.
    pub(super) rust_heap: crate::alloc_stats::Snapshot,
}

/// A sample with its values in output order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct Sample {
    pub(super) t_ms: u64,
    pub(super) private_bytes: Option<u64>,
    pub(super) unexplained_bytes: Option<i64>,
    values: Vec<(String, u64)>,
}

impl Sample {
    pub(super) fn to_summary(&self) -> MemoryLedgerSample {
        MemoryLedgerSample {
            t_ms: self.t_ms,
            unexplained_bytes: self.unexplained_bytes,
            values: self.values.iter().cloned().collect(),
        }
    }

    /// The stderr line: byte values in MiB (`*_bytes` becomes `*_mb`), zero values left out.
    /// It opens with `commit_mb`, the private commit charge (which includes video memory the
    /// driver charges to the process), and `ram_mb`, the working set.
    pub(super) fn line(&self) -> String {
        let mut line = format!("[nyxia-mem] t_ms={}", self.t_ms);
        for (label, name) in [("commit_mb", "private_bytes"), ("ram_mb", "ws_bytes")] {
            if let Some((_, value)) = self.values.iter().find(|(n, _)| n == name) {
                let _ = write!(line, " {label}={}", value >> 20);
            }
        }
        if let Some(unexplained) = self.unexplained_bytes {
            let _ = write!(line, " unexplained_mb={}", unexplained / (1 << 20));
        }
        for (name, value) in &self.values {
            if *value == 0 {
                continue;
            }
            match name.strip_suffix("_bytes") {
                Some(stem) => {
                    let _ = write!(line, " {stem}_mb={}", value >> 20);
                }
                None => {
                    let _ = write!(line, " {name}={value}");
                }
            }
        }
        line
    }
}

/// Private commit minus the categories that count toward it.
///
/// Counted:
/// - guest private committed bytes (includes default-allocator `XMemAlloc`; excludes mapped
///   physical sections and external GPU-heap slabs),
/// - memory the host allocated from the driver (`gpu_allocated_bytes`). When the host does not
///   report it: host buffers, textures (an estimate), explicit heaps and descriptor heaps, less
///   reserved resources, which hold no memory. Windows charges process commit for video memory,
///   but the amount is driver-dependent and has not been verified here,
/// - retained texture baselines, buffer CPU shadows, pending bytecode and resolved SPIR-V.
///   Pending bytecode is taken as `pending_blob_unique_bytes`: pipelines holding equal bytecode
///   share one allocation,
/// - compressed copies of released SPIR-V that the shader cache does not own,
/// - shader cache modules in RAM: compressed payloads, and raw words no resolved pipeline shares.
///
/// Not counted, to avoid counting twice or counting memory that is not private commit: imported
/// guest memory (already guest committed), physical sections (section commit), and `ShadowArena`
/// (already in host buffers). Memory waiting to be freed (`pending_free_*`, `inline_tex_retired_*`,
/// `staging_*`) is still counted by the host totals.
fn unexplained(i: &LedgerInputs) -> Option<i64> {
    let private = i.process.private_bytes?;
    let host_gpu = i.gpu.map_or_else(
        || {
            i.host
                .allocated_buffers_live_bytes
                .saturating_add(i.host.live_texture_estimated_bytes)
                .saturating_add(i.host.live_heap_bytes)
                .saturating_add(i.host.descriptor_heaps_live_bytes)
                .saturating_sub(i.d3d12.resource_textures.reserved_bytes)
        },
        |gpu| gpu.total_gpu_allocated_bytes(),
    );
    let explained = [
        i.guest.private_committed_bytes,
        host_gpu,
        i.d3d12.texture_baseline_linear_bytes,
        i.d3d12.texture_baseline_tiled_bytes,
        i.buffer_cpu_shadow_bytes,
        i.d3d12.pending_blob_unique_bytes,
        i.d3d12.resolved_spirv_bytes,
        i.d3d12.spirv_release.private_compressed_bytes,
        i.d3d12.shader_cache.compressed_bytes,
        i.d3d12
            .shader_cache
            .raw_bytes
            .saturating_sub(i.d3d12.shader_cache.raw_in_resolved_spirv_bytes),
    ]
    .into_iter()
    .fold(0u64, u64::saturating_add);
    let clamp = |v: u64| i64::try_from(v).unwrap_or(i64::MAX);
    Some(clamp(private).saturating_sub(clamp(explained)))
}

/// Live Rust allocations: the totals and, for each size class in use, its own. Class `NN` holds
/// the blocks smaller than `2^NN` bytes and at least half that; class 31 holds everything from
/// `2^30` bytes up. Bytes and blocks are read one after the other while threads allocate, so a
/// class can show one without the other.
fn put_rust_heap(heap: &crate::alloc_stats::Snapshot, put: &mut impl FnMut(&str, u64)) {
    let count: u64 = heap.blocks.iter().sum();
    let bytes: u64 = heap.bytes.iter().sum();
    if count == 0 && bytes == 0 {
        return;
    }
    put("rust_live_bytes", bytes);
    put("rust_live_count", count);
    for (class, (&bytes, &blocks)) in heap.bytes.iter().zip(&heap.blocks).enumerate() {
        if blocks != 0 || bytes != 0 {
            put(&format!("rust_c{class:02}_bytes"), bytes);
            put(&format!("rust_c{class:02}_count"), blocks);
        }
    }
}

/// Allocations and object counts tracked by the host. Only `gpu_allocated_bytes` is a total; the
/// `gpu_image_*` and `gpu_buffer_*` sizes are part of it and imported memory is not.
fn put_gpu(gpu: &HostMemoryStats, put: &mut impl FnMut(&str, u64)) {
    put("gpu_allocated_bytes", gpu.total_gpu_allocated_bytes());
    for (kind, stats) in [
        ("device", &gpu.device),
        ("upload", &gpu.upload),
        ("readback", &gpu.readback),
        ("device_host", &gpu.device_host_coherent),
    ] {
        put(&format!("gpu_{kind}_block_count"), stats.block_count);
        put(&format!("gpu_{kind}_block_bytes"), stats.block_bytes);
        put(&format!("gpu_{kind}_used_bytes"), stats.used_bytes);
        put(
            &format!("gpu_{kind}_requested_bytes"),
            stats.bytes_requested,
        );
        put(&format!("gpu_{kind}_live_count"), stats.live_allocations);
    }
    for (name, value) in [
        ("gpu_placed_heap_count", gpu.dedicated_or_placed_heap_count),
        ("gpu_placed_heap_bytes", gpu.dedicated_or_placed_heap_bytes),
        ("gpu_image_count", gpu.live_image_count),
        (
            "gpu_image_required_bytes",
            gpu.live_image_requirements_bytes,
        ),
        ("gpu_buffer_count", gpu.live_buffer_count),
        (
            "gpu_buffer_required_bytes",
            gpu.live_buffer_requirements_bytes,
        ),
        (
            "gpu_buffer_staging_upload_bytes",
            gpu.staging_and_upload_buffer_bytes,
        ),
        ("gpu_imported_count", gpu.imported_host_count),
        ("gpu_imported_bytes", gpu.imported_host_bytes),
        ("gpu_shader_module_count", gpu.cached_shader_modules),
        (
            "gpu_shader_module_source_bytes",
            gpu.cached_shader_module_spirv_bytes,
        ),
        ("gpu_graphics_pipeline_count", gpu.live_graphics_pipelines),
        ("gpu_compute_pipeline_count", gpu.live_compute_pipelines),
        ("gpu_image_view_count", gpu.live_image_views),
        ("gpu_sampler_count", gpu.live_samplers),
    ] {
        put(name, value);
    }
}

pub(super) fn build_sample(t_ms: u64, i: &LedgerInputs) -> Sample {
    let mut values: Vec<(String, u64)> = Vec::with_capacity(200);
    let mut put = |name: &str, value: u64| values.push((name.to_owned(), value));
    let process = [
        ("private_bytes", i.process.private_bytes),
        ("ws_bytes", i.process.working_set_bytes),
        ("vram_bytes", i.vram.map(|v| v.device_local_usage)),
        ("vram_budget_bytes", i.vram.map(|v| v.device_local_budget)),
        ("peak_private_bytes", i.process.peak_private_bytes),
        ("peak_ws_bytes", i.process.peak_working_set_bytes),
        ("sys_available_bytes", i.process.system_available_bytes),
        ("commit_available_bytes", i.process.commit_available_bytes),
    ];
    for (name, value) in process {
        if let Some(value) = value {
            put(name, value);
        }
    }
    if let Some(gpu) = &i.gpu {
        put_gpu(gpu, &mut put);
        // Video memory the driver holds for itself: pipelines, command and descriptor pools.
        if let Some(vram) = i.vram {
            let ours = gpu
                .device
                .block_bytes
                .saturating_add(gpu.device_host_coherent.block_bytes)
                .saturating_add(gpu.dedicated_or_placed_heap_bytes);
            put(
                "vram_outside_allocations_bytes",
                vram.device_local_usage.saturating_sub(ours),
            );
        }
    }
    for (name, value) in [
        ("ledger_sample_us", Some(i.sample_us)),
        ("process_thread_count", i.extras.thread_count),
        (
            "process_heap_allocated_bytes",
            i.extras.heap_allocated_bytes,
        ),
        (
            "process_heap_committed_bytes",
            i.extras.heap_committed_bytes,
        ),
    ] {
        if let Some(value) = value {
            put(name, value);
        }
    }
    put_rust_heap(&i.rust_heap, &mut put);
    let arriving = nyxia_d3d12::resource::snapshot_arriving_levels();
    put("partial_levels_sent", arriving.sent_in_part);
    put("partial_levels_completed", arriving.completed);
    put("levels_sent_again", arriving.sent_again);
    put("levels_sent_again_grown", arriving.sent_again_grown);
    put("watch_turn_sends", arriving.turn_sends);
    put("watch_left_unreferred", arriving.left_unreferred);
    put("watch_found_referred", arriving.found_referred);
    put("watched_textures", arriving.watched_textures);
    put("watched_hashed_bytes", arriving.watched_hashed_bytes);
    put(
        "hashed_outside_turns_bytes",
        arriving.hashed_outside_turns_bytes,
    );

    let g = &i.guest;
    let d = &i.d3d12;
    let h = &i.host;
    let inline = &d.inline_textures;
    let overlap = &inline.overlap;
    let differs = &overlap.same_address_differs;
    let (cache, views, pending) = (&d.shader_cache, &d.views, &d.pending_free);
    let res = &d.resource_textures;
    for (name, value) in [
        ("guest_private_committed_bytes", g.private_committed_bytes),
        (
            "guest_xmem_graphics_committed_bytes",
            g.xmem_graphics_committed_bytes,
        ),
        (
            "guest_xmem_virtual_alloc_committed_bytes",
            g.xmem_virtual_alloc_committed_bytes,
        ),
        (
            "guest_virtual_alloc_committed_bytes",
            g.virtual_alloc_committed_bytes,
        ),
        (
            "guest_xmem_alloc_default_committed_bytes",
            g.xmem_alloc_default_committed_bytes,
        ),
        (
            "guest_mem_physical_committed_bytes",
            g.mem_physical_committed_bytes,
        ),
        ("section_committed_bytes", i.sections.committed_bytes),
        ("section_mapped_bytes", i.sections.mapped_bytes),
        ("imported_guest_bytes", d.imported_guest_bytes),
        ("imported_placed_bytes", d.imported_guest.placed_bytes),
        ("imported_uma_bytes", d.imported_guest.uma_bytes),
        ("imported_other_use_bytes", d.imported_guest.other_use_bytes),
        (
            "imported_origin_xmem_va_bytes",
            d.imported_guest.origin_xmem_va_bytes,
        ),
        (
            "imported_origin_mem_phys_bytes",
            d.imported_guest.origin_mem_phys_bytes,
        ),
        (
            "imported_origin_xmem_def_bytes",
            d.imported_guest.origin_xmem_def_bytes,
        ),
        (
            "imported_origin_valloc_bytes",
            d.imported_guest.origin_valloc_bytes,
        ),
        (
            "imported_origin_other_bytes",
            d.imported_guest.origin_other_bytes,
        ),
        (
            "import_pin_rejected_frees_count",
            g.import_pin_rejected_frees,
        ),
        ("import_pin_rejected_bytes", g.import_pin_rejected_bytes),
        ("other_pin_rejected_frees_count", g.other_pin_rejected_frees),
        ("other_pin_rejected_bytes", g.other_pin_rejected_bytes),
        ("remap_pinned_calls_count", g.remap_pinned_calls),
        ("remap_released_imports_count", g.remap_released_imports),
        ("remap_released_bytes", g.remap_released_bytes),
        ("remap_pin_refusals_count", g.remap_pin_refusals),
        ("host_buffer_bytes", h.allocated_buffers_live_bytes),
        (
            "host_texture_estimated_bytes",
            h.live_texture_estimated_bytes,
        ),
        ("host_heap_bytes", h.live_heap_bytes),
        (
            "host_descriptor_heap_estimated_bytes",
            h.descriptor_heaps_live_bytes,
        ),
        ("reserved_resource_bytes", res.reserved_bytes),
        ("buffer_cpu_shadow_bytes", i.buffer_cpu_shadow_bytes),
        (
            "texture_baseline_linear_bytes",
            d.texture_baseline_linear_bytes,
        ),
        (
            "texture_baseline_tiled_bytes",
            d.texture_baseline_tiled_bytes,
        ),
        ("pending_blob_bytes", d.pending_blob_bytes),
        ("pending_blob_unique_bytes", d.pending_blob_unique_bytes),
        ("resolved_spirv_bytes", d.resolved_spirv_bytes),
        ("spirv_released_words", d.spirv_release.released_words),
        ("spirv_reloaded_words", d.spirv_release.reloaded_words),
        ("spirv_reload_count", d.spirv_release.reload_count),
        ("spirv_reload_us", d.spirv_release.reload_us),
        ("spirv_release_us", d.spirv_release.release_us),
        (
            "spirv_private_compressed_bytes",
            d.spirv_release.private_compressed_bytes,
        ),
        ("spirv_decompress_count", d.spirv_decompress_count),
        ("spirv_decompress_us", d.spirv_decompress_us),
        ("inline_tex_count", inline.entries),
        ("inline_tex_distinct_va_count", inline.distinct_guest_va),
        ("inline_tex_estimated_bytes", inline.estimated_bytes),
        ("inline_tex_guest_range_bytes", inline.guest_range_bytes),
        ("inline_tex_guest_union_bytes", inline.guest_union_bytes),
        ("inline_tex_no_range_count", inline.without_guest_range),
        ("inline_tex_unbound_count", inline.unbound_entries),
        ("inline_tex_unbound_estimated_bytes", inline.unbound_bytes),
        (
            "inline_tex_unbound_unreadable_count",
            inline.unbound_unreadable_entries,
        ),
        (
            "inline_tex_unbound_unreadable_estimated_bytes",
            inline.unbound_unreadable_bytes,
        ),
        (
            "inline_tex_inside_resource_count",
            inline.inside_resource_entries,
        ),
        (
            "inline_tex_inside_resource_estimated_bytes",
            inline.inside_resource_bytes,
        ),
        ("inline_tex_linear_count", inline.linear_entries),
        ("inline_tex_linear_estimated_bytes", inline.linear_bytes),
        ("inline_tex_tiled_count", inline.tiled_entries),
        ("inline_tex_tiled_estimated_bytes", inline.tiled_bytes),
        ("inline_tex_uav_count", inline.unordered_access_entries),
        (
            "inline_tex_uav_estimated_bytes",
            inline.unordered_access_bytes,
        ),
        (
            "inline_tex_same_va_differs_dimension_count",
            differs.dimension,
        ),
        ("inline_tex_same_va_differs_width_count", differs.width),
        ("inline_tex_same_va_differs_height_count", differs.height),
        (
            "inline_tex_same_va_differs_depth_or_array_count",
            differs.depth_or_array,
        ),
        ("inline_tex_same_va_differs_mips_count", differs.mip_levels),
        ("inline_tex_same_va_differs_format_count", differs.format),
        ("inline_tex_same_va_differs_layout_count", differs.layout),
        (
            "inline_tex_same_va_differs_uav_count",
            differs.unordered_access,
        ),
        ("inline_tex_same_va_count", overlap.same_address.count),
        (
            "inline_tex_same_va_estimated_bytes",
            overlap.same_address.estimated_bytes,
        ),
        ("inline_tex_inside_count", overlap.inside.count),
        (
            "inline_tex_inside_estimated_bytes",
            overlap.inside.estimated_bytes,
        ),
        ("inline_tex_partial_count", overlap.partial.count),
        (
            "inline_tex_partial_estimated_bytes",
            overlap.partial.estimated_bytes,
        ),
        ("inline_tex_container_count", overlap.container.count),
        (
            "inline_tex_container_estimated_bytes",
            overlap.container.estimated_bytes,
        ),
        (
            "inline_tex_shareable_contained_count",
            overlap.shareable_contained.count,
        ),
        (
            "inline_tex_shareable_contained_estimated_bytes",
            overlap.shareable_contained.estimated_bytes,
        ),
        (
            "inline_tex_shareable_identical_count",
            overlap.shareable_identical.count,
        ),
        (
            "inline_tex_shareable_identical_estimated_bytes",
            overlap.shareable_identical.estimated_bytes,
        ),
        ("inline_tex_unreadable_count", inline.unreadable_entries),
        (
            "inline_tex_unreadable_estimated_bytes",
            inline.unreadable_bytes,
        ),
        ("shader_cache_module_count", cache.modules),
        ("shader_cache_compressed_bytes", cache.compressed_bytes),
        ("shader_cache_cold_bytes", cache.cold_bytes),
        ("shader_cache_raw_bytes", cache.raw_bytes),
        (
            "shader_cache_raw_in_resolved_spirv_bytes",
            cache.raw_in_resolved_spirv_bytes,
        ),
        ("pipeline_state_count", d.live_objects.pipeline_states),
        ("command_list_count", d.live_objects.command_lists),
        ("command_allocator_count", d.live_objects.command_allocators),
        ("host_texture_count", h.textures.live),
        ("host_image_view_count", h.live_image_views),
        ("xbox_inline_view_count", views.inline_live),
        ("xbox_inline_unindexed_view_count", views.inline_unindexed),
        ("xbox_inline_retired_view_count", views.inline_retired),
        ("resource_child_view_count", views.resource_child),
        ("desc_token_live_count", views.tokens_live),
        ("desc_token_texture_view_count", views.tokens_texture_view),
        ("desc_token_slot_count", views.token_slots),
        ("desc_token_refused_count", views.tokens_refused),
        ("desc_token_buffer_row_count", views.token_buffer_rows),
        ("pending_free_buffer_count", pending.buffers),
        ("pending_free_buffer_bytes", pending.buffer_bytes),
        ("pending_free_texture_count", pending.textures),
        (
            "pending_free_texture_estimated_bytes",
            pending.texture_bytes,
        ),
        ("pending_free_image_view_count", pending.image_views),
        ("inline_tex_retired_count", pending.inline_textures),
        (
            "inline_tex_retired_estimated_bytes",
            pending.inline_texture_bytes,
        ),
        ("staging_inflight_count", pending.staging_inflight),
        ("staging_inflight_bytes", pending.staging_inflight_bytes),
        ("staging_pooled_count", pending.staging_pooled),
        ("staging_pooled_bytes", pending.staging_pooled_bytes),
        ("res_tex_count", res.count),
        ("res_tex_render_target_count", res.render_target_count),
        ("res_tex_depth_count", res.depth_stencil_count),
        ("res_tex_uav_count", res.unordered_access_count),
        ("res_tex_sampled_only_count", res.sampled_only_count),
        ("res_tex_estimated_bytes", res.estimated_bytes),
        ("res_tex_guest_range_bytes", res.guest_range_bytes),
        ("res_tex_guest_union_bytes", res.guest_union_bytes),
        ("res_tex_no_range_count", res.without_guest_range),
        (
            "res_tex_render_target_estimated_bytes",
            res.render_target_bytes,
        ),
        ("res_tex_depth_estimated_bytes", res.depth_stencil_bytes),
        ("res_tex_uav_estimated_bytes", res.unordered_access_bytes),
        (
            "res_tex_sampled_only_estimated_bytes",
            res.sampled_only_bytes,
        ),
    ] {
        put(name, value);
    }

    let shadow: [(&str, &ShadowOriginWalk); 6] = [
        ("xmem_graphics", &d.shadow_arena.xmem_graphics),
        ("xmem_virtual_alloc", &d.shadow_arena.xmem_virtual_alloc),
        ("virtual_alloc", &d.shadow_arena.virtual_alloc),
        ("xmem_alloc_default", &d.shadow_arena.xmem_alloc_default),
        ("mem_physical", &d.shadow_arena.mem_physical),
        ("unknown", &d.shadow_arena.unknown),
    ];
    for (origin, walk) in shadow {
        for (suffix, value) in [
            ("slabs_count", walk.slabs),
            ("allocated_bytes", walk.allocated_bytes),
            ("owned_bytes", walk.shadow_owned_bytes),
            ("promoted_64k_bytes", walk.promoted_64k_bytes),
            ("promoted_2m_bytes", walk.promoted_2m_bytes),
        ] {
            put(&format!("shadow_{origin}_{suffix}"), value);
        }
    }

    Sample {
        t_ms,
        private_bytes: i.process.private_bytes,
        unexplained_bytes: unexplained(i),
        values,
    }
}
