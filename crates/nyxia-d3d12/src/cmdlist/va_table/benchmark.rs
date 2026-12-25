//! Deterministic benchmark comparing the production **sorted interval table (binary search)**
//! against a **2-level 64 KiB sparse page directory (O(1) 2-hop lookup)** across realistic
//! allocation and `UpdatePageMappingsX` fragmentation profiles.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::time::Instant;

use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::mock::MockHost;
use gantry_host_api::resource::{BufferDesc, BufferUsage, GpuAddress, MemoryClass};
use gantry_host_api::{BufferId, GpuResult, HostGpu};

use super::snapshot::build_va_table_snapshot_with_cap;
use super::{VA_TABLE_ENTRY_STRIDE_BYTES, VaLookupResult, VaTableSnapshot};
use crate::cmdlist::uma::BufferAddressRegistry;
use crate::exports::XboxPageMappingOp;

/// 64 KiB sparse page directory page size.
pub const PAGE_DIR_PAGE_BYTES: u64 = 64 * 1024;
/// L1 directory entries covering a 40-bit (1 TiB) guest VA space (`4096 * 256 MiB = 1 TiB`).
pub const PAGE_DIR_L1_ENTRIES: usize = 4096;
/// L2 page table entries per 256 MiB region (`4096 * 64 KiB = 256 MiB`).
pub const PAGE_DIR_L2_ENTRIES: usize = 4096;
/// Safe L2 leaf entry byte size (`host_bda: u64` + `valid_len: u64` preserving sub-page / placed
/// logical extent clamping and chunk boundaries).
pub const PAGE_DIR_L2_ENTRY_BYTES: usize = 16;
/// L1 root directory byte size (`4096 * 8 = 32 KiB`).
const PAGE_DIR_L1_BYTES: u64 = (PAGE_DIR_L1_ENTRIES * 8) as u64;
/// One populated L2 leaf table byte size (`4096 * 16 = 64 KiB`).
const PAGE_DIR_L2_TABLE_BYTES: u64 = (PAGE_DIR_L2_ENTRIES * PAGE_DIR_L2_ENTRY_BYTES) as u64;

/// Representative GPU L1 vector/scalar cache size (32 KiB, RDNA3 CU L1 / GL0).
pub const L1_CACHE_BYTES: u64 = 32 * 1024;
/// Conservative GPU L2 cache budget (256 KiB, integrated / minimal discrete).
pub const L2_CACHE_BYTES_CONSERVATIVE: u64 = 256 * 1024;
/// High-end discrete GPU L2 cache budget (4 MiB, RDNA3 L2).
pub const L2_CACHE_BYTES_RDNA3: u64 = 4 * 1024 * 1024;

/// Cache line width used to model distinct cache-line touches per lookup.
const CACHE_LINE_BYTES: u64 = 64;

/// Single L2 leaf entry in the benchmark 2-level 64 KiB sparse page directory (16 bytes).
///
/// Stores the in-page `(valid_start_off, valid_len)` window alongside `host_bda` so both
/// page-aligned and single sub-page intervals preserve exact bounds within a 64 KiB page.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PageDirL2Entry {
    host_bda: u64,
    valid_start_off: u32,
    valid_len: u32,
}

/// Reference 2-level 64 KiB sparse page directory over a 40-bit guest VA space.
///
/// - Level 1 (root): 4,096 entries × 8 bytes = 32 KiB (indexed by `(va >> 28) & 0xFFF`, covering
///   256 MiB per slot).
/// - Level 2 (demand-allocated per active 256 MiB slot): 4,096 entries × 16 bytes = 64 KiB
///   (indexed by `(va >> 16) & 0xFFF`, storing `(host_bda, valid_len)` so sub-page placed bounds
///   and chunk boundaries are preserved).
#[derive(Clone, Debug)]
pub struct TwoLevelPageDirectory {
    l2_tables: BTreeMap<usize, Vec<PageDirL2Entry>>,
    populated_pages: usize,
}

impl TwoLevelPageDirectory {
    /// Build a 2-level 64 KiB sparse page directory directly from a flattened [`VaTableSnapshot`].
    ///
    /// Note: each 16-byte L2 leaf slot models one contiguous `(valid_start_off, valid_len)`
    /// sub-range within a 64 KiB page; benchmark profiles place at most one interval per 64 KiB
    /// page (a fundamental page-table limitation that the interval table avoids naturally).
    #[must_use]
    pub fn build_from_snapshot(snapshot: &VaTableSnapshot) -> Self {
        let mut l2_tables: BTreeMap<usize, Vec<PageDirL2Entry>> = BTreeMap::new();
        let mut populated_pages = 0usize;

        for entry in &snapshot.entries {
            let start = entry.guest_va_start;
            let end = entry.guest_va_end();
            let mut page_va = start & !(PAGE_DIR_PAGE_BYTES - 1);
            while page_va < end {
                let page_end = page_va.saturating_add(PAGE_DIR_PAGE_BYTES);
                let vpn = page_va >> 16;
                let l1_idx = ((vpn >> 12) & 0xFFF) as usize;
                let l2_idx = (vpn & 0xFFF) as usize;
                let table = l2_tables
                    .entry(l1_idx)
                    .or_insert_with(|| vec![PageDirL2Entry::default(); PAGE_DIR_L2_ENTRIES]);

                let valid_start = start.max(page_va);
                let valid_end = end.min(page_end);
                if valid_end > valid_start {
                    let delta = valid_start - start;
                    if table[l2_idx].host_bda == 0 {
                        populated_pages += 1;
                    }
                    table[l2_idx] = PageDirL2Entry {
                        host_bda: entry.host_bda_start.saturating_add(delta),
                        valid_start_off: (valid_start - page_va) as u32,
                        valid_len: (valid_end - valid_start) as u32,
                    };
                }
                page_va = page_end;
            }
        }

        Self {
            l2_tables,
            populated_pages,
        }
    }

    /// Total GPU memory footprint in bytes (`32 KiB L1 + active_l2_tables * 64 KiB`).
    #[must_use]
    pub fn gpu_memory_bytes(&self) -> u64 {
        PAGE_DIR_L1_BYTES + (self.l2_tables.len() as u64) * PAGE_DIR_L2_TABLE_BYTES
    }

    /// Number of demand-allocated L2 leaf tables (each 64 KiB).
    #[must_use]
    pub fn active_l2_table_count(&self) -> usize {
        self.l2_tables.len()
    }

    /// Number of non-empty 64 KiB page entries populated across all L2 tables.
    #[must_use]
    pub fn populated_page_count(&self) -> usize {
        self.populated_pages
    }

    /// Perform an O(1) 2-hop lookup (`L1` -> `L2`), returning `(hit, dependent_hops)`.
    #[must_use]
    pub fn lookup(&self, guest_va: u64, access_bytes: u64) -> (bool, u32) {
        if guest_va == 0 || access_bytes == 0 {
            return (false, 0);
        }
        let vpn = guest_va >> 16;
        let l1_idx = ((vpn >> 12) & 0xFFF) as usize;
        // Hop 1: dependent global load of L1 directory pointer.
        let Some(l2) = self.l2_tables.get(&l1_idx) else {
            return (false, 1);
        };
        let l2_idx = (vpn & 0xFFF) as usize;
        // Hop 2: dependent global load of L2 leaf descriptor.
        let leaf = l2[l2_idx];
        if leaf.host_bda == 0 {
            return (false, 2);
        }
        let page_off = guest_va & (PAGE_DIR_PAGE_BYTES - 1);
        let start_off = u64::from(leaf.valid_start_off);
        let valid_len = u64::from(leaf.valid_len);
        let hit = page_off >= start_off
            && (page_off - start_off) < valid_len
            && access_bytes <= (valid_len - (page_off - start_off));
        (hit, 2)
    }
}

/// Synthetic allocation / fragmentation benchmark profile class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VaTableBenchProfileKind {
    /// Profile A: modest live intervals (64–512) with large contiguous heaps.
    ProfileAModestContiguous,
    /// Profile B: heavy fragmentation (4,096–16,384) + `UpdatePageMappingsX` 64 KiB sparse remaps.
    ProfileBHeavyFragmentation,
}

/// Configuration for one deterministic interval-vs-directory benchmark run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VaTableBenchProfile {
    /// Human-readable profile name.
    pub name: &'static str,
    /// Profile family classification.
    pub kind: VaTableBenchProfileKind,
    /// Number of direct buffer intervals to register.
    pub direct_intervals: usize,
    /// Number of large contiguous UMA heaps (64 MiB each) to register.
    pub large_heaps: usize,
    /// Number of 64 KiB `UpdatePageMappingsX` sparse page remaps to apply.
    pub sparse_remap_pages: usize,
    /// Number of deterministic lookup queries to evaluate per strategy.
    pub query_count: usize,
    /// Number of repeated CPU build passes for median latency stability.
    pub build_iterations: usize,
}

/// Measured metrics for one translation table representation on one profile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VaTableStrategyMetrics {
    /// Median CPU build time in microseconds.
    pub cpu_build_median_us: f64,
    /// GPU table memory footprint in bytes.
    pub gpu_memory_bytes: u64,
    /// Worst-case lookup hops / probes observed across all benchmark queries.
    pub worst_lookup_hops: u32,
    /// Mean lookup hops / probes across all benchmark queries.
    pub avg_lookup_hops: f64,
    /// Number of queries that hit a valid mapping.
    pub hit_count: usize,
    /// Number of queries that missed (routed to sentinel).
    pub miss_count: usize,
    /// Total 64-byte cache lines required to hold the entire table.
    pub total_cache_lines: u64,
    /// Fraction of the table fitting in 32 KiB L1 cache (`0.0..=1.0`).
    pub l1_32k_residency: f64,
    /// Fraction of the table fitting in conservative 256 KiB L2 cache (`0.0..=1.0`).
    pub l2_256k_residency: f64,
    /// Fraction of the table fitting in 4 MiB RDNA3 L2 cache (`0.0..=1.0`).
    pub l2_4m_residency: f64,
}

/// Side-by-side comparison report for one [`VaTableBenchProfile`].
#[derive(Clone, Debug)]
pub struct VaTableBenchReport {
    /// Profile specification.
    pub profile: VaTableBenchProfile,
    /// Final emitted non-overlapping interval count.
    pub emitted_intervals: usize,
    /// Active demand-allocated 64 KiB L2 page tables in the 2-level directory.
    pub page_dir_l2_tables: usize,
    /// Metrics for the production sorted interval table (binary search).
    pub interval_table: VaTableStrategyMetrics,
    /// Metrics for the 2-level 64 KiB sparse page directory.
    pub page_directory: VaTableStrategyMetrics,
}

/// Lightweight synthetic `HostGpu` backing deterministic benchmarks with large synthetic buffer
/// sizes (e.g. 64 MiB contiguous heaps) without allocating gigabytes of host RAM.
struct BenchSyntheticHost {
    inner: MockHost,
    features: Features,
    virtual_sizes: HashMap<BufferId, u64>,
    virtual_bdas: HashMap<BufferId, u64>,
}

impl BenchSyntheticHost {
    fn new(max_buffer_bytes: u64) -> Self {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.max_buffer_bytes = max_buffer_bytes;
        Self {
            inner,
            features,
            virtual_sizes: HashMap::new(),
            virtual_bdas: HashMap::new(),
        }
    }

    fn alloc_synthetic(&mut self, logical_size: u64, bda: u64) -> BufferId {
        let id = self
            .inner
            .create_buffer(
                &BufferDesc::new(
                    256,
                    BufferUsage {
                        shader_read: true,
                        ..BufferUsage::default()
                    },
                )
                .in_memory(MemoryClass::Device),
            )
            .expect("mock synthetic buffer");
        self.virtual_sizes.insert(id, logical_size);
        self.virtual_bdas.insert(id, bda);
        id
    }
}

impl HostGpu for BenchSyntheticHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
    }
    fn features(&self) -> &Features {
        &self.features
    }
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_buffer(desc)
    }
    fn destroy_buffer(&self, id: BufferId) {
        self.inner.destroy_buffer(id);
    }
    fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
        let mut desc = self.inner.buffer_desc(id)?;
        if let Some(&sz) = self.virtual_sizes.get(&id) {
            desc.size = sz;
        }
        Ok(desc)
    }
    fn buffer_address(&self, id: BufferId) -> GpuResult<GpuAddress> {
        if let Some(&bda) = self.virtual_bdas.get(&id) {
            return Ok(bda);
        }
        self.inner.buffer_address(id)
    }
    fn map_buffer(
        &self,
        id: BufferId,
        offset: u64,
        size: u64,
    ) -> GpuResult<gantry_host_api::MappedRange<'_>> {
        self.inner.map_buffer(id, offset, size)
    }
    fn unmap_buffer(&self, range: gantry_host_api::MappedRange<'_>) {
        self.inner.unmap_buffer(range);
    }
    fn create_texture(
        &self,
        desc: &gantry_host_api::resource::TextureDesc,
    ) -> GpuResult<gantry_host_api::TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, id: gantry_host_api::TextureId) {
        self.inner.destroy_texture(id);
    }
    fn texture_desc(
        &self,
        id: gantry_host_api::TextureId,
    ) -> GpuResult<gantry_host_api::resource::TextureDesc> {
        self.inner.texture_desc(id)
    }
    fn create_texture_view(
        &self,
        desc: &gantry_host_api::resource::TextureViewDesc,
    ) -> GpuResult<gantry_host_api::TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, id: gantry_host_api::TextureViewId) {
        self.inner.destroy_texture_view(id);
    }
    fn create_descriptor_heap(
        &self,
        desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
    ) -> GpuResult<gantry_host_api::DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, id: gantry_host_api::DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(id);
    }
    fn write_descriptors(
        &self,
        heap: gantry_host_api::DescriptorHeapId,
        first: u32,
        descriptors: &[gantry_host_api::descriptor::Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
    }
    fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn copy_descriptors(
        &self,
        copies: &[gantry_host_api::descriptor::DescriptorCopy],
    ) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn create_root_signature(
        &self,
        desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
    ) -> GpuResult<gantry_host_api::RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, id: gantry_host_api::RootSignatureId) {
        self.inner.destroy_root_signature(id);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
    ) -> GpuResult<gantry_host_api::GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, id: gantry_host_api::GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(id);
    }
    fn create_compute_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
    ) -> GpuResult<gantry_host_api::ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, id: gantry_host_api::ComputePipelineId) {
        self.inner.destroy_compute_pipeline(id);
    }
    fn create_command_list(
        &self,
        kind: gantry_host_api::command::CommandListKind,
    ) -> GpuResult<gantry_host_api::CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, id: gantry_host_api::CommandListId) {
        self.inner.destroy_command_list(id);
    }
    fn begin_command_list(&self, cmd: gantry_host_api::CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(cmd)
    }
    fn end_command_list(&self, cmd: gantry_host_api::CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(cmd)
    }
    fn reset_command_list(&self, cmd: gantry_host_api::CommandListId) -> GpuResult<()> {
        self.inner.reset_command_list(cmd)
    }
    fn barriers(
        &self,
        cmd: gantry_host_api::CommandListId,
        barriers: &[gantry_host_api::command::Barrier],
    ) -> GpuResult<()> {
        self.inner.barriers(cmd, barriers)
    }
    fn copy_buffer(
        &self,
        cmd: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferCopy,
    ) -> GpuResult<()> {
        self.inner.copy_buffer(cmd, copy)
    }
    fn copy_texture(
        &self,
        cmd: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::TextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture(cmd, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        cmd: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_buffer_to_texture(cmd, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        cmd: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture_to_buffer(cmd, copy)
    }
    fn clear_render_target(
        &self,
        cmd: gantry_host_api::CommandListId,
        view: gantry_host_api::TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(cmd, view, color)
    }
    fn clear_depth_stencil(
        &self,
        cmd: gantry_host_api::CommandListId,
        view: gantry_host_api::TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(cmd, view, depth, stencil)
    }
    fn begin_render_pass(
        &self,
        cmd: gantry_host_api::CommandListId,
        desc: &gantry_host_api::command::RenderPassDesc<'_>,
    ) -> GpuResult<()> {
        self.inner.begin_render_pass(cmd, desc)
    }
    fn end_render_pass(&self, cmd: gantry_host_api::CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(cmd)
    }
    fn set_viewports(
        &self,
        cmd: gantry_host_api::CommandListId,
        viewports: &[gantry_host_api::command::Viewport],
    ) -> GpuResult<()> {
        self.inner.set_viewports(cmd, viewports)
    }
    fn set_scissors(
        &self,
        cmd: gantry_host_api::CommandListId,
        scissors: &[gantry_host_api::command::ScissorRect],
    ) -> GpuResult<()> {
        self.inner.set_scissors(cmd, scissors)
    }
    fn bind_graphics_pipeline(
        &self,
        cmd: gantry_host_api::CommandListId,
        pipeline: gantry_host_api::GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_graphics_pipeline(cmd, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        cmd: gantry_host_api::CommandListId,
        pipeline: gantry_host_api::ComputePipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_compute_pipeline(cmd, pipeline)
    }
    fn set_root_constants(
        &self,
        cmd: gantry_host_api::CommandListId,
        constants: gantry_host_api::command::RootConstants<'_>,
    ) -> GpuResult<()> {
        self.inner.set_root_constants(cmd, constants)
    }
    fn set_root_descriptor(
        &self,
        cmd: gantry_host_api::CommandListId,
        desc: gantry_host_api::command::RootDescriptor,
    ) -> GpuResult<()> {
        self.inner.set_root_descriptor(cmd, desc)
    }
    fn set_descriptor_table(
        &self,
        cmd: gantry_host_api::CommandListId,
        table: gantry_host_api::command::DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.inner.set_descriptor_table(cmd, table)
    }
    fn set_vertex_buffers(
        &self,
        cmd: gantry_host_api::CommandListId,
        first_slot: u32,
        views: &[gantry_host_api::command::VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(cmd, first_slot, views)
    }
    fn set_index_buffer(
        &self,
        cmd: gantry_host_api::CommandListId,
        view: gantry_host_api::command::IndexBufferView,
    ) -> GpuResult<()> {
        self.inner.set_index_buffer(cmd, view)
    }
    fn draw(
        &self,
        cmd: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DrawArgs,
    ) -> GpuResult<()> {
        self.inner.draw(cmd, args)
    }
    fn draw_indexed(
        &self,
        cmd: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DrawIndexedArgs,
    ) -> GpuResult<()> {
        self.inner.draw_indexed(cmd, args)
    }
    fn dispatch(
        &self,
        cmd: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DispatchArgs,
    ) -> GpuResult<()> {
        self.inner.dispatch(cmd, args)
    }
    fn create_fence(&self, initial: u64) -> GpuResult<gantry_host_api::FenceId> {
        self.inner.create_fence(initial)
    }
    fn destroy_fence(&self, id: gantry_host_api::FenceId) {
        self.inner.destroy_fence(id);
    }
    fn fence_value(&self, id: gantry_host_api::FenceId) -> GpuResult<u64> {
        self.inner.fence_value(id)
    }
    fn wait_fence(
        &self,
        id: gantry_host_api::FenceId,
        value: u64,
        timeout_ns: Option<u64>,
    ) -> GpuResult<()> {
        self.inner.wait_fence(id, value, timeout_ns)
    }
    fn submit(&self, desc: &gantry_host_api::command::SubmitDesc<'_>) -> GpuResult<()> {
        self.inner.submit(desc)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.inner.wait_idle()
    }
    fn create_swapchain(
        &self,
        desc: &gantry_host_api::swapchain::SwapchainDesc,
    ) -> GpuResult<gantry_host_api::SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, id: gantry_host_api::SwapchainId) {
        self.inner.destroy_swapchain(id);
    }
    fn swapchain_info(
        &self,
        id: gantry_host_api::SwapchainId,
    ) -> GpuResult<gantry_host_api::SwapchainInfo> {
        self.inner.swapchain_info(id)
    }
    fn acquire_next_image(
        &self,
        id: gantry_host_api::SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
        self.inner.acquire_next_image(id, timeout_ns)
    }
    fn present(
        &self,
        id: gantry_host_api::SwapchainId,
        image: gantry_host_api::swapchain::AcquiredImage,
    ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
        self.inner.present(id, image)
    }
    fn resize_swapchain(
        &self,
        id: gantry_host_api::SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<gantry_host_api::SwapchainInfo> {
        self.inner.resize_swapchain(id, width, height)
    }
}

#[inline]
fn residency_fraction(footprint_bytes: u64, cache_bytes: u64) -> f64 {
    if footprint_bytes == 0 {
        return 1.0;
    }
    (cache_bytes as f64 / footprint_bytes as f64).min(1.0)
}

fn median_us(samples_ns: &mut [u64]) -> f64 {
    if samples_ns.is_empty() {
        return 0.0;
    }
    samples_ns.sort_unstable();
    let mid = samples_ns.len() / 2;
    if samples_ns.len() % 2 == 1 {
        samples_ns[mid] as f64 / 1_000.0
    } else {
        (samples_ns[mid - 1] as f64 + samples_ns[mid] as f64) / 2_000.0
    }
}

/// Deterministic splitmix64 PRNG so benchmark profiles and queries are 100% reproducible.
#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Run one deterministic benchmark comparing the sorted interval table vs. the 2-level 64 KiB
/// sparse page directory for `profile`.
#[must_use]
pub fn run_va_table_benchmark(profile: VaTableBenchProfile) -> VaTableBenchReport {
    const TWO_GIB: u64 = 2 * 1024 * 1024 * 1024;
    const HEAP_SIZE: u64 = 64 * 1024 * 1024; // 64 MiB contiguous UMA heaps
    const SMALL_BUF_SIZE: u64 = 64 * 1024; // 64 KiB aligned buffer blocks
    const ARENA_STRIDE: u64 = 256 * 1024 * 1024; // 256 MiB per L1 directory slot

    let mut host = BenchSyntheticHost::new(TWO_GIB);
    let registry = BufferAddressRegistry::default();
    let mut query_vas: Vec<u64> = Vec::with_capacity(profile.query_count);

    // 1. Register large contiguous UMA heaps spaced across distinct 256 MiB arenas.
    let mut heap_va = 0x10_0000_0000u64;
    let mut host_bda = 0x40_0000_0000u64;
    for _ in 0..profile.large_heaps {
        let id = host.alloc_synthetic(HEAP_SIZE, host_bda);
        registry.insert_uma_slab(heap_va, HEAP_SIZE, id);
        heap_va += ARENA_STRIDE;
        host_bda += HEAP_SIZE;
    }

    // 2. Register direct fragmented intervals with realistic gaps so they don't collapse.
    let mut direct_va = 0x40_0000_0000u64;
    let stride = if profile.kind == VaTableBenchProfileKind::ProfileBHeavyFragmentation {
        // Spread fragmented allocations across multiple 256 MiB arenas with 64 KiB gaps.
        2 * PAGE_DIR_PAGE_BYTES
    } else {
        4 * PAGE_DIR_PAGE_BYTES
    };
    for i in 0..profile.direct_intervals {
        let id = host.alloc_synthetic(SMALL_BUF_SIZE, host_bda);
        registry.insert(direct_va, SMALL_BUF_SIZE, id);
        if i % 8 == 0 {
            let _ = registry.insert_placed_extent(direct_va, SMALL_BUF_SIZE);
        }
        direct_va += stride;
        host_bda += SMALL_BUF_SIZE;
    }

    // 3. Apply `UpdatePageMappingsX` non-contiguous 64 KiB sparse remaps backed by a backing pool.
    if profile.sparse_remap_pages > 0 {
        let pool_bytes = (profile.sparse_remap_pages as u64).max(16) * PAGE_DIR_PAGE_BYTES;
        let pool_va = 0x80_0000_0000u64;
        let pool_id = host.alloc_synthetic(pool_bytes, host_bda);
        registry.insert_uma_slab(pool_va, pool_bytes, pool_id);

        let sparse_dest_base = 0xC0_0000_0000u64;
        let mut ops = Vec::with_capacity(profile.sparse_remap_pages);
        for p in 0..profile.sparse_remap_pages {
            // Permute backing pages via coprime stride so consecutive destination pages are
            // strictly non-contiguous in the backing pool (worst-case sparse fragmentation).
            let backing_page = ((p * 7919) + 13) % profile.sparse_remap_pages;
            ops.push(XboxPageMappingOp::Map {
                dest_va: sparse_dest_base + (p as u64) * PAGE_DIR_PAGE_BYTES,
                backing_va: pool_va + (backing_page as u64) * PAGE_DIR_PAGE_BYTES,
                byte_len: PAGE_DIR_PAGE_BYTES,
            });
        }
        registry.apply_page_mapping_ops(&ops);
    }

    // 4. Measure CPU snapshot build latency for the sorted interval table.
    let iters = profile.build_iterations.max(1);
    let mut iv_build_ns = Vec::with_capacity(iters);
    let mut snapshot = None;
    for iter in 0..iters {
        let t0 = Instant::now();
        let snap = build_va_table_snapshot_with_cap(&registry, &host, (iter + 1) as u64, TWO_GIB);
        let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        iv_build_ns.push(ns);
        snapshot = Some(snap);
    }
    let snapshot = snapshot.expect("at least one iteration");

    // 5. Measure end-to-end CPU build latency for the 2-level 64 KiB sparse page directory
    //    (flattening `BufferAddressRegistry` + populating L1/L2 tables for an apples-to-apples
    //    comparison against the sorted interval table).
    let mut pd_build_ns = Vec::with_capacity(iters);
    let mut page_dir = None;
    for iter in 0..iters {
        let t0 = Instant::now();
        let snap = build_va_table_snapshot_with_cap(&registry, &host, (iter + 1) as u64, TWO_GIB);
        let pd = TwoLevelPageDirectory::build_from_snapshot(&snap);
        let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        pd_build_ns.push(ns);
        page_dir = Some(pd);
    }
    let page_dir = page_dir.expect("at least one iteration");

    // 6. Generate a deterministic mix of 75% mapped hits and 25% unmapped/straddling misses.
    let mut rng = 0x5EED_9330_1234_5678u64 ^ (profile.direct_intervals as u64);
    let n_entries = snapshot.entries.len();
    for q in 0..profile.query_count {
        let r = splitmix64(&mut rng);
        if n_entries > 0 && q % 4 != 3 {
            let entry = snapshot.entries[(r as usize) % n_entries];
            let max_off = entry.byte_len.saturating_sub(16).max(1);
            let off = ((r >> 16) % max_off) & !0xFu64;
            query_vas.push(entry.guest_va_start + off);
        } else {
            // Unmapped gap / OOB address within 40-bit VA space.
            let unmapped = 0xF0_0000_0000u64 + ((r & 0x0FFF_FFF0) << 4);
            query_vas.push(unmapped);
        }
    }

    // 7. Evaluate deterministic lookup hops for both structures.
    let mut iv_worst = 0u32;
    let mut iv_total_hops = 0u64;
    let mut iv_hits = 0usize;
    let mut iv_misses = 0usize;
    for &va in &query_vas {
        match snapshot.lookup_guest_va(va, 16) {
            VaLookupResult::Hit { probes, .. } => {
                iv_hits += 1;
                iv_worst = iv_worst.max(probes);
                iv_total_hops += u64::from(probes);
            }
            VaLookupResult::Miss { probes } => {
                iv_misses += 1;
                iv_worst = iv_worst.max(probes);
                iv_total_hops += u64::from(probes);
            }
        }
    }

    let mut pd_worst = 0u32;
    let mut pd_total_hops = 0u64;
    let mut pd_hits = 0usize;
    let mut pd_misses = 0usize;
    for &va in &query_vas {
        let (hit, hops) = page_dir.lookup(va, 16);
        if hit {
            pd_hits += 1;
        } else {
            pd_misses += 1;
        }
        pd_worst = pd_worst.max(hops);
        pd_total_hops += u64::from(hops);
    }

    let q_denom = query_vas.len().max(1) as f64;
    let iv_bytes = (snapshot.entries.len().max(1) as u64) * u64::from(VA_TABLE_ENTRY_STRIDE_BYTES);
    let pd_bytes = page_dir.gpu_memory_bytes();

    VaTableBenchReport {
        profile,
        emitted_intervals: snapshot.entries.len(),
        page_dir_l2_tables: page_dir.active_l2_table_count(),
        interval_table: VaTableStrategyMetrics {
            cpu_build_median_us: median_us(&mut iv_build_ns),
            gpu_memory_bytes: iv_bytes,
            worst_lookup_hops: iv_worst,
            avg_lookup_hops: iv_total_hops as f64 / q_denom,
            hit_count: iv_hits,
            miss_count: iv_misses,
            total_cache_lines: iv_bytes.div_ceil(CACHE_LINE_BYTES),
            l1_32k_residency: residency_fraction(iv_bytes, L1_CACHE_BYTES),
            l2_256k_residency: residency_fraction(iv_bytes, L2_CACHE_BYTES_CONSERVATIVE),
            l2_4m_residency: residency_fraction(iv_bytes, L2_CACHE_BYTES_RDNA3),
        },
        page_directory: VaTableStrategyMetrics {
            cpu_build_median_us: median_us(&mut pd_build_ns),
            gpu_memory_bytes: pd_bytes,
            worst_lookup_hops: pd_worst,
            avg_lookup_hops: pd_total_hops as f64 / q_denom,
            hit_count: pd_hits,
            miss_count: pd_misses,
            total_cache_lines: pd_bytes.div_ceil(CACHE_LINE_BYTES),
            l1_32k_residency: residency_fraction(pd_bytes, L1_CACHE_BYTES),
            l2_256k_residency: residency_fraction(pd_bytes, L2_CACHE_BYTES_CONSERVATIVE),
            l2_4m_residency: residency_fraction(pd_bytes, L2_CACHE_BYTES_RDNA3),
        },
    }
}

/// Run the canonical 4-profile benchmark suite spanning Profile A (64 & 512 intervals + large
/// contiguous heaps) and Profile B (4,096 & 16,384 fragmented intervals + `UpdatePageMappingsX`
/// 64 KiB sparse remaps).
#[must_use]
pub fn run_va_table_benchmark_suite() -> Vec<VaTableBenchReport> {
    let profiles = [
        VaTableBenchProfile {
            name: "Profile A-64 (modest + 4x64MiB heaps)",
            kind: VaTableBenchProfileKind::ProfileAModestContiguous,
            direct_intervals: 60,
            large_heaps: 4,
            sparse_remap_pages: 0,
            query_count: 8_192,
            build_iterations: 7,
        },
        VaTableBenchProfile {
            name: "Profile A-512 (modest + 8x64MiB heaps)",
            kind: VaTableBenchProfileKind::ProfileAModestContiguous,
            direct_intervals: 504,
            large_heaps: 8,
            sparse_remap_pages: 0,
            query_count: 8_192,
            build_iterations: 7,
        },
        VaTableBenchProfile {
            name: "Profile B-4096 (frag + 1024 sparse remaps)",
            kind: VaTableBenchProfileKind::ProfileBHeavyFragmentation,
            direct_intervals: 3_072,
            large_heaps: 4,
            sparse_remap_pages: 1_024,
            query_count: 8_192,
            build_iterations: 5,
        },
        VaTableBenchProfile {
            name: "Profile B-16384 (heavy frag + 4096 sparse remaps)",
            kind: VaTableBenchProfileKind::ProfileBHeavyFragmentation,
            direct_intervals: 12_288,
            large_heaps: 8,
            sparse_remap_pages: 4_096,
            query_count: 8_192,
            build_iterations: 3,
        },
    ];
    profiles.into_iter().map(run_va_table_benchmark).collect()
}

/// Format benchmark reports into a clean Markdown table for PR reports and diagnostics.
#[must_use]
pub fn format_benchmark_markdown_table(reports: &[VaTableBenchReport]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        &mut out,
        "| Profile | Emitted Intervals | Interval Build (us) | PageDir Build (us) | Interval Footprint | PageDir Footprint (L2s) | Interval Hops (avg/max) | PageDir Hops (avg/max) | Interval L1/L2(256K)/L2(4M) | PageDir L1/L2(256K)/L2(4M) |"
    );
    let _ = writeln!(
        &mut out,
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    );
    for r in reports {
        let iv = r.interval_table;
        let pd = r.page_directory;
        let _ = writeln!(
            &mut out,
            "| {} | {} | {:.1} | {:.1} | {:.1} KiB | {:.1} KiB ({}) | {:.2} / {} | {:.2} / {} | {:.0}% / {:.0}% / {:.0}% | {:.0}% / {:.0}% / {:.0}% |",
            r.profile.name,
            r.emitted_intervals,
            iv.cpu_build_median_us,
            pd.cpu_build_median_us,
            iv.gpu_memory_bytes as f64 / 1024.0,
            pd.gpu_memory_bytes as f64 / 1024.0,
            r.page_dir_l2_tables,
            iv.avg_lookup_hops,
            iv.worst_lookup_hops,
            pd.avg_lookup_hops,
            pd.worst_lookup_hops,
            iv.l1_32k_residency * 100.0,
            iv.l2_256k_residency * 100.0,
            iv.l2_4m_residency * 100.0,
            pd.l1_32k_residency * 100.0,
            pd.l2_256k_residency * 100.0,
            pd.l2_4m_residency * 100.0,
        );
    }
    out
}
