use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use crate::native_surface::{
    NativePresentStatus, NativeWindowTarget, present_mode_candidates_for_cap,
};
use anyhow::Result;
use gantry_host_api::swapchain::PresentMode;
use gantry_host_api::{GpuError, HostGpu};
use nyxia_d3d12::{
    BackingAlias, BackingAliasResolver, D3D12RuntimeContext, EventSignalerCallback, FrameSink,
    GuestAllocationOrigin, GuestAllocationOriginQueryCallback, GuestAllocationOutcome,
    GuestLogicalExtent, GuestLogicalExtentQueryCallback, GuestLogicalExtentSource, GuestMemoryPin,
    GuestMemoryPinner, GuestResourceAllocator, GuestVirtualAllocation, NativeSwapchainPresenter,
    SessionHostGpu, VirtualAllocationQueryCallback, WeakPinReleaser, WeakSparseAliasClearer,
    XboxPageMappingOp, XboxPageMappingOutcome, XboxVirtualMemoryMapper,
};
use nyxia_hle::kernel::{
    BackingAlias as HleBackingAlias, PhysicalPageMappingOp, PhysicalPageMappingOutcome,
};
use nyxia_hle::{
    GuestLogicalExtentSource as HleGuestLogicalExtentSource, KernelContext,
    VirtualAllocationOrigin as HleVirtualAllocationOrigin, XMemTitleHookAllocOutcome,
    xmem_alloc_through_title_hooks, xmem_free_guest,
};

use crate::upscale::FrameCapMode;

/// Adapt `KernelContext`'s read-only XMem logical-extent lookup to the `nyxia-d3d12` callback.
pub(crate) fn kernel_guest_logical_extent_query(
    kernel: &Arc<KernelContext>,
) -> GuestLogicalExtentQueryCallback {
    let kernel = Arc::clone(kernel);
    Arc::new(move |addr: usize| {
        kernel
            .query_guest_logical_extent(addr)
            .map(|ext| GuestLogicalExtent {
                source: match ext.source {
                    HleGuestLogicalExtentSource::XMemAlloc => GuestLogicalExtentSource::XMemAlloc,
                    HleGuestLogicalExtentSource::XMemMapping => {
                        GuestLogicalExtentSource::XMemMapping
                    }
                },
                remaining_bytes: ext.remaining_bytes,
            })
    })
}

/// Adapt `KernelContext`'s tracked guest virtual allocations to the `nyxia-d3d12` query callback.
pub(crate) fn kernel_virtual_allocation_query(
    kernel: &Arc<KernelContext>,
) -> VirtualAllocationQueryCallback {
    let kernel = Arc::clone(kernel);
    Arc::new(move |addr: usize| {
        kernel
            .query_virtual_allocation(addr)
            .map(|info| GuestVirtualAllocation {
                allocation_base: info.allocation_base,
                allocation_size: info.allocation_size,
                region_base: info.region_base,
                region_size: info.region_size,
                committed: info.committed,
                protection: info.protection,
                is_physical: info.is_physical,
            })
    })
}

struct KernelGuestResourceAllocator {
    kernel: Arc<KernelContext>,
}

impl GuestResourceAllocator for KernelGuestResourceAllocator {
    fn allocate(&self, size: usize, attributes: u64) -> GuestAllocationOutcome {
        match xmem_alloc_through_title_hooks(&self.kernel, size, attributes) {
            XMemTitleHookAllocOutcome::Absent => GuestAllocationOutcome::Skipped,
            XMemTitleHookAllocOutcome::Allocated(address) => {
                GuestAllocationOutcome::Allocated(address)
            }
            XMemTitleHookAllocOutcome::Failed => GuestAllocationOutcome::Failed,
        }
    }

    fn free(&self, address: usize, attributes: u64) {
        xmem_free_guest(&self.kernel, address as *mut c_void, attributes);
    }
}

/// Adapt `KernelContext`'s guest `XMem` title hooks to the `nyxia-d3d12` committed-resource
/// allocator interface.
pub(crate) fn kernel_guest_resource_allocator(
    kernel: &Arc<KernelContext>,
) -> Arc<dyn GuestResourceAllocator> {
    Arc::new(KernelGuestResourceAllocator {
        kernel: Arc::clone(kernel),
    })
}

struct KernelGuestMemoryPin(#[allow(dead_code)] nyxia_hle::kernel::VirtualRangePin);

impl GuestMemoryPin for KernelGuestMemoryPin {}

struct KernelGuestMemoryPinBatch(#[allow(dead_code)] nyxia_hle::kernel::VirtualRangePinBatch);

impl GuestMemoryPin for KernelGuestMemoryPinBatch {}

struct KernelGuestMemoryPinner {
    kernel: Arc<KernelContext>,
}

impl GuestMemoryPinner for KernelGuestMemoryPinner {
    fn pin_readable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        self.kernel
            .pin_virtual_range(addr, size)
            .map(|pin| Box::new(KernelGuestMemoryPin(pin)) as Box<dyn GuestMemoryPin>)
    }

    fn pin_import_readable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        self.kernel
            .pin_virtual_range_for_import(addr, size)
            .map(|pin| Box::new(KernelGuestMemoryPin(pin)) as Box<dyn GuestMemoryPin>)
    }

    fn pin_writable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        self.kernel
            .pin_virtual_range_writable(addr, size)
            .map(|pin| Box::new(KernelGuestMemoryPin(pin)) as Box<dyn GuestMemoryPin>)
    }

    fn query_and_pin_readable_runs(
        &self,
        range_start: usize,
        range_end: usize,
        align_base: usize,
        align_step: usize,
        max_steps: usize,
    ) -> Option<Vec<nyxia_d3d12::exports::PinnedReadableRun>> {
        Some(
            self.kernel
                .query_and_pin_readable_runs(
                    range_start,
                    range_end,
                    align_base,
                    align_step,
                    max_steps,
                )
                .into_iter()
                .map(|(addr, len, pin)| {
                    (
                        addr,
                        len,
                        Box::new(KernelGuestMemoryPin(pin)) as Box<dyn GuestMemoryPin>,
                    )
                })
                .collect(),
        )
    }

    fn pin_readable_batch(
        &self,
        ranges: &[(usize, usize)],
    ) -> Option<(Box<dyn GuestMemoryPin>, Vec<bool>)> {
        let (batch, valid) = self.kernel.pin_virtual_ranges_readable(ranges);
        Some((
            Box::new(KernelGuestMemoryPinBatch(batch)) as Box<dyn GuestMemoryPin>,
            valid,
        ))
    }
}

/// Adapt `KernelContext`'s tracked guest virtual-memory pinning to the `nyxia-d3d12` pinner
/// interface gating zero-copy host buffer imports.
pub(crate) fn kernel_guest_memory_pinner(
    kernel: &Arc<KernelContext>,
) -> Arc<dyn GuestMemoryPinner> {
    Arc::new(KernelGuestMemoryPinner {
        kernel: Arc::clone(kernel),
    })
}

struct KernelXboxVirtualMemoryMapper {
    kernel: Arc<KernelContext>,
}

impl KernelXboxVirtualMemoryMapper {
    fn to_hle_ops(ops: &[XboxPageMappingOp]) -> Vec<PhysicalPageMappingOp> {
        ops.iter()
            .map(|&op| match op {
                XboxPageMappingOp::Map {
                    dest_va,
                    backing_va,
                    byte_len,
                } => PhysicalPageMappingOp::Map {
                    dest_va,
                    backing_va,
                    byte_len,
                },
                XboxPageMappingOp::Unmap { dest_va, byte_len } => {
                    PhysicalPageMappingOp::Unmap { dest_va, byte_len }
                }
            })
            .collect()
    }
}

impl XboxVirtualMemoryMapper for KernelXboxVirtualMemoryMapper {
    fn register_pin_releaser(&self, releaser: WeakPinReleaser) {
        self.kernel.add_guest_pin_releaser(releaser);
    }

    fn register_sparse_alias_clearer(&self, clearer: WeakSparseAliasClearer) {
        self.kernel.add_guest_sparse_alias_clearer(clearer);
    }

    fn apply_page_mappings(&self, ops: &[XboxPageMappingOp]) -> bool {
        let hle_ops = Self::to_hle_ops(ops);
        self.kernel.apply_xbox_page_mappings(&hle_ops)
    }

    fn apply_page_mappings_attempt(
        &self,
        ops: &[XboxPageMappingOp],
        is_final_attempt: bool,
    ) -> XboxPageMappingOutcome {
        let hle_ops = Self::to_hle_ops(ops);
        match self
            .kernel
            .apply_xbox_page_mappings_attempt(&hle_ops, is_final_attempt)
        {
            PhysicalPageMappingOutcome::Applied => XboxPageMappingOutcome::Applied,
            PhysicalPageMappingOutcome::OverlappingPin => XboxPageMappingOutcome::OverlappingPin,
            PhysicalPageMappingOutcome::Failed => XboxPageMappingOutcome::Failed,
        }
    }
}

/// Adapt `KernelContext`'s per-context physical-page aliasing to Xbox `ID3D12CommandQueue`
/// slot `31` (`+0xF8`).
pub(crate) fn kernel_xbox_virtual_memory_mapper(
    kernel: &Arc<KernelContext>,
) -> Arc<dyn XboxVirtualMemoryMapper> {
    Arc::new(KernelXboxVirtualMemoryMapper {
        kernel: Arc::clone(kernel),
    })
}

/// Adapt `KernelContext`'s live `UpdatePageMappingsX` backing-VA alias table to the
/// `nyxia-d3d12` backing-alias resolver callback.
pub(crate) fn kernel_backing_alias_resolver(kernel: &Arc<KernelContext>) -> BackingAliasResolver {
    let kernel = Arc::clone(kernel);
    Arc::new(
        move |va: u64, size: u64| match kernel.resolve_backing_alias(va, size) {
            HleBackingAlias::NotAliased => BackingAlias::NotAliased,
            HleBackingAlias::ContiguousBacking { backing_va } => {
                BackingAlias::ContiguousBacking { backing_va }
            }
            HleBackingAlias::NonContiguousOrUnmapped => BackingAlias::NonContiguousOrUnmapped,
        },
    )
}

/// Adapt `KernelContext`'s tracked guest virtual-allocation origin to the `nyxia-d3d12`
/// `ShadowArena` origin-telemetry query callback.
pub(crate) fn kernel_allocation_origin_query(
    kernel: &Arc<KernelContext>,
) -> GuestAllocationOriginQueryCallback {
    let kernel = Arc::clone(kernel);
    Arc::new(move |addr: usize| {
        kernel
            .query_virtual_allocation(addr)
            .map(|info| match info.origin {
                HleVirtualAllocationOrigin::XMemGraphics => GuestAllocationOrigin::XMemGraphics,
                HleVirtualAllocationOrigin::XMemVirtualAlloc => {
                    GuestAllocationOrigin::XMemVirtualAlloc
                }
                HleVirtualAllocationOrigin::VirtualAlloc => GuestAllocationOrigin::VirtualAlloc,
                HleVirtualAllocationOrigin::XMemAllocDefault => {
                    GuestAllocationOrigin::XMemAllocDefault
                }
                HleVirtualAllocationOrigin::MemPhysical => GuestAllocationOrigin::MemPhysical,
            })
    })
}

struct D3d12RebarRetirementHook {
    d3d_ctx: Weak<D3D12RuntimeContext>,
}

impl super::rebar::DeferredRetirementHook for D3d12RebarRetirementHook {
    fn current_retire_epoch(&self) -> u64 {
        u64::MAX
    }

    fn completed_epoch(&self) -> u64 {
        0
    }

    fn try_retire_buffer(&self, buffer_id: gantry_host_api::BufferId, size: u64) -> bool {
        self.d3d_ctx
            .upgrade()
            .is_some_and(|ctx| ctx.retire_rebar_buffer_on_live_devices(buffer_id, size))
    }

    fn flush_on_unaccepted_retire(&self) -> bool {
        true
    }
}

/// Wire a live [`super::rebar::RebarGpuHeapAllocator`] into `d3d_ctx` (direct slab resolver) and
/// attach `d3d_ctx`'s weak live-device timeline reaper hook onto `rebar_alloc`.
///
/// Must be called on the **final** `Arc<D3D12RuntimeContext>` (after all `with_*` builders) and
/// before `d3d_ctx.enter()` / D3D12 device creation so the resolver snapshot and weak hook stay live.
pub(crate) fn install_rebar_context_wiring(
    d3d_ctx: &Arc<D3D12RuntimeContext>,
    rebar_alloc: &Arc<super::rebar::RebarGpuHeapAllocator>,
) {
    d3d_ctx.set_rebar_resolver(Some(rebar_alloc.backing_resolver()));
    let _ = rebar_alloc.set_retirement_hook(Arc::new(D3d12RebarRetirementHook {
        d3d_ctx: Arc::downgrade(d3d_ctx),
    }));
}

pub(crate) struct DStorageWriteNotifierGuard {
    generation: u64,
}

impl Drop for DStorageWriteNotifierGuard {
    fn drop(&mut self) {
        nyxia_hle::dstorage::clear_dstorage_guest_write_notifier_if_generation(self.generation);
    }
}

/// Wire DirectStorage guest-memory write completions into `d3d_ctx`'s live devices so overlapping
/// textures and `GuestVaSync` buffers re-verify immediately on the next submission.
pub(crate) fn install_dstorage_write_notifier(
    d3d_ctx: &Arc<D3D12RuntimeContext>,
) -> DStorageWriteNotifierGuard {
    let weak_ctx = Arc::downgrade(d3d_ctx);
    let generation = nyxia_hle::dstorage::set_dstorage_guest_write_notifier(Some(Arc::new(
        move |guest_va: u64, byte_len: usize| {
            if let Some(ctx) = weak_ctx.upgrade() {
                ctx.notify_guest_write_range(guest_va, byte_len);
            }
        },
    )));
    DStorageWriteNotifierGuard { generation }
}

struct OsWatchedBufferMemory {
    memory: Arc<dyn nyxia_os::HostMemory>,
    page_watch: Arc<dyn nyxia_os::PageWatch>,
    region: Option<nyxia_os::VirtualRegion>,
    handle: Option<nyxia_os::WatchHandle>,
}

impl nyxia_d3d12::exports::WatchedBufferMemory for OsWatchedBufferMemory {
    fn base_addr(&self) -> usize {
        self.region
            .as_ref()
            .map_or(0, nyxia_os::VirtualRegion::base)
    }

    fn capacity(&self) -> usize {
        self.region
            .as_ref()
            .map_or(0, nyxia_os::VirtualRegion::size)
    }

    fn page_size(&self) -> usize {
        self.memory.page_size()
    }

    fn poll_dirty_pages(&self, reset: bool) -> nyxia_d3d12::exports::DirtyPagePoll {
        let Some(handle) = self.handle.as_ref() else {
            return nyxia_d3d12::exports::DirtyPagePoll::Overflow;
        };
        match self.page_watch.poll_dirty_pages(handle, reset) {
            Ok(pages) => nyxia_d3d12::exports::DirtyPagePoll::Pages(pages),
            Err(_) => nyxia_d3d12::exports::DirtyPagePoll::Overflow,
        }
    }

    fn reset_dirty_pages(&self) {
        if let Some(handle) = self.handle.as_ref() {
            let _ = self.page_watch.reset_dirty_pages(handle);
        }
    }
}

impl Drop for OsWatchedBufferMemory {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = self.page_watch.unregister_watch(handle);
        }
        if let Some(region) = self.region.take() {
            let _ = self.memory.free(region);
        }
    }
}

/// OS write-watch dirty-page tracker shared across both CLI probes and interactive sessions.
pub(crate) struct OsDirtyPageTracker {
    memory: Arc<dyn nyxia_os::HostMemory>,
    page_watch: Arc<dyn nyxia_os::PageWatch>,
}

impl OsDirtyPageTracker {
    pub(crate) fn default_platform() -> Arc<Self> {
        Arc::new(Self {
            memory: Arc::from(nyxia_os::default_memory()),
            page_watch: Arc::from(nyxia_os::default_page_watch()),
        })
    }
}

impl nyxia_d3d12::exports::DirtyPageTracker for OsDirtyPageTracker {
    fn allocate_watched(
        &self,
        min_size: usize,
    ) -> Option<Box<dyn nyxia_d3d12::exports::WatchedBufferMemory>> {
        if min_size == 0 {
            return None;
        }
        let gran = self
            .memory
            .allocation_granularity()
            .max(nyxia_os::ALLOCATION_GRANULARITY);
        let rem = min_size % gran;
        let alloc_size = if rem == 0 {
            min_size
        } else {
            min_size.checked_add(gran - rem)?
        };
        let region = self.memory.reserve_watched(alloc_size, 0).ok()?;
        if self
            .memory
            .commit(
                &region,
                0,
                alloc_size,
                nyxia_os::MemoryProtection::ReadWrite,
            )
            .is_err()
        {
            let _ = self.memory.free(region);
            return None;
        }
        let Ok(handle) = self.page_watch.register_watch(&region, None) else {
            let _ = self.memory.free(region);
            return None;
        };
        if self.page_watch.reset_dirty_pages(&handle).is_err() {
            let _ = self.page_watch.unregister_watch(handle);
            let _ = self.memory.free(region);
            return None;
        }
        Some(Box::new(OsWatchedBufferMemory {
            memory: Arc::clone(&self.memory),
            page_watch: Arc::clone(&self.page_watch),
            region: Some(region),
            handle: Some(handle),
        }))
    }
}

/// Build a D3D12 runtime context with the guest virtual-allocation query, the HLE-backed
/// committed-resource guest allocator, the guest virtual-memory pinner, the Xbox
/// virtual-memory page mapper, the live backing-VA alias resolver, the allocation-origin
/// telemetry query, and the OS dirty-page write-watch tracker installed.
pub(crate) fn build_d3d12_runtime_context(
    host: Arc<dyn HostGpu>,
    frame_sink: Arc<FrameSink>,
    event_signaler: Option<EventSignalerCallback>,
    kernel: &Arc<KernelContext>,
) -> Arc<D3D12RuntimeContext> {
    D3D12RuntimeContext::new(host, frame_sink, event_signaler)
        .with_virtual_allocation_query(kernel_virtual_allocation_query(kernel))
        .with_guest_logical_extent_query(kernel_guest_logical_extent_query(kernel))
        .with_guest_resource_allocator(kernel_guest_resource_allocator(kernel))
        .with_guest_memory_pinner(kernel_guest_memory_pinner(kernel))
        .with_xbox_virtual_memory_mapper(kernel_xbox_virtual_memory_mapper(kernel))
        .with_backing_alias_resolver(kernel_backing_alias_resolver(kernel))
        .with_allocation_origin_query(kernel_allocation_origin_query(kernel))
        .with_dirty_page_tracker(OsDirtyPageTracker::default_platform())
}

pub(super) struct TempDir(PathBuf);

impl TempDir {
    pub(super) fn new(prefix: &str) -> Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("nyxia-rt-{prefix}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    pub(super) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(super) struct NativePresentWiring {
    pub(super) target: Arc<Mutex<Option<NativeWindowTarget>>>,
    pub(super) presenter_slot: Arc<Mutex<Option<Weak<NativeSwapchainPresenter>>>>,
    pub(super) presenter_dropped: Arc<AtomicBool>,
    pub(super) attached_flag: Arc<AtomicBool>,
    pub(super) fallback_slot: Arc<Mutex<Option<NativePresentStatus>>>,
}

/// Thin `HostGpu` forwarding wrapper held by `NativeSwapchainPresenter`.
///
/// It reports the inner host's features, so it has to forward every method: one left to the
/// trait default refuses a call its own features advertise. A test compares it against
/// `SessionHostGpu`.
///
/// Rust drops struct fields strictly **after** `Drop::drop` returns, so setting `dropped` in
/// `TrackedPresenterHost::drop` guarantees `destroy_swapchain` has fully completed before the
/// reaper thread revokes [`SessionHostGpu`] — eliminating the `Weak::strong_count() == 0` race.
pub(super) struct TrackedPresenterHost {
    pub(super) inner: Arc<SessionHostGpu>,
    pub(super) dropped: Arc<AtomicBool>,
}

impl Drop for TrackedPresenterHost {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::Release);
    }
}

impl HostGpu for TrackedPresenterHost {
    fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
        self.inner.device_info()
    }
    fn features(&self) -> &gantry_host_api::device::Features {
        self.inner.features()
    }
    fn memory_budget_usage(&self) -> Option<gantry_host_api::device::MemoryBudgetUsage> {
        self.inner.memory_budget_usage()
    }
    fn memory_stats(&self) -> Option<gantry_host_api::HostMemoryStats> {
        self.inner.memory_stats()
    }
    fn create_buffer(
        &self,
        desc: &gantry_host_api::resource::BufferDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::BufferId> {
        self.inner.create_buffer(desc)
    }
    fn destroy_buffer(&self, buffer: gantry_host_api::BufferId) {
        self.inner.destroy_buffer(buffer);
    }
    fn buffer_desc(
        &self,
        buffer: gantry_host_api::BufferId,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::BufferDesc> {
        self.inner.buffer_desc(buffer)
    }
    fn buffer_address(
        &self,
        buffer: gantry_host_api::BufferId,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::GpuAddress> {
        self.inner.buffer_address(buffer)
    }
    fn buffer_host_ptr(
        &self,
        buffer: gantry_host_api::BufferId,
    ) -> gantry_host_api::GpuResult<*mut u8> {
        self.inner.buffer_host_ptr(buffer)
    }
    fn map_buffer(
        &self,
        buffer: gantry_host_api::BufferId,
        offset: u64,
        size: u64,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::MappedRange<'_>> {
        self.inner.map_buffer(buffer, offset, size)
    }
    fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
        self.inner.unmap_buffer(range);
    }
    fn create_texture(
        &self,
        desc: &gantry_host_api::resource::TextureDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, texture: gantry_host_api::TextureId) {
        self.inner.destroy_texture(texture);
    }
    fn texture_desc(
        &self,
        texture: gantry_host_api::TextureId,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::TextureDesc> {
        self.inner.texture_desc(texture)
    }
    fn create_texture_view(
        &self,
        desc: &gantry_host_api::resource::TextureViewDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, view: gantry_host_api::TextureViewId) {
        self.inner.destroy_texture_view(view);
    }
    fn create_descriptor_heap(
        &self,
        desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, heap: gantry_host_api::DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap);
    }
    fn write_descriptors(
        &self,
        heap: gantry_host_api::DescriptorHeapId,
        first: u32,
        descriptors: &[gantry_host_api::descriptor::Descriptor],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
    }
    fn write_descriptor_runs(
        &self,
        heap: gantry_host_api::DescriptorHeapId,
        runs: &[(u32, &[gantry_host_api::descriptor::Descriptor])],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.write_descriptor_runs(heap, runs)
    }
    fn copy_descriptors(
        &self,
        copies: &[gantry_host_api::descriptor::DescriptorCopy],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(
        &self,
        desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, signature: gantry_host_api::RootSignatureId) {
        self.inner.destroy_root_signature(signature);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, pipeline: gantry_host_api::GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_compute_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, pipeline: gantry_host_api::ComputePipelineId) {
        self.inner.destroy_compute_pipeline(pipeline);
    }
    fn create_command_list(
        &self,
        kind: gantry_host_api::command::CommandListKind,
    ) -> gantry_host_api::GpuResult<gantry_host_api::CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, list: gantry_host_api::CommandListId) {
        self.inner.destroy_command_list(list);
    }
    fn begin_command_list(
        &self,
        list: gantry_host_api::CommandListId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.begin_command_list(list)
    }
    fn end_command_list(
        &self,
        list: gantry_host_api::CommandListId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.end_command_list(list)
    }
    fn reset_command_list(
        &self,
        list: gantry_host_api::CommandListId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.reset_command_list(list)
    }
    fn barriers(
        &self,
        list: gantry_host_api::CommandListId,
        barriers: &[gantry_host_api::command::Barrier],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.barriers(list, barriers)
    }
    // The presenter records this whenever `features().global_barriers` is true. Without the
    // forwarder the trait default refused it, which switched the GPU overlay compositor off.
    fn global_barriers(
        &self,
        list: gantry_host_api::CommandListId,
        barriers: &[gantry_host_api::execution::GlobalBarrier],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.global_barriers(list, barriers)
    }
    fn copy_buffer(
        &self,
        list: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_buffer(list, copy)
    }
    fn copy_texture(
        &self,
        list: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::TextureCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_texture(list, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        list: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferTextureCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_buffer_to_texture(list, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        list: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferTextureCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_texture_to_buffer(list, copy)
    }
    fn clear_render_target(
        &self,
        list: gantry_host_api::CommandListId,
        view: gantry_host_api::TextureViewId,
        color: [f32; 4],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.clear_render_target(list, view, color)
    }
    fn clear_depth_stencil(
        &self,
        list: gantry_host_api::CommandListId,
        view: gantry_host_api::TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.clear_depth_stencil(list, view, depth, stencil)
    }
    fn begin_render_pass(
        &self,
        list: gantry_host_api::CommandListId,
        desc: &gantry_host_api::command::RenderPassDesc<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(
        &self,
        list: gantry_host_api::CommandListId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.end_render_pass(list)
    }
    fn set_viewports(
        &self,
        list: gantry_host_api::CommandListId,
        viewports: &[gantry_host_api::command::Viewport],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(
        &self,
        list: gantry_host_api::CommandListId,
        scissors: &[gantry_host_api::command::ScissorRect],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_scissors(list, scissors)
    }
    fn bind_graphics_pipeline(
        &self,
        list: gantry_host_api::CommandListId,
        pipeline: gantry_host_api::GraphicsPipelineId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.bind_graphics_pipeline(list, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        list: gantry_host_api::CommandListId,
        pipeline: gantry_host_api::ComputePipelineId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.bind_compute_pipeline(list, pipeline)
    }
    fn set_root_constants(
        &self,
        list: gantry_host_api::CommandListId,
        constants: gantry_host_api::command::RootConstants<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_root_constants(list, constants)
    }
    fn set_root_descriptor(
        &self,
        list: gantry_host_api::CommandListId,
        descriptor: gantry_host_api::command::RootDescriptor,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_root_descriptor(list, descriptor)
    }
    fn set_descriptor_table(
        &self,
        list: gantry_host_api::CommandListId,
        table: gantry_host_api::command::DescriptorTable<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_descriptor_table(list, table)
    }
    fn set_vertex_buffers(
        &self,
        list: gantry_host_api::CommandListId,
        first_slot: u32,
        views: &[gantry_host_api::command::VertexBufferView],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_vertex_buffers(list, first_slot, views)
    }
    fn set_index_buffer(
        &self,
        list: gantry_host_api::CommandListId,
        view: gantry_host_api::command::IndexBufferView,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_index_buffer(list, view)
    }
    fn draw(
        &self,
        list: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DrawArgs,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.draw(list, args)
    }
    fn draw_indexed(
        &self,
        list: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DrawIndexedArgs,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.draw_indexed(list, args)
    }
    fn dispatch(
        &self,
        list: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DispatchArgs,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.dispatch(list, args)
    }
    fn create_fence(
        &self,
        initial_value: u64,
    ) -> gantry_host_api::GpuResult<gantry_host_api::FenceId> {
        self.inner.create_fence(initial_value)
    }
    fn destroy_fence(&self, fence: gantry_host_api::FenceId) {
        self.inner.destroy_fence(fence);
    }
    fn fence_value(&self, fence: gantry_host_api::FenceId) -> gantry_host_api::GpuResult<u64> {
        self.inner.fence_value(fence)
    }
    fn submit(
        &self,
        desc: &gantry_host_api::command::SubmitDesc<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.submit(desc)
    }
    fn wait_fence(
        &self,
        fence: gantry_host_api::FenceId,
        value: u64,
        timeout_ns: Option<u64>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.wait_fence(fence, value, timeout_ns)
    }
    fn signal_fence(
        &self,
        fence: gantry_host_api::FenceId,
        value: u64,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.signal_fence(fence, value)
    }
    fn wait_idle(&self) -> gantry_host_api::GpuResult<()> {
        self.inner.wait_idle()
    }
    fn create_swapchain(
        &self,
        desc: &gantry_host_api::swapchain::SwapchainDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
        self.inner.destroy_swapchain(swapchain);
    }
    fn swapchain_info(
        &self,
        swapchain: gantry_host_api::SwapchainId,
    ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.swapchain_info(swapchain)
    }
    fn acquire_next_image(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        timeout_ns: Option<u64>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::AcquiredImage> {
        self.inner.acquire_next_image(swapchain, timeout_ns)
    }
    fn present(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        image: gantry_host_api::swapchain::AcquiredImage,
    ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::PresentResult> {
        self.inner.present(swapchain, image)
    }
    fn resize_swapchain(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        width: u32,
        height: u32,
    ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.resize_swapchain(swapchain, width, height)
    }
    fn create_query_heap(
        &self,
        desc: &gantry_host_api::query::QueryHeapDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::QueryHeapId> {
        self.inner.create_query_heap(desc)
    }
    fn destroy_query_heap(&self, heap: gantry_host_api::QueryHeapId) {
        self.inner.destroy_query_heap(heap);
    }
    fn reset_queries(
        &self,
        list: gantry_host_api::CommandListId,
        range: gantry_host_api::query::QueryRange,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.reset_queries(list, range)
    }
    fn begin_query(
        &self,
        list: gantry_host_api::CommandListId,
        heap: gantry_host_api::QueryHeapId,
        index: u32,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.begin_query(list, heap, index)
    }
    fn end_query(
        &self,
        list: gantry_host_api::CommandListId,
        heap: gantry_host_api::QueryHeapId,
        index: u32,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.end_query(list, heap, index)
    }
    fn resolve_queries(
        &self,
        list: gantry_host_api::CommandListId,
        range: gantry_host_api::query::QueryRange,
        destination: gantry_host_api::resource::GpuAddress,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.resolve_queries(list, range, destination)
    }
    fn write_timestamp(
        &self,
        list: gantry_host_api::CommandListId,
        heap: gantry_host_api::QueryHeapId,
        index: u32,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.write_timestamp(list, heap, index)
    }
    fn draw_indirect(
        &self,
        list: gantry_host_api::CommandListId,
        args: gantry_host_api::command::IndirectArgs,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.draw_indirect(list, args)
    }
    fn draw_indexed_indirect(
        &self,
        list: gantry_host_api::CommandListId,
        args: gantry_host_api::command::IndirectArgs,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.draw_indexed_indirect(list, args)
    }
    fn dispatch_indirect(
        &self,
        list: gantry_host_api::CommandListId,
        address: gantry_host_api::resource::GpuAddress,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.dispatch_indirect(list, address)
    }
    fn create_mesh_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::MeshPipelineDesc<'_>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::GraphicsPipelineId> {
        self.inner.create_mesh_pipeline(desc)
    }
    fn draw_mesh_tasks(
        &self,
        list: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DispatchArgs,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.draw_mesh_tasks(list, args)
    }
    fn create_mesh_pipeline_ex(
        &self,
        desc: &gantry_host_api::pipeline::MeshPipelineDescEx<'_>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::GraphicsPipelineId> {
        self.inner.create_mesh_pipeline_ex(desc)
    }
    fn draw_mesh_tasks_indirect(
        &self,
        list: gantry_host_api::CommandListId,
        args: gantry_host_api::command::IndirectArgs,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.draw_mesh_tasks_indirect(list, args)
    }
    fn create_reserved_buffer(
        &self,
        desc: &gantry_host_api::resource::BufferDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::BufferId> {
        self.inner.create_reserved_buffer(desc)
    }
    fn create_reserved_texture(
        &self,
        desc: &gantry_host_api::resource::TextureDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::TextureId> {
        self.inner.create_reserved_texture(desc)
    }
    fn create_tile_pool(
        &self,
        desc: &gantry_host_api::sparse::TilePoolDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::TilePoolId> {
        self.inner.create_tile_pool(desc)
    }
    fn destroy_tile_pool(&self, pool: gantry_host_api::TilePoolId) {
        self.inner.destroy_tile_pool(pool)
    }
    fn update_tile_mappings(
        &self,
        mappings: &[gantry_host_api::sparse::TileMapping],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.update_tile_mappings(mappings)
    }
    fn copy_memory(
        &self,
        list: gantry_host_api::CommandListId,
        copy: gantry_host_api::execution::MemoryCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_memory(list, copy)
    }
    fn write_value(
        &self,
        list: gantry_host_api::CommandListId,
        write: gantry_host_api::execution::ValueWrite,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.write_value(list, write)
    }
    fn wait_value(
        &self,
        list: gantry_host_api::CommandListId,
        wait: gantry_host_api::execution::ValueWait,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.wait_value(list, wait)
    }
    fn clear_depth_stencil_planes(
        &self,
        list: gantry_host_api::CommandListId,
        view: gantry_host_api::TextureViewId,
        depth: Option<f32>,
        stencil: Option<u8>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner
            .clear_depth_stencil_planes(list, view, depth, stencil)
    }
    fn create_root_signature_ex(
        &self,
        desc: &gantry_host_api::pipeline::RootSignatureDescEx<'_>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::RootSignatureId> {
        self.inner.create_root_signature_ex(desc)
    }
    fn set_descriptor_heaps(
        &self,
        list: gantry_host_api::CommandListId,
        heaps: &[gantry_host_api::DescriptorHeapId],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_descriptor_heaps(list, heaps)
    }
    fn set_stencil_reference(
        &self,
        list: gantry_host_api::CommandListId,
        reference: u32,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_stencil_reference(list, reference)
    }
    fn set_blend_factor(
        &self,
        list: gantry_host_api::CommandListId,
        factor: [f32; 4],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_blend_factor(list, factor)
    }
    fn set_depth_bounds(
        &self,
        list: gantry_host_api::CommandListId,
        min_depth: f32,
        max_depth: f32,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_depth_bounds(list, min_depth, max_depth)
    }
    fn create_graphics_pipeline_ex(
        &self,
        desc: &gantry_host_api::pipeline::GraphicsPipelineDescEx<'_>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::GraphicsPipelineId> {
        self.inner.create_graphics_pipeline_ex(desc)
    }
    fn begin_render_pass_ex(
        &self,
        list: gantry_host_api::CommandListId,
        desc: &gantry_host_api::command::RenderPassDescEx<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.begin_render_pass_ex(list, desc)
    }
    fn dispatch_indirect_ex(
        &self,
        list: gantry_host_api::CommandListId,
        args: gantry_host_api::command::IndirectArgs,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.dispatch_indirect_ex(list, args)
    }
    fn host_memory_import_alignment(&self) -> Option<u64> {
        self.inner.host_memory_import_alignment()
    }
    unsafe fn import_host_buffer(
        &self,
        desc: &gantry_host_api::resource::BufferDesc,
        host_ptr: usize,
    ) -> gantry_host_api::GpuResult<gantry_host_api::BufferId> {
        // SAFETY: the caller upholds the trait contract, forwarded unchanged.
        unsafe { self.inner.import_host_buffer(desc, host_ptr) }
    }
    fn buffer_memory_requirements(
        &self,
        desc: &gantry_host_api::resource::BufferDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::MemoryRequirements> {
        self.inner.buffer_memory_requirements(desc)
    }
    fn texture_memory_requirements(
        &self,
        desc: &gantry_host_api::resource::TextureDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::MemoryRequirements> {
        self.inner.texture_memory_requirements(desc)
    }
    fn create_heap(
        &self,
        desc: &gantry_host_api::resource::MemoryHeapDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::HeapId> {
        self.inner.create_heap(desc)
    }
    fn destroy_heap(&self, heap: gantry_host_api::HeapId) {
        self.inner.destroy_heap(heap)
    }
    fn create_placed_buffer(
        &self,
        heap: gantry_host_api::HeapId,
        offset: u64,
        desc: &gantry_host_api::resource::BufferDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::BufferId> {
        self.inner.create_placed_buffer(heap, offset, desc)
    }
    fn create_placed_texture(
        &self,
        heap: gantry_host_api::HeapId,
        offset: u64,
        desc: &gantry_host_api::resource::TextureDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::TextureId> {
        self.inner.create_placed_texture(heap, offset, desc)
    }
    fn resolve_texture(
        &self,
        list: gantry_host_api::CommandListId,
        resolve: &gantry_host_api::command::TextureResolve,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.resolve_texture(list, resolve)
    }
    fn fill_buffer(
        &self,
        list: gantry_host_api::CommandListId,
        fill: &gantry_host_api::command::BufferFill,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.fill_buffer(list, fill)
    }
    fn clear_color_texture(
        &self,
        list: gantry_host_api::CommandListId,
        texture: gantry_host_api::TextureId,
        subresource: gantry_host_api::resource::SubresourceRange,
        color: gantry_host_api::command::ClearColor,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner
            .clear_color_texture(list, texture, subresource, color)
    }
}

/// Try creating a [`NativeSwapchainPresenter`] using the ordered `PresentMode` candidates for
/// `frame_cap`, retrying only on `GpuError::Unsupported("present mode")`.
pub(super) fn try_create_native_presenter(
    host: Arc<dyn HostGpu>,
    target: NativeWindowTarget,
    frame_cap: FrameCapMode,
) -> std::result::Result<(Arc<NativeSwapchainPresenter>, PresentMode), GpuError> {
    let mut last_err = GpuError::Unsupported("present mode");
    let width = target.initial_width.max(1);
    let height = target.initial_height.max(1);
    let surface = target.to_surface_target();
    for &mode in present_mode_candidates_for_cap(frame_cap) {
        match NativeSwapchainPresenter::new(Arc::clone(&host), surface, width, height, mode) {
            Ok(presenter) => return Ok((Arc::new(presenter), mode)),
            Err(err @ GpuError::Unsupported("present mode")) => {
                last_err = err;
            }
            Err(err) => return Err(err),
        }
    }
    Err(last_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, MemoryClass, ResourceState as GpuResourceState,
    };
    use nyxia_d3d12::resource::{ResourceHandle, UploadTracker, new_resource};
    use nyxia_d3d12::types::{
        D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, DXGI_FORMAT_UNKNOWN,
        DXGI_SAMPLE_DESC,
    };

    #[test]
    fn build_d3d12_runtime_context_installs_os_dirty_page_tracker_and_skips_clean_submit() {
        use nyxia_d3d12::exports::DirtyPagePoll;

        let tmp = TempDir::new("dirty-tracker-ctx").expect("temp dir");
        let vfs: Arc<dyn nyxia_vfs::TitleVfs> =
            Arc::new(nyxia_vfs::LooseDirVfs::open(tmp.path()).expect("open vfs"));
        let mem: Arc<dyn nyxia_os::HostMemory> = Arc::from(nyxia_os::default_memory());
        let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(nyxia_os::default_clock());
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let kernel = Arc::new(KernelContext::new(vfs, mem, clock));
        let ctx = build_d3d12_runtime_context(
            Arc::clone(&host),
            Arc::new(FrameSink::new()),
            None,
            &kernel,
        );
        let dirty_tracker = ctx
            .dirty_page_tracker()
            .expect("build_d3d12_runtime_context must install OsDirtyPageTracker");

        const BUF_SIZE: usize = 64 * 1024;
        let tracker = UploadTracker::with_dirty_page_tracker(Some(Arc::clone(&dirty_tracker)));
        let buf_id = host
            .create_buffer(
                &BufferDesc::new(
                    BUF_SIZE as u64,
                    BufferUsage {
                        constant: true,
                        ..BufferUsage::default()
                    },
                )
                .in_memory(MemoryClass::Upload)
                .starting_in(GpuResourceState::Common),
            )
            .expect("create upload buffer");
        let rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: BUF_SIZE as u64,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            flags: 0,
        };
        let res = new_resource(
            Arc::clone(&host),
            ResourceHandle::Buffer(buf_id),
            rd,
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Upload,
            0x1000,
            &tracker,
        );
        let mut ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut ptr) },
            nyxia_d3d12::com::S_OK
        );
        if let Some(mem) = dirty_tracker.allocate_watched(BUF_SIZE) {
            // Confirm the installed tracker tracks single-page writes and resets cleanly.
            assert_eq!(mem.poll_dirty_pages(true), DirtyPagePoll::Pages(Vec::new()));
            let base = mem.base_addr();
            unsafe {
                *(base as *mut u8) = 0xAB;
            }
            match mem.poll_dirty_pages(true) {
                DirtyPagePoll::Pages(addrs) => assert_eq!(addrs, vec![base]),
                DirtyPagePoll::Overflow => panic!("unexpected dirty-page overflow"),
            }
            assert_eq!(mem.poll_dirty_pages(true), DirtyPagePoll::Pages(Vec::new()));
            // Confirm clean submit on the >= 16 KiB Upload shadow buffer succeeds without error
            // and reports the buffer visited.
            let before = nyxia_d3d12::trace::snapshot_upload_flush_stats();
            tracker.flush_all_mapped().expect("clean watched flush");
            let after = nyxia_d3d12::trace::snapshot_upload_flush_stats();
            assert!(after.upload_flush_skipped_clean > before.upload_flush_skipped_clean);
        }
    }
}
