//! CPU-only MockHost unit tests for `#1083` (inline Xbox texture cache residency telemetry,
//! `texture_addrs` miss breakdown, SRV/UAV upload-tracking isolation, bounded LRU eviction,
//! eviction-time view scrubbing, late-view scrubbing during reap, `upload_tracker` unregistration,
//! and timeline-gated deferred retirement).

use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicU32, AtomicU64};
use std::sync::{Arc, Mutex};

use gantry_host_api::descriptor::{BufferView, Descriptor};
use gantry_host_api::device::{HostMemoryStats, MemoryBudgetUsage};
use gantry_host_api::resource::{TextureDimension, TextureViewDimension};

use super::super::resources::resolve_or_create_xbox_texture;
use super::*;
use crate::exports::GuestVirtualAllocation;
use crate::heap::{CpuDescriptorSlot, new_test_heap_entry};
use crate::queue::ScratchBufferReaper;
use crate::types::{DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM};

mod idle;
mod reclaim;
mod srv_refresh;

type WriteDescriptorsHook = Box<dyn FnOnce(u32, &[Descriptor]) + Send>;
type WriteDescriptorsFilter = Box<dyn Fn(u32, &[Descriptor]) -> bool + Send + Sync>;
type DestroyTextureHook = Box<dyn FnOnce() + Send>;
type CreateViewHook = Box<dyn FnOnce(&TextureViewDesc) + Send>;

struct DestroyTrackingHost {
    inner: MockHost,
    destroyed_textures: Mutex<Vec<TextureId>>,
    destroyed_views: Mutex<Vec<TextureViewId>>,
    write_calls: Mutex<Vec<(DescriptorHeapId, u32, usize)>>,
    write_descs: Mutex<Vec<(DescriptorHeapId, u32, Vec<Descriptor>)>>,
    written_ranges: Mutex<Vec<DescriptorRange>>,
    copy_calls: Mutex<Vec<Vec<DescriptorCopy>>>,
    write_hook: Mutex<Option<WriteDescriptorsHook>>,
    write_filter: Mutex<Option<WriteDescriptorsFilter>>,
    destroy_hook: Mutex<Option<DestroyTextureHook>>,
    create_view_hook: Mutex<Option<CreateViewHook>>,
    create_view_calls: AtomicU32,
    /// The next so many `create_texture` calls fail.
    fail_creates: std::sync::atomic::AtomicU32,
    /// `create_texture` fails for another reason than memory while this is set.
    invalid_creates: std::sync::atomic::AtomicBool,
    /// `create_texture` calls, refused ones included.
    create_calls: AtomicU32,
    live_textures: AtomicU32,
    /// Creations are refused while this many textures are alive.
    texture_limit: AtomicU32,
    /// The video memory budget and what each live texture counts against it; no budget while the
    /// budget is 0.
    budget: AtomicU64,
    bytes_per_texture: AtomicU64,
    /// Free space reported inside the host's own blocks.
    free_in_blocks: AtomicU64,
    /// Baseline live image views added to the host's live created-minus-destroyed view count.
    base_live_image_views: AtomicU64,
    /// Live image views created minus destroyed on this mock host.
    live_image_views: AtomicU64,
    features: Features,
}

impl DestroyTrackingHost {
    fn new() -> Self {
        Self {
            inner: MockHost::new(),
            destroyed_textures: Mutex::new(Vec::new()),
            destroyed_views: Mutex::new(Vec::new()),
            write_calls: Mutex::new(Vec::new()),
            write_descs: Mutex::new(Vec::new()),
            written_ranges: Mutex::new(Vec::new()),
            copy_calls: Mutex::new(Vec::new()),
            write_hook: Mutex::new(None),
            write_filter: Mutex::new(None),
            destroy_hook: Mutex::new(None),
            create_view_hook: Mutex::new(None),
            create_view_calls: AtomicU32::new(0),
            fail_creates: std::sync::atomic::AtomicU32::new(0),
            invalid_creates: std::sync::atomic::AtomicBool::new(false),
            create_calls: AtomicU32::new(0),
            live_textures: AtomicU32::new(0),
            texture_limit: AtomicU32::new(u32::MAX),
            budget: AtomicU64::new(0),
            bytes_per_texture: AtomicU64::new(0),
            free_in_blocks: AtomicU64::new(0),
            base_live_image_views: AtomicU64::new(0),
            live_image_views: AtomicU64::new(0),
            features: {
                let mut features = *MockHost::new().features();
                features.placed_resources = true;
                features
            },
        }
    }

    fn set_write_hook(&self, hook: WriteDescriptorsHook) {
        *self.write_hook.lock().unwrap_or_else(|p| p.into_inner()) = Some(hook);
    }

    fn set_write_filter(&self, filter: Option<WriteDescriptorsFilter>) {
        *self.write_filter.lock().unwrap_or_else(|p| p.into_inner()) = filter;
    }

    fn set_destroy_hook(&self, hook: DestroyTextureHook) {
        *self.destroy_hook.lock().unwrap_or_else(|p| p.into_inner()) = Some(hook);
    }

    fn set_create_view_hook(&self, hook: CreateViewHook) {
        *self
            .create_view_hook
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(hook);
    }

    fn create_view_calls(&self) -> u32 {
        self.create_view_calls.load(Relaxed)
    }

    fn destroyed_textures(&self) -> Vec<TextureId> {
        self.destroyed_textures
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    fn destroyed_views(&self) -> Vec<TextureViewId> {
        self.destroyed_views
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    fn take_write_calls(&self) -> Vec<(DescriptorHeapId, u32, usize)> {
        self.write_descs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        std::mem::take(&mut *self.write_calls.lock().unwrap_or_else(|p| p.into_inner()))
    }

    fn take_write_descs(&self) -> Vec<(DescriptorHeapId, u32, Vec<Descriptor>)> {
        self.write_calls
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        std::mem::take(&mut *self.write_descs.lock().unwrap_or_else(|p| p.into_inner()))
    }

    fn take_written_ranges(&self) -> Vec<DescriptorRange> {
        std::mem::take(
            &mut *self
                .written_ranges
                .lock()
                .unwrap_or_else(|p| p.into_inner()),
        )
    }

    fn take_copy_calls(&self) -> Vec<Vec<DescriptorCopy>> {
        std::mem::take(&mut *self.copy_calls.lock().unwrap_or_else(|p| p.into_inner()))
    }
}

impl HostGpu for DestroyTrackingHost {
    forward_hostgpu_rest!();

    fn features(&self) -> &Features {
        &self.features
    }

    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_buffer(desc)
    }

    fn destroy_buffer(&self, buffer: BufferId) {
        self.inner.destroy_buffer(buffer);
    }

    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.create_calls.fetch_add(1, Relaxed);
        // Only the test thread creates textures.
        if self.invalid_creates.load(Relaxed) {
            return Err(GpuError::InvalidArgument("refused by the test"));
        }
        let failures = self.fail_creates.load(Relaxed);
        if failures > 0 {
            self.fail_creates.store(failures - 1, Relaxed);
            return Err(GpuError::OutOfMemory);
        }
        if self.live_textures.load(Relaxed) >= self.texture_limit.load(Relaxed) {
            return Err(GpuError::OutOfMemory);
        }
        let texture = self.inner.create_texture(desc)?;
        self.live_textures.fetch_add(1, Relaxed);
        Ok(texture)
    }

    fn memory_budget_usage(&self) -> Option<MemoryBudgetUsage> {
        let budget = self.budget.load(Relaxed);
        let each = self.bytes_per_texture.load(Relaxed);
        (budget > 0).then(|| MemoryBudgetUsage {
            device_local_usage: u64::from(self.live_textures.load(Relaxed)) * each,
            device_local_budget: budget,
        })
    }

    fn memory_stats(&self) -> Option<HostMemoryStats> {
        let mut stats = HostMemoryStats::default();
        stats.device.block_bytes = self.free_in_blocks.load(Relaxed);
        stats.live_image_views = self
            .base_live_image_views
            .load(Relaxed)
            .saturating_add(self.live_image_views.load(Relaxed));
        Some(stats)
    }

    fn destroy_texture(&self, texture: TextureId) {
        self.destroyed_textures
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(texture);
        self.live_textures.fetch_sub(1, Relaxed);
        self.inner.destroy_texture(texture);
        let hook = self
            .destroy_hook
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        if let Some(hook) = hook {
            hook();
        }
    }

    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.create_view_calls.fetch_add(1, Relaxed);
        let view = self.inner.create_texture_view(desc)?;
        self.live_image_views.fetch_add(1, Relaxed);
        let hook = self
            .create_view_hook
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        if let Some(hook) = hook {
            hook(desc);
        }
        Ok(view)
    }

    fn destroy_texture_view(&self, view: TextureViewId) {
        self.destroyed_views
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(view);
        let mut current = self.live_image_views.load(Relaxed);
        while let Err(actual) = self.live_image_views.compare_exchange_weak(
            current,
            current.saturating_sub(1),
            Relaxed,
            Relaxed,
        ) {
            current = actual;
        }
        self.inner.destroy_texture_view(view);
    }

    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }

    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap);
    }

    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        if self
            .write_filter
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .is_some_and(|f| !f(first, descriptors))
        {
            return Err(GpuError::InvalidHandle);
        }
        self.write_calls
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push((heap, first, descriptors.len()));
        self.write_descs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push((heap, first, descriptors.to_vec()));
        let res = self.inner.write_descriptors(heap, first, descriptors);
        let hook = self
            .write_hook
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        if let Some(hook) = hook {
            hook(first, descriptors);
        }
        res
    }

    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.copy_calls
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(copies.to_vec());
        self.inner.copy_descriptors(copies)
    }

    fn descriptors_written(&self, range: DescriptorRange) {
        self.written_ranges
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(range);
        self.inner.descriptors_written(range);
    }

    fn signal_fence(&self, fence: FenceId, value: u64) -> GpuResult<()> {
        self.inner.signal_fence(fence, value)
    }

    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
    }

    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.inner.barriers(list, barriers)
    }

    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(list, view, color)
    }

    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(list, view, depth, stencil)
    }

    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(list, desc)
    }

    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(list)
    }

    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }

    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(list, scissors)
    }

    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.inner.set_root_constants(list, constants)
    }

    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.inner.set_root_descriptor(list, descriptor)
    }

    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.inner.set_descriptor_table(list, table)
    }

    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(list, first_slot, views)
    }
}

fn make_rgba8_2d_desc(width: u64, height: u32) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        width,
        height,
        D3D12_RESOURCE_FLAG_NONE,
    )
}

fn make_linear_rgba8_2d_desc(width: u64, height: u32) -> D3D12_RESOURCE_DESC {
    let mut desc = make_rgba8_2d_desc(width, height);
    desc.mip_levels = 1;
    desc.layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc
}

fn make_view_for_tex(host: &dyn HostGpu, texture: TextureId) -> TextureViewId {
    host.create_texture_view(&TextureViewDesc {
        texture,
        dimension: TextureViewDimension::D2,
        format: Format::R8G8B8A8Unorm,
        aspect: gantry_host_api::resource::TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    })
    .expect("create_texture_view")
}

#[test]
fn parse_inline_texture_env_caps() {
    assert_eq!(DEFAULT_INLINE_TEXTURE_BUDGET_BYTES, 0);
    assert_eq!(DEFAULT_INLINE_TEXTURE_MAX_ENTRIES, 0);
    assert_eq!(parse_inline_texture_budget_bytes(None), 0);
    assert_eq!(parse_inline_texture_budget_bytes(Some("")), 0);
    assert_eq!(parse_inline_texture_budget_bytes(Some("0")), 0);
    assert_eq!(
        parse_inline_texture_budget_bytes(Some(" 512 ")),
        512 * 1024 * 1024
    );
    assert_eq!(parse_inline_texture_budget_bytes(Some("bogus")), 0);

    assert_eq!(parse_inline_texture_max_entries(None), 0);
    assert_eq!(parse_inline_texture_max_entries(Some("0")), 0);
    assert_eq!(parse_inline_texture_max_entries(Some("4096")), 4096);
    assert_eq!(parse_inline_texture_max_entries(Some("nope")), 0);
}

#[test]
fn default_limits_are_unbounded_while_telemetry_records() {
    let raw = Arc::new(DestroyTrackingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    // Explicitly test default parsed values (no eviction unless opted in via env or setter).
    dev.state.set_inline_texture_limits(
        parse_inline_texture_budget_bytes(None),
        parse_inline_texture_max_entries(None),
    );
    let desc = make_linear_rgba8_2d_desc(16, 16); // 1024 B each
    for i in 0..4u64 {
        let _ = resolve_or_create_xbox_texture(
            &dev.state,
            &desc,
            0x90_0000 + i * 0x1000,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
        )
        .expect("create inline");
    }
    assert!(raw.destroyed_textures().is_empty());
    let snap = dev.state.inline_texture_residency_snapshot();
    assert_eq!(snap.budget_bytes, 0);
    assert_eq!(snap.max_entries, 0);
    assert_eq!(snap.created, 4);
    assert_eq!(snap.live_count, 4);
    assert_eq!(snap.live_estimated_bytes, 4 * 1024);
    assert_eq!(snap.evicted_count, 0);
    assert_eq!(snap.texture_addr_miss_untracked, 4);
}

#[test]
fn lru_eviction_by_max_entries_and_byte_budget() {
    let raw = Arc::new(DestroyTrackingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );

    // 1. Entry-count cap = 2: touch entry 1 so entry 2 becomes LRU and gets evicted by entry 3.
    dev.state.set_inline_texture_limits(0, 2);
    let desc = make_linear_rgba8_2d_desc(16, 16); // 1024 B each
    let (e1, _, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &desc,
        0x10_0000,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("e1");
    let (e2, _, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &desc,
        0x20_0000,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("e2");
    // Promote e1 via cache hit.
    let (e1_hit, _, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &desc,
        0x10_0000,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("e1 hit");
    assert_eq!(e1_hit.texture_id, e1.texture_id);

    // Inserting e3 must evict e2 (LRU), keeping e1 and e3.
    let (e3, _, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &desc,
        0x30_0000,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("e3");
    assert_eq!(dev.state.xbox_inline_textures.live_entry_count(), 2);
    assert!(raw.destroyed_textures().contains(&e2.texture_id));
    assert!(!raw.destroyed_textures().contains(&e1.texture_id));
    assert!(!raw.destroyed_textures().contains(&e3.texture_id));

    let snap = dev.state.inline_texture_residency_snapshot();
    assert_eq!(snap.created, 3);
    assert_eq!(snap.cache_hits, 1);
    assert_eq!(snap.cache_misses, 3);
    assert_eq!(snap.live_count, 2);
    assert_eq!(snap.live_estimated_bytes, 2 * 1024);
    assert_eq!(snap.peak_live_count, 3);
    assert_eq!(snap.evicted_count, 1);
    assert_eq!(snap.evicted_bytes, 1024);

    // 2. Byte budget cap = 4096 B: inserting a 32x32 (4096 B) texture must evict both 16x16 entries.
    dev.state.set_inline_texture_limits(4096, 0);
    let big_desc = make_linear_rgba8_2d_desc(32, 32); // 4096 B
    let (e4, _, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &big_desc,
        0x40_0000,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("e4");
    assert_eq!(dev.state.xbox_inline_textures.live_entry_count(), 1);
    let snap2 = dev.state.inline_texture_residency_snapshot();
    assert_eq!(snap2.live_estimated_bytes, 4096);
    assert_eq!(snap2.evicted_count, 3);
    assert!(raw.destroyed_textures().contains(&e1.texture_id));
    assert!(raw.destroyed_textures().contains(&e3.texture_id));
    assert!(!raw.destroyed_textures().contains(&e4.texture_id));
}

#[test]
fn eviction_purges_cached_views_and_unregisters_upload_tracker() {
    let raw = Arc::new(DestroyTrackingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let buf1 = vec![0xAAu8; 4096];
    let buf2 = vec![0xBBu8; 4096];
    let addr1 = buf1.as_ptr() as usize;
    let addr2 = buf2.as_ptr() as usize;
    let va_query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        if addr >= addr1 && addr < addr1 + 4096 {
            Some(GuestVirtualAllocation {
                allocation_base: addr1,
                allocation_size: 4096,
                region_base: addr1,
                region_size: 4096,
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
        } else if addr >= addr2 && addr < addr2 + 4096 {
            Some(GuestVirtualAllocation {
                allocation_base: addr2,
                allocation_size: 4096,
                region_base: addr2,
                region_size: 4096,
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
        } else {
            None
        }
    });
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host),
        None,
        Some(va_query),
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    dev.state.set_inline_texture_limits(0, 1);

    let desc = make_linear_rgba8_2d_desc(16, 16);
    let (e1, is_inline1, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &desc,
        addr1 as u64,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("e1");
    assert!(is_inline1);
    let v1 = make_view_for_tex(&*host, e1.texture_id);
    dev.state
        .xbox_inline_textures
        .register_view(e1.texture_id, v1);
    assert_eq!(
        dev.state
            .xbox_inline_textures
            .live_view_count_for_texture(e1.texture_id),
        1
    );
    // Registration follows the first upload.
    dev.state
        .upload_tracker
        .flush_first_uploads(&dev.state.host);
    assert_eq!(dev.state.upload_tracker.tracked_inline_count(), 1);
    // Memory ledger: the entry is unbound until a descriptor slot holds one of its views.
    let mut entries = Vec::new();
    let mut in_slots = dev.state.descriptors.texture_views_in_slots();
    dev.state
        .xbox_inline_textures
        .collect_ledger_entries(&in_slots, &mut entries);
    in_slots.insert(v1);
    dev.state
        .xbox_inline_textures
        .collect_ledger_entries(&in_slots, &mut entries);
    let seen: Vec<_> = entries
        .iter()
        .map(|e| (e.guest_va, e.linear, e.in_descriptor))
        .collect();
    let va = addr1 as u64;
    assert_eq!(seen, [(va, true, false), (va, true, true)]);

    // Hold an active recording epoch so deferred retirement keeps e1 & v1 pending while evicted.
    let epoch = dev.state.device_timeline.pin_recording_epoch();
    let (e2, _, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &desc,
        addr2 as u64,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("e2");
    dev.state
        .upload_tracker
        .flush_first_uploads(&dev.state.host);
    assert_ne!(e1.texture_id, e2.texture_id);

    // Memory ledger: the view and its texture move to the retired counts until the reap.
    let counts = dev
        .state
        .xbox_inline_textures
        .collect_ledger_entries(&in_slots, &mut Vec::new());
    assert_eq!((counts.live_views, counts.retired_views), (0, 1));
    assert_eq!(
        (counts.retired_textures, counts.retired_estimated_bytes),
        (1, 1024)
    );
    assert!(counts.query.is_some());

    // View must be purged from live cache AND upload_tracker entry unregistered immediately.
    assert_eq!(
        dev.state
            .xbox_inline_textures
            .live_view_count_for_texture(e1.texture_id),
        0
    );
    assert_eq!(dev.state.upload_tracker.tracked_inline_count(), 1);
    let snap = dev.state.inline_texture_residency_snapshot();
    assert_eq!(snap.views_purged_count, 1);
    assert_eq!(snap.views_live_count, 0);
    assert_eq!(snap.pending_retire_count, 1);
    assert!(!raw.destroyed_views().contains(&v1));
    assert!(!raw.destroyed_textures().contains(&e1.texture_id));

    // Releasing epoch allows deferred reap to destroy v1 and e1 cleanly.
    dev.state.device_timeline.release_recording_epoch(epoch);
    assert_eq!(dev.state.reap_retired_inline_textures(), 1);
    assert!(raw.destroyed_views().contains(&v1));
    assert!(raw.destroyed_textures().contains(&e1.texture_id));
    let counts = dev
        .state
        .xbox_inline_textures
        .collect_ledger_entries(&in_slots, &mut Vec::new());
    assert_eq!(
        (
            counts.live_views,
            counts.retired_views,
            counts.retired_textures
        ),
        (0, 0, 0)
    );
}

#[test]
fn deferred_retirement_respects_epoch_and_inflight_ticket_and_late_view() {
    let raw = Arc::new(DestroyTrackingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    dev.state.set_inline_texture_limits(0, 1);

    let fence = host.create_fence(0).expect("create_fence");
    let queue_reaper = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence));
    dev.state.device_timeline.register_queue(&queue_reaper);

    let desc = make_linear_rgba8_2d_desc(16, 16);
    let (e1, _, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &desc,
        0x11_0000,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("e1");
    let v1 = make_view_for_tex(&*host, e1.texture_id);
    dev.state
        .xbox_inline_textures
        .register_view(e1.texture_id, v1);

    // Pin active recording epoch (simulating open unsubmitted command list referencing e1).
    let epoch = dev.state.device_timeline.pin_recording_epoch();
    // Evict e1 by creating e2.
    let (_e2, _, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &desc,
        0x22_0000,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("e2");

    // Simulate a late view registration racing with eviction.
    let v1_late = make_view_for_tex(&*host, e1.texture_id);
    dev.state
        .xbox_inline_textures
        .register_view(e1.texture_id, v1_late);

    // While epoch is pinned, reap must NOT destroy e1, v1, or v1_late.
    assert_eq!(dev.state.reap_retired_inline_textures(), 0);
    assert!(raw.destroyed_textures().is_empty());
    assert!(raw.destroyed_views().is_empty());
    assert_eq!(dev.state.xbox_inline_textures.pending_retire_count(), 1);

    // Re-requesting evicted VA/key must create a fresh non-aliased host texture while e1 stays pending.
    let (e1_recreated, _, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &desc,
        0x11_0000,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("e1 recreated");
    assert_ne!(e1_recreated.texture_id, e1.texture_id);
    assert!(!raw.destroyed_textures().contains(&e1.texture_id));

    // Transition active epoch to submitted queue ticket 1 (GPU fence still at 0).
    queue_reaper.record_submitted(1);
    dev.state
        .device_timeline
        .transition_epoch_to_submitted(epoch, &queue_reaper, 1);

    // Still in flight -> must NOT destroy e1 or its views!
    assert_eq!(dev.state.reap_retired_inline_textures(), 0);
    assert!(!raw.destroyed_textures().contains(&e1.texture_id));
    assert!(!raw.destroyed_views().contains(&v1));
    assert!(!raw.destroyed_views().contains(&v1_late));

    // Complete fence value 1 -> now reap MUST destroy e1, v1, and v1_late!
    host.submit(&SubmitDesc {
        command_lists: &[],
        wait: None,
        signal: Some(gantry_host_api::command::FenceSignal { fence, value: 1 }),
    })
    .expect("submit signal fence");
    let reaped = dev.state.reap_retired_inline_textures();
    assert!(reaped >= 1);
    assert!(raw.destroyed_textures().contains(&e1.texture_id));
    assert!(raw.destroyed_views().contains(&v1));
    assert!(raw.destroyed_views().contains(&v1_late));
    assert!(!raw.destroyed_textures().contains(&e1_recreated.texture_id));
    let snap = dev.state.inline_texture_residency_snapshot();
    assert_eq!(snap.pending_retire_count, 0);
    assert_eq!(snap.retired_destroyed_count, 2);
    assert_eq!(snap.retired_destroyed_bytes, 2 * 1024);
}

#[test]
fn srv_and_uav_inline_textures_stay_distinct_for_upload_tracking() {
    let raw = Arc::new(DestroyTrackingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let buf1 = vec![0xAAu8; 4096];
    let buf2 = vec![0xBBu8; 4096];
    let addr1 = buf1.as_ptr() as usize;
    let addr2 = buf2.as_ptr() as usize;
    let va_query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        if addr >= addr1 && addr < addr1 + 4096 {
            Some(GuestVirtualAllocation {
                allocation_base: addr1,
                allocation_size: 4096,
                region_base: addr1,
                region_size: 4096,
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
        } else if addr >= addr2 && addr < addr2 + 4096 {
            Some(GuestVirtualAllocation {
                allocation_base: addr2,
                allocation_size: 4096,
                region_base: addr2,
                region_size: 4096,
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
        } else {
            None
        }
    });
    let dev = create_device_with_callbacks_and_origin(
        host,
        None,
        Some(va_query),
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );

    let desc = make_linear_rgba8_2d_desc(16, 16);
    // UAV first -> GPU-writable, must NOT be registered as non-writable in UploadTracker.
    let (uav_entry, _, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &desc,
        addr1 as u64,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        true,
    )
    .expect("uav create");
    assert_eq!(dev.state.upload_tracker.tracked_inline_count(), 0);
    // SRV second at same VA/desc -> must NOT reuse the UAV entry, and MUST register in
    // UploadTracker so linear CPU guest updates are never lost.
    let (srv_entry, _, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &desc,
        addr1 as u64,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("srv distinct");
    assert_ne!(srv_entry.texture_id, uav_entry.texture_id);
    // Registration follows the first upload.
    dev.state
        .upload_tracker
        .flush_first_uploads(&dev.state.host);
    assert_eq!(dev.state.upload_tracker.tracked_inline_count(), 1);

    // Reverse order (SRV first, then UAV) also stays distinct and tracks only the SRV.
    let (srv_only, _, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &desc,
        addr2 as u64,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("srv only");
    dev.state
        .upload_tracker
        .flush_first_uploads(&dev.state.host);
    assert_eq!(dev.state.upload_tracker.tracked_inline_count(), 2);
    let (uav_separate, _, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &desc,
        addr2 as u64,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        true,
    )
    .expect("uav separate");
    assert_ne!(srv_only.texture_id, uav_separate.texture_id);
    assert_eq!(dev.state.upload_tracker.tracked_inline_count(), 2);

    // Repeating exact SRV key hits cache.
    let (srv_hit, _, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &desc,
        addr1 as u64,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("srv hit");
    assert_eq!(srv_hit.texture_id, srv_entry.texture_id);

    let snap = dev.state.inline_texture_residency_snapshot();
    assert_eq!(snap.created, 4);
    assert_eq!(snap.cache_hits, 1);
    assert_eq!(snap.cache_misses, 4);
}

#[test]
fn eviction_invalidates_tokens_without_live_heap_write_and_reap_scrubs_including_late_view() {
    let raw = Arc::new(DestroyTrackingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    dev.state.set_inline_texture_limits(0, 1);

    let heap = new_test_heap_entry(&host, 4);
    let _heap_id = dev
        .state
        .descriptors
        .insert(Arc::clone(&heap))
        .expect("insert test heap");
    let null_slot = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)));

    let desc = make_linear_rgba8_2d_desc(16, 16);
    let (e1, _, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &desc,
        0x81_0000,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("e1");
    let v1 = make_view_for_tex(&*host, e1.texture_id);
    assert!(heap.set_slot_tracked(0, CpuDescriptorSlot::Shader(Descriptor::Texture(v1))));
    let v1_token = dev
        .state
        .descriptors
        .intern_xbox_token(
            crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            Descriptor::Texture(v1),
            None,
        )
        .expect("intern v1 token");
    let (v1_tok_id, v1_tok_gen, _) = crate::heap::decode_xbox_desc_token(v1_token).expect("decode");
    dev.state
        .xbox_inline_textures
        .register_view(e1.texture_id, v1);

    // Clear any prior write records before triggering eviction under a pinned epoch.
    let _ = raw.take_write_calls();

    // Pin recording epoch so e1 stays retired/pending and cannot be destroyed at eviction time.
    let epoch = dev.state.device_timeline.pin_recording_epoch();
    let (_e2, _, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &desc,
        0x82_0000,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("e2");

    // Eviction MUST invalidate v1's CPU token immediately WITHOUT calling `host.write_descriptors`
    // on live shader-visible heaps while the epoch/timeline is still in flight (#1087).
    assert!(
        raw.take_write_calls().is_empty(),
        "eviction must not call host.write_descriptors on live heaps before timeline completion"
    );
    assert_eq!(
        heap.slots.read().unwrap_or_else(|p| p.into_inner())[0],
        CpuDescriptorSlot::Shader(Descriptor::Texture(v1))
    );
    assert!(
        !dev.state.descriptors.is_token_live(
            v1_tok_id,
            v1_tok_gen,
            crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        ),
        "eviction must invalidate v1's CPU descriptor token before arming"
    );
    assert_eq!(dev.state.xbox_inline_textures.pending_retire_count(), 1);
    assert!(!raw.destroyed_views().contains(&v1));
    assert!(!raw.destroyed_textures().contains(&e1.texture_id));

    // Attach a post-eviction view v_pre_reap in slot 1, and prepare v_during_reap in slot 2 to be
    // registered mid-reap while `reaping == true` and `inner` is NOT held during scrubbing.
    let v_pre_reap = make_view_for_tex(&*host, e1.texture_id);
    assert!(heap.set_slot_tracked(
        1,
        CpuDescriptorSlot::Shader(Descriptor::Texture(v_pre_reap))
    ));
    dev.state
        .xbox_inline_textures
        .register_view(e1.texture_id, v_pre_reap);

    let v_during_reap = make_view_for_tex(&*host, e1.texture_id);
    assert!(heap.set_slot_tracked(
        2,
        CpuDescriptorSlot::Shader(Descriptor::Texture(v_during_reap))
    ));
    let cache_for_hook = Arc::clone(&dev.state.xbox_inline_textures);
    let e1_id = e1.texture_id;
    raw.set_write_hook(Box::new(move |first, descs| {
        assert_eq!(
            (first, descs.len()),
            (0, 2),
            "reap scrub pass should batch contiguous slots 0 and 1 first"
        );
        cache_for_hook.register_view(e1_id, v_during_reap);
    }));

    // Release epoch and reap: slots 0 and 1 are scrubbed first, triggering v_during_reap
    // registration while `e1` is still in `pending_retired` (`reaping = true`). Reap MUST
    // re-scrub slot 2 and destroy all three views plus e1 without leaking v_during_reap.
    dev.state.device_timeline.release_recording_epoch(epoch);
    assert_eq!(dev.state.reap_retired_inline_textures(), 1);
    assert_eq!(
        heap.slots.read().unwrap_or_else(|p| p.into_inner())[0],
        null_slot
    );
    assert_eq!(
        heap.slots.read().unwrap_or_else(|p| p.into_inner())[1],
        null_slot
    );
    assert_eq!(
        heap.slots.read().unwrap_or_else(|p| p.into_inner())[2],
        null_slot
    );
    assert!(raw.destroyed_views().contains(&v1));
    assert!(raw.destroyed_views().contains(&v_pre_reap));
    assert!(raw.destroyed_views().contains(&v_during_reap));
    assert!(raw.destroyed_textures().contains(&e1.texture_id));
    assert_eq!(dev.state.xbox_inline_textures.unindexed_view_count(), 0);
    assert_eq!(dev.state.xbox_inline_textures.pending_retire_count(), 0);

    let snap = dev.state.inline_texture_residency_snapshot();
    assert_eq!(snap.views_purged_count, 3);
    assert_eq!(snap.views_live_count, 0);
    assert_eq!(snap.retired_destroyed_count, 1);
}

#[test]
fn texture_addr_miss_breakdown_counts_all_categories() {
    let raw = Arc::new(DestroyTrackingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );

    let tex_no_uav = host
        .create_texture(&TextureDesc {
            dimension: TextureDimension::D2,
            format: Format::R8G8B8A8Unorm,
            width: 8,
            height: 8,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            sample_count: 1,
            usage: TextureUsage {
                sampled: true,
                ..TextureUsage::NONE
            },
            memory: MemoryClass::Device,
            initial_state: ResourceState::Common,
        })
        .expect("tex_no_uav");
    dev.state.texture_addrs.insert(
        0x50_0000,
        TextureVaEntry {
            texture_id: tex_no_uav,
            format: Format::R8G8B8A8Unorm,
            dimension: make_linear_rgba8_2d_desc(8, 8).dimension,
            width: 8,
            height: 8,
            depth_or_array: 1,
            mip_levels: 1,
        },
    );

    let desc_8x8 = make_linear_rgba8_2d_desc(8, 8);
    let desc_16x16 = make_linear_rgba8_2d_desc(16, 16);

    // 1. Hit texture_addrs
    let (_, is_inline, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &desc_8x8,
        0x50_0000,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("hit");
    assert!(!is_inline);
    // 2. Miss: untracked VA
    let _ = resolve_or_create_xbox_texture(
        &dev.state,
        &desc_8x8,
        0x60_0000,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("untracked");
    // 3. Miss: descriptor mismatch
    let _ = resolve_or_create_xbox_texture(
        &dev.state,
        &desc_16x16,
        0x50_0000,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("mismatch");
    // 4. Miss: UAV unsupported on non-UAV tracked texture
    let err = resolve_or_create_xbox_texture(
        &dev.state,
        &desc_8x8,
        0x50_0000,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        true,
    )
    .expect_err("uav unsupported");
    assert_eq!(err, "unsupported_usage");

    // 5. BC1 UAV also counts as uav_unsupported when matching entry is BC1
    let bc_tex = host
        .create_texture(&TextureDesc {
            dimension: TextureDimension::D2,
            format: Format::Bc1Unorm,
            width: 8,
            height: 8,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            sample_count: 1,
            usage: TextureUsage {
                sampled: true,
                ..TextureUsage::NONE
            },
            memory: MemoryClass::Device,
            initial_state: ResourceState::Common,
        })
        .expect("bc_tex");
    dev.state.texture_addrs.insert(
        0x70_0000,
        TextureVaEntry {
            texture_id: bc_tex,
            format: Format::Bc1Unorm,
            dimension: desc_8x8.dimension,
            width: 8,
            height: 8,
            depth_or_array: 1,
            mip_levels: 1,
        },
    );
    let mut bc_desc = desc_8x8;
    bc_desc.format = DXGI_FORMAT_BC1_UNORM;
    let err_bc = resolve_or_create_xbox_texture(
        &dev.state,
        &bc_desc,
        0x70_0000,
        DXGI_FORMAT_BC1_UNORM,
        true,
    )
    .expect_err("bc uav unsupported");
    assert_eq!(err_bc, "unsupported_format");

    let snap = dev.state.inline_texture_residency_snapshot();
    assert_eq!(snap.texture_addr_hits, 1);
    assert_eq!(snap.texture_addr_miss_untracked, 1);
    assert_eq!(snap.texture_addr_miss_desc_mismatch, 1);
    assert_eq!(snap.texture_addr_miss_uav_unsupported, 2);

    host.destroy_texture(tex_no_uav);
    host.destroy_texture(bc_tex);
}

#[test]
fn eviction_blocks_post_eviction_sync_copy_and_late_write_then_reap_clears_retired() {
    use super::super::descriptors::{
        DescriptorCopyChunk, copy_host_descriptor_chunks, write_shader_descriptor,
    };
    use crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;

    let raw = Arc::new(DestroyTrackingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    dev.state.set_inline_texture_limits(0, 1);

    let make_tracked_heap = |count: u32| {
        let mut entry = new_test_heap_entry(&host, count);
        Arc::get_mut(&mut entry).unwrap().last_synced = vec![0u64; count as usize].into();
        let _ = dev
            .state
            .descriptors
            .insert(Arc::clone(&entry))
            .expect("insert heap");
        entry
    };

    let sync_heap = make_tracked_heap(4);
    let copy_src_tok = make_tracked_heap(4);
    let copy_src_direct = new_test_heap_entry(&host, 4);
    let _ = dev
        .state
        .descriptors
        .insert(Arc::clone(&copy_src_direct))
        .expect("insert direct src");
    let copy_dst = make_tracked_heap(4);
    let late_dst = make_tracked_heap(4);
    let reap_heap = make_tracked_heap(4);

    let null_desc = Descriptor::Buffer(BufferView::raw(0, 0));
    let null_slot = CpuDescriptorSlot::Shader(null_desc);

    let desc = make_linear_rgba8_2d_desc(16, 16);
    let (e1, _, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &desc,
        0x91_0000,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("e1");
    let v1 = make_view_for_tex(&*host, e1.texture_id);
    let v1_desc = Descriptor::Texture(v1);
    dev.state
        .xbox_inline_textures
        .register_view(e1.texture_id, v1);

    assert!(write_shader_descriptor(&dev.state, &sync_heap, 0, v1_desc));
    assert!(write_shader_descriptor(
        &dev.state,
        &copy_src_tok,
        0,
        v1_desc
    ));
    assert!(copy_src_direct.set_slot_tracked(0, CpuDescriptorSlot::Shader(v1_desc)));
    assert!(write_shader_descriptor(&dev.state, &reap_heap, 0, v1_desc));

    let v1_token = dev
        .state
        .descriptors
        .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, v1_desc, None)
        .expect("intern v1");
    let (v1_tok_id, v1_tok_gen, _) = crate::heap::decode_xbox_desc_token(v1_token).expect("decode");

    let _ = raw.take_write_calls();
    let _ = raw.take_copy_calls();

    // Pin epoch and evict e1 via e2.
    let epoch = dev.state.device_timeline.pin_recording_epoch();
    let (_e2, _, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &desc,
        0x92_0000,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("e2");

    // Eviction must remain strictly CPU-only (zero host.write_descriptors calls on live heaps).
    assert!(
        raw.take_write_calls().is_empty(),
        "eviction must not mutate live GPU heaps before timeline completion"
    );
    assert!(dev.state.descriptors.is_texture_view_retired(v1));
    assert!(!dev.state.descriptors.is_token_live(
        v1_tok_id,
        v1_tok_gen,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
    ));
    assert!(
        dev.state
            .descriptors
            .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, v1_desc, None)
            .is_none(),
        "retired view must never be re-interned"
    );
    // `reap_heap` mirror stays intact until reap-time scrub.
    assert_eq!(
        reap_heap.slots.read().unwrap_or_else(|p| p.into_inner())[0],
        CpuDescriptorSlot::Shader(v1_desc)
    );

    // 1. Post-eviction `sync_heap_range` must NOT skip via `w1 == prev`: resolves dead token to null.
    dev.state
        .descriptors
        .sync_heap_range(&*host, &sync_heap, 0, 1, "post_evict_test");
    let sync_writes = raw.take_write_descs();
    assert_eq!(
        sync_writes,
        vec![(sync_heap.host_heap_id().unwrap(), 0, vec![null_desc])],
        "sync_heap_range must rewrite retired slot to null_desc"
    );
    assert_eq!(
        sync_heap.slots.read().unwrap_or_else(|p| p.into_inner())[0],
        null_slot
    );
    // The retired token is recorded as judged, so the same one does not differ again.
    assert_eq!(sync_heap.last_synced.get(0).unwrap(), v1_token[1]);

    // 2. Post-eviction `CopyDescriptors` on direct mirror (Windows path) must write null_desc and
    //    NOT invoke `host.copy_descriptors` with the retired view.
    let direct_chunk = vec![DescriptorCopyChunk {
        dst_entry: Arc::clone(&copy_dst),
        dst_slot: 0,
        src_entry: Arc::clone(&copy_src_direct),
        src_slot: 0,
        count: 1,
    }];
    assert!(copy_host_descriptor_chunks(
        &*host,
        &dev.state.descriptors,
        DeviceOrigin::Windows,
        &direct_chunk,
        1
    ));
    assert!(
        raw.take_copy_calls().is_empty(),
        "CopyDescriptors must not call host.copy_descriptors for retired source slots"
    );
    assert_eq!(
        raw.take_write_descs(),
        vec![(copy_dst.host_heap_id().unwrap(), 0, vec![null_desc])]
    );
    assert_eq!(
        copy_dst.slots.read().unwrap_or_else(|p| p.into_inner())[0],
        null_slot
    );

    // 3. Post-eviction `CopyDescriptors` on Xbox token-backed heap must yield null_desc and never
    //    re-intern a live Xbox token for v1.
    let tok_chunk = vec![DescriptorCopyChunk {
        dst_entry: Arc::clone(&copy_dst),
        dst_slot: 1,
        src_entry: Arc::clone(&copy_src_tok),
        src_slot: 0,
        count: 1,
    }];
    assert!(copy_host_descriptor_chunks(
        &*host,
        &dev.state.descriptors,
        DeviceOrigin::Xbox,
        &tok_chunk,
        1
    ));
    assert_eq!(
        copy_dst.slots.read().unwrap_or_else(|p| p.into_inner())[1],
        null_slot
    );
    assert_eq!(
        copy_src_tok.slots.read().unwrap_or_else(|p| p.into_inner())[0],
        null_slot
    );
    assert!(
        dev.state
            .descriptors
            .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, v1_desc, None)
            .is_none()
    );

    // 4. Late `write_shader_descriptor` with retired v1 must publish null_desc and skip interning.
    let _ = raw.take_write_descs();
    assert!(write_shader_descriptor(&dev.state, &late_dst, 0, v1_desc));
    assert_eq!(
        raw.take_write_descs(),
        vec![(late_dst.host_heap_id().unwrap(), 0, vec![null_desc])]
    );
    assert_eq!(
        late_dst.slots.read().unwrap_or_else(|p| p.into_inner())[0],
        null_slot
    );
    assert_eq!(late_dst.last_synced.get(0).unwrap(), 0);

    // 5. Reap scrubs untouched `reap_heap`, destroys v1 and e1, and clears retired_texture_views.
    dev.state.device_timeline.release_recording_epoch(epoch);
    assert_eq!(dev.state.reap_retired_inline_textures(), 1);
    assert_eq!(
        reap_heap.slots.read().unwrap_or_else(|p| p.into_inner())[0],
        null_slot
    );
    assert!(raw.destroyed_views().contains(&v1));
    assert!(raw.destroyed_textures().contains(&e1.texture_id));
    assert!(!dev.state.descriptors.is_texture_view_retired(v1));
    assert_eq!(dev.state.descriptors.retired_texture_view_count(), 0);
}
