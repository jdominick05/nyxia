//! Runtime context binding and Win64 ABI export table for `d3d12.dll` and `dxgi.dll`.

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use gantry_host_api::{GpuError, HostGpu};

use crate::blob::create_blob;
use crate::com::{
    ComImpl, ComPtr, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_POINTER, GUID, HRESULT, IID_IUNKNOWN,
    S_FALSE, S_OK,
};
use crate::device::{
    DeviceOrigin, DeviceState, ID3D12Device, create_device_with_callbacks_and_origin_and_rebar,
};
use crate::dxgi::{FrameSink, create_dxgi_factory4};
use crate::fence::FenceEventSignaler;
use crate::pipeline_usage::PipelineUsageJournal;
use crate::root_sig::{
    create_root_signature_deserializer, create_versioned_root_signature_deserializer,
    serialize_root_signature_desc, serialize_versioned_root_signature_desc,
};
use crate::shader::ShaderCache;
use crate::trace::{d3d12_trace_enabled, format_iid_bytes, guid_to_bytes};
use crate::types::{
    D3D_ROOT_SIGNATURE_VERSION_1_0, D3D12_ROOT_SIGNATURE_DESC, D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
};

/// Event signaler callback taking a Win32 `HANDLE` value (`u64`).
pub type EventSignalerCallback = Arc<dyn Fn(u64) + Send + Sync>;

/// Guest virtual-allocation geometry for `ID3D12Device3::OpenExistingHeapFromAddress`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestVirtualAllocation {
    /// Base address returned by the guest `VirtualAlloc` (64 KiB-aligned).
    pub allocation_base: usize,
    /// Full reserved size of that guest allocation in bytes (64 KiB-aligned).
    pub allocation_size: usize,
    /// Base address of the contiguous same-commit/same-protection run containing the address.
    pub region_base: usize,
    /// Size in bytes of that contiguous run.
    pub region_size: usize,
    /// Whether the page containing the address is committed.
    pub committed: bool,
    /// Win32 page protection bits of the page containing the address.
    pub protection: u32,
    /// Whether the containing guest reservation was allocated with `MEM_PHYSICAL`.
    pub is_physical: bool,
}

/// Optional query callback resolving a guest virtual address to its tracked allocation.
pub type VirtualAllocationQueryCallback =
    Arc<dyn Fn(usize) -> Option<GuestVirtualAllocation> + Send + Sync>;

/// Provenance of a trustworthy guest logical extent returned by
/// [`GuestLogicalExtentQueryCallback`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestLogicalExtentSource {
    /// Exact `XMemAlloc` / `XMemAllocDefault` logical allocation (`requested_size`).
    XMemAlloc,
    /// Disjoint physical-page mapping interval (`XMemState::mappings`, `base -> len`).
    XMemMapping,
}

impl GuestLogicalExtentSource {
    /// Privacy-safe static token matching `frame_inspect`'s `guest_extent_source`.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::XMemAlloc => "xmem_alloc",
            Self::XMemMapping => "xmem_mapping",
        }
    }
}

/// Read-only trustworthy logical extent covering a guest virtual address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestLogicalExtent {
    /// Source table (`XMemAlloc` or `XMemMapping`).
    pub source: GuestLogicalExtentSource,
    /// Remaining logical bytes from the queried address to the end of the covering extent.
    pub remaining_bytes: u64,
}

/// Optional query callback resolving a guest virtual address to its exact XMem logical extent.
pub type GuestLogicalExtentQueryCallback =
    Arc<dyn Fn(usize) -> Option<GuestLogicalExtent> + Send + Sync>;

/// Lifetime guard returned by [`GuestMemoryPinner::pin_readable`] that prevents the backing
/// guest virtual-memory range from being freed, decommitted, or made unreadable while live.
pub trait GuestMemoryPin: Send + Sync {}

/// One committed, CPU-readable sub-run `(addr, byte_len, pin)` returned by
/// [`GuestMemoryPinner::query_and_pin_readable_runs`].
pub type PinnedReadableRun = (usize, usize, Box<dyn GuestMemoryPin>);

/// Host/HLE callback that pins a committed, CPU-readable (or CPU-writable) guest virtual-memory
/// range before zero-copy `import_host_buffer` calls or deferred bottom-of-pipe writes.
pub trait GuestMemoryPinner: Send + Sync {
    /// Pin `[addr .. addr + size)` if it is completely covered by committed, readable guest
    /// pages, keeping it alive and readable until the returned guard is dropped.
    fn pin_readable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>>;

    /// [`Self::pin_readable`] for a pin held as long as a zero-copy import of the range.
    ///
    /// Must pin identically; hosts override it only to tell the two apart in diagnostics.
    fn pin_import_readable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        self.pin_readable(addr, size)
    }

    /// Pin `[addr .. addr + size)` if it is completely covered by committed, CPU-writable guest
    /// pages, keeping it alive and writable until the returned guard is dropped.
    fn pin_writable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        None
    }

    /// Single-lock fast path returning all committed, CPU-readable sub-runs intersecting
    /// `[range_start, range_end)` aligned inward to `align_step` relative to `align_base`,
    /// each paired with a live [`GuestMemoryPin`] covering `(sub_addr, sub_bytes)`.
    ///
    /// Returns `None` when this pinner does not implement batched query-and-pin, in which case
    /// callers fall back to per-region query + [`Self::pin_readable`] calls.
    fn query_and_pin_readable_runs(
        &self,
        _range_start: usize,
        _range_end: usize,
        _align_base: usize,
        _align_step: usize,
        _max_steps: usize,
    ) -> Option<Vec<PinnedReadableRun>> {
        None
    }

    /// Atomically validate and pin all committed, CPU-readable `(addr, size)` entries in `ranges`
    /// under a single virtual-memory lock and pin-table lock.
    ///
    /// Returns `None` when the pinner does not support batch pinning (callers fall back to
    /// per-range query + `pin_readable`). When returning `Some((guard, valid))`, `valid.len()`
    /// MUST equal `ranges.len()`, and every index `i` with `valid[i] == true` is guaranteed to
    /// be committed, CPU-readable, and pinned until `guard` is dropped — callers do not need
    /// separate `is_committed_readable_guest_range` checks for those entries.
    fn pin_readable_batch(
        &self,
        _ranges: &[(usize, usize)],
    ) -> Option<(Box<dyn GuestMemoryPin>, Vec<bool>)> {
        None
    }
}

/// Outcome of requesting guest memory for a committed D3D12 resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuestAllocationOutcome {
    /// No title guest allocator hooks are active; retain existing host-only behavior.
    Skipped,
    /// Guest allocation succeeded at the non-zero guest address.
    Allocated(usize),
    /// The title allocator failed the request; committed creation returns `E_OUTOFMEMORY`.
    Failed,
}

/// Paired guest allocation and free callbacks for committed D3D12 resources.
///
/// A single object owns both directions so a successful [`Self::allocate`] is always
/// paired with exactly one [`Self::free`] carrying the same address and attributes.
pub trait GuestResourceAllocator: Send + Sync {
    /// Request a guest allocation of `size` bytes with guest XMem `attributes`.
    ///
    /// On [`GuestAllocationOutcome::Allocated`], the returned address must cover at least `size`
    /// committed, CPU-readable bytes that remain valid until the paired [`Self::free`] call.
    fn allocate(&self, size: usize, attributes: u64) -> GuestAllocationOutcome;
    /// Release a previously allocated guest address with the same attributes.
    fn free(&self, address: usize, attributes: u64);
}

/// Result of polling OS dirty pages for a write-watched upload shadow buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DirtyPagePoll {
    /// Page base virtual addresses dirtied since the last reset.
    Pages(Vec<usize>),
    /// Dirty-page tracking overflowed, failed, or is unsupported; caller must flush the full buffer.
    Overflow,
}

/// Owned committed memory region backed by OS dirty-page write watching (e.g., `MEM_WRITE_WATCH`).
///
/// The backing allocation stays committed, CPU-readable/writable, and at a stable address until
/// dropped.
pub trait WatchedBufferMemory: Send + Sync {
    /// Base virtual address of the write-watched allocation.
    fn base_addr(&self) -> usize;
    /// Committed byte capacity (`>= requested min_size`).
    fn capacity(&self) -> usize;
    /// Dirty-page tracking granularity in bytes (typically 4096).
    fn page_size(&self) -> usize;
    /// Query dirty page base virtual addresses since the last reset.
    ///
    /// When `reset` is `true`, implementations must clear OS dirty bits *before* returning so
    /// concurrent CPU stores during the caller's copy re-arm the dirty bit for the next submit.
    fn poll_dirty_pages(&self, reset: bool) -> DirtyPagePoll;
    /// Clear recorded dirty-page bits without returning them.
    fn reset_dirty_pages(&self);
}

/// OS-independent dirty-page tracker factory injected into [`D3D12RuntimeContext`].
///
/// Used for persistently mapped shadow-buffered `Upload` buffers `>= 16 KiB` so submissions
/// flush only modified page spans without adding OS-specific dependencies to `nyxia-d3d12`.
pub trait DirtyPageTracker: Send + Sync {
    /// Allocate a committed, read-write, zero-initialized, write-watched buffer of at least
    /// `min_size` bytes. Returns `None` if write watching is unavailable or allocation fails.
    fn allocate_watched(&self, min_size: usize) -> Option<Box<dyn WatchedBufferMemory>>;
}

/// Single validated, coalesced Xbox GPU virtual-memory page mapping operation emitted by
/// `ID3D12CommandQueue` slot `31` (`+0xF8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XboxPageMappingOp {
    /// Alias `byte_len` bytes from `[backing_va .. backing_va + byte_len)` into
    /// `[dest_va .. dest_va + byte_len)`.
    Map {
        /// 64 KiB-aligned destination GPU virtual address.
        dest_va: u64,
        /// 64 KiB-aligned source backing virtual address.
        backing_va: u64,
        /// Non-zero byte length (multiple of 64 KiB).
        byte_len: u64,
    },
    /// Unmap `byte_len` bytes at `[dest_va .. dest_va + byte_len)` while preserving the
    /// underlying reservation.
    Unmap {
        /// 64 KiB-aligned destination GPU virtual address.
        dest_va: u64,
        /// Non-zero byte length (multiple of 64 KiB).
        byte_len: u64,
    },
}

/// Outcome of applying a validated Xbox virtual-memory page mapping batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XboxPageMappingOutcome {
    /// Every operation in the batch succeeded.
    Applied,
    /// Validation rejected the batch before any mutation because a destination range overlapped
    /// an active guest virtual-memory pin (transient pins may clear after yielding).
    OverlappingPin,
    /// Validation or host mapping failed for a non-pin reason (non-retryable).
    Failed,
}

pub use nyxia_os::pin_retry::PinReleaseScope;

/// Lets go of the device's imports over `[start, end)` guest ranges matching `scope` and returns
/// those it found, as `(base, bytes)`. An import that work in flight still reads is let go once
/// that work is done.
pub type PinReleaser = Arc<dyn Fn(&[(u64, u64)], PinReleaseScope) -> Vec<(u64, u64)> + Send + Sync>;

/// Weak handle to a [`PinReleaser`] retained on the owning device's importer so dropped devices
/// are pruned instead of lingering in the guest memory mapper.
pub type WeakPinReleaser =
    Weak<dyn Fn(&[(u64, u64)], PinReleaseScope) -> Vec<(u64, u64)> + Send + Sync>;

/// Clears tracked sparse GPU VA aliases overlapping `[start, end)` guest ranges without evicting
/// slabs or waiting on GPU work.
pub type SparseAliasClearer = Arc<dyn Fn(&[(u64, u64)]) + Send + Sync>;

/// Weak handle to a [`SparseAliasClearer`] retained on the owning device's importer so dropped
/// devices are pruned instead of lingering in the guest memory mapper.
pub type WeakSparseAliasClearer = Weak<dyn Fn(&[(u64, u64)]) + Send + Sync>;

/// Host/HLE callback applying validated Xbox virtual-memory page mapping batches without
/// coupling `nyxia-d3d12` to `nyxia-hle` or `nyxia-os`.
pub trait XboxVirtualMemoryMapper: Send + Sync {
    /// Take `releaser`, which the guest's other memory calls ask when they meet an import.
    fn register_pin_releaser(&self, _releaser: WeakPinReleaser) {}

    /// Take `clearer`, which the guest's memory calls notify whenever tracked aliases are cleared
    /// on unmap, decommit, or remap (including unpinned calls that never invoke `pin_releaser`).
    fn register_sparse_alias_clearer(&self, _clearer: WeakSparseAliasClearer) {}

    /// Apply a pre-validated, coalesced batch of map/unmap operations.
    ///
    /// Returns `true` if every operation succeeded, or `false` if any destination or
    /// backing range was invalid, unmapped, misaligned, or pinned.
    fn apply_page_mappings(&self, ops: &[XboxPageMappingOp]) -> bool;

    /// Apply a pre-validated batch with structured failure classification so transient
    /// overlapping-pin rejections can be retried without retrying permanent errors.
    ///
    /// When `is_final_attempt` is `false`, implementations may suppress redundant
    /// overlapping-pin rejection diagnostics because the caller will retry and pass
    /// `is_final_attempt = true` if the retry bound is exhausted.
    fn apply_page_mappings_attempt(
        &self,
        ops: &[XboxPageMappingOp],
        _is_final_attempt: bool,
    ) -> XboxPageMappingOutcome {
        if self.apply_page_mappings(ops) {
            XboxPageMappingOutcome::Applied
        } else {
            XboxPageMappingOutcome::Failed
        }
    }
}

/// Result of resolving a guest virtual address range `[va .. va + size)` through live
/// `UpdatePageMappingsX` physical-page aliases without coupling `nyxia-d3d12` to `nyxia-hle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackingAlias {
    /// No byte of `[va .. va + size)` overlaps any live `UpdatePageMappingsX` alias destination.
    NotAliased,
    /// The entire `[va .. va + size)` maps contiguously onto `[backing_va .. backing_va + size)`
    /// inside a stable physical backing pool (not itself an alias destination).
    ContiguousBacking {
        /// Corresponding guest virtual address in the stable physical backing pool.
        backing_va: u64,
    },
    /// `[va .. va + size)` overlaps at least one live `UpdatePageMappingsX` alias destination
    /// but crosses non-contiguous runs, an unmapped hole, or a chained alias destination.
    NonContiguousOrUnmapped,
}

/// Optional query callback resolving a guest virtual address range `[va .. va + size)` through
/// live `UpdatePageMappingsX` physical-page aliases.
pub type BackingAliasResolver = Arc<dyn Fn(u64, u64) -> BackingAlias + Send + Sync>;

/// Pre-allocated ReBAR slab backing owned by the host/HLE allocator (`#1075`).
///
/// The backing `buffer_id` is owned and retired by the allocator (never destroyed by
/// `UmaAutoImporter` or individual aliased `ID3D12Resource` instances).
///
/// # Coherency precondition
/// `base_va` **must** equal the persistently-mapped CPU pointer returned by
/// `HostGpu::buffer_host_ptr(buffer_id)` so D3D12 `Map` calls returning `guest_va` directly are
/// CPU/GPU coherent without copying.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RebarSlabBacking {
    /// Host GPU buffer handle backing the entire ReBAR slab.
    pub buffer_id: gantry_host_api::BufferId,
    /// Guest virtual base address of the ReBAR slab.
    pub base_va: usize,
    /// Total byte length of the ReBAR slab.
    pub size: usize,
    /// Verified non-zero host GPU buffer device address (`VkDeviceAddress`) at `base_va`.
    pub gpu_bda: u64,
}

/// Optional callback resolving `(guest_va, byte_size)` to the owning live ReBAR slab when
/// `[guest_va .. guest_va + byte_size)` lies completely inside
/// `[slab.base_va .. slab.base_va + slab.size)`.
pub type RebarBackingResolver = Arc<dyn Fn(usize, usize) -> Option<RebarSlabBacking> + Send + Sync>;

/// Privacy-safe provenance category describing which guest allocator created a virtual address
/// range (`#1075`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GuestAllocationOrigin {
    /// `XMemAlloc` graphics allocation (`xmem_graphics`).
    XMemGraphics,
    /// `XMemVirtualAlloc` (`xmem_virtual_alloc`).
    XMemVirtualAlloc,
    /// Win32 `VirtualAlloc` (`virtual_alloc`).
    VirtualAlloc,
    /// `XMemAllocDefault` (`xmem_alloc_default`).
    XMemAllocDefault,
    /// `MEM_PHYSICAL` reservation (`mem_physical`).
    MemPhysical,
    /// Origin unknown or no query callback installed (`unknown`).
    #[default]
    Unknown,
}

impl GuestAllocationOrigin {
    /// Privacy-safe static token suitable for telemetry and diagnostics.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::XMemGraphics => "xmem_graphics",
            Self::XMemVirtualAlloc => "xmem_virtual_alloc",
            Self::VirtualAlloc => "virtual_alloc",
            Self::XMemAllocDefault => "xmem_alloc_default",
            Self::MemPhysical => "mem_physical",
            Self::Unknown => "unknown",
        }
    }

    /// Dense array index matching `ShadowSlabOriginStats` buckets (`0..6`).
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::XMemGraphics => 0,
            Self::XMemVirtualAlloc => 1,
            Self::VirtualAlloc => 2,
            Self::XMemAllocDefault => 3,
            Self::MemPhysical => 4,
            Self::Unknown => 5,
        }
    }

    /// All origin variants in canonical index order.
    pub const ALL: [Self; 6] = [
        Self::XMemGraphics,
        Self::XMemVirtualAlloc,
        Self::VirtualAlloc,
        Self::XMemAllocDefault,
        Self::MemPhysical,
        Self::Unknown,
    ];
}

/// Optional read-only callback returning the allocator origin of a guest virtual address.
pub type GuestAllocationOriginQueryCallback =
    Arc<dyn Fn(usize) -> Option<GuestAllocationOrigin> + Send + Sync>;

struct DeviceRebarRetireTarget {
    buffer_addrs: Weak<crate::cmdlist::BufferAddressRegistry>,
    deferred_buffer_reaper: Weak<crate::resource::DeferredBufferReaper>,
    upload_tracker: Weak<crate::resource::UploadTracker>,
    host: Weak<dyn HostGpu>,
}

/// Active D3D12/DXGI runtime state bound during guest PE32+ execution.
pub struct D3D12RuntimeContext {
    /// Host GPU backend (`VkHost` or `MockHost`).
    pub host: Arc<dyn HostGpu>,
    /// Shared cross-platform frame sink receiving `IDXGISwapChain3::Present` frames.
    pub frame_sink: Arc<FrameSink>,
    /// Optional Win32 event signaler invoked by `ID3D12Fence::SetEventOnCompletion`.
    pub event_signaler: Option<EventSignalerCallback>,
    /// Optional guest virtual-allocation query used by `OpenExistingHeapFromAddress`.
    pub virtual_allocation_query: Option<VirtualAllocationQueryCallback>,
    /// Optional read-only guest XMem logical-extent query used by `#1009` attribution and
    /// opt-in `NYXIA_DIAG_PSB_UMA_MODE=verified_extent` diagnostics.
    pub guest_logical_extent_query: Option<GuestLogicalExtentQueryCallback>,
    /// Optional guest allocator used by committed-resource creation (slots 27 and 127).
    pub resource_allocator: Option<Arc<dyn GuestResourceAllocator>>,
    /// Optional guest virtual-memory pinner gating zero-copy host buffer imports.
    pub memory_pinner: Option<Arc<dyn GuestMemoryPinner>>,
    /// Optional OS dirty-page tracker for persistently mapped shadow upload buffers `>= 16 KiB`.
    pub dirty_page_tracker: Option<Arc<dyn DirtyPageTracker>>,
    /// Optional shared [`ShaderCache`] (used to wire persistent disk caching across devices).
    pub shader_cache: Option<Arc<ShaderCache>>,
    /// Optional Xbox virtual-memory page mapper backing `ID3D12CommandQueue` slot `31` (`+0xF8`).
    pub xbox_vm_mapper: Option<Arc<dyn XboxVirtualMemoryMapper>>,
    /// Optional live `UpdatePageMappingsX` backing-VA alias resolver used by `UmaAutoImporter`,
    /// `BufferAddressRegistry`, and `CreatePlacedResourceX`.
    pub backing_alias_resolver: Option<BackingAliasResolver>,
    /// Optional persistent pipeline usage journal (recorder and predictive prewarm source).
    pub usage_journal: Option<Arc<PipelineUsageJournal>>,
    /// Optional direct ReBAR slab backing resolver (`#1075`).
    rebar_resolver: RwLock<Option<RebarBackingResolver>>,
    /// Optional guest allocation-origin query for `ShadowArena` slab diagnostics (`#1075`).
    allocation_origin_query: RwLock<Option<GuestAllocationOriginQueryCallback>>,
    /// Weak handles to live devices created from this context for zero-UAF timeline-deferred
    /// retirement of allocator-owned ReBAR slab buffers (`#1078`).
    live_rebar_targets: Arc<Mutex<Vec<DeviceRebarRetireTarget>>>,
}

thread_local! {
    static THREAD_CONTEXTS: RefCell<Vec<Arc<D3D12RuntimeContext>>> = const { RefCell::new(Vec::new()) };
}

static PROCESS_CONTEXTS: Mutex<Vec<Arc<D3D12RuntimeContext>>> = Mutex::new(Vec::new());

/// Scoped RAII guard binding a [`D3D12RuntimeContext`] for the current thread (with a
/// process-scoped fallback for secondary guest threads).
pub struct D3D12RuntimeGuard {
    ctx: Arc<D3D12RuntimeContext>,
}

impl Drop for D3D12RuntimeGuard {
    fn drop(&mut self) {
        THREAD_CONTEXTS.with(|stack| {
            let _ = stack.borrow_mut().pop();
        });
        let mut global = PROCESS_CONTEXTS.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(pos) = global.iter().rposition(|c| Arc::ptr_eq(c, &self.ctx)) {
            global.remove(pos);
        }
    }
}

impl D3D12RuntimeContext {
    /// Create a new [`D3D12RuntimeContext`].
    #[must_use]
    pub fn new(
        host: Arc<dyn HostGpu>,
        frame_sink: Arc<FrameSink>,
        event_signaler: Option<EventSignalerCallback>,
    ) -> Arc<Self> {
        Arc::new(Self {
            host,
            frame_sink,
            event_signaler,
            virtual_allocation_query: None,
            guest_logical_extent_query: None,
            resource_allocator: None,
            memory_pinner: None,
            dirty_page_tracker: None,
            shader_cache: None,
            xbox_vm_mapper: None,
            backing_alias_resolver: None,
            usage_journal: None,
            rebar_resolver: RwLock::new(None),
            allocation_origin_query: RwLock::new(None),
            live_rebar_targets: Arc::new(Mutex::new(Vec::new())),
        })
    }

    /// Install or replace the optional [`RebarBackingResolver`] on this context (`#1075`).
    ///
    /// **Snapshot semantics:** devices snapshot this callback at device creation time. Install
    /// (or update) it before creating an `ID3D12Device`; later changes do not affect
    /// already-created devices.
    pub fn set_rebar_resolver(&self, resolver: Option<RebarBackingResolver>) {
        *self
            .rebar_resolver
            .write()
            .unwrap_or_else(|p| p.into_inner()) = resolver;
    }

    /// Return the currently installed [`RebarBackingResolver`], if any (`#1075`).
    #[must_use]
    pub fn rebar_resolver(&self) -> Option<RebarBackingResolver> {
        self.rebar_resolver
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Return a new context sharing this context's existing callbacks and caches with
    /// `resolver` installed for direct ReBAR slab resolution (`#1075`). Call before `enter()`.
    #[must_use]
    pub fn with_rebar_resolver(self: Arc<Self>, resolver: RebarBackingResolver) -> Arc<Self> {
        Arc::new(Self {
            host: Arc::clone(&self.host),
            frame_sink: Arc::clone(&self.frame_sink),
            event_signaler: self.event_signaler.clone(),
            virtual_allocation_query: self.virtual_allocation_query.clone(),
            guest_logical_extent_query: self.guest_logical_extent_query.clone(),
            resource_allocator: self.resource_allocator.clone(),
            memory_pinner: self.memory_pinner.clone(),
            dirty_page_tracker: self.dirty_page_tracker.clone(),
            shader_cache: self.shader_cache.clone(),
            xbox_vm_mapper: self.xbox_vm_mapper.clone(),
            backing_alias_resolver: self.backing_alias_resolver.clone(),
            usage_journal: self.usage_journal.clone(),
            rebar_resolver: RwLock::new(Some(resolver)),
            allocation_origin_query: RwLock::new(self.allocation_origin_query()),
            live_rebar_targets: Arc::clone(&self.live_rebar_targets),
        })
    }

    /// Install or replace the optional [`GuestAllocationOriginQueryCallback`] on this context
    /// (`#1075`).
    ///
    /// **Snapshot semantics:** devices snapshot this callback at device creation time. Install
    /// (or update) it before creating an `ID3D12Device`; later changes do not affect
    /// already-created devices.
    pub fn set_allocation_origin_query(&self, query: Option<GuestAllocationOriginQueryCallback>) {
        *self
            .allocation_origin_query
            .write()
            .unwrap_or_else(|p| p.into_inner()) = query;
    }

    /// Return the currently installed [`GuestAllocationOriginQueryCallback`], if any (`#1075`).
    #[must_use]
    pub fn allocation_origin_query(&self) -> Option<GuestAllocationOriginQueryCallback> {
        self.allocation_origin_query
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Return a new context sharing this context's existing callbacks and caches with
    /// `query` installed for `ShadowArena` slab-origin telemetry (`#1075`). Call before `enter()`.
    #[must_use]
    pub fn with_allocation_origin_query(
        self: Arc<Self>,
        query: GuestAllocationOriginQueryCallback,
    ) -> Arc<Self> {
        Arc::new(Self {
            host: Arc::clone(&self.host),
            frame_sink: Arc::clone(&self.frame_sink),
            event_signaler: self.event_signaler.clone(),
            virtual_allocation_query: self.virtual_allocation_query.clone(),
            guest_logical_extent_query: self.guest_logical_extent_query.clone(),
            resource_allocator: self.resource_allocator.clone(),
            memory_pinner: self.memory_pinner.clone(),
            dirty_page_tracker: self.dirty_page_tracker.clone(),
            shader_cache: self.shader_cache.clone(),
            xbox_vm_mapper: self.xbox_vm_mapper.clone(),
            backing_alias_resolver: self.backing_alias_resolver.clone(),
            usage_journal: self.usage_journal.clone(),
            rebar_resolver: RwLock::new(self.rebar_resolver()),
            allocation_origin_query: RwLock::new(Some(query)),
            live_rebar_targets: Arc::clone(&self.live_rebar_targets),
        })
    }

    /// Return a new context sharing this context's host, frame sink, event signaler,
    /// resource allocator, memory pinner, dirty-page tracker, shader cache, Xbox VM mapper, and
    /// backing-alias resolver with `query` installed. Call before `enter()`.
    #[must_use]
    pub fn with_virtual_allocation_query(
        self: Arc<Self>,
        query: VirtualAllocationQueryCallback,
    ) -> Arc<Self> {
        Arc::new(Self {
            host: Arc::clone(&self.host),
            frame_sink: Arc::clone(&self.frame_sink),
            event_signaler: self.event_signaler.clone(),
            virtual_allocation_query: Some(query),
            guest_logical_extent_query: self.guest_logical_extent_query.clone(),
            resource_allocator: self.resource_allocator.clone(),
            memory_pinner: self.memory_pinner.clone(),
            dirty_page_tracker: self.dirty_page_tracker.clone(),
            shader_cache: self.shader_cache.clone(),
            xbox_vm_mapper: self.xbox_vm_mapper.clone(),
            backing_alias_resolver: self.backing_alias_resolver.clone(),
            usage_journal: self.usage_journal.clone(),
            rebar_resolver: RwLock::new(self.rebar_resolver()),
            allocation_origin_query: RwLock::new(self.allocation_origin_query()),
            live_rebar_targets: Arc::clone(&self.live_rebar_targets),
        })
    }

    /// Return a new context sharing this context's existing callbacks and caches with
    /// `query` installed for read-only XMem logical-extent lookups. Call before `enter()`.
    #[must_use]
    pub fn with_guest_logical_extent_query(
        self: Arc<Self>,
        query: GuestLogicalExtentQueryCallback,
    ) -> Arc<Self> {
        Arc::new(Self {
            host: Arc::clone(&self.host),
            frame_sink: Arc::clone(&self.frame_sink),
            event_signaler: self.event_signaler.clone(),
            virtual_allocation_query: self.virtual_allocation_query.clone(),
            guest_logical_extent_query: Some(query),
            resource_allocator: self.resource_allocator.clone(),
            memory_pinner: self.memory_pinner.clone(),
            dirty_page_tracker: self.dirty_page_tracker.clone(),
            shader_cache: self.shader_cache.clone(),
            xbox_vm_mapper: self.xbox_vm_mapper.clone(),
            backing_alias_resolver: self.backing_alias_resolver.clone(),
            usage_journal: self.usage_journal.clone(),
            rebar_resolver: RwLock::new(self.rebar_resolver()),
            allocation_origin_query: RwLock::new(self.allocation_origin_query()),
            live_rebar_targets: Arc::clone(&self.live_rebar_targets),
        })
    }

    /// Return a new context sharing this context's host, frame sink, event signaler,
    /// virtual-allocation query, memory pinner, dirty-page tracker, shader cache, Xbox VM mapper,
    /// and backing-alias resolver with `allocator` installed. Call before `enter()`.
    #[must_use]
    pub fn with_guest_resource_allocator(
        self: Arc<Self>,
        allocator: Arc<dyn GuestResourceAllocator>,
    ) -> Arc<Self> {
        Arc::new(Self {
            host: Arc::clone(&self.host),
            frame_sink: Arc::clone(&self.frame_sink),
            event_signaler: self.event_signaler.clone(),
            virtual_allocation_query: self.virtual_allocation_query.clone(),
            guest_logical_extent_query: self.guest_logical_extent_query.clone(),
            resource_allocator: Some(allocator),
            memory_pinner: self.memory_pinner.clone(),
            dirty_page_tracker: self.dirty_page_tracker.clone(),
            shader_cache: self.shader_cache.clone(),
            xbox_vm_mapper: self.xbox_vm_mapper.clone(),
            backing_alias_resolver: self.backing_alias_resolver.clone(),
            usage_journal: self.usage_journal.clone(),
            rebar_resolver: RwLock::new(self.rebar_resolver()),
            allocation_origin_query: RwLock::new(self.allocation_origin_query()),
            live_rebar_targets: Arc::clone(&self.live_rebar_targets),
        })
    }

    /// Return a new context sharing this context's host, frame sink, event signaler,
    /// virtual-allocation query, resource allocator, dirty-page tracker, shader cache, Xbox VM
    /// mapper, and backing-alias resolver with `pinner` installed. Call before `enter()`.
    #[must_use]
    pub fn with_guest_memory_pinner(
        self: Arc<Self>,
        pinner: Arc<dyn GuestMemoryPinner>,
    ) -> Arc<Self> {
        Arc::new(Self {
            host: Arc::clone(&self.host),
            frame_sink: Arc::clone(&self.frame_sink),
            event_signaler: self.event_signaler.clone(),
            virtual_allocation_query: self.virtual_allocation_query.clone(),
            guest_logical_extent_query: self.guest_logical_extent_query.clone(),
            resource_allocator: self.resource_allocator.clone(),
            memory_pinner: Some(pinner),
            dirty_page_tracker: self.dirty_page_tracker.clone(),
            shader_cache: self.shader_cache.clone(),
            xbox_vm_mapper: self.xbox_vm_mapper.clone(),
            backing_alias_resolver: self.backing_alias_resolver.clone(),
            usage_journal: self.usage_journal.clone(),
            rebar_resolver: RwLock::new(self.rebar_resolver()),
            allocation_origin_query: RwLock::new(self.allocation_origin_query()),
            live_rebar_targets: Arc::clone(&self.live_rebar_targets),
        })
    }

    /// Return a new context sharing this context's host, frame sink, event signaler,
    /// virtual-allocation query, resource allocator, memory pinner, shader cache, Xbox VM mapper,
    /// and backing-alias resolver with `tracker` installed. Call before `enter()`.
    #[must_use]
    pub fn with_dirty_page_tracker(
        self: Arc<Self>,
        tracker: Arc<dyn DirtyPageTracker>,
    ) -> Arc<Self> {
        Arc::new(Self {
            host: Arc::clone(&self.host),
            frame_sink: Arc::clone(&self.frame_sink),
            event_signaler: self.event_signaler.clone(),
            virtual_allocation_query: self.virtual_allocation_query.clone(),
            guest_logical_extent_query: self.guest_logical_extent_query.clone(),
            resource_allocator: self.resource_allocator.clone(),
            memory_pinner: self.memory_pinner.clone(),
            dirty_page_tracker: Some(tracker),
            shader_cache: self.shader_cache.clone(),
            xbox_vm_mapper: self.xbox_vm_mapper.clone(),
            backing_alias_resolver: self.backing_alias_resolver.clone(),
            usage_journal: self.usage_journal.clone(),
            rebar_resolver: RwLock::new(self.rebar_resolver()),
            allocation_origin_query: RwLock::new(self.allocation_origin_query()),
            live_rebar_targets: Arc::clone(&self.live_rebar_targets),
        })
    }

    /// Return the installed OS dirty-page tracker, if any.
    #[must_use]
    pub fn dirty_page_tracker(&self) -> Option<Arc<dyn DirtyPageTracker>> {
        self.dirty_page_tracker.clone()
    }

    /// Return a new context sharing this context's host, frame sink, event signaler,
    /// virtual-allocation query, resource allocator, memory pinner, dirty-page tracker, Xbox VM
    /// mapper, and backing-alias resolver with `shader_cache` installed. Call before `enter()`.
    #[must_use]
    pub fn with_shader_cache(self: Arc<Self>, shader_cache: Arc<ShaderCache>) -> Arc<Self> {
        Arc::new(Self {
            host: Arc::clone(&self.host),
            frame_sink: Arc::clone(&self.frame_sink),
            event_signaler: self.event_signaler.clone(),
            virtual_allocation_query: self.virtual_allocation_query.clone(),
            guest_logical_extent_query: self.guest_logical_extent_query.clone(),
            resource_allocator: self.resource_allocator.clone(),
            memory_pinner: self.memory_pinner.clone(),
            dirty_page_tracker: self.dirty_page_tracker.clone(),
            shader_cache: Some(shader_cache),
            xbox_vm_mapper: self.xbox_vm_mapper.clone(),
            backing_alias_resolver: self.backing_alias_resolver.clone(),
            usage_journal: self.usage_journal.clone(),
            rebar_resolver: RwLock::new(self.rebar_resolver()),
            allocation_origin_query: RwLock::new(self.allocation_origin_query()),
            live_rebar_targets: Arc::clone(&self.live_rebar_targets),
        })
    }

    /// Return a new context sharing this context's existing callbacks and caches with
    /// `mapper` installed for Xbox `ID3D12CommandQueue` slot `31` (`+0xF8`). Call before `enter()`.
    #[must_use]
    pub fn with_xbox_virtual_memory_mapper(
        self: Arc<Self>,
        mapper: Arc<dyn XboxVirtualMemoryMapper>,
    ) -> Arc<Self> {
        Arc::new(Self {
            host: Arc::clone(&self.host),
            frame_sink: Arc::clone(&self.frame_sink),
            event_signaler: self.event_signaler.clone(),
            virtual_allocation_query: self.virtual_allocation_query.clone(),
            guest_logical_extent_query: self.guest_logical_extent_query.clone(),
            resource_allocator: self.resource_allocator.clone(),
            memory_pinner: self.memory_pinner.clone(),
            dirty_page_tracker: self.dirty_page_tracker.clone(),
            shader_cache: self.shader_cache.clone(),
            xbox_vm_mapper: Some(mapper),
            backing_alias_resolver: self.backing_alias_resolver.clone(),
            usage_journal: self.usage_journal.clone(),
            rebar_resolver: RwLock::new(self.rebar_resolver()),
            allocation_origin_query: RwLock::new(self.allocation_origin_query()),
            live_rebar_targets: Arc::clone(&self.live_rebar_targets),
        })
    }

    /// Return a new context sharing this context's existing callbacks and caches with
    /// `resolver` installed for zero-copy `UpdatePageMappingsX` backing-VA aliasing. Call before
    /// `enter()`.
    #[must_use]
    pub fn with_backing_alias_resolver(
        self: Arc<Self>,
        resolver: BackingAliasResolver,
    ) -> Arc<Self> {
        Arc::new(Self {
            host: Arc::clone(&self.host),
            frame_sink: Arc::clone(&self.frame_sink),
            event_signaler: self.event_signaler.clone(),
            virtual_allocation_query: self.virtual_allocation_query.clone(),
            guest_logical_extent_query: self.guest_logical_extent_query.clone(),
            resource_allocator: self.resource_allocator.clone(),
            memory_pinner: self.memory_pinner.clone(),
            dirty_page_tracker: self.dirty_page_tracker.clone(),
            shader_cache: self.shader_cache.clone(),
            xbox_vm_mapper: self.xbox_vm_mapper.clone(),
            backing_alias_resolver: Some(resolver),
            usage_journal: self.usage_journal.clone(),
            rebar_resolver: RwLock::new(self.rebar_resolver()),
            allocation_origin_query: RwLock::new(self.allocation_origin_query()),
            live_rebar_targets: Arc::clone(&self.live_rebar_targets),
        })
    }

    /// Return a new context sharing this context's existing callbacks and caches with the
    /// persistent pipeline usage `journal` installed (recorder and prewarm source). Call before
    /// `enter()`; the device attaches it before any pipeline is created.
    #[must_use]
    pub fn with_usage_journal(self: Arc<Self>, journal: Arc<PipelineUsageJournal>) -> Arc<Self> {
        Arc::new(Self {
            host: Arc::clone(&self.host),
            frame_sink: Arc::clone(&self.frame_sink),
            event_signaler: self.event_signaler.clone(),
            virtual_allocation_query: self.virtual_allocation_query.clone(),
            guest_logical_extent_query: self.guest_logical_extent_query.clone(),
            resource_allocator: self.resource_allocator.clone(),
            memory_pinner: self.memory_pinner.clone(),
            dirty_page_tracker: self.dirty_page_tracker.clone(),
            shader_cache: self.shader_cache.clone(),
            xbox_vm_mapper: self.xbox_vm_mapper.clone(),
            backing_alias_resolver: self.backing_alias_resolver.clone(),
            usage_journal: Some(journal),
            rebar_resolver: RwLock::new(self.rebar_resolver()),
            allocation_origin_query: RwLock::new(self.allocation_origin_query()),
            live_rebar_targets: Arc::clone(&self.live_rebar_targets),
        })
    }

    fn register_live_rebar_target(&self, state: &DeviceState) {
        let mut targets = self
            .live_rebar_targets
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        targets.retain(|t| {
            t.buffer_addrs.strong_count() > 0
                && t.deferred_buffer_reaper.strong_count() > 0
                && t.host.strong_count() > 0
        });
        targets.push(DeviceRebarRetireTarget {
            buffer_addrs: Arc::downgrade(&state.buffer_addrs),
            deferred_buffer_reaper: Arc::downgrade(&state.deferred_buffer_reaper),
            upload_tracker: Arc::downgrade(&state.upload_tracker),
            host: Arc::downgrade(&state.host),
        });
    }

    /// Queue a host/DirectStorage guest-memory write completion `[guest_va, guest_va + byte_len)`
    /// across all live devices created from this context.
    ///
    /// Never locks D3D12 submission, bucket, or recording mutexes; drained on the next
    /// `UploadTracker::flush_all_mapped` before `ShadowArenaOwner` reconciliation.
    pub fn notify_guest_write_range(&self, guest_va: u64, byte_len: usize) {
        if guest_va == 0 || byte_len == 0 || guest_va.checked_add(byte_len as u64).is_none() {
            return;
        }
        let trackers: Vec<Arc<crate::resource::UploadTracker>> = {
            let mut targets = self
                .live_rebar_targets
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let mut upgraded = Vec::with_capacity(targets.len());
            targets.retain(|t| {
                let alive = t.buffer_addrs.strong_count() > 0
                    && t.deferred_buffer_reaper.strong_count() > 0
                    && t.host.strong_count() > 0;
                if alive && let Some(tracker) = t.upload_tracker.upgrade() {
                    upgraded.push(tracker);
                }
                alive
            });
            upgraded
        };
        for tracker in trackers {
            tracker.notify_guest_write(guest_va, byte_len);
        }
    }

    /// Evict `buf_id` from all live devices created from this context and, when exactly one live
    /// device remains, transfer ownership of `buf_id` onto that device's
    /// [`crate::resource::DeferredBufferReaper`] timeline without stalling on `wait_idle()`.
    ///
    /// Returns `true` when ownership was transferred (the caller must NOT push `buf_id` into its
    /// own deferred list or call `destroy_buffer` a second time). Returns `false` when zero or
    /// multiple live devices exist; `buf_id` has still been evicted from every live device's
    /// `buffer_addrs`, and the caller should fall back to `wait_idle()` + destroy.
    pub fn retire_rebar_buffer_on_live_devices(
        &self,
        buf_id: gantry_host_api::BufferId,
        estimated_bytes: u64,
    ) -> bool {
        let live: Vec<(
            Arc<crate::cmdlist::BufferAddressRegistry>,
            Arc<crate::resource::DeferredBufferReaper>,
            Arc<dyn HostGpu>,
        )> = {
            let mut targets = self
                .live_rebar_targets
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let mut upgraded = Vec::with_capacity(targets.len());
            targets.retain(|t| {
                match (
                    t.buffer_addrs.upgrade(),
                    t.deferred_buffer_reaper.upgrade(),
                    t.host.upgrade(),
                ) {
                    (Some(ba), Some(reaper), Some(host)) => {
                        upgraded.push((ba, reaper, host));
                        true
                    }
                    _ => false,
                }
            });
            upgraded
        };
        for (ba, _, _) in &live {
            ba.remove_by_id(buf_id);
        }
        if live.len() == 1 {
            let (_, reaper, host) = &live[0];
            reaper.retire_buffer(&**host, buf_id, estimated_bytes);
            return true;
        }
        false
    }

    /// Bind this context for the lifetime of the returned [`D3D12RuntimeGuard`].
    #[must_use]
    pub fn enter(self: &Arc<Self>) -> D3D12RuntimeGuard {
        THREAD_CONTEXTS.with(|stack| {
            stack.borrow_mut().push(Arc::clone(self));
        });
        PROCESS_CONTEXTS
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(Arc::clone(self));
        D3D12RuntimeGuard {
            ctx: Arc::clone(self),
        }
    }

    /// Retrieve the currently active [`D3D12RuntimeContext`] for the calling thread,
    /// falling back to the most recently entered process-wide context.
    #[must_use]
    pub fn current() -> Option<Arc<Self>> {
        let local = THREAD_CONTEXTS.with(|stack| stack.borrow().last().cloned());
        if local.is_some() {
            return local;
        }
        PROCESS_CONTEXTS
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .last()
            .cloned()
    }
}

/// [`crate::dxgi::FrameSink::is_quiet_exit`] for objects with no sink of their own (fences,
/// command lists).
pub(crate) fn current_context_is_quiet_exit() -> bool {
    D3D12RuntimeContext::current().is_some_and(|ctx| ctx.frame_sink.is_quiet_exit())
}

/// Whether a failed call of an object with no sink of its own may be hidden from the guest: a
/// quiet exit is under way and `error` is the refusal of a closed session.
pub(crate) fn refused_by_quiet_exit(host: &dyn HostGpu, error: &GpuError) -> bool {
    current_context_is_quiet_exit() && crate::session_host::refused_by_closed_session(host, error)
}

pub(crate) fn create_runtime_device(
    ctx: &D3D12RuntimeContext,
    device_origin: DeviceOrigin,
) -> ComPtr<ID3D12Device> {
    let fence_signaler: Option<FenceEventSignaler> =
        ctx.event_signaler.as_ref().map(|cb| -> FenceEventSignaler {
            let cb = Arc::clone(cb);
            Arc::new(move |h_event: *mut c_void| {
                if !h_event.is_null() {
                    cb(h_event as u64);
                }
            })
        });

    let dev = create_device_with_callbacks_and_origin_and_rebar(
        Arc::clone(&ctx.host),
        fence_signaler,
        ctx.virtual_allocation_query.clone(),
        ctx.guest_logical_extent_query.clone(),
        ctx.resource_allocator.clone(),
        ctx.memory_pinner.clone(),
        ctx.dirty_page_tracker.clone(),
        ctx.shader_cache.clone(),
        ctx.backing_alias_resolver.clone(),
        ctx.rebar_resolver(),
        ctx.allocation_origin_query(),
        device_origin,
    );
    ctx.register_live_rebar_target(&dev.state);
    if let Some(mapper) = &ctx.xbox_vm_mapper {
        mapper.register_pin_releaser(dev.state.uma_importer.weak_pin_releaser());
        mapper.register_sparse_alias_clearer(dev.state.uma_importer.weak_sparse_alias_clearer());
    }
    if let Some(journal) = &ctx.usage_journal {
        // Attach before the device is handed to the guest so no pipeline predates the journal.
        dev.state.attach_usage_journal(Arc::clone(journal));
    }
    let pacer_weak = Arc::downgrade(&dev.state.frame_pacer);
    let stop_hook: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        if let Some(pacer) = pacer_weak.upgrade() {
            pacer.request_stop();
        }
    });
    ctx.frame_sink
        .register_stop_listener(Arc::downgrade(&stop_hook));
    *dev.state
        .frame_pacer_stop_hook
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(stop_hook);
    dev
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `d3d12.dll!D3D12CreateDevice`.
///
/// # Safety
/// `pp_device` (when non-null) must point to a writable `*mut c_void`, and `riid` (when non-null)
/// must point to a valid [`GUID`].
pub unsafe extern "win64" fn win64_d3d12_create_device(
    _p_adapter: *mut c_void,
    _minimum_feature_level: u32,
    riid: *const GUID,
    pp_device: *mut *mut c_void,
) -> HRESULT {
    if d3d12_trace_enabled() {
        // SAFETY: `riid` is only dereferenced when non-null, per caller contract.
        let riid_bytes = if riid.is_null() {
            None
        } else {
            Some(guid_to_bytes(unsafe { &*riid }))
        };
        eprintln!(
            "[nyxia-d3d12] D3D12CreateDevice(min_feature_level=0x{_minimum_feature_level:x}, riid={}, pp_device={pp_device:p})",
            format_iid_bytes(riid_bytes)
        );
    }
    if !pp_device.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pp_device = std::ptr::null_mut() };
    }
    let Some(ctx) = D3D12RuntimeContext::current() else {
        return E_FAIL;
    };
    if pp_device.is_null() {
        if riid.is_null() {
            return S_FALSE;
        }
        // SAFETY: `riid` is non-null; copied once with an unaligned read.
        let iid = unsafe { std::ptr::read_unaligned(riid) };
        return if iid == IID_IUNKNOWN || DeviceState::IIDS.contains(&iid) {
            S_FALSE
        } else {
            E_NOINTERFACE
        };
    }

    let dev = create_runtime_device(&ctx, DeviceOrigin::Windows);
    if !riid.is_null() {
        // SAFETY: Valid `ID3D12Device` COM pointer and caller-provided `riid`.
        let hr =
            unsafe { ((*dev.vtbl).unknown.query_interface)(dev.as_void_ptr(), riid, pp_device) };
        drop(dev);
        return hr;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_device = dev.into_raw() as *mut c_void };
    S_OK
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `d3d12_xs!D3D12XboxCreateDevice`.
///
/// `adapter` and `params` are opaque and never dereferenced (`params` may be null or any pointer).
/// `riid` is read exactly once into a local copy when non-null. Emits one trace line with the
/// actual result when `NYXIA_TRACE_D3D12` is enabled.
///
/// # Safety
/// `riid` (when non-null) must point to a readable 16-byte COM `GUID`, and `ppv_device`
/// (when non-null) must point to a writable `*mut c_void`.
pub unsafe extern "win64" fn win64_d3d12_xbox_create_device(
    adapter: *mut c_void,
    params: *const c_void,
    riid: *const [u8; 16],
    ppv_device: *mut *mut c_void,
) -> i32 {
    // Read the guest IID exactly once into a local copy; never dereference `riid` again.
    // SAFETY: `riid` is only dereferenced when non-null, per caller contract.
    let riid_bytes: Option<[u8; 16]> = if riid.is_null() {
        None
    } else {
        Some(unsafe { std::ptr::read(riid) })
    };
    // SAFETY: Same pointer contract as this thunk; opaque arguments are forwarded untouched.
    let hr = unsafe { xbox_create_device_inner(riid_bytes, ppv_device) };
    crate::trace::trace_xbox_create_device(adapter, params, riid_bytes, ppv_device, hr);
    hr
}
}

unsafe fn xbox_create_device_inner(
    riid_bytes: Option<[u8; 16]>,
    ppv_device: *mut *mut c_void,
) -> i32 {
    if !ppv_device.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *ppv_device = std::ptr::null_mut() };
    }
    let Some(riid_bytes) = riid_bytes else {
        return E_INVALIDARG;
    };
    let iid = crate::trace::guid_from_bytes(riid_bytes);
    let Some(ctx) = D3D12RuntimeContext::current() else {
        return E_FAIL;
    };
    if ppv_device.is_null() {
        return if iid == IID_IUNKNOWN || DeviceState::IIDS.contains(&iid) {
            S_FALSE
        } else {
            E_NOINTERFACE
        };
    }

    let dev = create_runtime_device(&ctx, DeviceOrigin::Xbox);
    // SAFETY: Valid `ID3D12Device` COM pointer, stack `iid`, and non-null `ppv_device`.
    let hr = unsafe { ((*dev.vtbl).unknown.query_interface)(dev.as_void_ptr(), &iid, ppv_device) };
    drop(dev);
    hr
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `dxgi.dll!CreateDXGIFactory1`.
///
/// # Safety
/// `pp_factory` (when non-null) must point to a writable `*mut c_void`, and `riid` (when non-null)
/// must point to a valid [`GUID`].
pub unsafe extern "win64" fn win64_create_dxgi_factory1(
    riid: *const GUID,
    pp_factory: *mut *mut c_void,
) -> HRESULT {
    if d3d12_trace_enabled() {
        // SAFETY: `riid` is only dereferenced when non-null, per caller contract.
        let riid_bytes = if riid.is_null() {
            None
        } else {
            Some(guid_to_bytes(unsafe { &*riid }))
        };
        eprintln!(
            "[nyxia-d3d12] CreateDXGIFactory1(riid={}, pp_factory={pp_factory:p})",
            format_iid_bytes(riid_bytes)
        );
    }
    unsafe { win64_create_dxgi_factory2(0, riid, pp_factory) }
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `dxgi.dll!CreateDXGIFactory2`.
///
/// # Safety
/// `pp_factory` (when non-null) must point to a writable `*mut c_void`, and `riid` (when non-null)
/// must point to a valid [`GUID`].
pub unsafe extern "win64" fn win64_create_dxgi_factory2(
    flags: u32,
    riid: *const GUID,
    pp_factory: *mut *mut c_void,
) -> HRESULT {
    if d3d12_trace_enabled() {
        // SAFETY: `riid` is only dereferenced when non-null, per caller contract.
        let riid_bytes = if riid.is_null() {
            None
        } else {
            Some(guid_to_bytes(unsafe { &*riid }))
        };
        eprintln!(
            "[nyxia-d3d12] CreateDXGIFactory2(flags=0x{flags:x}, riid={}, pp_factory={pp_factory:p})",
            format_iid_bytes(riid_bytes)
        );
    }
    if pp_factory.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_factory = std::ptr::null_mut() };
    let Some(ctx) = D3D12RuntimeContext::current() else {
        return E_FAIL;
    };

    let factory = create_dxgi_factory4(Arc::clone(&ctx.host), Arc::clone(&ctx.frame_sink), flags);
    if !riid.is_null() {
        // SAFETY: Valid `IDXGIFactory4` COM pointer and caller-provided `riid`.
        let hr = unsafe {
            ((*factory.vtbl).unknown.query_interface)(factory.as_void_ptr(), riid, pp_factory)
        };
        drop(factory);
        return hr;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_factory = factory.into_raw() as *mut c_void };
    S_OK
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `d3d12.dll!D3D12SerializeRootSignature`.
///
/// # Safety
/// `p_root_signature` must point to a valid [`D3D12_ROOT_SIGNATURE_DESC`], and `pp_blob`
/// (when non-null) must point to a writable `*mut c_void`.
pub unsafe extern "win64" fn win64_d3d12_serialize_root_signature(
    p_root_signature: *const D3D12_ROOT_SIGNATURE_DESC,
    version: u32,
    pp_blob: *mut *mut c_void,
    pp_error_blob: *mut *mut c_void,
) -> HRESULT {
    if d3d12_trace_enabled() {
        eprintln!(
            "[nyxia-d3d12] D3D12SerializeRootSignature(version={version}, pp_blob={pp_blob:p})"
        );
    }
    if !pp_error_blob.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pp_error_blob = std::ptr::null_mut() };
    }
    if pp_blob.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_blob = std::ptr::null_mut() };
    if p_root_signature.is_null() || version != D3D_ROOT_SIGNATURE_VERSION_1_0 {
        return E_INVALIDARG;
    }
    // SAFETY: Caller guarantees valid `D3D12_ROOT_SIGNATURE_DESC`.
    let desc = unsafe { &*p_root_signature };
    match unsafe { serialize_root_signature_desc(desc) } {
        Ok(bytes) => {
            let blob = create_blob(bytes);
            // SAFETY: Checked non-null.
            unsafe { *pp_blob = blob.into_raw() as *mut c_void };
            S_OK
        }
        Err((hr, msg)) => {
            if !pp_error_blob.is_null() {
                let mut err_bytes = msg.into_bytes();
                err_bytes.push(0);
                let err_blob = create_blob(err_bytes);
                // SAFETY: Checked non-null.
                unsafe { *pp_error_blob = err_blob.into_raw() as *mut c_void };
            }
            hr
        }
    }
}
}

const ROOT_SIG_TRACE_CAP: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SerializeVersionedRootSigOutcome<'a> {
    Ok { bytes: usize },
    Err { hr: HRESULT, msg: &'a str },
}

fn try_take_trace_slot(counter: &AtomicU32, limit: u32) -> bool {
    let mut current = counter.load(Ordering::Relaxed);
    loop {
        if current >= limit {
            return false;
        }
        match counter.compare_exchange_weak(
            current,
            current + 1,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return true,
            Err(observed) => current = observed,
        }
    }
}

fn sanitize_trace_message(msg: &str) -> String {
    let mut out = String::with_capacity(msg.len());
    for ch in msg.chars() {
        match ch {
            '\r' | '\n' | '\t' => out.push(' '),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn format_serialize_versioned_root_signature_trace(
    version: Option<u32>,
    outcome: SerializeVersionedRootSigOutcome<'_>,
) -> String {
    let version_desc = match version {
        Some(v) => v.to_string(),
        None => "none".to_string(),
    };
    match outcome {
        SerializeVersionedRootSigOutcome::Ok { bytes } => format!(
            "[nyxia-d3d12] D3D12SerializeVersionedRootSignature(version={version_desc}) bytes={bytes} -> S_OK"
        ),
        SerializeVersionedRootSigOutcome::Err { hr, msg } => format!(
            "[nyxia-d3d12] D3D12SerializeVersionedRootSignature(version={version_desc}) hr={:#x} err={}",
            hr as u32,
            sanitize_trace_message(msg)
        ),
    }
}

fn trace_serialize_versioned_root_signature(
    version: Option<u32>,
    outcome: SerializeVersionedRootSigOutcome<'_>,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static OK_EMITTED: AtomicU32 = AtomicU32::new(0);
    static ERR_EMITTED: AtomicU32 = AtomicU32::new(0);
    let counter = match outcome {
        SerializeVersionedRootSigOutcome::Ok { .. } => &OK_EMITTED,
        SerializeVersionedRootSigOutcome::Err { .. } => &ERR_EMITTED,
    };
    if !try_take_trace_slot(counter, ROOT_SIG_TRACE_CAP) {
        return;
    }
    eprintln!(
        "{}",
        format_serialize_versioned_root_signature_trace(version, outcome)
    );
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `d3d12.dll!D3D12SerializeVersionedRootSignature`.
///
/// # Safety
/// `p_root_signature` must point to a valid [`D3D12_VERSIONED_ROOT_SIGNATURE_DESC`], and
/// `pp_blob` (when non-null) must point to a writable `*mut c_void`.
pub unsafe extern "win64" fn win64_d3d12_serialize_versioned_root_signature(
    p_root_signature: *const D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
    pp_blob: *mut *mut c_void,
    pp_error_blob: *mut *mut c_void,
) -> HRESULT {
    if !pp_error_blob.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pp_error_blob = std::ptr::null_mut() };
    }
    if pp_blob.is_null() {
        trace_serialize_versioned_root_signature(
            None,
            SerializeVersionedRootSigOutcome::Err {
                hr: E_POINTER,
                msg: "null pp_blob",
            },
        );
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_blob = std::ptr::null_mut() };
    if p_root_signature.is_null() {
        trace_serialize_versioned_root_signature(
            None,
            SerializeVersionedRootSigOutcome::Err {
                hr: E_INVALIDARG,
                msg: "null p_root_signature",
            },
        );
        return E_INVALIDARG;
    }
    // SAFETY: Caller guarantees valid `D3D12_VERSIONED_ROOT_SIGNATURE_DESC`.
    let desc = unsafe { &*p_root_signature };
    let version = desc.version;
    match unsafe { serialize_versioned_root_signature_desc(desc) } {
        Ok(bytes) => {
            trace_serialize_versioned_root_signature(
                Some(version),
                SerializeVersionedRootSigOutcome::Ok { bytes: bytes.len() },
            );
            let blob = create_blob(bytes);
            // SAFETY: Checked non-null.
            unsafe { *pp_blob = blob.into_raw() as *mut c_void };
            S_OK
        }
        Err((hr, msg)) => {
            trace_serialize_versioned_root_signature(
                Some(version),
                SerializeVersionedRootSigOutcome::Err { hr, msg: &msg },
            );
            if !pp_error_blob.is_null() {
                let mut err_bytes = msg.into_bytes();
                err_bytes.push(0);
                let err_blob = create_blob(err_bytes);
                // SAFETY: Checked non-null.
                unsafe { *pp_error_blob = err_blob.into_raw() as *mut c_void };
            }
            hr
        }
    }
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `d3d12.dll!D3D12GetDebugInterface`.
///
/// # Safety
/// `ppv_debug` (when non-null) must point to a writable `*mut c_void`.
pub unsafe extern "win64" fn win64_d3d12_get_debug_interface(
    _riid: *const GUID,
    ppv_debug: *mut *mut c_void,
) -> HRESULT {
    if !ppv_debug.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *ppv_debug = std::ptr::null_mut() };
    }
    E_NOINTERFACE
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `d3d12.dll!D3D12CreateRootSignatureDeserializer`.
///
/// # Safety
/// `p_src_data` must be readable for `src_data_size_in_bytes`, `riid` (when non-null) must point
/// to a valid [`GUID`], and `pp_root_signature_deserializer` must point to a writable `*mut c_void`.
pub unsafe extern "win64" fn win64_d3d12_create_root_signature_deserializer(
    p_src_data: *const c_void,
    src_data_size_in_bytes: usize,
    riid: *const GUID,
    pp_root_signature_deserializer: *mut *mut c_void,
) -> HRESULT {
    if d3d12_trace_enabled() {
        // SAFETY: `riid` is only dereferenced when non-null, per caller contract.
        let riid_bytes = if riid.is_null() {
            None
        } else {
            Some(guid_to_bytes(unsafe { &*riid }))
        };
        eprintln!(
            "[nyxia-d3d12] D3D12CreateRootSignatureDeserializer(size={src_data_size_in_bytes}, riid={}, pp_deser={pp_root_signature_deserializer:p})",
            format_iid_bytes(riid_bytes)
        );
    }
    if pp_root_signature_deserializer.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_root_signature_deserializer = std::ptr::null_mut() };
    if p_src_data.is_null()
        || src_data_size_in_bytes == 0
        || src_data_size_in_bytes > isize::MAX as usize
    {
        return E_INVALIDARG;
    }
    // SAFETY: Caller guarantees `p_src_data` has `src_data_size_in_bytes` readable bytes.
    let bytes =
        unsafe { std::slice::from_raw_parts(p_src_data.cast::<u8>(), src_data_size_in_bytes) };
    let Some(deser) = create_root_signature_deserializer(bytes).or_else(|| {
        crate::root_sig_container::transcode_dxbc_rts0_to_nyrs_blob(bytes)
            .ok()
            .and_then(|nyrs_blob| create_root_signature_deserializer(&nyrs_blob))
    }) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
        // SAFETY: Valid `ID3D12RootSignatureDeserializer` COM pointer and caller-provided `riid`.
        let hr = unsafe {
            ((*deser.vtbl).unknown.query_interface)(
                deser.as_void_ptr(),
                riid,
                pp_root_signature_deserializer,
            )
        };
        drop(deser);
        return hr;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_root_signature_deserializer = deser.into_raw() as *mut c_void };
    S_OK
}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `d3d12.dll!D3D12CreateVersionedRootSignatureDeserializer`.
///
/// # Safety
/// `p_src_data` must be readable for `src_data_size_in_bytes`, `riid` (when non-null) must point
/// to a valid [`GUID`], and `pp_root_signature_deserializer` must point to a writable `*mut c_void`.
pub unsafe extern "win64" fn win64_d3d12_create_versioned_root_signature_deserializer(
    p_src_data: *const c_void,
    src_data_size_in_bytes: usize,
    riid: *const GUID,
    pp_root_signature_deserializer: *mut *mut c_void,
) -> HRESULT {
    if d3d12_trace_enabled() {
        // SAFETY: `riid` is only dereferenced when non-null, per caller contract.
        let riid_bytes = if riid.is_null() {
            None
        } else {
            Some(guid_to_bytes(unsafe { &*riid }))
        };
        eprintln!(
            "[nyxia-d3d12] D3D12CreateVersionedRootSignatureDeserializer(size={src_data_size_in_bytes}, riid={}, pp_deser={pp_root_signature_deserializer:p})",
            format_iid_bytes(riid_bytes)
        );
    }
    if pp_root_signature_deserializer.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_root_signature_deserializer = std::ptr::null_mut() };
    if p_src_data.is_null()
        || src_data_size_in_bytes == 0
        || src_data_size_in_bytes > isize::MAX as usize
    {
        return E_INVALIDARG;
    }
    // SAFETY: Caller guarantees `p_src_data` has `src_data_size_in_bytes` readable bytes.
    let bytes =
        unsafe { std::slice::from_raw_parts(p_src_data.cast::<u8>(), src_data_size_in_bytes) };
    let Some(deser) = create_versioned_root_signature_deserializer(bytes).or_else(|| {
        crate::root_sig_container::transcode_dxbc_rts0_to_nyrs_blob(bytes)
            .ok()
            .and_then(|nyrs_blob| create_versioned_root_signature_deserializer(&nyrs_blob))
    }) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
        // SAFETY: Valid `ID3D12VersionedRootSignatureDeserializer` COM pointer and `riid`.
        let hr = unsafe {
            ((*deser.vtbl).unknown.query_interface)(
                deser.as_void_ptr(),
                riid,
                pp_root_signature_deserializer,
            )
        };
        drop(deser);
        return hr;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_root_signature_deserializer = deser.into_raw() as *mut c_void };
    S_OK
}
}

/// Export table of `(module_name, symbol_name, fn_addr)` entries for `nyxia-hle::ExportRegistry`.
#[must_use]
pub fn d3d12_export_table() -> &'static [(&'static str, &'static str, usize)] {
    // Cache function addresses in a static slice via `OnceLock`? No, function pointers cast to
    // `usize` are not `const` in all Rust versions, so we store in a `OnceLock` or return a
    // `LazyLock`.
    static TABLE: OnceLock<[(&'static str, &'static str, usize); 14]> = OnceLock::new();
    TABLE.get_or_init(|| {
        [
            (
                "d3d12.dll",
                "D3D12CreateDevice",
                win64_d3d12_create_device as *const () as usize,
            ),
            (
                "d3d12_xs",
                "D3D12XboxCreateDevice",
                win64_d3d12_xbox_create_device as *const () as usize,
            ),
            (
                "d3d12_xs",
                "D3D12CreateDevice",
                win64_d3d12_create_device as *const () as usize,
            ),
            (
                "d3d12_xs",
                "D3D12SerializeRootSignature",
                win64_d3d12_serialize_root_signature as *const () as usize,
            ),
            (
                "d3d12.dll",
                "D3D12SerializeRootSignature",
                win64_d3d12_serialize_root_signature as *const () as usize,
            ),
            (
                "d3d12.dll",
                "D3D12SerializeVersionedRootSignature",
                win64_d3d12_serialize_versioned_root_signature as *const () as usize,
            ),
            (
                "d3d12_xs.dll",
                "D3D12SerializeVersionedRootSignature",
                win64_d3d12_serialize_versioned_root_signature as *const () as usize,
            ),
            (
                "d3d12.dll",
                "D3D12CreateRootSignatureDeserializer",
                win64_d3d12_create_root_signature_deserializer as *const () as usize,
            ),
            (
                "d3d12_xs.dll",
                "D3D12CreateRootSignatureDeserializer",
                win64_d3d12_create_root_signature_deserializer as *const () as usize,
            ),
            (
                "d3d12.dll",
                "D3D12CreateVersionedRootSignatureDeserializer",
                win64_d3d12_create_versioned_root_signature_deserializer as *const () as usize,
            ),
            (
                "d3d12_xs.dll",
                "D3D12CreateVersionedRootSignatureDeserializer",
                win64_d3d12_create_versioned_root_signature_deserializer as *const () as usize,
            ),
            (
                "d3d12.dll",
                "D3D12GetDebugInterface",
                win64_d3d12_get_debug_interface as *const () as usize,
            ),
            (
                "dxgi.dll",
                "CreateDXGIFactory1",
                win64_create_dxgi_factory1 as *const () as usize,
            ),
            (
                "dxgi.dll",
                "CreateDXGIFactory2",
                win64_create_dxgi_factory2 as *const () as usize,
            ),
        ]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blob::ID3DBlob;
    use crate::root_sig::{ID3D12RootSignatureDeserializer, IID_ID3D12ROOT_SIGNATURE_DESERIALIZER};
    use crate::types::{
        D3D_ROOT_SIGNATURE_VERSION_1_0, D3D12_ROOT_CONSTANTS, D3D12_ROOT_PARAMETER,
        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, D3D12_ROOT_PARAMETER_UNION,
        D3D12_ROOT_SIGNATURE_DESC, D3D12_SHADER_VISIBILITY_ALL,
    };

    #[test]
    fn root_signature_deserializer_round_trip_and_exports() {
        let table = d3d12_export_table();
        assert!(
            table.iter().any(|&(m, s, _)| {
                m == "d3d12.dll" && s == "D3D12CreateRootSignatureDeserializer"
            })
        );
        assert!(table.iter().any(|&(m, s, _)| {
            m == "d3d12_xs.dll" && s == "D3D12CreateRootSignatureDeserializer"
        }));

        const D3D12_SHADER_VISIBILITY_VERTEX: u32 = 1;
        let param = D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            u: D3D12_ROOT_PARAMETER_UNION {
                constants: D3D12_ROOT_CONSTANTS {
                    shader_register: 2,
                    register_space: 0,
                    num_32bit_values: 4,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_VERTEX,
        };
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            num_parameters: 1,
            p_parameters: &param,
            num_static_samplers: 0,
            p_static_samplers: std::ptr::null(),
            flags: 0x1, // ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
        };

        let mut blob_ptr: *mut c_void = std::ptr::null_mut();
        let mut err_ptr: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            win64_d3d12_serialize_root_signature(
                &desc,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut blob_ptr,
                &mut err_ptr,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!blob_ptr.is_null());

        let blob = blob_ptr as *mut ID3DBlob;
        let data_ptr = unsafe { ((*(*blob).vtbl).get_buffer_pointer)(blob_ptr) };
        let data_len = unsafe { ((*(*blob).vtbl).get_buffer_size)(blob_ptr) };

        let mut deser_ptr: *mut c_void = std::ptr::null_mut();
        let hr_deser = unsafe {
            win64_d3d12_create_root_signature_deserializer(
                data_ptr,
                data_len,
                &IID_ID3D12ROOT_SIGNATURE_DESERIALIZER,
                &mut deser_ptr,
            )
        };
        assert_eq!(hr_deser, S_OK);
        assert!(!deser_ptr.is_null());

        let deser = deser_ptr as *mut ID3D12RootSignatureDeserializer;
        let out_desc = unsafe { &*((*(*deser).vtbl).get_root_signature_desc)(deser_ptr) };
        assert_eq!(out_desc.num_parameters, 1);
        assert_eq!(out_desc.flags, 0x1);
        let out_param = unsafe { &*out_desc.p_parameters };
        assert_eq!(out_param.shader_visibility, D3D12_SHADER_VISIBILITY_VERTEX);
        assert_eq!(
            out_param.parameter_type,
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS
        );
        unsafe {
            assert_eq!(out_param.u.constants.shader_register, 2);
            assert_eq!(out_param.u.constants.num_32bit_values, 4);
            ((*(*deser).vtbl).unknown.release)(deser_ptr);
            ((*(*blob).vtbl).unknown.release)(blob_ptr);
        }
    }

    #[test]
    fn versioned_root_signature_deserializer_round_trip_and_exports() {
        use crate::root_sig::{
            ID3D12VersionedRootSignatureDeserializer,
            IID_ID3D12VERSIONED_ROOT_SIGNATURE_DESERIALIZER,
        };
        use crate::types::{
            D3D_ROOT_SIGNATURE_VERSION_1_1, D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            D3D12_DESCRIPTOR_RANGE1, D3D12_ROOT_DESCRIPTOR_TABLE1,
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, D3D12_ROOT_PARAMETER1,
            D3D12_ROOT_PARAMETER1_UNION, D3D12_ROOT_SIGNATURE_DESC1,
            D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
            D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION,
        };

        let table = d3d12_export_table();
        for module in ["d3d12.dll", "d3d12_xs.dll"] {
            assert!(
                table.iter().any(|&(m, s, _)| {
                    m == module && s == "D3D12SerializeVersionedRootSignature"
                })
            );
            assert!(table.iter().any(|&(m, s, _)| {
                m == module && s == "D3D12CreateVersionedRootSignatureDeserializer"
            }));
        }

        let range = D3D12_DESCRIPTOR_RANGE1 {
            range_type: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            num_descriptors: 2,
            base_shader_register: 0,
            register_space: 0,
            flags: 0x2, // DESCRIPTORS_VOLATILE
            offset_in_descriptors_from_table_start: 0,
        };
        let param = D3D12_ROOT_PARAMETER1 {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            u: D3D12_ROOT_PARAMETER1_UNION {
                descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    num_descriptor_ranges: 1,
                    p_descriptor_ranges: &range,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let versioned = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            u: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION {
                desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    num_parameters: 1,
                    p_parameters: &param,
                    num_static_samplers: 0,
                    p_static_samplers: std::ptr::null(),
                    flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                },
            },
        };

        let mut blob_ptr: *mut c_void = std::ptr::null_mut();
        let mut err_ptr: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            win64_d3d12_serialize_versioned_root_signature(&versioned, &mut blob_ptr, &mut err_ptr)
        };
        assert_eq!(hr, S_OK);
        assert!(!blob_ptr.is_null());

        let blob = blob_ptr as *mut ID3DBlob;
        let data_ptr = unsafe { ((*(*blob).vtbl).get_buffer_pointer)(blob_ptr) };
        let data_len = unsafe { ((*(*blob).vtbl).get_buffer_size)(blob_ptr) };

        let mut deser_ptr: *mut c_void = std::ptr::null_mut();
        let hr_deser = unsafe {
            win64_d3d12_create_versioned_root_signature_deserializer(
                data_ptr,
                data_len,
                &IID_ID3D12VERSIONED_ROOT_SIGNATURE_DESERIALIZER,
                &mut deser_ptr,
            )
        };
        assert_eq!(hr_deser, S_OK);
        assert!(!deser_ptr.is_null());

        let deser = deser_ptr as *mut ID3D12VersionedRootSignatureDeserializer;
        let unconverted =
            unsafe { &*((*(*deser).vtbl).get_unconverted_root_signature_desc)(deser_ptr) };
        assert_eq!(unconverted.version, D3D_ROOT_SIGNATURE_VERSION_1_1);
        unsafe {
            assert_eq!(unconverted.u.desc_1_1.num_parameters, 1);
            assert_eq!(
                unconverted.u.desc_1_1.flags,
                D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED
            );
        }

        let mut desc_1_0_ptr: *const D3D12_VERSIONED_ROOT_SIGNATURE_DESC = std::ptr::null();
        let hr_1_0 = unsafe {
            ((*(*deser).vtbl).get_root_signature_desc_at_version)(
                deser_ptr,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut desc_1_0_ptr,
            )
        };
        assert_eq!(hr_1_0, S_OK);
        assert!(!desc_1_0_ptr.is_null());
        unsafe {
            assert_eq!((*desc_1_0_ptr).version, D3D_ROOT_SIGNATURE_VERSION_1_0);
            assert_eq!((*desc_1_0_ptr).u.desc_1_0.num_parameters, 1);
            let tbl = (*unconverted.u.desc_1_1.p_parameters).u.descriptor_table;
            assert_eq!((*tbl.p_descriptor_ranges).flags, 0x2);
            ((*(*deser).vtbl).unknown.release)(deser_ptr);
            ((*(*blob).vtbl).unknown.release)(blob_ptr);
        }

        // Also verify 1.0-origin blob preserves version == 1.0 and non-ALL visibility
        const D3D12_SHADER_VISIBILITY_PIXEL: u32 = 5;
        let p_1_0 = D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            u: D3D12_ROOT_PARAMETER_UNION {
                constants: D3D12_ROOT_CONSTANTS {
                    shader_register: 1,
                    register_space: 0,
                    num_32bit_values: 2,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_PIXEL,
        };
        let v_1_0 = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            version: D3D_ROOT_SIGNATURE_VERSION_1_0,
            u: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION {
                desc_1_0: D3D12_ROOT_SIGNATURE_DESC {
                    num_parameters: 1,
                    p_parameters: &p_1_0,
                    num_static_samplers: 0,
                    p_static_samplers: std::ptr::null(),
                    flags: 0x1, // ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
                },
            },
        };
        let mut blob_1_0: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                win64_d3d12_serialize_versioned_root_signature(
                    &v_1_0,
                    &mut blob_1_0,
                    std::ptr::null_mut(),
                )
            },
            S_OK
        );
        let b10 = blob_1_0 as *mut ID3DBlob;
        let mut deser_1_0: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                win64_d3d12_create_versioned_root_signature_deserializer(
                    ((*(*b10).vtbl).get_buffer_pointer)(blob_1_0),
                    ((*(*b10).vtbl).get_buffer_size)(blob_1_0),
                    &IID_ID3D12VERSIONED_ROOT_SIGNATURE_DESERIALIZER,
                    &mut deser_1_0,
                )
            },
            S_OK
        );
        let d10 = deser_1_0 as *mut ID3D12VersionedRootSignatureDeserializer;
        let unconv_1_0 =
            unsafe { &*((*(*d10).vtbl).get_unconverted_root_signature_desc)(deser_1_0) };
        assert_eq!(unconv_1_0.version, D3D_ROOT_SIGNATURE_VERSION_1_0);
        unsafe {
            assert_eq!(unconv_1_0.u.desc_1_0.flags, 0x1);
            assert_eq!(
                (*unconv_1_0.u.desc_1_0.p_parameters).shader_visibility,
                D3D12_SHADER_VISIBILITY_PIXEL
            );
            ((*(*d10).vtbl).unknown.release)(deser_1_0);
            ((*(*b10).vtbl).unknown.release)(blob_1_0);
        }
    }

    #[test]
    fn serialize_versioned_root_signature_trace_formats_and_caps() {
        let ok_line = format_serialize_versioned_root_signature_trace(
            Some(2),
            SerializeVersionedRootSigOutcome::Ok { bytes: 48 },
        );
        assert_eq!(
            ok_line,
            "[nyxia-d3d12] D3D12SerializeVersionedRootSignature(version=2) bytes=48 -> S_OK"
        );

        let err_line = format_serialize_versioned_root_signature_trace(
            Some(1),
            SerializeVersionedRootSigOutcome::Err {
                hr: E_INVALIDARG,
                msg: "bad desc\nline two\r\t!",
            },
        );
        assert_eq!(
            err_line,
            "[nyxia-d3d12] D3D12SerializeVersionedRootSignature(version=1) hr=0x80070057 err=bad desc line two  !"
        );
        assert!(!err_line.contains('\n'));
        assert!(!err_line.contains('\r'));

        let null_line = format_serialize_versioned_root_signature_trace(
            None,
            SerializeVersionedRootSigOutcome::Err {
                hr: E_POINTER,
                msg: "null pp_blob",
            },
        );
        assert_eq!(
            null_line,
            "[nyxia-d3d12] D3D12SerializeVersionedRootSignature(version=none) hr=0x80004003 err=null pp_blob"
        );

        let counter = AtomicU32::new(0);
        let allowed = (0..(ROOT_SIG_TRACE_CAP + 10))
            .filter(|_| try_take_trace_slot(&counter, ROOT_SIG_TRACE_CAP))
            .count();
        assert_eq!(allowed, ROOT_SIG_TRACE_CAP as usize);
        assert_eq!(counter.load(Ordering::Relaxed), ROOT_SIG_TRACE_CAP);
    }

    #[test]
    fn root_signature_deserializers_accept_dxbc_rts0_containers() {
        use crate::root_sig::{
            ID3D12VersionedRootSignatureDeserializer,
            IID_ID3D12VERSIONED_ROOT_SIGNATURE_DESERIALIZER,
        };
        use crate::root_sig_container::{DXBC_CONTAINER_MAGIC, RTS0_FOURCC};
        use crate::types::{
            D3D_ROOT_SIGNATURE_VERSION_1_1,
            D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        };

        // Hand-built v1.1 RTS0 part: 1 RootConstants param (b2, space1, 4 dwords, PIXEL) + 0 samplers.
        const D3D12_SHADER_VISIBILITY_PIXEL: u32 = 5;
        let mut rts0 = Vec::new();
        rts0.extend_from_slice(&D3D_ROOT_SIGNATURE_VERSION_1_1.to_le_bytes());
        rts0.extend_from_slice(&1u32.to_le_bytes()); // num_parameters
        rts0.extend_from_slice(&24u32.to_le_bytes()); // parameters_offset
        rts0.extend_from_slice(&0u32.to_le_bytes()); // num_static_samplers
        rts0.extend_from_slice(&48u32.to_le_bytes()); // static_samplers_offset
        rts0.extend_from_slice(
            &D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT.to_le_bytes(),
        );
        // RootParameterHeader (12 bytes at offset 24): type=1 (Constants), vis=5 (Pixel), off=36.
        rts0.extend_from_slice(&D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS.to_le_bytes());
        rts0.extend_from_slice(&D3D12_SHADER_VISIBILITY_PIXEL.to_le_bytes());
        rts0.extend_from_slice(&36u32.to_le_bytes());
        // RootConstants (12 bytes at offset 36): reg=2, space=1, count=4.
        rts0.extend_from_slice(&2u32.to_le_bytes());
        rts0.extend_from_slice(&1u32.to_le_bytes());
        rts0.extend_from_slice(&4u32.to_le_bytes());

        // Wrap alongside a synthetic DXIL chunk inside a DXBC container.
        let fake_dxil = [0xAAu8; 16];
        let part0_off = 32 + 2 * 4;
        let part1_off = part0_off + 8 + fake_dxil.len();
        let total_size = part1_off + 8 + rts0.len();
        let mut container = Vec::with_capacity(total_size);
        container.extend_from_slice(&DXBC_CONTAINER_MAGIC);
        container.extend_from_slice(&[0u8; 16]);
        container.extend_from_slice(&1u16.to_le_bytes());
        container.extend_from_slice(&0u16.to_le_bytes());
        container.extend_from_slice(&(total_size as u32).to_le_bytes());
        container.extend_from_slice(&2u32.to_le_bytes());
        container.extend_from_slice(&(part0_off as u32).to_le_bytes());
        container.extend_from_slice(&(part1_off as u32).to_le_bytes());
        container.extend_from_slice(b"DXIL");
        container.extend_from_slice(&(fake_dxil.len() as u32).to_le_bytes());
        container.extend_from_slice(&fake_dxil);
        container.extend_from_slice(&RTS0_FOURCC);
        container.extend_from_slice(&(rts0.len() as u32).to_le_bytes());
        container.extend_from_slice(&rts0);

        let mut deser_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                win64_d3d12_create_root_signature_deserializer(
                    container.as_ptr().cast::<c_void>(),
                    container.len(),
                    &IID_ID3D12ROOT_SIGNATURE_DESERIALIZER,
                    &mut deser_ptr,
                )
            },
            S_OK
        );
        assert!(!deser_ptr.is_null());
        unsafe {
            let deser = deser_ptr as *mut ID3D12RootSignatureDeserializer;
            let desc = &*((*(*deser).vtbl).get_root_signature_desc)(deser_ptr);
            assert_eq!(desc.num_parameters, 1);
            assert_eq!(
                desc.flags,
                D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
            );
            let p = &*desc.p_parameters;
            assert_eq!(p.parameter_type, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
            assert_eq!(p.shader_visibility, D3D12_SHADER_VISIBILITY_PIXEL);
            assert_eq!(p.u.constants.shader_register, 2);
            assert_eq!(p.u.constants.register_space, 1);
            assert_eq!(p.u.constants.num_32bit_values, 4);
            ((*(*deser).vtbl).unknown.release)(deser_ptr);
        }

        let mut vdeser_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                win64_d3d12_create_versioned_root_signature_deserializer(
                    container.as_ptr().cast::<c_void>(),
                    container.len(),
                    &IID_ID3D12VERSIONED_ROOT_SIGNATURE_DESERIALIZER,
                    &mut vdeser_ptr,
                )
            },
            S_OK
        );
        assert!(!vdeser_ptr.is_null());
        unsafe {
            let vdeser = vdeser_ptr as *mut ID3D12VersionedRootSignatureDeserializer;
            let unconv = &*((*(*vdeser).vtbl).get_unconverted_root_signature_desc)(vdeser_ptr);
            assert_eq!(unconv.version, D3D_ROOT_SIGNATURE_VERSION_1_1);
            assert_eq!(unconv.u.desc_1_1.num_parameters, 1);
            let p = &*unconv.u.desc_1_1.p_parameters;
            assert_eq!(p.shader_visibility, D3D12_SHADER_VISIBILITY_PIXEL);
            assert_eq!(p.u.constants.shader_register, 2);
            assert_eq!(p.u.constants.register_space, 1);
            assert_eq!(p.u.constants.num_32bit_values, 4);
            ((*(*vdeser).vtbl).unknown.release)(vdeser_ptr);
        }
    }
}
