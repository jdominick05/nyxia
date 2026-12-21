//! `ID3D12Resource` COM object and sound `Map`/`Unmap` shadow-buffer staging.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::{OsStr, c_void};
use std::mem::align_of;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
use std::time::Instant;

use gantry_host_api::command::{
    Barrier, BufferTextureCopy, CommandListKind, Extent3, Offset3, SubmitDesc, TextureSubresource,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState as GpuResourceState,
    SubresourceRange, TextureAspect, TextureDesc, TextureUsage,
};
use gantry_host_api::{BufferId, FenceId, GpuError, GpuResult, HostGpu, TextureId, TextureViewId};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_FAIL, E_INVALIDARG, E_NOTIMPL, GUID, HRESULT,
    IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE, IID_ID3D12RESOURCE, IUnknownVtbl,
    S_OK, unknown_vtbl,
};
use crate::exports::{
    DirtyPagePoll, DirtyPageTracker, GuestMemoryPin, GuestResourceAllocator,
    VirtualAllocationQueryCallback, WatchedBufferMemory,
};
use crate::types::{
    D3D12_BOX, D3D12_GPU_VIRTUAL_ADDRESS, D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_RANGE,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAGS, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
    D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, DXGI_FORMAT, DXGI_FORMAT_B4G4R4A4_UNORM,
    DXGI_FORMAT_D16_UNORM_S8_UINT, DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R16_UNORM_X8_TYPELESS,
    dxgi_format_block_info, is_linear_texture_layout, unpack_b4g4r4a4_to_b8g8r8a8,
};

/// Coherence dirty state for one subresource of a dual depth+UAV texture pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirtyState {
    /// Both depth and storage companion backings match (or companion is not yet allocated).
    Clean,
    /// Primary depth texture holds newer data than the storage companion.
    DepthDirty,
    /// Storage companion texture holds newer data than the primary depth texture.
    StorageDirty,
}

/// Per-plane coherence and tracked host resource state for one storage companion plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneSync {
    /// Which backing currently holds the latest contents for this plane.
    pub dirty: DirtyState,
    /// Last tracked host state for this subresource on the plane's storage companion texture.
    pub storage_state: GpuResourceState,
}

impl PlaneSync {
    /// Initial clean state in `Common`.
    pub const INITIAL: Self = Self {
        dirty: DirtyState::Clean,
        storage_state: GpuResourceState::Common,
    };
}

/// Per-subresource coherence and tracked host resource state for a dual depth+UAV pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubresourceSync {
    /// Last tracked host state for this subresource on the primary depth texture.
    pub depth_state: GpuResourceState,
    /// Independent coherence state for the depth-plane storage companion.
    pub depth_plane: PlaneSync,
    /// Independent coherence state for the stencil-plane storage companion.
    pub stencil_plane: PlaneSync,
}

impl SubresourceSync {
    /// Return a shared reference to the plane sync slot for `aspect`.
    #[must_use]
    pub const fn plane(&self, aspect: TextureAspect) -> &PlaneSync {
        match aspect {
            TextureAspect::Stencil => &self.stencil_plane,
            _ => &self.depth_plane,
        }
    }

    /// Return a mutable reference to the plane sync slot for `aspect`.
    pub fn plane_mut(&mut self, aspect: TextureAspect) -> &mut PlaneSync {
        match aspect {
            TextureAspect::Stencil => &mut self.stencil_plane,
            _ => &mut self.depth_plane,
        }
    }
}

/// Independent lazily allocated storage companion slots for depth and stencil planes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DualPlaneCompanions {
    /// Depth-plane storage companion `(TextureId, Format)`.
    pub depth: Option<(TextureId, Format)>,
    /// Stencil-plane storage companion `(TextureId, Format)`.
    pub stencil: Option<(TextureId, Format)>,
}

/// Shared registry mapping primary depth `TextureId`s to their [`DualDepthUavState`].
pub type DualDepthUavRegistry = RwLock<HashMap<TextureId, Arc<DualDepthUavState>>>;

/// Shared state linking a primary depth texture with its lazy, per-plane format-locked storage
/// companions for Xbox-origin slot-133 depth+UAV placed resources.
pub struct DualDepthUavState {
    /// Primary depth texture ID (created without `unordered_access`).
    pub depth_id: TextureId,
    /// Original guest DXGI format (distinguishes `DXGI_FORMAT_D16_UNORM_S8_UINT` from
    /// `DXGI_FORMAT_D32_FLOAT_S8X24_UINT` when both map to `Format::D32FloatS8Uint`).
    pub guest_dxgi_format: DXGI_FORMAT,
    /// Primary depth format (`Format::D16Unorm`, `Format::D32Float`, `Format::D24UnormS8Uint`,
    /// or `Format::D32FloatS8Uint`).
    pub depth_format: Format,
    /// Texture dimension (`D3D12_RESOURCE_DIMENSION_TEXTURE1D` or `TEXTURE2D`).
    pub dimension: u32,
    /// Texture width in texels.
    pub width: u32,
    /// Texture height in texels (`1` for 1D).
    pub height: u32,
    /// Array layer count (`>= 1`).
    pub depth_or_array: u32,
    /// Mip level count (`>= 1`).
    pub mip_levels: u32,
    /// Lazily created, per-plane format-locked storage companion textures (single mutex avoids
    /// lock-ordering issues across depth and stencil planes).
    pub storage: Mutex<DualPlaneCompanions>,
    /// Map from created UAV `TextureViewId` to the plane (`Depth` or `Stencil`) it addresses,
    /// enabling `ClearUnorderedAccessView*` to target the exact companion even across
    /// `CopyDescriptors`.
    pub uav_view_aspects: Mutex<HashMap<TextureViewId, TextureAspect>>,
    /// Lazily created device-local staging buffer for combined depth-stencil plane sync copies,
    /// sized to the maximum texel width across supported planes of `depth_format`.
    pub staging_buffer: Mutex<Option<BufferId>>,
    /// Whether at least one depth/stencil-format SRV has been written against `depth_id`.
    pub has_depth_srv: AtomicBool,
    /// Whether at least one color-format SRV has been written against the depth-plane companion.
    pub has_depth_storage_srv: AtomicBool,
    /// Whether at least one color-format SRV has been written against the stencil-plane companion.
    pub has_stencil_storage_srv: AtomicBool,
    /// Per-subresource coherence state indexed by `mip + layer * mip_levels`.
    pub coherence: Mutex<Vec<SubresourceSync>>,
}

impl DualDepthUavState {
    /// Construct initial dual depth+UAV state for a freshly created depth texture.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        depth_id: TextureId,
        guest_dxgi_format: DXGI_FORMAT,
        depth_format: Format,
        dimension: u32,
        width: u32,
        height: u32,
        depth_or_array: u32,
        mip_levels: u32,
        initial_state: GpuResourceState,
    ) -> Self {
        let layers = depth_or_array.max(1);
        let mips = mip_levels.max(1);
        let count = (layers as usize).saturating_mul(mips as usize);
        let coherence = vec![
            SubresourceSync {
                depth_state: initial_state,
                depth_plane: PlaneSync::INITIAL,
                stencil_plane: PlaneSync::INITIAL,
            };
            count
        ];
        Self {
            depth_id,
            guest_dxgi_format,
            depth_format,
            dimension,
            width: width.max(1),
            height: if dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
                1
            } else {
                height.max(1)
            },
            depth_or_array: layers,
            mip_levels: mips,
            storage: Mutex::new(DualPlaneCompanions::default()),
            uav_view_aspects: Mutex::new(HashMap::new()),
            staging_buffer: Mutex::new(None),
            has_depth_srv: AtomicBool::new(false),
            has_depth_storage_srv: AtomicBool::new(false),
            has_stencil_storage_srv: AtomicBool::new(false),
            coherence: Mutex::new(coherence),
        }
    }

    /// Return the single texture aspect copied between `depth_format` and `storage_fmt`,
    /// or `None` when `storage_fmt` is not a compatible companion format for `depth_format`.
    pub const fn storage_sync_aspect(
        depth_format: Format,
        storage_fmt: Format,
    ) -> Option<TextureAspect> {
        match (depth_format, storage_fmt) {
            (Format::D16Unorm, Format::R16Unorm | Format::R16Uint | Format::R16Float)
            | (Format::D32Float, Format::R32Float | Format::R32Uint | Format::R32Sint)
            | (Format::D32FloatS8Uint, Format::R32Float | Format::R32Uint | Format::R32Sint)
            | (Format::D24UnormS8Uint, Format::R32Uint) => Some(TextureAspect::Depth),
            (
                Format::D32FloatS8Uint | Format::D24UnormS8Uint,
                Format::R8Uint | Format::R8Unorm | Format::R8Sint,
            ) => Some(TextureAspect::Stencil),
            _ => None,
        }
    }

    /// Return `true` when `requested` is a valid bit-compatible color companion format for
    /// `depth_format`.
    pub const fn compatible_storage_format(depth_format: Format, requested: Format) -> bool {
        Self::storage_sync_aspect(depth_format, requested).is_some()
    }

    /// Promote normalized-float depth view formats on Xbox `D16_UNORM_S8_UINT` resources backed
    /// by the lossless `Format::D32FloatS8Uint` superset to `Format::R32Float` for storage
    /// companion allocation and view creation.
    ///
    /// Both `R16_UNORM` and `R32_FLOAT` represent `[0.0, 1.0]` floating-point depth values in
    /// shaders, and `Format::R32Float` reuses the existing GPU-resident `StagedSubresourceCopy`
    /// depth<->storage sync path without reinterpreting integer bits. Non-normalized
    /// integer/float views (`R16_UINT`, `R16_SINT`, `R16_FLOAT`) and non-`D16_UNORM_S8_UINT`
    /// resources (`D32_FLOAT_S8X24_UINT`, `R32G8X24_TYPELESS`, `D16_UNORM`) are left unchanged.
    pub const fn resolve_storage_view_format(
        res_dxgi_fmt: DXGI_FORMAT,
        depth_format: Format,
        view_dxgi_fmt: DXGI_FORMAT,
        view_fmt: Format,
    ) -> Format {
        match (res_dxgi_fmt, depth_format, view_dxgi_fmt) {
            (
                DXGI_FORMAT_D16_UNORM_S8_UINT,
                Format::D32FloatS8Uint,
                DXGI_FORMAT_R16_UNORM | DXGI_FORMAT_R16_UNORM_X8_TYPELESS,
            ) => Format::R32Float,
            _ => view_fmt,
        }
    }

    /// Return the currently locked storage companion `(TextureId, Format)` for `aspect`, if
    /// allocated (`TextureAspect::Depth` or `TextureAspect::Stencil`).
    pub fn storage_for_aspect(&self, aspect: TextureAspect) -> Option<(TextureId, Format)> {
        let guard = self.storage.lock().unwrap_or_else(|p| p.into_inner());
        match aspect {
            TextureAspect::Depth => guard.depth,
            TextureAspect::Stencil => guard.stencil,
            _ => None,
        }
    }

    /// Snapshot both companion slots as `[depth, stencil]`.
    pub fn storage_companions(&self) -> [Option<(TextureAspect, TextureId, Format)>; 2] {
        let guard = self.storage.lock().unwrap_or_else(|p| p.into_inner());
        [
            guard.depth.map(|(id, fmt)| (TextureAspect::Depth, id, fmt)),
            guard
                .stencil
                .map(|(id, fmt)| (TextureAspect::Stencil, id, fmt)),
        ]
    }

    /// Return `true` when at least one storage companion (depth or stencil) is allocated.
    pub fn has_any_storage(&self) -> bool {
        let guard = self.storage.lock().unwrap_or_else(|p| p.into_inner());
        guard.depth.is_some() || guard.stencil.is_some()
    }

    /// Return the format of the sole allocated companion, or `None` if zero or both planes are
    /// allocated (avoiding ambiguity for `DXGI_FORMAT_UNKNOWN` UAV descriptors).
    pub fn sole_storage_format(&self) -> Option<Format> {
        let guard = self.storage.lock().unwrap_or_else(|p| p.into_inner());
        match (guard.depth, guard.stencil) {
            (Some((_, fmt)), None) | (None, Some((_, fmt))) => Some(fmt),
            _ => None,
        }
    }

    /// Return whether at least one color-format SRV has been written against the companion for
    /// `aspect`.
    pub fn has_storage_srv_for_aspect(&self, aspect: TextureAspect) -> bool {
        match aspect {
            TextureAspect::Stencil => self.has_stencil_storage_srv.load(Ordering::Acquire),
            _ => self.has_depth_storage_srv.load(Ordering::Acquire),
        }
    }

    /// Record that a color-format SRV has been written against the companion for `aspect`.
    pub fn mark_storage_srv_for_aspect(&self, aspect: TextureAspect) {
        match aspect {
            TextureAspect::Stencil => self.has_stencil_storage_srv.store(true, Ordering::Release),
            _ => self.has_depth_storage_srv.store(true, Ordering::Release),
        }
    }

    /// Record which storage plane (`Depth` or `Stencil`) a created UAV `TextureViewId` targets.
    pub fn register_uav_view_aspect(&self, view_id: TextureViewId, aspect: TextureAspect) {
        self.uav_view_aspects
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(view_id, aspect);
    }

    /// Resolve the `(TextureAspect, TextureId, Format)` companion targeted by a UAV view.
    ///
    /// Uses the recorded view-to-plane map first; when absent, falls back only if exactly one
    /// plane companion is allocated (never guessing when both exist).
    pub fn storage_for_view(
        &self,
        view_id: TextureViewId,
    ) -> Option<(TextureAspect, TextureId, Format)> {
        let recorded_aspect = self
            .uav_view_aspects
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&view_id)
            .copied();
        let guard = self.storage.lock().unwrap_or_else(|p| p.into_inner());
        match recorded_aspect {
            Some(TextureAspect::Depth) => {
                guard.depth.map(|(id, fmt)| (TextureAspect::Depth, id, fmt))
            }
            Some(TextureAspect::Stencil) => guard
                .stencil
                .map(|(id, fmt)| (TextureAspect::Stencil, id, fmt)),
            Some(_) => None,
            None => match (guard.depth, guard.stencil) {
                (Some((id, fmt)), None) => Some((TextureAspect::Depth, id, fmt)),
                (None, Some((id, fmt))) => Some((TextureAspect::Stencil, id, fmt)),
                _ => None,
            },
        }
    }

    /// Return the flat coherence table index for `(mip, layer)`.
    pub fn subresource_index(&self, mip: u32, layer: u32) -> Option<usize> {
        if mip >= self.mip_levels || layer >= self.depth_or_array {
            return None;
        }
        Some((mip + layer * self.mip_levels) as usize)
    }

    /// Return the texel extent for one mip level.
    pub fn mip_extent(&self, mip: u32) -> Extent3 {
        Extent3::new(
            (self.width >> mip).max(1),
            if self.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
                1
            } else {
                (self.height >> mip).max(1)
            },
            1,
        )
    }

    /// Lazily create and lock the storage companion texture for the plane implied by
    /// `requested_fmt` on first UAV or color-SRV view.
    ///
    /// Depth and stencil planes on combined depth-stencil resources hold independent slots so a
    /// depth-plane companion and a stencil-plane companion can coexist without conflict.
    /// Returns an explicit error string if `requested_fmt` is incompatible with `depth_format`,
    /// conflicts with the already-locked format on the same plane, or fails host creation.
    pub fn ensure_storage(
        &self,
        host: &dyn HostGpu,
        requested_fmt: Format,
    ) -> Result<(TextureId, Format), &'static str> {
        let aspect = Self::storage_sync_aspect(self.depth_format, requested_fmt)
            .ok_or("incompatible_storage_format")?;
        let mut guard = self.storage.lock().unwrap_or_else(|p| p.into_inner());
        let slot = match aspect {
            TextureAspect::Depth => &mut guard.depth,
            TextureAspect::Stencil => &mut guard.stencil,
            _ => return Err("incompatible_storage_format"),
        };
        if let Some((id, locked_fmt)) = *slot {
            if locked_fmt == requested_fmt {
                return Ok((id, locked_fmt));
            }
            return Err("storage_format_conflict");
        }
        let usage = TextureUsage {
            sampled: true,
            render_target: false,
            depth_stencil: false,
            unordered_access: true,
            copy_source: true,
            copy_dest: true,
        };
        let tex_desc = if self.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
            TextureDesc::texture_1d(self.width, requested_fmt, usage)
        } else {
            TextureDesc::texture_2d(self.width, self.height, requested_fmt, usage)
        }
        .with_layers(self.depth_or_array)
        .with_mips(self.mip_levels)
        .in_memory(MemoryClass::Device)
        .starting_in(GpuResourceState::Common);
        let id = host.create_texture(&tex_desc).map_err(|err| match err {
            GpuError::InvalidArgument(_) => "host_invalid_arg",
            GpuError::Unsupported(_) => "host_unsupported",
            GpuError::OutOfMemory => "host_oom",
            GpuError::DeviceLost => "host_device_lost",
            _ => "host_create_storage_failed",
        })?;
        *slot = Some((id, requested_fmt));
        Ok((id, requested_fmt))
    }

    /// Lazily allocate a device-local staging buffer sized for one mip-0 slice of the widest
    /// supported plane of `depth_format` when synchronizing a combined depth-stencil dual resource
    /// via buffer copies.
    ///
    /// Sizing for the maximum plane width guarantees a stencil-first sync (1 byte/texel) never
    /// leaves the cached buffer undersized for a subsequent depth sync (4 bytes/texel).
    pub fn ensure_staging_buffer(
        &self,
        host: &dyn HostGpu,
        copy_aspect: TextureAspect,
    ) -> Result<BufferId, &'static str> {
        let mut guard = self
            .staging_buffer
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Some(id) = *guard {
            return Ok(id);
        }
        let requested_unit = self
            .depth_format
            .texel_size(copy_aspect)
            .ok_or("unsupported_staging_aspect")?;
        let max_unit = [TextureAspect::Depth, TextureAspect::Stencil]
            .into_iter()
            .filter_map(|aspect| self.depth_format.texel_size(aspect))
            .max()
            .unwrap_or(requested_unit);
        let unit = u64::from(max_unit.max(requested_unit));
        let size = u64::from(self.width)
            .checked_mul(u64::from(self.height))
            .and_then(|px| px.checked_mul(unit))
            .ok_or("staging_size_overflow")?
            .max(4)
            .next_multiple_of(4);
        let buf_desc = BufferDesc::new(
            size,
            BufferUsage {
                copy_source: true,
                copy_dest: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Device)
        .starting_in(GpuResourceState::Common);
        let id = host.create_buffer(&buf_desc).map_err(|err| match err {
            GpuError::InvalidArgument(_) => "host_invalid_arg",
            GpuError::Unsupported(_) => "host_unsupported",
            GpuError::OutOfMemory => "host_oom",
            GpuError::DeviceLost => "host_device_lost",
            _ => "host_create_staging_failed",
        })?;
        *guard = Some(id);
        Ok(id)
    }
}

/// Underlying Gantry resource handle.
#[derive(Clone, Copy, Debug)]
pub enum ResourceHandle {
    /// Buffer resource.
    Buffer(BufferId),
    /// Texture resource.
    Texture {
        /// Gantry texture ID.
        id: TextureId,
        /// Gantry texture format.
        format: Format,
    },
}

/// Minimum shadow-buffer size (16 KiB) eligible for OS dirty-page write watching.
pub const DIRTY_PAGE_WATCH_MIN_BYTES: usize = 16 * 1024;

/// Parse the `NYXIA_UPLOAD_FORCE_FULL_FLUSH` kill-switch value (`"1"` enables full-range flushes).
#[must_use]
pub fn parse_force_full_flush_env(value: Option<&OsStr>) -> bool {
    value == Some(OsStr::new("1"))
}

/// Returns `true` when `NYXIA_UPLOAD_FORCE_FULL_FLUSH=1` forces conservative full-range upload
/// flushes for A/B bisection.
#[must_use]
pub fn upload_force_full_flush() -> bool {
    static FORCE_FULL: OnceLock<bool> = OnceLock::new();
    *FORCE_FULL.get_or_init(|| {
        parse_force_full_flush_env(std::env::var_os("NYXIA_UPLOAD_FORCE_FULL_FLUSH").as_deref())
    })
}

/// Normalize an optional `D3D12_RANGE` written range against `size`.
///
/// - `None` (null pointer) conservatively yields `Some(0..size)` (or `None` when `size == 0`).
/// - `end <= begin` (including `{0, 0}`) or `begin >= size` yields `None` (0 bytes written).
/// - Otherwise returns `Some(begin..end.min(size))`.
pub(crate) fn normalize_written_range(
    range: Option<D3D12_RANGE>,
    size: usize,
) -> Option<Range<usize>> {
    if size == 0 {
        return None;
    }
    let Some(r) = range else {
        return Some(0..size);
    };
    if r.end <= r.begin || r.begin >= size {
        return None;
    }
    let end = r.end.min(size);
    (end > r.begin).then_some(r.begin..end)
}

fn union_range(a: Option<Range<usize>>, b: Option<Range<usize>>) -> Option<Range<usize>> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(ra), Some(rb)) => Some(ra.start.min(rb.start)..ra.end.max(rb.end)),
    }
}

/// Sort and merge overlapping or contiguous dirty byte-offset spans.
fn merge_spans(spans: &mut Vec<Range<usize>>) {
    if spans.len() <= 1 {
        return;
    }
    spans.sort_unstable_by_key(|r| (r.start, r.end));
    let mut write = 0usize;
    for read in 1..spans.len() {
        let next = spans[read].clone();
        if next.start <= spans[write].end {
            spans[write].end = spans[write].end.max(next.end);
        } else {
            write += 1;
            spans[write] = next;
        }
    }
    spans.truncate(write + 1);
}

/// Convert OS dirty page base virtual addresses into sorted, coalesced byte-offset spans clamped
/// to `[0..logical_size)`.
///
/// Returns `None` if `page_size` is invalid or any reported address falls outside
/// `[base_addr..base_addr + region_capacity)`, signalling the caller to fall back to a full flush.
pub(crate) fn coalesce_dirty_pages(
    dirty_addrs: &mut [usize],
    base_addr: usize,
    region_capacity: usize,
    page_size: usize,
    logical_size: usize,
) -> Option<Vec<Range<usize>>> {
    if logical_size == 0 {
        return Some(Vec::new());
    }
    if page_size == 0 || !page_size.is_power_of_two() {
        return None;
    }
    if dirty_addrs.is_empty() {
        return Some(Vec::new());
    }
    let region_end = base_addr.checked_add(region_capacity)?;
    dirty_addrs.sort_unstable();
    let mut spans: Vec<Range<usize>> = Vec::new();
    for &addr in dirty_addrs.iter() {
        if addr < base_addr || addr >= region_end {
            return None;
        }
        let offset = (addr - base_addr) & !(page_size - 1);
        if offset >= logical_size {
            continue;
        }
        let end = offset.saturating_add(page_size).min(logical_size);
        if let Some(last) = spans.last_mut()
            && offset <= last.end
        {
            last.end = last.end.max(end);
            continue;
        }
        spans.push(offset..end);
    }
    Some(spans)
}

enum ShadowBacking {
    Heap(Box<[u8]>),
    Watched {
        memory: Box<dyn WatchedBufferMemory>,
        logical_size: usize,
    },
}

impl ShadowBacking {
    fn len(&self) -> usize {
        match self {
            ShadowBacking::Heap(data) => data.len(),
            ShadowBacking::Watched { logical_size, .. } => *logical_size,
        }
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            ShadowBacking::Heap(data) => data,
            ShadowBacking::Watched {
                memory,
                logical_size,
            } => {
                if *logical_size == 0 {
                    return &[];
                }
                // SAFETY: `WatchedBufferMemory` guarantees `[base_addr..base_addr + capacity)`
                // is committed, readable, and `capacity >= logical_size` until dropped.
                unsafe {
                    std::slice::from_raw_parts(memory.base_addr() as *const u8, *logical_size)
                }
            }
        }
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        match self {
            ShadowBacking::Heap(data) => data.as_mut_ptr(),
            ShadowBacking::Watched { memory, .. } => memory.base_addr() as *mut u8,
        }
    }
}

struct ShadowBuffer {
    backing: ShadowBacking,
    map_count: u32,
    pending_dirty: Option<Range<usize>>,
}

/// Per-resource outcome returned by [`ResourceInner::flush_upload_detailed`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct UploadFlushOutcome {
    pub(crate) buffers: u64,
    pub(crate) shadow_bytes: u64,
    pub(crate) guest_va_sync_bytes: u64,
    pub(crate) skipped_clean: u64,
}

impl UploadFlushOutcome {
    const fn skipped_clean() -> Self {
        Self {
            buffers: 0,
            shadow_bytes: 0,
            guest_va_sync_bytes: 0,
            skipped_clean: 1,
        }
    }
}

/// Device-wide registry tracking live host-imported virtual address ranges `[base, end)`.
///
/// Enforces Gantry's `import_host_buffer` non-overlap precondition across committed buffer
/// imports, Xbox placed page-rounded buffer imports, and `UmaAutoImporter` windows.
#[derive(Clone, Default)]
pub struct ActiveHostImportRegistry {
    ranges: Arc<Mutex<BTreeMap<usize, usize>>>,
}

impl ActiveHostImportRegistry {
    /// Atomically reserve `[base .. base + size)` if it is non-empty, does not overflow, and
    /// does not overlap any currently live imported host buffer range.
    #[must_use]
    pub fn try_reserve(&self, base: usize, size: usize) -> Option<HostImportRangeGuard> {
        if base == 0 || size == 0 {
            return None;
        }
        let end = base.checked_add(size)?;
        let mut ranges = self.ranges.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((_, &prev_end)) = ranges.range(..end).next_back()
            && prev_end > base
        {
            return None;
        }
        ranges.insert(base, end);
        Some(HostImportRangeGuard {
            ranges: Arc::clone(&self.ranges),
            base,
        })
    }

    /// Atomically reserve the maximal `align`-rounded free interval `[clamped_start, clamped_end)`
    /// inside `[desired_start, desired_end)` that fully covers `[va, va + min_len)` without
    /// overlapping any currently live imported host buffer range.
    #[must_use]
    pub fn try_reserve_clamped(
        &self,
        va: usize,
        min_len: usize,
        desired_start: usize,
        desired_end: usize,
        align: usize,
    ) -> Option<(usize, usize, HostImportRangeGuard)> {
        if va == 0 || min_len == 0 || align == 0 || !align.is_power_of_two() {
            return None;
        }
        let va_end = va.checked_add(min_len)?;
        if desired_start == 0
            || desired_start > va
            || va_end > desired_end
            || !desired_start.is_multiple_of(align)
            || !desired_end.is_multiple_of(align)
        {
            return None;
        }
        let mut ranges = self.ranges.lock().unwrap_or_else(|p| p.into_inner());
        let start = if let Some((_, &prev_end)) = ranges.range(..=va).next_back() {
            if prev_end > va {
                return None;
            }
            desired_start.max(prev_end.checked_next_multiple_of(align)?)
        } else {
            desired_start
        };
        let end = if let Some((&next_start, _)) = ranges
            .range((std::ops::Bound::Excluded(va), std::ops::Bound::Unbounded))
            .next()
        {
            if next_start < va_end {
                return None;
            }
            desired_end.min(next_start & !(align - 1))
        } else {
            desired_end
        };
        if start > va
            || va_end > end
            || start >= end
            || !start.is_multiple_of(align)
            || !end.is_multiple_of(align)
        {
            return None;
        }
        ranges.insert(start, end);
        Some((
            start,
            end,
            HostImportRangeGuard {
                ranges: Arc::clone(&self.ranges),
                base: start,
            },
        ))
    }
}

/// RAII guard releasing an [`ActiveHostImportRegistry`] reservation when dropped.
///
/// Must be dropped only after `host.destroy_buffer()` completes (or leaked via
/// `std::mem::forget` if `wait_idle()` fails so the still-live GPU import stays reserved).
pub struct HostImportRangeGuard {
    ranges: Arc<Mutex<BTreeMap<usize, usize>>>,
    base: usize,
}

impl Drop for HostImportRangeGuard {
    fn drop(&mut self) {
        let mut ranges = self.ranges.lock().unwrap_or_else(|p| p.into_inner());
        ranges.remove(&self.base);
    }
}

/// Owned guest allocation paired with the allocator that produced it.
///
/// Constructed only for a non-zero successful [`GuestResourceAllocator::allocate`] result
/// and freed exactly once when its owning [`ResourceInner`] drops.
pub(crate) struct GuestAllocation {
    allocator: Arc<dyn GuestResourceAllocator>,
    address: usize,
    attributes: u64,
    imported: bool,
    import_range: Option<HostImportRangeGuard>,
}

impl GuestAllocation {
    pub(crate) fn new(
        allocator: Arc<dyn GuestResourceAllocator>,
        address: usize,
        attributes: u64,
        imported: bool,
    ) -> Self {
        Self {
            allocator,
            address,
            attributes,
            imported,
            import_range: None,
        }
    }

    pub(crate) fn new_imported(
        allocator: Arc<dyn GuestResourceAllocator>,
        address: usize,
        attributes: u64,
        import_range: HostImportRangeGuard,
    ) -> Self {
        Self {
            allocator,
            address,
            attributes,
            imported: true,
            import_range: Some(import_range),
        }
    }

    fn free(mut self) {
        // Release the active-import range reservation after `destroy_buffer()` has already run
        // and before handing the address back to the guest allocator.
        drop(self.import_range.take());
        self.allocator.free(self.address, self.attributes);
    }
}

/// Public WinNT `PAGE_NOACCESS` base protection.
const PAGE_NOACCESS: u32 = 0x01;
/// Public WinNT `PAGE_READWRITE` base protection.
const PAGE_READWRITE: u32 = 0x04;
/// Public WinNT `PAGE_WRITECOPY` base protection.
const PAGE_WRITECOPY: u32 = 0x08;
/// Public WinNT `PAGE_EXECUTE` base protection (not CPU-readable).
const PAGE_EXECUTE: u32 = 0x10;
/// Public WinNT `PAGE_EXECUTE_READWRITE` base protection.
const PAGE_EXECUTE_READWRITE: u32 = 0x40;
/// Public WinNT `PAGE_EXECUTE_WRITECOPY` base protection.
const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
/// Public WinNT `PAGE_GUARD` modifier.
const PAGE_GUARD: u32 = 0x100;
/// Mask extracting the base WinNT page protection value.
const PAGE_PROTECTION_MASK: u32 = 0xFF;

/// Return `true` when `protection` denotes a CPU-readable, non-guarded Win32 page protection.
pub(crate) fn is_readable_page_protection(protection: u32) -> bool {
    let base = protection & PAGE_PROTECTION_MASK;
    base != 0 && base != PAGE_NOACCESS && base != PAGE_EXECUTE && (protection & PAGE_GUARD) == 0
}

/// Return `true` when `protection` denotes a CPU-writable, non-guarded Win32 page protection.
pub(crate) fn is_writable_page_protection(protection: u32) -> bool {
    let base = protection & PAGE_PROTECTION_MASK;
    (protection & PAGE_GUARD) == 0
        && matches!(
            base,
            PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
        )
}

fn is_committed_guest_range_with(
    query: &VirtualAllocationQueryCallback,
    addr: u64,
    size: u64,
    protect_ok: impl Fn(u32) -> bool,
) -> bool {
    if addr == 0 || size == 0 {
        return false;
    }
    let Some(end) = addr.checked_add(size) else {
        return false;
    };
    if usize::try_from(addr).is_err()
        || usize::try_from(size).is_err()
        || usize::try_from(end).is_err()
    {
        return false;
    }
    let mut cursor = addr;
    while cursor < end {
        let Ok(cursor_usize) = usize::try_from(cursor) else {
            return false;
        };
        let Some(info) = query(cursor_usize) else {
            return false;
        };
        if !info.committed || !protect_ok(info.protection) || info.region_size == 0 {
            return false;
        }
        let region_base = info.region_base as u64;
        let Some(region_end) = region_base.checked_add(info.region_size as u64) else {
            return false;
        };
        if cursor < region_base || region_end <= cursor {
            return false;
        }
        cursor = region_end;
    }
    true
}

/// Verify that `[addr .. addr + size)` is completely covered by committed, CPU-readable guest
/// virtual regions reported by `query`.
///
/// Rejects zero addresses, zero sizes, arithmetic overflow, addresses/sizes that do not fit in
/// `usize`, zero-sized or non-progressing regions, uncommitted regions, and non-readable or
/// guarded Win32 page protections.
pub(crate) fn is_committed_readable_guest_range(
    query: &VirtualAllocationQueryCallback,
    addr: u64,
    size: u64,
) -> bool {
    is_committed_guest_range_with(query, addr, size, is_readable_page_protection)
}

/// Verify that `[addr .. addr + size)` is completely covered by committed, CPU-writable guest
/// virtual regions reported by `query`.
pub(crate) fn is_committed_writable_guest_range(
    query: &VirtualAllocationQueryCallback,
    addr: u64,
    size: u64,
) -> bool {
    is_committed_guest_range_with(query, addr, size, is_writable_page_protection)
}

/// Non-owning guest UMA virtual-memory range synchronized into a host `Upload` buffer on submit.
pub(crate) struct GuestVaSync {
    addr: usize,
    size: usize,
    query: VirtualAllocationQueryCallback,
    last_flushed: Mutex<Option<Vec<u8>>>,
    /// Optional lifetime pin keeping `[addr .. addr + size)` committed and readable until after
    /// `ResourceInner::drop` destroys the host buffer (or leaked on `wait_idle()` failure).
    _pin: Option<Box<dyn GuestMemoryPin>>,
}

impl GuestVaSync {
    /// Create a new guest-VA sync source covering `[addr .. addr + size)`.
    pub(crate) fn new(addr: usize, size: usize, query: VirtualAllocationQueryCallback) -> Self {
        Self {
            addr,
            size,
            query,
            last_flushed: Mutex::new(None),
            _pin: None,
        }
    }

    /// Create a new guest-VA sync source pre-seeded with the exact bytes already uploaded to the
    /// host buffer at creation time.
    ///
    /// Falls back to an unseeded snapshot (`None`) when `initial.len() != size`.
    pub(crate) fn with_initial(
        addr: usize,
        size: usize,
        query: VirtualAllocationQueryCallback,
        initial: Vec<u8>,
    ) -> Self {
        let last_flushed = (initial.len() == size).then_some(initial);
        Self {
            addr,
            size,
            query,
            last_flushed: Mutex::new(last_flushed),
            _pin: None,
        }
    }

    /// Create a new guest-VA sync source pre-seeded with `initial` bytes and owning a lifetime
    /// [`GuestMemoryPin`] that remains active until after `ResourceInner::drop` destroys the host
    /// buffer.
    pub(crate) fn with_initial_and_pin(
        addr: usize,
        size: usize,
        query: VirtualAllocationQueryCallback,
        initial: Vec<u8>,
        pin: Box<dyn GuestMemoryPin>,
    ) -> Self {
        let last_flushed = (initial.len() == size).then_some(initial);
        Self {
            addr,
            size,
            query,
            last_flushed: Mutex::new(last_flushed),
            _pin: Some(pin),
        }
    }
}

const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

const fn lcm_u64(a: u64, b: u64) -> Option<u64> {
    if a == 0 || b == 0 {
        return None;
    }
    (a / gcd_u64(a, b)).checked_mul(b)
}

/// Return `true` if `bytes` contains at least one non-zero byte.
pub(crate) fn has_any_nonzero_byte(bytes: &[u8]) -> bool {
    let mut chunks = bytes.chunks_exact(8);
    if chunks.any(|c| u64::from_ne_bytes(c.try_into().unwrap()) != 0) {
        return true;
    }
    chunks.remainder().iter().any(|&b| b != 0)
}

/// Per-subresource layout metadata for an Xbox UMA placed texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct XboxTextureSubresourceLayout {
    pub(crate) mip: u32,
    pub(crate) array_slice: u32,
    pub(crate) offset: usize,
    pub(crate) row_pitch: u32,
    pub(crate) slice_2d_size: usize,
    pub(crate) size: usize,
    pub(crate) row_bytes: u32,
    pub(crate) rows: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
}

/// Full subresource layout table for an Xbox UMA placed texture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct XboxTextureLayout {
    pub(crate) mip_levels: u32,
    pub(crate) array_size: u32,
    pub(crate) total_size: usize,
    pub(crate) subresources: Vec<XboxTextureSubresourceLayout>,
}

/// Compute the guest UMA subresource layout for a non-MSAA color texture descriptor.
///
/// Returns `None` for non-texture dimensions, MSAA textures, depth-stencil/typeless formats,
/// unknown DXGI formats, or overflowing dimensions.
pub(crate) fn compute_xbox_texture_layout(rd: &D3D12_RESOURCE_DESC) -> Option<XboxTextureLayout> {
    if !matches!(
        rd.dimension,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D
            | D3D12_RESOURCE_DIMENSION_TEXTURE2D
            | D3D12_RESOURCE_DIMENSION_TEXTURE3D
    ) || rd.width == 0
        || rd.sample_desc.count > 1
        || (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0
        || crate::trace::is_typeless_or_depth_dxgi_format(rd.format)
    {
        return None;
    }
    let (block_dim, block_bytes) = dxgi_format_block_info(rd.format)?;
    let is_1d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    let is_3d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let base_w = u32::try_from(rd.width).ok()?.max(1);
    let base_h = if is_1d { 1 } else { rd.height.max(1) };
    let base_d = if is_3d {
        u32::from(rd.depth_or_array_size).max(1)
    } else {
        1
    };
    let array_size = if is_3d {
        1
    } else {
        u32::from(rd.depth_or_array_size).max(1)
    };
    let mip_levels = if rd.mip_levels == 0 {
        32 - base_w.max(base_h).max(base_d).leading_zeros()
    } else {
        u32::from(rd.mip_levels)
    };
    let linear = is_linear_texture_layout(rd.layout);

    struct MipEntry {
        mip: u32,
        mip_offset: usize,
        row_pitch: u32,
        slice_2d_size: usize,
        size: usize,
        row_bytes: u32,
        rows: u32,
        width: u32,
        height: u32,
        depth: u32,
    }

    let mut mips = Vec::with_capacity(usize::try_from(mip_levels).ok()?);
    let mut mip_offset = 0usize;
    for mip in 0..mip_levels {
        let (width, height, depth) = if mip >= 32 {
            (1, 1, 1)
        } else {
            (
                (base_w >> mip).max(1),
                (base_h >> mip).max(1),
                if is_3d { (base_d >> mip).max(1) } else { 1 },
            )
        };
        let blocks_w = width.div_ceil(block_dim);
        let rows = height.div_ceil(block_dim);
        let row_bytes = blocks_w.checked_mul(block_bytes)?;
        let row_pitch = if linear {
            row_bytes.checked_next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)?
        } else {
            row_bytes
        };
        let slice_2d_size =
            usize::try_from(u64::from(row_pitch).checked_mul(u64::from(rows))?).ok()?;
        let size = slice_2d_size.checked_mul(usize::try_from(depth).ok()?)?;
        mips.push(MipEntry {
            mip,
            mip_offset,
            row_pitch,
            slice_2d_size,
            size,
            row_bytes,
            rows,
            width,
            height,
            depth,
        });
        mip_offset = mip_offset.checked_add(size)?;
    }

    let slice_stride = mip_offset;
    let total_size = slice_stride.checked_mul(usize::try_from(array_size).ok()?)?;
    if total_size == 0 || total_size > isize::MAX as usize {
        return None;
    }

    let sub_count = usize::try_from(array_size)
        .ok()?
        .checked_mul(usize::try_from(mip_levels).ok()?)?;
    let mut subresources = Vec::with_capacity(sub_count);
    for array_slice in 0..array_size {
        let slice_base = (array_slice as usize).checked_mul(slice_stride)?;
        for entry in &mips {
            subresources.push(XboxTextureSubresourceLayout {
                mip: entry.mip,
                array_slice,
                offset: slice_base.checked_add(entry.mip_offset)?,
                row_pitch: entry.row_pitch,
                slice_2d_size: entry.slice_2d_size,
                size: entry.size,
                row_bytes: entry.row_bytes,
                rows: entry.rows,
                width: entry.width,
                height: entry.height,
                depth: entry.depth,
            });
        }
    }

    Some(XboxTextureLayout {
        mip_levels,
        array_size,
        total_size,
        subresources,
    })
}

struct XboxTextureUploadState {
    fence: Option<FenceId>,
    next_fence_value: u64,
    last_submitted_value: u64,
    pending_staging: Vec<(u64, BufferId)>,
    last_flushed: Option<Vec<u8>>,
}

impl Default for XboxTextureUploadState {
    fn default() -> Self {
        Self {
            fence: None,
            next_fence_value: 1,
            last_submitted_value: 0,
            pending_staging: Vec::new(),
            last_flushed: None,
        }
    }
}

/// Guest UMA backing metadata and deadlock-free asynchronous staging-upload state for an Xbox
/// placed color texture.
pub(crate) struct XboxTextureGuestBacking {
    pub(crate) base_addr: usize,
    pub(crate) layout: XboxTextureLayout,
    pub(crate) query: VirtualAllocationQueryCallback,
    pub(crate) guest_dxgi_format: DXGI_FORMAT,
    pub(crate) host_format: Format,
    pub(crate) tex_id: TextureId,
    pub(crate) map_count: AtomicU32,
    destroyed: AtomicBool,
    tracked_states: Mutex<Vec<GpuResourceState>>,
    upload_state: Mutex<XboxTextureUploadState>,
}

impl XboxTextureGuestBacking {
    pub(crate) fn new(
        base_addr: usize,
        layout: XboxTextureLayout,
        query: VirtualAllocationQueryCallback,
        guest_dxgi_format: DXGI_FORMAT,
        host_format: Format,
        tex_id: TextureId,
        initial_state: GpuResourceState,
    ) -> Self {
        let count = layout.subresources.len();
        Self {
            base_addr,
            layout,
            query,
            guest_dxgi_format,
            host_format,
            tex_id,
            map_count: AtomicU32::new(0),
            destroyed: AtomicBool::new(false),
            tracked_states: Mutex::new(vec![initial_state; count]),
            upload_state: Mutex::new(XboxTextureUploadState::default()),
        }
    }

    /// Return `true` once the owning host texture is destroyed or marked torn down.
    pub(crate) fn is_destroyed(&self) -> bool {
        self.destroyed.load(Ordering::Acquire)
    }

    /// Mark this backing destroyed so weak tracker entries never issue uploads against it.
    pub(crate) fn mark_destroyed(&self) {
        let _st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        self.destroyed.store(true, Ordering::Release);
    }

    /// Return `(width, height)` of subresource 0 for trace diagnostics.
    pub(crate) fn trace_dims(&self) -> (u32, u32) {
        self.layout
            .subresources
            .first()
            .map_or((0, 0), |s| (s.width, s.height))
    }

    /// Return the currently tracked state for `subresource`, if in range.
    pub(crate) fn tracked_state(&self, subresource: usize) -> Option<GpuResourceState> {
        self.tracked_states
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(subresource)
            .copied()
    }

    /// Update the tracked host resource state after a command-list transition barrier.
    pub(crate) fn update_tracked_state_range(
        &self,
        subresource_opt: Option<u32>,
        after: GpuResourceState,
    ) {
        let mut states = self
            .tracked_states
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        match subresource_opt {
            None => states.fill(after),
            Some(sub) => {
                if let Some(slot) = states.get_mut(sub as usize) {
                    *slot = after;
                }
            }
        }
    }

    /// Asynchronously upload the specified subresources from guest UMA memory into `self.tex_id`
    /// using a single staging buffer and a lazily created timeline fence (never calling
    /// `wait_idle()`).
    ///
    /// Returns the number of guest bytes uploaded (`0` if nothing was uploaded or the guest range
    /// is no longer committed and readable).
    pub(crate) fn upload_subresources(
        &self,
        host: &Arc<dyn HostGpu>,
        subresources: &[usize],
    ) -> GpuResult<u64> {
        if self.destroyed.load(Ordering::Acquire) || subresources.is_empty() {
            return Ok(0);
        }
        let total_subs = self.layout.subresources.len();
        let mut valid_subs: Vec<usize> = subresources
            .iter()
            .copied()
            .filter(|&idx| idx < total_subs)
            .collect();
        if valid_subs.is_empty() {
            return Ok(0);
        }
        valid_subs.sort_unstable();
        valid_subs.dedup();

        if self.layout.total_size == 0
            || !is_committed_readable_guest_range(
                &self.query,
                self.base_addr as u64,
                self.layout.total_size as u64,
            )
        {
            return Ok(0);
        }

        let unpack_b4g4r4a4 = self.guest_dxgi_format == DXGI_FORMAT_B4G4R4A4_UNORM
            && self.host_format == Format::B8G8R8A8Unorm;
        let dst_block_bytes: u32 = if unpack_b4g4r4a4 {
            4
        } else {
            dxgi_format_block_info(self.guest_dxgi_format).map_or(1, |(_, b)| b)
        };
        let dst_offset_align = lcm_u64(
            D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
            u64::from(dst_block_bytes),
        )
        .ok_or(GpuError::OutOfMemory)?;
        let dst_pitch_align = u32::try_from(
            lcm_u64(
                u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT),
                u64::from(dst_block_bytes),
            )
            .ok_or(GpuError::OutOfMemory)?,
        )
        .map_err(|_| GpuError::OutOfMemory)?;

        struct StagingPlan {
            sub_idx: usize,
            buffer_offset: u64,
            dst_row_bytes: u32,
            dst_row_pitch: u32,
            dst_slice_pitch: u32,
        }

        let mut plans = Vec::with_capacity(valid_subs.len());
        let mut staging_total = 0u64;
        for &sub_idx in &valid_subs {
            let sub = &self.layout.subresources[sub_idx];
            let buffer_offset = staging_total
                .checked_next_multiple_of(dst_offset_align)
                .ok_or(GpuError::OutOfMemory)?;
            let dst_row_bytes = if unpack_b4g4r4a4 {
                sub.width.checked_mul(4).ok_or(GpuError::OutOfMemory)?
            } else {
                sub.row_bytes
            };
            let dst_row_pitch = dst_row_bytes
                .checked_next_multiple_of(dst_pitch_align)
                .ok_or(GpuError::OutOfMemory)?;
            let dst_slice_pitch = dst_row_pitch
                .checked_mul(sub.rows)
                .ok_or(GpuError::OutOfMemory)?;
            let sub_staging_size = u64::from(dst_slice_pitch)
                .checked_mul(u64::from(sub.depth))
                .ok_or(GpuError::OutOfMemory)?;
            staging_total = buffer_offset
                .checked_add(sub_staging_size)
                .ok_or(GpuError::OutOfMemory)?;
            plans.push(StagingPlan {
                sub_idx,
                buffer_offset,
                dst_row_bytes,
                dst_row_pitch,
                dst_slice_pitch,
            });
        }
        if staging_total == 0 {
            return Ok(0);
        }

        let mut st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        if self.destroyed.load(Ordering::Acquire) {
            return Ok(0);
        }
        let fence = match st.fence {
            Some(f) => f,
            None => {
                let f = host.create_fence(0)?;
                st.fence = Some(f);
                f
            }
        };

        // Reap any previously submitted staging buffers whose fence value has completed.
        if !st.pending_staging.is_empty()
            && let Ok(cur_val) = host.fence_value(fence)
        {
            let mut i = 0;
            while i < st.pending_staging.len() {
                if cur_val >= st.pending_staging[i].0 {
                    let (_, buf_id) = st.pending_staging.swap_remove(i);
                    host.destroy_buffer(buf_id);
                } else {
                    i += 1;
                }
            }
        }

        let staging_desc = BufferDesc::new(
            staging_total,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload);
        let staging_id = host.create_buffer(&staging_desc)?;

        // Snapshot guest bytes once per subresource (TOCTOU-safe against concurrent guest writes).
        // SAFETY: `is_committed_readable_guest_range` verified that
        // `[self.base_addr .. self.base_addr + self.layout.total_size)` is committed, readable,
        // and bounded by `isize::MAX`.
        let guest_bytes = unsafe {
            std::slice::from_raw_parts(self.base_addr as *const u8, self.layout.total_size)
        };
        let mut snapshots: Vec<(usize, Vec<u8>)> = Vec::with_capacity(plans.len());
        for plan in &plans {
            let sub = &self.layout.subresources[plan.sub_idx];
            snapshots.push((
                plan.sub_idx,
                guest_bytes[sub.offset..sub.offset + sub.size].to_vec(),
            ));
        }

        let write_res = host
            .map_buffer(staging_id, 0, staging_total)
            .and_then(|mut mapped| {
                let mut r = Ok(());
                let mut unpack_row = Vec::new();
                'outer: for (plan, (_, snap)) in plans.iter().zip(snapshots.iter()) {
                    let sub = &self.layout.subresources[plan.sub_idx];
                    if !unpack_b4g4r4a4 && plan.dst_row_pitch == sub.row_pitch {
                        if let Err(e) = mapped.write(plan.buffer_offset, snap) {
                            r = Err(e);
                            break 'outer;
                        }
                        continue;
                    }
                    if unpack_b4g4r4a4 {
                        unpack_row.resize(plan.dst_row_bytes as usize, 0);
                    }
                    for z in 0..u64::from(sub.depth) {
                        for y in 0..u64::from(sub.rows) {
                            let src_off = (z as usize)
                                .saturating_mul(sub.slice_2d_size)
                                .saturating_add(
                                    (y as usize).saturating_mul(sub.row_pitch as usize),
                                );
                            let src_end = src_off + sub.row_bytes as usize;
                            let dst_off = plan.buffer_offset
                                + z * u64::from(plan.dst_slice_pitch)
                                + y * u64::from(plan.dst_row_pitch);
                            let res = if unpack_b4g4r4a4 {
                                unpack_b4g4r4a4_to_b8g8r8a8(
                                    &snap[src_off..src_end],
                                    &mut unpack_row,
                                );
                                mapped.write(dst_off, &unpack_row)
                            } else {
                                mapped.write(dst_off, &snap[src_off..src_end])
                            };
                            if let Err(e) = res {
                                r = Err(e);
                                break 'outer;
                            }
                        }
                    }
                }
                host.unmap_buffer(mapped);
                r
            });
        if let Err(e) = write_res {
            host.destroy_buffer(staging_id);
            return Err(e);
        }

        let (pre_barriers, post_barriers, undefined_indices) = {
            let states = self
                .tracked_states
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let mut pre = Vec::new();
            let mut post = Vec::new();
            let mut undef = Vec::new();
            for plan in &plans {
                let sub = &self.layout.subresources[plan.sub_idx];
                let cur = states
                    .get(plan.sub_idx)
                    .copied()
                    .unwrap_or(GpuResourceState::Common);
                if cur != GpuResourceState::CopyDest {
                    let range = SubresourceRange {
                        aspect: TextureAspect::Color,
                        base_mip: sub.mip,
                        mip_count: 1,
                        base_layer: sub.array_slice,
                        layer_count: 1,
                    };
                    pre.push(Barrier::texture(
                        self.tex_id,
                        range,
                        cur,
                        GpuResourceState::CopyDest,
                    ));
                    let restore = if cur == GpuResourceState::Undefined {
                        undef.push(plan.sub_idx);
                        GpuResourceState::Common
                    } else {
                        cur
                    };
                    post.push(Barrier::texture(
                        self.tex_id,
                        range,
                        GpuResourceState::CopyDest,
                        restore,
                    ));
                }
            }
            (pre, post, undef)
        };

        let copies: Vec<BufferTextureCopy> = plans
            .iter()
            .map(|plan| {
                let sub = &self.layout.subresources[plan.sub_idx];
                BufferTextureCopy {
                    buffer: staging_id,
                    buffer_offset: plan.buffer_offset,
                    row_pitch: plan.dst_row_pitch,
                    slice_pitch: plan.dst_slice_pitch,
                    texture: TextureSubresource {
                        texture: self.tex_id,
                        subresource: SubresourceRange {
                            aspect: TextureAspect::Color,
                            base_mip: sub.mip,
                            mip_count: 1,
                            base_layer: sub.array_slice,
                            layer_count: 1,
                        },
                        offset: Offset3::ZERO,
                    },
                    extent: Extent3::new(sub.width, sub.height, sub.depth),
                }
            })
            .collect();

        let cmd = match host.create_command_list(CommandListKind::Graphics) {
            Ok(c) => c,
            Err(e) => {
                host.destroy_buffer(staging_id);
                return Err(e);
            }
        };
        let rec_res = host
            .begin_command_list(cmd)
            .and_then(|()| {
                if pre_barriers.is_empty() {
                    Ok(())
                } else {
                    host.barriers(cmd, &pre_barriers)
                }
            })
            .and_then(|()| {
                for copy in &copies {
                    host.copy_buffer_to_texture(cmd, copy)?;
                }
                Ok(())
            })
            .and_then(|()| {
                if post_barriers.is_empty() {
                    Ok(())
                } else {
                    host.barriers(cmd, &post_barriers)
                }
            })
            .and_then(|()| host.end_command_list(cmd));
        if let Err(e) = rec_res {
            host.destroy_command_list(cmd);
            host.destroy_buffer(staging_id);
            return Err(e);
        }

        let next_val = st.next_fence_value;
        let submit_res = host.submit(&SubmitDesc::new(&[cmd]).signalling(fence, next_val));
        // VkHost timeline-retires command lists automatically; destroy immediately after submit.
        host.destroy_command_list(cmd);
        if let Err(e) = submit_res {
            host.destroy_buffer(staging_id);
            return Err(e);
        }

        st.next_fence_value = next_val.saturating_add(1);
        st.last_submitted_value = next_val;
        st.pending_staging.push((next_val, staging_id));

        if !undefined_indices.is_empty() {
            let mut states = self
                .tracked_states
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            for sub_idx in undefined_indices {
                if let Some(slot) = states.get_mut(sub_idx)
                    && *slot == GpuResourceState::Undefined
                {
                    *slot = GpuResourceState::Common;
                }
            }
        }

        let prev = st
            .last_flushed
            .get_or_insert_with(|| vec![0u8; self.layout.total_size]);
        if prev.len() != self.layout.total_size {
            *prev = vec![0u8; self.layout.total_size];
        }
        let mut total_guest_bytes = 0u64;
        for (sub_idx, snap) in snapshots {
            let sub = &self.layout.subresources[sub_idx];
            prev[sub.offset..sub.offset + sub.size].copy_from_slice(&snap);
            total_guest_bytes = total_guest_bytes.saturating_add(sub.size as u64);
        }

        Ok(total_guest_bytes)
    }

    /// Compare guest UMA memory against the last flushed snapshot (or check for any non-zero byte
    /// when never flushed) and asynchronously upload only dirty subresources.
    ///
    /// Never holds `upload_state` across [`Self::upload_subresources`]. Returns `0` with zero GPU
    /// work when the range is unreadable or all subresources are clean.
    pub(crate) fn upload_dirty_subresources(&self, host: &Arc<dyn HostGpu>) -> GpuResult<u64> {
        if self.destroyed.load(Ordering::Acquire)
            || self.layout.total_size == 0
            || !is_committed_readable_guest_range(
                &self.query,
                self.base_addr as u64,
                self.layout.total_size as u64,
            )
        {
            return Ok(0);
        }
        let dirty_subs: Vec<usize> = {
            let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
            if self.destroyed.load(Ordering::Acquire) {
                return Ok(0);
            }
            // SAFETY: `is_committed_readable_guest_range` verified that
            // `[self.base_addr .. self.base_addr + self.layout.total_size)` is committed, readable,
            // and bounded by `isize::MAX`.
            let guest_bytes = unsafe {
                std::slice::from_raw_parts(self.base_addr as *const u8, self.layout.total_size)
            };
            match st.last_flushed.as_ref() {
                Some(prev) if prev.len() == self.layout.total_size => self
                    .layout
                    .subresources
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, sub)| {
                        let range = sub.offset..sub.offset + sub.size;
                        (guest_bytes[range.clone()] != prev[range]).then_some(idx)
                    })
                    .collect(),
                _ => self
                    .layout
                    .subresources
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, sub)| {
                        let range = sub.offset..sub.offset + sub.size;
                        has_any_nonzero_byte(&guest_bytes[range]).then_some(idx)
                    })
                    .collect(),
            }
        };
        if dirty_subs.is_empty() {
            return Ok(0);
        }
        self.upload_subresources(host, &dirty_subs)
    }

    /// Wait for any pending upload submissions and destroy staging buffers and the lazy timeline
    /// fence.
    ///
    /// Returns `true` when all host upload resources were destroyed and the owning texture may be
    /// safely destroyed, or `false` if waiting failed so the caller must leave the texture alive.
    pub(crate) fn destroy_host_resources(&self, host: &dyn HostGpu) -> bool {
        let (fence, last_val, pending) = {
            let mut st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
            self.destroyed.store(true, Ordering::Release);
            (
                st.fence.take(),
                st.last_submitted_value,
                std::mem::take(&mut st.pending_staging),
            )
        };
        if let Some(fence_id) = fence {
            let can_destroy = if last_val > 0 {
                host.wait_fence(fence_id, last_val, None).is_ok()
            } else {
                true
            };
            if can_destroy {
                for (_, buf_id) in pending {
                    host.destroy_buffer(buf_id);
                }
                host.destroy_fence(fence_id);
                true
            } else {
                // If waiting failed, leave in-flight staging buffers, fence, and texture alive.
                false
            }
        } else if last_val == 0 {
            for (_, buf_id) in pending {
                host.destroy_buffer(buf_id);
            }
            true
        } else {
            false
        }
    }
}

/// Shared inner resource state so `ID3D12CommandQueue::ExecuteCommandLists` can
/// flush any persistently-mapped Upload buffers before `HostGpu::submit`.
pub struct ResourceInner {
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Underlying Gantry handle.
    pub handle: ResourceHandle,
    /// D3D12 resource description.
    pub desc: D3D12_RESOURCE_DESC,
    /// Heap properties.
    pub heap_props: D3D12_HEAP_PROPERTIES,
    /// Heap flags reported by `ID3D12Resource::GetHeapProperties`.
    pub heap_flags: D3D12_HEAP_FLAGS,
    /// Memory class (`Device`, `Upload`, or `Readback`).
    pub memory_class: MemoryClass,
    /// Cached GPU virtual address (`0` for textures).
    pub gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    /// Whether this resource was created as a reserved resource (`GetHeapProperties` returns
    /// `E_INVALIDARG` for reserved resources).
    pub reserved: bool,
    /// Safe heap-allocated shadow buffer for `Map`/`Unmap` (no lifetime-transmutation UB).
    shadow: Mutex<Option<ShadowBuffer>>,
    /// Active direct-map count for a zero-copy imported buffer.
    imported_map_count: AtomicU32,
    /// Optional guest allocation retained for exact-once release on drop.
    guest_allocation: Option<GuestAllocation>,
    /// Optional non-owning guest VA for externally host-imported placed buffers.
    ///
    /// Kept separate from [`Self::guest_allocation`] so drop never frees guest-owned memory.
    external_host_import_addr: Option<usize>,
    /// Lifetime pin preventing release, decommit, or readability revocation on an externally
    /// host-imported guest range until after `wait_idle()` and `destroy_buffer()`.
    external_host_import_pin: Option<Box<dyn GuestMemoryPin>>,
    /// Active-import non-overlap reservation for an externally host-imported placed buffer.
    external_host_import_range: Option<HostImportRangeGuard>,
    /// Byte offset inside the underlying host `BufferId` (non-zero for aliased UMA slab views).
    host_buffer_offset: u64,
    /// Whether dropping this `ResourceInner` owns and destroys the underlying host `BufferId`.
    owns_host_buffer: bool,
    /// Retained shared owner keeping an aliased host-imported slab alive strictly longer than
    /// this resource.
    aliased_host_import_owner: Option<Arc<dyn std::any::Any + Send + Sync>>,
    /// Optional guest-VA sync source for unaligned console placed upload buffers.
    guest_va_sync: Option<GuestVaSync>,
    /// Optional guest UMA backing metadata for Xbox placed color textures.
    pub(crate) xbox_texture_backing: Option<Arc<XboxTextureGuestBacking>>,
    /// Optional dual depth+UAV companion state for Xbox-origin slot-133 depth+UAV resources.
    pub dual_depth_uav: Option<Arc<DualDepthUavState>>,
    /// Tracked subresource-0 layout/state for texture resources (initialized from creation state
    /// and advanced only after `HostGpu::submit` succeeds on barrier-bearing command lists).
    tracked_texture_state: Mutex<GpuResourceState>,
    /// Optional OS dirty-page tracker factory for shadow-buffered upload buffers `>= 16 KiB`.
    dirty_page_tracker: Option<Arc<dyn DirtyPageTracker>>,
    /// Shared kill-switch forcing conservative full-range upload flushes.
    force_full_flush: Arc<AtomicBool>,
    /// Optional cleanup hook invoked before the host resource handle is destroyed on drop.
    on_drop: Option<Box<dyn FnOnce() + Send + Sync>>,
}

impl ResourceInner {
    /// Byte offset inside the underlying host `BufferId` (zero for non-aliased resources).
    #[inline]
    pub(crate) fn host_buffer_offset(&self) -> u64 {
        self.host_buffer_offset
    }

    /// Return the currently tracked subresource-0 layout/state for this texture resource.
    #[inline]
    pub(crate) fn current_texture_state(&self) -> GpuResourceState {
        *self
            .tracked_texture_state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
    }

    /// Update the tracked subresource-0 layout/state for this texture resource.
    #[inline]
    pub(crate) fn set_tracked_texture_state(&self, state: GpuResourceState) {
        *self
            .tracked_texture_state
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = state;
    }

    fn is_imported(&self) -> bool {
        self.external_host_import_addr.is_some()
            || self.aliased_host_import_owner.is_some()
            || self
                .guest_allocation
                .as_ref()
                .is_some_and(|allocation| allocation.imported)
    }

    fn flush_slice(&self, buf_id: BufferId, dst_offset: usize, data: &[u8]) -> GpuResult<u64> {
        let len = data.len();
        if len == 0 {
            return Ok(0);
        }
        let mut mapped = self
            .host
            .map_buffer(buf_id, dst_offset as u64, len as u64)?;
        let write_res = mapped.write(0, data);
        self.host.unmap_buffer(mapped);
        write_res?;
        Ok(len as u64)
    }

    /// Write repacked CPU readback bytes into the host buffer and mirror into any active shadow
    /// backing so both unmapped `Map()` calls and persistently mapped pointers observe the data.
    pub(crate) fn write_readback_bytes(
        &self,
        buf_id: BufferId,
        offset: u64,
        data: &[u8],
    ) -> GpuResult<()> {
        if data.is_empty() {
            return Ok(());
        }
        let mut mapped = self.host.map_buffer(buf_id, offset, data.len() as u64)?;
        let write_res = mapped.write(0, data);
        self.host.unmap_buffer(mapped);
        write_res?;
        let mut guard = self.shadow.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(shadow) = guard.as_mut()
            && shadow.map_count > 0
            && let Ok(start) = usize::try_from(offset)
            && let Some(end) = start.checked_add(data.len())
            && end <= shadow.backing.len()
        {
            match &mut shadow.backing {
                ShadowBacking::Heap(buf) => buf[start..end].copy_from_slice(data),
                ShadowBacking::Watched { memory, .. } => {
                    // SAFETY: `memory` is committed, writable, and `end <= backing.len()`.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (memory.base_addr() + start) as *mut u8,
                            data.len(),
                        )
                    };
                    dst.copy_from_slice(data);
                }
            }
        }
        Ok(())
    }

    fn flush_span(&self, buf_id: BufferId, data: &[u8], span: Range<usize>) -> GpuResult<u64> {
        let len = span.end.saturating_sub(span.start);
        if len == 0 {
            return Ok(0);
        }
        self.flush_slice(buf_id, span.start, &data[span])
    }

    /// Flush shadow buffer or guest-VA UMA contents to the host Upload buffer if active.
    pub fn flush_upload_if_mapped(&self) -> GpuResult<()> {
        let _ = self.flush_upload_detailed()?;
        Ok(())
    }

    fn flush_xbox_texture_detailed(&self) -> GpuResult<UploadFlushOutcome> {
        const GPU_WRITABLE_FLAGS: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
            | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
            | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let Some(backing) = self.xbox_texture_backing.as_ref() else {
            return Ok(UploadFlushOutcome::default());
        };
        if backing.is_destroyed() {
            return Ok(UploadFlushOutcome::default());
        }
        let auto_flush_linear = is_linear_texture_layout(self.desc.layout)
            && (self.desc.flags & GPU_WRITABLE_FLAGS) == 0;
        if backing.map_count.load(Ordering::Acquire) == 0 && !auto_flush_linear {
            return Ok(UploadFlushOutcome::default());
        }
        let total_size = backing.layout.total_size;
        if total_size == 0
            || !is_committed_readable_guest_range(
                &backing.query,
                backing.base_addr as u64,
                total_size as u64,
            )
        {
            return Ok(UploadFlushOutcome::default());
        }
        let force_full = self.force_full_flush.load(Ordering::Relaxed);
        let dirty_subresources: Vec<usize> = {
            // SAFETY: `is_committed_readable_guest_range` verified that
            // `[backing.base_addr .. backing.base_addr + total_size)` is committed, readable,
            // and bounded by `isize::MAX`.
            let src =
                unsafe { std::slice::from_raw_parts(backing.base_addr as *const u8, total_size) };
            if force_full {
                (0..backing.layout.subresources.len()).collect()
            } else {
                let st = backing
                    .upload_state
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                if let Some(prev) = st.last_flushed.as_ref()
                    && prev.len() == total_size
                {
                    backing
                        .layout
                        .subresources
                        .iter()
                        .enumerate()
                        .filter_map(|(i, sub)| {
                            let end = sub.offset + sub.size;
                            (src[sub.offset..end] != prev[sub.offset..end]).then_some(i)
                        })
                        .collect()
                } else {
                    backing
                        .layout
                        .subresources
                        .iter()
                        .enumerate()
                        .filter_map(|(i, sub)| {
                            let end = sub.offset + sub.size;
                            has_any_nonzero_byte(&src[sub.offset..end]).then_some(i)
                        })
                        .collect()
                }
            }
        };
        if dirty_subresources.is_empty() {
            return Ok(UploadFlushOutcome::skipped_clean());
        }
        let uploaded_bytes = backing.upload_subresources(&self.host, &dirty_subresources)?;
        if self.current_texture_state() == GpuResourceState::Undefined
            && backing.tracked_state(0) == Some(GpuResourceState::Common)
        {
            self.set_tracked_texture_state(GpuResourceState::Common);
        }
        if uploaded_bytes == 0 {
            return Ok(UploadFlushOutcome::default());
        }
        let (w, h) = backing.trace_dims();
        crate::trace::trace_xbox_uma_tex_flush(
            crate::trace::opaque_texture_id(backing.tex_id),
            w,
            h,
            backing.guest_dxgi_format,
            uploaded_bytes,
            false,
        );
        Ok(UploadFlushOutcome {
            buffers: 1,
            shadow_bytes: 0,
            guest_va_sync_bytes: uploaded_bytes,
            skipped_clean: 0,
        })
    }

    pub(crate) fn flush_upload_detailed(&self) -> GpuResult<UploadFlushOutcome> {
        let buf_id = match self.handle {
            ResourceHandle::Buffer(buf_id) => buf_id,
            ResourceHandle::Texture { .. } => return self.flush_xbox_texture_detailed(),
        };
        if self.memory_class != MemoryClass::Upload {
            return Ok(UploadFlushOutcome::default());
        }
        if self.is_imported() {
            // Imported Upload memory is coherent; direct Map writes need no staging copy.
            return Ok(UploadFlushOutcome::default());
        }
        if let Some(sync) = self.guest_va_sync.as_ref() {
            // Console UMA writes directly to `resource_location` without `Map()`.
            // Re-verify before every copy so an unmapped/freed range is skipped cleanly.
            if sync.size == 0
                || !is_committed_readable_guest_range(
                    &sync.query,
                    sync.addr as u64,
                    sync.size as u64,
                )
            {
                return Ok(UploadFlushOutcome::default());
            }
            let force_full = self.force_full_flush.load(Ordering::Relaxed);
            // SAFETY: `is_committed_readable_guest_range` verified that
            // `[sync.addr .. sync.addr + sync.size)` is committed and CPU-readable.
            let src = unsafe { std::slice::from_raw_parts(sync.addr as *const u8, sync.size) };
            let mut guard = sync.last_flushed.lock().unwrap_or_else(|p| p.into_inner());
            if !force_full
                && let Some(prev) = guard.as_mut()
                && prev.len() == sync.size
            {
                if src == prev.as_slice() {
                    return Ok(UploadFlushOutcome::skipped_clean());
                }
                const CHUNK: usize = 4096;
                let mut spans: Vec<Range<usize>> = Vec::new();
                let mut offset = 0usize;
                while offset < sync.size {
                    let end = offset.saturating_add(CHUNK).min(sync.size);
                    if src[offset..end] != prev[offset..end] {
                        if let Some(last) = spans.last_mut()
                            && last.end == offset
                        {
                            last.end = end;
                        } else {
                            spans.push(offset..end);
                        }
                    }
                    offset = end;
                }
                if spans.is_empty() {
                    return Ok(UploadFlushOutcome::skipped_clean());
                }
                let mut total_written = 0u64;
                let mut staging = Vec::new();
                for span in spans {
                    staging.clear();
                    staging.extend_from_slice(&src[span.clone()]);
                    let bytes = self.flush_slice(buf_id, span.start, &staging)?;
                    // Update snapshot from the exact bytes written to the host (TOCTOU-safe
                    // against concurrent guest CPU writes and never hides failed flushes).
                    prev[span].copy_from_slice(&staging);
                    total_written = total_written.saturating_add(bytes);
                }
                return Ok(UploadFlushOutcome {
                    buffers: 1,
                    shadow_bytes: 0,
                    guest_va_sync_bytes: total_written,
                    skipped_clean: 0,
                });
            }
            let staging = src.to_vec();
            let bytes = self.flush_slice(buf_id, 0, &staging)?;
            *guard = Some(staging);
            return Ok(UploadFlushOutcome {
                buffers: 1,
                shadow_bytes: 0,
                guest_va_sync_bytes: bytes,
                skipped_clean: 0,
            });
        }
        let mut guard = self.shadow.lock().unwrap_or_else(|p| p.into_inner());
        let Some(shadow) = guard.as_mut() else {
            return Ok(UploadFlushOutcome::default());
        };
        if shadow.map_count == 0 {
            return Ok(UploadFlushOutcome::default());
        }
        let size = shadow.backing.len();
        if size == 0 {
            return Ok(UploadFlushOutcome::default());
        }
        let force_full = self.force_full_flush.load(Ordering::Relaxed);
        if force_full {
            shadow.pending_dirty = None;
            let bytes = self.flush_span(buf_id, shadow.backing.as_slice(), 0..size)?;
            return Ok(UploadFlushOutcome {
                buffers: 1,
                shadow_bytes: bytes,
                guest_va_sync_bytes: 0,
                skipped_clean: 0,
            });
        }
        let pending = shadow.pending_dirty.take();
        match &shadow.backing {
            ShadowBacking::Heap(data) => {
                let bytes = self.flush_span(buf_id, data, 0..size)?;
                Ok(UploadFlushOutcome {
                    buffers: 1,
                    shadow_bytes: bytes,
                    guest_va_sync_bytes: 0,
                    skipped_clean: 0,
                })
            }
            ShadowBacking::Watched {
                memory,
                logical_size,
            } => {
                // Soundness invariant (reset-before-read): poll with reset=true BEFORE reading
                // any bytes so concurrent guest CPU stores re-arm the dirty bit for next submit.
                let poll = memory.poll_dirty_pages(true);
                let maybe_spans = match poll {
                    DirtyPagePoll::Pages(mut addrs) => coalesce_dirty_pages(
                        &mut addrs,
                        memory.base_addr(),
                        memory.capacity(),
                        memory.page_size(),
                        *logical_size,
                    ),
                    DirtyPagePoll::Overflow => None,
                };
                let Some(mut spans) = maybe_spans else {
                    let bytes = self.flush_span(buf_id, shadow.backing.as_slice(), 0..size)?;
                    return Ok(UploadFlushOutcome {
                        buffers: 1,
                        shadow_bytes: bytes,
                        guest_va_sync_bytes: 0,
                        skipped_clean: 0,
                    });
                };
                if let Some(p) = pending {
                    spans.push(p);
                    merge_spans(&mut spans);
                }
                if spans.is_empty() {
                    return Ok(UploadFlushOutcome::skipped_clean());
                }
                let src = shadow.backing.as_slice();
                let mut total_bytes = 0u64;
                for span in spans {
                    total_bytes = total_bytes.saturating_add(self.flush_span(buf_id, src, span)?);
                }
                Ok(UploadFlushOutcome {
                    buffers: 1,
                    shadow_bytes: total_bytes,
                    guest_va_sync_bytes: 0,
                    skipped_clean: 0,
                })
            }
        }
    }

    fn map(&self, subresource: u32, pp_data: *mut *mut c_void) -> HRESULT {
        let buf_id = match self.handle {
            ResourceHandle::Buffer(buf_id) => buf_id,
            ResourceHandle::Texture { .. } => {
                let Some(backing) = self.xbox_texture_backing.as_ref() else {
                    return E_INVALIDARG;
                };
                let Some(sub) = backing.layout.subresources.get(subresource as usize) else {
                    return E_INVALIDARG;
                };
                if !is_committed_readable_guest_range(
                    &backing.query,
                    backing.base_addr as u64,
                    backing.layout.total_size as u64,
                ) {
                    return E_FAIL;
                }
                let Some(ptr) = backing.base_addr.checked_add(sub.offset) else {
                    return E_FAIL;
                };
                backing.map_count.fetch_add(1, Ordering::AcqRel);
                if !pp_data.is_null() {
                    // SAFETY: `is_committed_readable_guest_range` verified that
                    // `[base_addr .. base_addr + total_size)` is committed and CPU-readable,
                    // and `sub.offset <= total_size`.
                    unsafe { *pp_data = ptr as *mut c_void };
                }
                return S_OK;
            }
        };
        if !self.memory_class.is_host_visible() {
            return E_INVALIDARG;
        }
        if self.is_imported() {
            let addr = self
                .external_host_import_addr
                .or_else(|| self.guest_allocation.as_ref().map(|a| a.address))
                .unwrap_or(0);
            if addr == 0 {
                return E_FAIL;
            }
            self.imported_map_count.fetch_add(1, Ordering::AcqRel);
            if !pp_data.is_null() {
                // SAFETY: the guest allocation range is pinned/committed and CPU-accessible for
                // its lifetime; caller receives a writable pointer into that imported range.
                unsafe { *pp_data = addr as *mut c_void };
            }
            return S_OK;
        }
        if let Some(sync) = self.guest_va_sync.as_ref() {
            if sync.addr == 0
                || sync.size == 0
                || !is_committed_readable_guest_range(
                    &sync.query,
                    sync.addr as u64,
                    sync.size as u64,
                )
            {
                return E_FAIL;
            }
            self.imported_map_count.fetch_add(1, Ordering::AcqRel);
            if !pp_data.is_null() {
                // SAFETY: `is_committed_readable_guest_range` verified that
                // `[sync.addr .. sync.addr + sync.size)` is committed and CPU-readable.
                // Mapping directly exposes live guest UMA bytes and syncs writes on Unmap/submit.
                unsafe { *pp_data = sync.addr as *mut c_void };
            }
            return S_OK;
        }
        let size = self.desc.width;
        let size_usize = size as usize;
        if self.memory_class == MemoryClass::Readback {
            // Wait only on pending B4G4R4A4 readback submissions targeting this buffer before
            // taking `self.shadow` so we never deadlock or nest locks.
            let _ = crate::cmdlist::flush_b4g4r4a4_readbacks_for_buffer(&self.host, buf_id);
        }
        let mut guard = self.shadow.lock().unwrap_or_else(|p| p.into_inner());
        let shadow = guard.get_or_insert_with(|| {
            let backing = if self.memory_class == MemoryClass::Upload
                && size_usize >= DIRTY_PAGE_WATCH_MIN_BYTES
                && let Some(tracker) = self.dirty_page_tracker.as_ref()
                && let Some(memory) = tracker.allocate_watched(size_usize)
                && memory.capacity() >= size_usize
            {
                ShadowBacking::Watched {
                    memory,
                    logical_size: size_usize,
                }
            } else {
                ShadowBacking::Heap(vec![0u8; size_usize].into_boxed_slice())
            };
            ShadowBuffer {
                backing,
                map_count: 0,
                pending_dirty: None,
            }
        });
        if self.memory_class == MemoryClass::Readback && shadow.map_count == 0 && size > 0 {
            let Ok(mut mapped) = self.host.map_buffer(buf_id, 0, size) else {
                return E_FAIL;
            };
            let dst = match &mut shadow.backing {
                ShadowBacking::Heap(data) => data.as_mut(),
                ShadowBacking::Watched {
                    memory,
                    logical_size,
                } => {
                    // SAFETY: `memory` is committed, writable, and has capacity >= logical_size.
                    unsafe {
                        std::slice::from_raw_parts_mut(memory.base_addr() as *mut u8, *logical_size)
                    }
                }
            };
            if mapped.read(0, dst).is_err() {
                self.host.unmap_buffer(mapped);
                return E_FAIL;
            }
            self.host.unmap_buffer(mapped);
        }
        shadow.map_count = shadow.map_count.saturating_add(1);
        if !pp_data.is_null() {
            // SAFETY: Caller passed a valid output pointer; `shadow.backing` stays at a stable
            // heap/virtual address for the lifetime of `ResourceInner`.
            unsafe { *pp_data = shadow.backing.as_mut_ptr() as *mut c_void };
        }
        S_OK
    }

    fn unmap(&self, subresource: u32, written_range: Option<D3D12_RANGE>) {
        let buf_id = match self.handle {
            ResourceHandle::Buffer(buf_id) => buf_id,
            ResourceHandle::Texture { .. } => {
                let Some(backing) = self.xbox_texture_backing.as_ref() else {
                    return;
                };
                let _ =
                    backing
                        .map_count
                        .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                            Some(count.saturating_sub(1))
                        });
                if let Some(r) = written_range
                    && r.end <= r.begin
                {
                    return;
                }
                let total_subs = backing.layout.subresources.len();
                let targets: Vec<usize> = if subresource == 0 {
                    if let Some(r) = written_range {
                        let mut matched: Vec<usize> = backing
                            .layout
                            .subresources
                            .iter()
                            .enumerate()
                            .filter_map(|(i, sub)| {
                                let sub_start = sub.offset;
                                let sub_end = sub.offset.saturating_add(sub.size);
                                (sub_start < r.end && sub_end > r.begin).then_some(i)
                            })
                            .collect();
                        if matched.is_empty() && total_subs > 0 {
                            // Caller passed a subresource-local written range on subresource 0.
                            matched.push(0);
                        }
                        matched
                    } else {
                        (0..total_subs).collect()
                    }
                } else if (subresource as usize) < total_subs {
                    vec![subresource as usize]
                } else {
                    return;
                };
                if targets.is_empty() {
                    return;
                }
                let _ = backing.upload_subresources(&self.host, &targets);
                if self.current_texture_state() == GpuResourceState::Undefined
                    && backing.tracked_state(0) == Some(GpuResourceState::Common)
                {
                    self.set_tracked_texture_state(GpuResourceState::Common);
                }
                return;
            }
        };
        if !self.memory_class.is_host_visible() {
            return;
        }
        if self.is_imported() {
            let _ =
                self.imported_map_count
                    .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                        count.checked_sub(1)
                    });
            return;
        }
        if self.guest_va_sync.is_some() {
            let _ =
                self.imported_map_count
                    .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                        count.checked_sub(1)
                    });
            let started = Instant::now();
            if let Ok(outcome) = self.flush_upload_detailed()
                && (outcome.buffers > 0 || outcome.skipped_clean > 0)
            {
                let elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
                crate::trace::upload_flush_stats().record_unmap_flush(
                    outcome.buffers,
                    outcome.shadow_bytes,
                    outcome.guest_va_sync_bytes,
                    elapsed_us,
                    outcome.skipped_clean,
                );
                crate::trace::trace_upload_flush(
                    "unmap",
                    outcome.buffers,
                    outcome
                        .shadow_bytes
                        .saturating_add(outcome.guest_va_sync_bytes),
                    outcome.shadow_bytes,
                    outcome.guest_va_sync_bytes,
                    outcome.skipped_clean,
                    elapsed_us,
                );
            }
            return;
        }
        let started = Instant::now();
        let mut guard = self.shadow.lock().unwrap_or_else(|p| p.into_inner());
        let Some(shadow) = guard.as_mut() else {
            return;
        };
        if shadow.map_count == 0 {
            return;
        }
        shadow.map_count -= 1;
        if self.memory_class != MemoryClass::Upload {
            return;
        }
        let size = shadow.backing.len();
        if size == 0 {
            return;
        }
        if self.force_full_flush.load(Ordering::Relaxed) {
            shadow.pending_dirty = None;
            if let ShadowBacking::Watched { memory, .. } = &shadow.backing {
                memory.reset_dirty_pages();
            }
            let bytes = self
                .flush_span(buf_id, shadow.backing.as_slice(), 0..size)
                .unwrap_or(0);
            let elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
            crate::trace::upload_flush_stats().record_unmap_flush(
                u64::from(bytes > 0),
                bytes,
                0,
                elapsed_us,
                0,
            );
            crate::trace::trace_upload_flush(
                "unmap",
                u64::from(bytes > 0),
                bytes,
                bytes,
                0,
                0,
                elapsed_us,
            );
            return;
        }
        let normalized = normalize_written_range(written_range, size);
        shadow.pending_dirty = union_range(shadow.pending_dirty.take(), normalized);
        if shadow.map_count > 0 {
            // Preserve pending dirty bytes owed by remaining live mappings.
            return;
        }
        let Some(span) = shadow.pending_dirty.take() else {
            let elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
            crate::trace::upload_flush_stats().record_unmap_flush(0, 0, 0, elapsed_us, 1);
            crate::trace::trace_upload_flush("unmap", 0, 0, 0, 0, 1, elapsed_us);
            return;
        };
        if span.start == 0
            && span.end == size
            && let ShadowBacking::Watched { memory, .. } = &shadow.backing
        {
            // Reset-before-read for full-buffer flush on final unmap.
            memory.reset_dirty_pages();
        }
        let bytes = self
            .flush_span(buf_id, shadow.backing.as_slice(), span)
            .unwrap_or(0);
        let elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        let buffers = u64::from(bytes > 0);
        crate::trace::upload_flush_stats().record_unmap_flush(buffers, bytes, 0, elapsed_us, 0);
        crate::trace::trace_upload_flush("unmap", buffers, bytes, bytes, 0, 0, elapsed_us);
    }
}

impl Drop for ResourceInner {
    fn drop(&mut self) {
        match self.handle {
            ResourceHandle::Buffer(id) => {
                if !self.owns_host_buffer {
                    if let Some(on_drop) = self.on_drop.take() {
                        on_drop();
                    }
                    // Shared host buffer is owned by `aliased_host_import_owner`, which drops
                    // after `Drop::drop` finishes so the slab strictly outlives this resource.
                } else if self.is_imported() {
                    // The imported host range must stay valid through `destroy_buffer` and
                    // every GPU submission that could access it; conservatively quiesce the
                    // device first and skip both teardown steps (and leak the pin rather than
                    // unpinning live GPU memory) on wait failure.
                    if self.host.wait_idle().is_ok() {
                        self.host.destroy_buffer(id);
                        drop(self.external_host_import_pin.take());
                        drop(self.external_host_import_range.take());
                        if let Some(allocation) = self.guest_allocation.take() {
                            allocation.free();
                        }
                    } else {
                        if let Some(pin) = self.external_host_import_pin.take() {
                            std::mem::forget(pin);
                        }
                        if let Some(range) = self.external_host_import_range.take() {
                            std::mem::forget(range);
                        }
                        if let Some(allocation) = self.guest_allocation.take() {
                            std::mem::forget(allocation);
                        }
                    }
                } else {
                    self.host.destroy_buffer(id);
                    if let Some(allocation) = self.guest_allocation.take() {
                        allocation.free();
                    }
                }
            }
            ResourceHandle::Texture { id, .. } => {
                if let Some(on_drop) = self.on_drop.take() {
                    on_drop();
                }
                unregister_trace_rtv_resource(&self.host, id);
                let mut can_destroy_texture = true;
                if let Some(backing) = self.xbox_texture_backing.take() {
                    can_destroy_texture = backing.destroy_host_resources(self.host.as_ref());
                }
                if let Some(dual) = self.dual_depth_uav.take() {
                    let companions = {
                        let mut guard = dual.storage.lock().unwrap_or_else(|p| p.into_inner());
                        std::mem::take(&mut *guard)
                    };
                    if let Some((depth_storage_id, _)) = companions.depth {
                        self.host.destroy_texture(depth_storage_id);
                    }
                    if let Some((stencil_storage_id, _)) = companions.stencil {
                        self.host.destroy_texture(stencil_storage_id);
                    }
                    if let Some(staging_id) = dual
                        .staging_buffer
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .take()
                    {
                        self.host.destroy_buffer(staging_id);
                    }
                }
                if can_destroy_texture {
                    self.host.destroy_texture(id);
                }
                if let Some(allocation) = self.guest_allocation.take() {
                    allocation.free();
                }
            }
        }
    }
}

/// Device-wide tracker of live Upload resources for persistent-map flushing on submit.
pub struct UploadTracker {
    uploads: Mutex<Vec<Weak<ResourceInner>>>,
    inline_xbox_textures: Mutex<Vec<(Weak<XboxTextureGuestBacking>, Weak<dyn HostGpu>)>>,
    dirty_page_tracker: Option<Arc<dyn DirtyPageTracker>>,
    force_full_flush: Arc<AtomicBool>,
}

impl Default for UploadTracker {
    fn default() -> Self {
        Self::with_dirty_page_tracker(None)
    }
}

impl UploadTracker {
    /// Construct an [`UploadTracker`] with an optional OS dirty-page tracker factory.
    #[must_use]
    pub fn with_dirty_page_tracker(dirty_page_tracker: Option<Arc<dyn DirtyPageTracker>>) -> Self {
        Self {
            uploads: Mutex::new(Vec::new()),
            inline_xbox_textures: Mutex::new(Vec::new()),
            dirty_page_tracker,
            force_full_flush: Arc::new(AtomicBool::new(upload_force_full_flush())),
        }
    }

    pub(crate) fn dirty_page_tracker(&self) -> Option<Arc<dyn DirtyPageTracker>> {
        self.dirty_page_tracker.clone()
    }

    pub(crate) fn force_full_flush_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.force_full_flush)
    }

    /// Override the full-range flush kill-switch for this tracker (used in tests and benchmarks).
    pub fn set_force_full_flush(&self, force: bool) {
        self.force_full_flush.store(force, Ordering::Relaxed);
    }

    /// Register an Upload resource or an Xbox UMA placed texture with guest backing.
    pub fn register(&self, res: &Arc<ResourceInner>) {
        if res.memory_class == MemoryClass::Upload || res.xbox_texture_backing.is_some() {
            self.uploads
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(Arc::downgrade(res));
        }
    }

    /// Register a non-UAV linear inline Xbox UMA texture backing for dirty-subresource flushing
    /// on submit without extending the lifetime of either the backing or the host.
    pub(crate) fn register_inline_xbox_texture(
        &self,
        host: &Arc<dyn HostGpu>,
        backing: &Arc<XboxTextureGuestBacking>,
    ) {
        self.inline_xbox_textures
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push((Arc::downgrade(backing), Arc::downgrade(host)));
    }

    /// Flush all currently-mapped Upload resources and live linear Xbox UMA textures to `HostGpu`.
    ///
    /// Snapshots alive `Arc` entries before dropping each mutex so host calls never run under a
    /// lock and a flush `Err` never discards remaining live entries.
    pub fn flush_all_mapped(&self) -> GpuResult<()> {
        let started = Instant::now();
        let snapshot: Vec<Arc<ResourceInner>> = {
            let mut guard = self.uploads.lock().unwrap_or_else(|p| p.into_inner());
            let mut alive = Vec::with_capacity(guard.len());
            guard.retain(|weak| {
                if let Some(res) = weak.upgrade() {
                    alive.push(res);
                    true
                } else {
                    false
                }
            });
            alive
        };
        let inline_snapshot: Vec<(Arc<XboxTextureGuestBacking>, Arc<dyn HostGpu>)> = {
            let mut guard = self
                .inline_xbox_textures
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let mut alive = Vec::with_capacity(guard.len());
            guard.retain(|(weak_backing, weak_host)| {
                if let (Some(backing), Some(host)) = (weak_backing.upgrade(), weak_host.upgrade()) {
                    if backing.is_destroyed() {
                        false
                    } else {
                        alive.push((backing, host));
                        true
                    }
                } else {
                    false
                }
            });
            alive
        };
        let mut buffers = 0u64;
        let mut shadow_bytes = 0u64;
        let mut guest_va_sync_bytes = 0u64;
        let mut skipped_clean = 0u64;
        let mut first_err: Option<GpuError> = None;
        for res in snapshot {
            match res.flush_upload_detailed() {
                Ok(outcome) => {
                    buffers = buffers.saturating_add(outcome.buffers);
                    shadow_bytes = shadow_bytes.saturating_add(outcome.shadow_bytes);
                    guest_va_sync_bytes =
                        guest_va_sync_bytes.saturating_add(outcome.guest_va_sync_bytes);
                    skipped_clean = skipped_clean.saturating_add(outcome.skipped_clean);
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        for (backing, host) in inline_snapshot {
            match backing.upload_dirty_subresources(&host) {
                Ok(uploaded_bytes) => {
                    if uploaded_bytes > 0 {
                        buffers = buffers.saturating_add(1);
                        guest_va_sync_bytes = guest_va_sync_bytes.saturating_add(uploaded_bytes);
                        let (w, h) = backing.trace_dims();
                        crate::trace::trace_xbox_uma_tex_flush(
                            crate::trace::opaque_texture_id(backing.tex_id),
                            w,
                            h,
                            backing.guest_dxgi_format,
                            uploaded_bytes,
                            true,
                        );
                    } else {
                        skipped_clean = skipped_clean.saturating_add(1);
                    }
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        if buffers > 0 || skipped_clean > 0 {
            let elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
            let total_bytes = shadow_bytes.saturating_add(guest_va_sync_bytes);
            crate::trace::upload_flush_stats().record_submit_batch(
                buffers,
                shadow_bytes,
                guest_va_sync_bytes,
                elapsed_us,
                skipped_clean,
            );
            crate::trace::trace_upload_flush(
                "submit",
                buffers,
                total_bytes,
                shadow_bytes,
                guest_va_sync_bytes,
                skipped_clean,
                elapsed_us,
            );
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

/// Process-wide registry of live `ID3D12Resource` COM object pointers.
///
/// Stores only integer addresses; pointers are never dereferenced while the lock is held.
static ACTIVE_RESOURCES: OnceLock<RwLock<HashSet<usize>>> = OnceLock::new();

fn active_resources() -> &'static RwLock<HashSet<usize>> {
    ACTIVE_RESOURCES.get_or_init(|| RwLock::new(HashSet::new()))
}

fn register_resource(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_resources()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key);
}

fn unregister_resource(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_resources()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&key);
}

/// Return `true` if `this` currently refers to a live registered `ID3D12Resource`.
#[must_use]
pub fn is_active_resource(this: *const c_void) -> bool {
    let key = this as usize;
    if key == 0 {
        return false;
    }
    active_resources()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&key)
}

/// Trace-only registry mapping `(host_ptr, TextureId)` to `Weak<ResourceInner>` for RTVs.
///
/// Never initialized or locked when `NYXIA_TRACE_D3D12` is disabled. Uses `Weak` so destroyed
/// resources are never retained.
static TRACE_RTV_RESOURCES: OnceLock<RwLock<HashMap<(usize, TextureId), Weak<ResourceInner>>>> =
    OnceLock::new();

fn trace_rtv_resources() -> &'static RwLock<HashMap<(usize, TextureId), Weak<ResourceInner>>> {
    TRACE_RTV_RESOURCES.get_or_init(|| RwLock::new(HashMap::new()))
}

#[inline]
fn host_arc_key(host: &Arc<dyn HostGpu>) -> usize {
    Arc::as_ptr(host) as *const () as usize
}

/// Record a weak reference to a texture resource with an RTV while `NYXIA_TRACE_D3D12` is active.
pub(crate) fn register_trace_rtv_resource(
    host: &Arc<dyn HostGpu>,
    tex_id: TextureId,
    inner: &Arc<ResourceInner>,
) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    let mut map = trace_rtv_resources()
        .write()
        .unwrap_or_else(|p| p.into_inner());
    if map.len() >= 1024 {
        map.retain(|_, w| w.strong_count() > 0);
    }
    map.insert((host_arc_key(host), tex_id), Arc::downgrade(inner));
}

/// Look up the weak resource reference for `tex_id` on `host` while `NYXIA_TRACE_D3D12` is active.
pub(crate) fn lookup_trace_rtv_resource(
    host: &Arc<dyn HostGpu>,
    tex_id: TextureId,
) -> Option<Weak<ResourceInner>> {
    if !crate::trace::d3d12_trace_enabled() {
        return None;
    }
    trace_rtv_resources()
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .get(&(host_arc_key(host), tex_id))
        .filter(|w| w.strong_count() > 0)
        .cloned()
}

/// Remove a dropped texture resource's weak entry from the trace RTV registry when tracing is on.
fn unregister_trace_rtv_resource(host: &Arc<dyn HostGpu>, tex_id: TextureId) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    if let Some(map) = TRACE_RTV_RESOURCES.get() {
        let mut guard = map.write().unwrap_or_else(|p| p.into_inner());
        let key = (host_arc_key(host), tex_id);
        if guard.get(&key).is_some_and(|w| w.strong_count() == 0) {
            guard.remove(&key);
        }
    }
}

/// `ID3D12Resource` Win64 COM vtable.
#[repr(C)]
pub struct ID3D12ResourceVtbl {
    /// `IUnknown` base.
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData`.
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateData`.
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateDataInterface`.
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetName`.
    pub set_name: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT),
    /// `ID3D12DeviceChild::GetDevice`.
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `ID3D12Resource::Map`.
    pub map: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *const D3D12_RANGE, *mut *mut c_void) -> HRESULT
    ),
    /// `ID3D12Resource::Unmap`.
    pub unmap: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const D3D12_RANGE)),
    /// `ID3D12Resource::GetDesc` (dual-convention sret).
    ///
    /// Accepts both `(this, result)` (MSVC member order) and `(result, this)` (guest sret-first
    /// order) on live resources, resolving roles by live-resource registry membership.
    pub get_desc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void) -> *mut D3D12_RESOURCE_DESC
    ),
    /// `ID3D12Resource::GetGPUVirtualAddress`.
    pub get_gpu_virtual_address:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> D3D12_GPU_VIRTUAL_ADDRESS),
    /// `ID3D12Resource::WriteToSubresource`.
    pub write_to_subresource: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *const c_void,
            *const c_void,
            u32,
            u32,
        ) -> HRESULT
    ),
    /// `ID3D12Resource::ReadFromSubresource`.
    pub read_from_subresource: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, u32, *const c_void) -> HRESULT
    ),
    /// `ID3D12Resource::GetHeapProperties`.
    pub get_heap_properties: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut D3D12_HEAP_PROPERTIES, *mut u32) -> HRESULT
    ),
}

/// Inner state of `ID3D12Resource`.
pub struct ResourceState {
    /// Shared resource payload.
    pub inner: Arc<ResourceInner>,
    /// Registered COM object pointer cleared from `ACTIVE_RESOURCES` on drop.
    com_this: AtomicUsize,
}

impl Drop for ResourceState {
    fn drop(&mut self) {
        let this = self.com_this.load(Ordering::Acquire);
        if this != 0 {
            unregister_resource(this as *mut c_void);
        }
    }
}

impl ComImpl for ResourceState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
        IID_ID3D12RESOURCE,
    ];
}

/// `ID3D12Resource` COM object type.
pub type ID3D12Resource = ComObject<ID3D12ResourceVtbl, ResourceState>;

static RESOURCE_VTBL: ID3D12ResourceVtbl = ID3D12ResourceVtbl {
    unknown: unknown_vtbl::<ID3D12ResourceVtbl, ResourceState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: stub_get_device,
    map: resource_map,
    unmap: resource_unmap,
    get_desc: resource_get_desc,
    get_gpu_virtual_address: resource_get_gpu_virtual_address,
    write_to_subresource: resource_write_to_subresource,
    read_from_subresource: stub_read_from_subresource,
    get_heap_properties: resource_get_heap_properties,
};

/// Create an `ID3D12Resource` COM object.
pub fn new_resource(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
) -> ComPtr<ID3D12Resource> {
    new_resource_inner(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        false,
        None,
        None,
        None,
        None,
        0,
        true,
        None,
        None,
        None,
        None,
        None,
    )
}

/// Create an `ID3D12Resource` COM object with a drop hook invoked before host teardown.
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_drop_hook(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    on_drop: Box<dyn FnOnce() + Send + Sync>,
) -> ComPtr<ID3D12Resource> {
    new_resource_inner(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        false,
        None,
        None,
        None,
        None,
        0,
        true,
        None,
        None,
        None,
        None,
        Some(on_drop),
    )
}

/// Create an `ID3D12Resource` COM object for an Xbox UMA placed color texture with guest backing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_xbox_texture_backing(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    xbox_texture_backing: Arc<XboxTextureGuestBacking>,
    on_drop: Box<dyn FnOnce() + Send + Sync>,
) -> ComPtr<ID3D12Resource> {
    new_resource_inner(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        false,
        None,
        None,
        None,
        None,
        0,
        true,
        None,
        None,
        Some(xbox_texture_backing),
        None,
        Some(on_drop),
    )
}

/// Create an `ID3D12Resource` COM object backed by a dual depth+UAV companion texture pair.
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_dual_depth_uav(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    dual_depth_uav: Arc<DualDepthUavState>,
    on_drop: Box<dyn FnOnce() + Send + Sync>,
) -> ComPtr<ID3D12Resource> {
    new_resource_inner(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        false,
        None,
        None,
        None,
        None,
        0,
        true,
        None,
        None,
        None,
        Some(dual_depth_uav),
        Some(on_drop),
    )
}

/// Create an `ID3D12Resource` COM object marked as a reserved resource.
///
/// Reserved resources report `E_INVALIDARG` from `ID3D12Resource::GetHeapProperties` without
/// writing its output arguments.
pub fn new_reserved_resource(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
) -> ComPtr<ID3D12Resource> {
    new_resource_inner(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        true,
        None,
        None,
        None,
        None,
        0,
        true,
        None,
        None,
        None,
        None,
        None,
    )
}

/// Create an `ID3D12Resource` COM object that also owns an optional guest allocation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_guest_allocation(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    reserved: bool,
    guest_allocation: Option<GuestAllocation>,
) -> ComPtr<ID3D12Resource> {
    new_resource_inner(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        reserved,
        guest_allocation,
        None,
        None,
        None,
        0,
        true,
        None,
        None,
        None,
        None,
        None,
    )
}

/// Create an `ID3D12Resource` COM object backed by a non-owning external host-memory import
/// guarded by a live [`GuestMemoryPin`] and [`HostImportRangeGuard`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_external_host_import(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    host_import_addr: usize,
    host_import_pin: Box<dyn GuestMemoryPin>,
    host_import_range: HostImportRangeGuard,
) -> ComPtr<ID3D12Resource> {
    new_resource_inner(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        false,
        None,
        Some(host_import_addr),
        Some(host_import_pin),
        Some(host_import_range),
        0,
        true,
        None,
        None,
        None,
        None,
        None,
    )
}

/// Create an `ID3D12Resource` COM object aliasing a subrange `(host_buffer_offset ..
/// host_buffer_offset + desc.width)` of a shared host-imported buffer owned by `owner`.
///
/// The resource does not register with `UploadTracker` (coherent zero-copy memory), reports
/// `host_import_addr` directly from `Map`/`Unmap`, and never destroys the shared host `BufferId`
/// on drop. `owner` is retained so the slab owner strictly outlives this resource.
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_aliased_host_import(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    host_buffer_offset: u64,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    host_import_addr: usize,
    owner: Arc<dyn std::any::Any + Send + Sync>,
) -> ComPtr<ID3D12Resource> {
    new_resource_inner(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        false,
        None,
        Some(host_import_addr),
        None,
        None,
        host_buffer_offset,
        false,
        Some(owner),
        None,
        None,
        None,
        None,
    )
}

/// Create an `Arc<ResourceInner>` backed by a host `Upload` buffer synchronized from a guest
/// virtual-memory range via [`GuestVaSync`] and registered in `upload_tracker` without allocating
/// a COM `ID3D12Resource` wrapper.
///
/// The `GuestVaSync` pin (if any) stays alive strictly until after `ResourceInner::drop` calls
/// `host.destroy_buffer(buf_id)`, including when `UploadTracker::flush_all_mapped` temporarily
/// upgrades the weak reference.
pub(crate) fn new_guest_va_sync_buffer_inner(
    host: Arc<dyn HostGpu>,
    buf_id: BufferId,
    size: u64,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    guest_va_sync: GuestVaSync,
) -> Arc<ResourceInner> {
    let desc = D3D12_RESOURCE_DESC {
        dimension: crate::types::D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width: size,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: crate::types::DXGI_FORMAT_UNKNOWN,
        sample_desc: crate::types::DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: crate::types::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: 0,
    };
    let inner = Arc::new(ResourceInner {
        host,
        handle: ResourceHandle::Buffer(buf_id),
        desc,
        heap_props: D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT),
        heap_flags: crate::types::D3D12_HEAP_FLAG_NONE,
        memory_class: MemoryClass::Upload,
        gpu_address,
        reserved: false,
        shadow: Mutex::new(None),
        imported_map_count: AtomicU32::new(0),
        guest_allocation: None,
        external_host_import_addr: None,
        external_host_import_pin: None,
        external_host_import_range: None,
        host_buffer_offset: 0,
        owns_host_buffer: true,
        aliased_host_import_owner: None,
        guest_va_sync: Some(guest_va_sync),
        xbox_texture_backing: None,
        dual_depth_uav: None,
        tracked_texture_state: Mutex::new(GpuResourceState::Common),
        dirty_page_tracker: upload_tracker.dirty_page_tracker(),
        force_full_flush: upload_tracker.force_full_flush_flag(),
        on_drop: None,
    });
    upload_tracker.register(&inner);
    inner
}

/// Create an `ID3D12Resource` COM object backed by a host `Upload` buffer synchronized from a
/// guest virtual-memory range on submit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_resource_with_guest_va_sync(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    guest_va_sync: GuestVaSync,
) -> ComPtr<ID3D12Resource> {
    new_resource_inner(
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        upload_tracker,
        false,
        None,
        None,
        None,
        None,
        0,
        true,
        None,
        Some(guest_va_sync),
        None,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn new_resource_inner(
    host: Arc<dyn HostGpu>,
    handle: ResourceHandle,
    desc: D3D12_RESOURCE_DESC,
    heap_props: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    upload_tracker: &UploadTracker,
    reserved: bool,
    guest_allocation: Option<GuestAllocation>,
    external_host_import_addr: Option<usize>,
    external_host_import_pin: Option<Box<dyn GuestMemoryPin>>,
    external_host_import_range: Option<HostImportRangeGuard>,
    host_buffer_offset: u64,
    owns_host_buffer: bool,
    aliased_host_import_owner: Option<Arc<dyn std::any::Any + Send + Sync>>,
    guest_va_sync: Option<GuestVaSync>,
    xbox_texture_backing: Option<Arc<XboxTextureGuestBacking>>,
    dual_depth_uav: Option<Arc<DualDepthUavState>>,
    on_drop: Option<Box<dyn FnOnce() + Send + Sync>>,
) -> ComPtr<ID3D12Resource> {
    let register_upload = aliased_host_import_owner.is_none();
    let inner = Arc::new(ResourceInner {
        host,
        handle,
        desc,
        heap_props,
        heap_flags,
        memory_class,
        gpu_address,
        reserved,
        shadow: Mutex::new(None),
        imported_map_count: AtomicU32::new(0),
        guest_allocation,
        external_host_import_addr,
        external_host_import_pin,
        external_host_import_range,
        host_buffer_offset,
        owns_host_buffer,
        aliased_host_import_owner,
        guest_va_sync,
        xbox_texture_backing,
        dual_depth_uav,
        tracked_texture_state: Mutex::new(GpuResourceState::Common),
        dirty_page_tracker: upload_tracker.dirty_page_tracker(),
        force_full_flush: upload_tracker.force_full_flush_flag(),
        on_drop,
    });
    if register_upload {
        upload_tracker.register(&inner);
    }
    let ptr = ComObject::new(
        &RESOURCE_VTBL,
        ResourceState {
            inner,
            com_this: AtomicUsize::new(0),
        },
    );
    let this = ptr.as_void_ptr();
    ptr.state.com_this.store(this as usize, Ordering::Release);
    register_resource(this);
    ptr
}

nyxia_guest_fn! {
unsafe extern "win64" fn resource_map(
    this: *mut c_void,
    subresource: u32,
    _read_range: *const D3D12_RANGE,
    pp_data: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: Caller passes a valid `ID3D12Resource`.
    let Some(obj) = (unsafe { ID3D12Resource::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    obj.state.inner.map(subresource, pp_data)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn resource_unmap(
    this: *mut c_void,
    subresource: u32,
    written_range: *const D3D12_RANGE,
) {
    // SAFETY: Caller passes a valid `ID3D12Resource`.
    let Some(obj) = (unsafe { ID3D12Resource::from_raw(this) }) else {
        return;
    };
    // SAFETY: When non-null, caller guarantees `written_range` points to a readable `D3D12_RANGE`.
    let range = if written_range.is_null() {
        None
    } else {
        Some(unsafe { std::ptr::read(written_range) })
    };
    obj.state.inner.unmap(subresource, range);
}
}

#[derive(Clone, Copy, Debug)]
struct ResolvedResourceSret {
    this: *mut c_void,
    result: *mut c_void,
    this_is_resource: bool,
    result_refused_resource: bool,
}

fn resolve_resource_sret(arg1: *mut c_void, arg2: *mut c_void) -> ResolvedResourceSret {
    let a1 = arg1 as usize;
    let a2 = arg2 as usize;
    let (a1_is_resource, a2_is_resource) = {
        let guard = active_resources().read().unwrap_or_else(|p| p.into_inner());
        (
            a1 != 0 && guard.contains(&a1),
            a2 != 0 && guard.contains(&a2),
        )
    };
    if a1_is_resource {
        if a2_is_resource {
            ResolvedResourceSret {
                this: arg1,
                result: std::ptr::null_mut(),
                this_is_resource: true,
                result_refused_resource: true,
            }
        } else {
            ResolvedResourceSret {
                this: arg1,
                result: arg2,
                this_is_resource: true,
                result_refused_resource: false,
            }
        }
    } else if a2_is_resource {
        ResolvedResourceSret {
            this: arg2,
            result: arg1,
            this_is_resource: true,
            result_refused_resource: false,
        }
    } else {
        ResolvedResourceSret {
            this: arg2,
            result: arg1,
            this_is_resource: false,
            result_refused_resource: false,
        }
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn resource_get_desc(
    arg1: *mut c_void,
    arg2: *mut c_void,
) -> *mut D3D12_RESOURCE_DESC {
    let call = resolve_resource_sret(arg1, arg2);
    if !call.this_is_resource
        || call.result_refused_resource
        || call.result.is_null()
        || (call.result as usize) % align_of::<D3D12_RESOURCE_DESC>() != 0
    {
        return std::ptr::null_mut();
    }
    // SAFETY: `this_is_resource` was confirmed by live-resource registry membership above.
    let Some(obj) = (unsafe { ID3D12Resource::from_raw(call.this) }) else {
        return std::ptr::null_mut();
    };
    let result = call.result.cast::<D3D12_RESOURCE_DESC>();
    // SAFETY: `result` is a non-null, aligned out pointer that is not a registered live resource
    // pointer; the caller provides writable storage for one descriptor.
    unsafe { std::ptr::write(result, obj.state.inner.desc) };
    result
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn resource_get_gpu_virtual_address(
    this: *mut c_void,
) -> D3D12_GPU_VIRTUAL_ADDRESS {
    // SAFETY: Caller passes a valid `ID3D12Resource`.
    let Some(obj) = (unsafe { ID3D12Resource::from_raw(this) }) else {
        return 0;
    };
    obj.state.inner.gpu_address
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn resource_get_heap_properties(
    this: *mut c_void,
    heap_properties: *mut D3D12_HEAP_PROPERTIES,
    heap_flags: *mut u32,
) -> HRESULT {
    // SAFETY: Caller passes a valid `ID3D12Resource`.
    let Some(obj) = (unsafe { ID3D12Resource::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if obj.state.inner.reserved {
        return E_INVALIDARG;
    }
    if !heap_properties.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *heap_properties = obj.state.inner.heap_props };
    }
    if !heap_flags.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *heap_flags = obj.state.inner.heap_flags };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_get_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: u32,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_name(_this: *mut c_void, _name: *const u16) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_get_device(
    _this: *mut c_void,
    _riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if !ppv.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *ppv = std::ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn resource_write_to_subresource(
    this: *mut c_void,
    dst_subresource: u32,
    dst_box: *const c_void,
    src_data: *const c_void,
    src_row_pitch: u32,
    src_depth_pitch: u32,
) -> HRESULT {
    // SAFETY: Caller passes a valid `ID3D12Resource`.
    let Some(obj) = (unsafe { ID3D12Resource::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let inner = &obj.state.inner;
    let ResourceHandle::Texture { id: tex_id, format } = inner.handle else {
        return E_NOTIMPL;
    };
    if inner.desc.format != DXGI_FORMAT_B4G4R4A4_UNORM || format != Format::B8G8R8A8Unorm {
        return E_NOTIMPL;
    }
    if src_data.is_null() {
        return E_INVALIDARG;
    }
    let rd = &inner.desc;
    let is_1d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    let is_3d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let base_w = (rd.width as u32).max(1);
    let base_h = if is_1d { 1 } else { rd.height.max(1) };
    let base_d = if is_3d {
        u32::from(rd.depth_or_array_size).max(1)
    } else {
        1
    };
    let mip_levels = if rd.mip_levels == 0 {
        32 - base_w.max(base_h).max(base_d).leading_zeros()
    } else {
        u32::from(rd.mip_levels)
    };
    let array_size = if is_3d {
        1
    } else {
        u32::from(rd.depth_or_array_size).max(1)
    };
    let mip = dst_subresource % mip_levels;
    let layer = dst_subresource / mip_levels;
    if layer >= array_size {
        return E_INVALIDARG;
    }
    let sub_w = (base_w >> mip).max(1);
    let sub_h = (base_h >> mip).max(1);
    let sub_d = (base_d >> mip).max(1);
    let (offset, extent) = if dst_box.is_null() {
        (Offset3::ZERO, Extent3::new(sub_w, sub_h, sub_d))
    } else {
        // SAFETY: Caller passes a readable `D3D12_BOX` when `dst_box` is non-null.
        let b = unsafe { std::ptr::read_unaligned(dst_box.cast::<D3D12_BOX>()) };
        if b.right < b.left
            || b.bottom < b.top
            || b.back < b.front
            || b.right > sub_w
            || b.bottom > sub_h
            || b.back > sub_d
        {
            return E_INVALIDARG;
        }
        let w = b.right - b.left;
        let h = b.bottom - b.top;
        let d = b.back - b.front;
        if w == 0 || h == 0 || d == 0 {
            return S_OK;
        }
        (Offset3::new(b.left, b.top, b.front), Extent3::new(w, h, d))
    };

    let Some(src_row_bytes) = extent.width.checked_mul(2) else {
        return E_INVALIDARG;
    };
    let eff_src_row_pitch = if src_row_pitch == 0 && extent.height == 1 {
        src_row_bytes
    } else {
        src_row_pitch
    };
    if eff_src_row_pitch < src_row_bytes {
        return E_INVALIDARG;
    }
    let Some(src_slice_min) = u64::from(eff_src_row_pitch).checked_mul(u64::from(extent.height))
    else {
        return E_INVALIDARG;
    };
    let eff_src_depth_pitch = if src_depth_pitch == 0 && extent.depth == 1 {
        src_slice_min
    } else {
        u64::from(src_depth_pitch)
    };
    if eff_src_depth_pitch < src_slice_min {
        return E_INVALIDARG;
    }
    let total_src_len = u64::from(extent.depth - 1)
        .checked_mul(eff_src_depth_pitch)
        .and_then(|v| {
            v.checked_add(
                u64::from(extent.height - 1).checked_mul(u64::from(eff_src_row_pitch))?,
            )
        })
        .and_then(|v| v.checked_add(u64::from(src_row_bytes)));
    let Some(total_src_len) = total_src_len.filter(|&n| n <= isize::MAX as u64) else {
        return E_INVALIDARG;
    };

    let Some(dst_row_bytes) = extent.width.checked_mul(4) else {
        return E_INVALIDARG;
    };
    let Some(dst_row_pitch) =
        dst_row_bytes.checked_next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)
    else {
        return E_INVALIDARG;
    };
    let Some(dst_slice_pitch) = dst_row_pitch.checked_mul(extent.height) else {
        return E_INVALIDARG;
    };
    let Some(staging_size) = u64::from(dst_slice_pitch).checked_mul(u64::from(extent.depth))
    else {
        return E_INVALIDARG;
    };

    let host = &inner.host;
    let staging_desc = BufferDesc::new(
        staging_size,
        BufferUsage {
            copy_source: true,
            ..BufferUsage::NONE
        },
    )
    .in_memory(MemoryClass::Upload);
    let Ok(staging_id) = host.create_buffer(&staging_desc) else {
        return E_FAIL;
    };

    // SAFETY: Caller supplies a readable buffer covering `total_src_len` bytes, bounded above by
    // `isize::MAX`.
    let src_bytes = unsafe { std::slice::from_raw_parts(src_data.cast::<u8>(), total_src_len as usize) };
    let mut dst_row = vec![0u8; dst_row_bytes as usize];
    let write_res = host
        .map_buffer(staging_id, 0, staging_size)
        .and_then(|mut mapped| {
            let mut r = Ok(());
            'outer: for z in 0..u64::from(extent.depth) {
                for y in 0..u64::from(extent.height) {
                    let src_off =
                        (z * eff_src_depth_pitch + y * u64::from(eff_src_row_pitch)) as usize;
                    let src_end = src_off + src_row_bytes as usize;
                    unpack_b4g4r4a4_to_b8g8r8a8(&src_bytes[src_off..src_end], &mut dst_row);
                    let dst_off = z * u64::from(dst_slice_pitch) + y * u64::from(dst_row_pitch);
                    if let Err(e) = mapped.write(dst_off, &dst_row) {
                        r = Err(e);
                        break 'outer;
                    }
                }
            }
            host.unmap_buffer(mapped);
            r
        });
    if write_res.is_err() {
        host.destroy_buffer(staging_id);
        return E_FAIL;
    }

    let Ok(cmd) = host.create_command_list(CommandListKind::Graphics) else {
        host.destroy_buffer(staging_id);
        return E_FAIL;
    };
    let range = SubresourceRange {
        aspect: TextureAspect::Color,
        base_mip: mip,
        mip_count: 1,
        base_layer: layer,
        layer_count: 1,
    };
    let copy = BufferTextureCopy {
        buffer: staging_id,
        buffer_offset: 0,
        row_pitch: dst_row_pitch,
        slice_pitch: dst_slice_pitch,
        texture: TextureSubresource {
            texture: tex_id,
            subresource: range,
            offset,
        },
        extent,
    };
    let current_state = if mip == 0 && layer == 0 {
        inner.current_texture_state()
    } else {
        GpuResourceState::Common
    };
    let rec_res = host
        .begin_command_list(cmd)
        .and_then(|()| {
            if current_state != GpuResourceState::CopyDest {
                host.barriers(
                    cmd,
                    &[Barrier::texture(
                        tex_id,
                        range,
                        current_state,
                        GpuResourceState::CopyDest,
                    )],
                )
            } else {
                Ok(())
            }
        })
        .and_then(|()| host.copy_buffer_to_texture(cmd, &copy))
        .and_then(|()| {
            if current_state != GpuResourceState::CopyDest {
                let restore = if current_state == GpuResourceState::Undefined {
                    GpuResourceState::Common
                } else {
                    current_state
                };
                host.barriers(
                    cmd,
                    &[Barrier::texture(
                        tex_id,
                        range,
                        GpuResourceState::CopyDest,
                        restore,
                    )],
                )
            } else {
                Ok(())
            }
        })
        .and_then(|()| host.end_command_list(cmd));
    if rec_res.is_err() {
        host.destroy_command_list(cmd);
        host.destroy_buffer(staging_id);
        return E_FAIL;
    }
    let submit_res = host.submit(&SubmitDesc {
        command_lists: &[cmd],
        wait: None,
        signal: None,
    });
    if submit_res.is_err() {
        host.destroy_command_list(cmd);
        host.destroy_buffer(staging_id);
        return E_FAIL;
    }
    if mip == 0 && layer == 0 && current_state == GpuResourceState::Undefined {
        inner.set_tracked_texture_state(GpuResourceState::Common);
    }
    let idle_res = host.wait_idle();
    host.destroy_command_list(cmd);
    if idle_res.is_ok() {
        host.destroy_buffer(staging_id);
        S_OK
    } else {
        // Leave `staging_id` alive if GPU quiescence could not be confirmed.
        E_FAIL
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_read_from_subresource(
    _this: *mut c_void,
    _dst_data: *mut c_void,
    _dst_row_pitch: u32,
    _dst_depth_pitch: u32,
    _src_subresource: u32,
    _src_box: *const c_void,
) -> HRESULT {
    E_NOTIMPL
}
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::{Arc, Mutex};

    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
        DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
        ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
    };
    use gantry_host_api::descriptor::{
        Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
    };
    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, GpuAddress, MappedRange, MemoryClass, MemoryHeapDesc,
        ResourceState as GpuResourceState, TextureDesc, TextureViewDesc,
    };
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
    use gantry_host_api::{
        BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
        GraphicsPipelineId, HeapId, HostGpu, RootSignatureId, SwapchainId, TextureId,
        TextureViewId,
    };

    use super::*;
    use crate::exports::DirtyPagePoll;
    use crate::types::{
        D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_HEAP_FLAG_NONE,
        D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE, D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, DXGI_FORMAT_UNKNOWN,
        DXGI_SAMPLE_DESC,
    };

    #[derive(Default)]
    struct RecordingState {
        map_calls: Vec<(BufferId, u64, u64)>,
        events: Vec<&'static str>,
        fail_buffers: HashSet<BufferId>,
        captured_copies: Vec<(BufferTextureCopy, Vec<u8>)>,
        created_buffers: Vec<BufferId>,
        destroyed_buffers: Vec<BufferId>,
        destroyed_textures: Vec<TextureId>,
        destroyed_fences: Vec<FenceId>,
        barriers: Vec<Barrier>,
        submit_count: usize,
        wait_idle_calls: usize,
        wait_fence_calls: Vec<(FenceId, u64)>,
        override_fence_value: Option<u64>,
        fail_wait_fence: bool,
    }

    struct RecordingHost {
        inner: MockHost,
        state: Arc<Mutex<RecordingState>>,
    }

    impl RecordingHost {
        fn new(events: Arc<Mutex<Vec<&'static str>>>) -> (Arc<Self>, Arc<Mutex<RecordingState>>) {
            let state = Arc::new(Mutex::new(RecordingState::default()));
            let host = Arc::new(Self {
                inner: MockHost::new(),
                state: Arc::clone(&state),
            });
            let _ = events;
            (host, state)
        }

        fn with_shared_state(state: Arc<Mutex<RecordingState>>) -> Arc<Self> {
            Arc::new(Self {
                inner: MockHost::new(),
                state,
            })
        }
    }

    impl HostGpu for RecordingHost {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &Features {
            self.inner.features()
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            let id = self.inner.create_buffer(desc)?;
            self.state.lock().unwrap().created_buffers.push(id);
            Ok(id)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.state.lock().unwrap().destroyed_buffers.push(buffer);
            self.inner.destroy_buffer(buffer);
        }
        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
            self.inner.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            let mut st = self.state.lock().unwrap();
            st.map_calls.push((buffer, offset, size));
            st.events.push("host_map");
            if st.fail_buffers.contains(&buffer) {
                return Err(GpuError::DeviceLost);
            }
            drop(st);
            self.inner.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.state.lock().unwrap().destroyed_textures.push(texture);
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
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
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, signature: RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
            self.inner.destroy_compute_pipeline(pipeline);
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, list: CommandListId) {
            self.inner.destroy_command_list(list);
        }
        fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(list)
        }
        fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(list)
        }
        fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(list)
        }
        fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.state
                .lock()
                .unwrap()
                .barriers
                .extend_from_slice(barriers);
            self.inner.barriers(list, barriers)
        }
        fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(list, copy)
        }
        fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(list, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            let sz = self.inner.buffer_desc(copy.buffer)?.size;
            let mut data = vec![0u8; sz as usize];
            let mut mapped = self.inner.map_buffer(copy.buffer, 0, sz)?;
            mapped.read(0, &mut data)?;
            self.inner.unmap_buffer(mapped);
            self.inner.copy_buffer_to_texture(list, copy)?;
            self.state
                .lock()
                .unwrap()
                .captured_copies
                .push((*copy, data));
            Ok(())
        }
        fn copy_texture_to_buffer(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(list, copy)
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
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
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
        fn bind_graphics_pipeline(
            &self,
            list: CommandListId,
            pipeline: GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(list, pipeline)
        }
        fn bind_compute_pipeline(
            &self,
            list: CommandListId,
            pipeline: ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(list, pipeline)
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
        fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
            self.inner.set_index_buffer(list, view)
        }
        fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
            self.inner.draw(list, args)
        }
        fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
            self.inner.draw_indexed(list, args)
        }
        fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
            self.inner.dispatch(list, args)
        }
        fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial_value)
        }
        fn destroy_fence(&self, fence: FenceId) {
            self.state.lock().unwrap().destroyed_fences.push(fence);
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
            if let Some(val) = self.state.lock().unwrap().override_fence_value {
                return Ok(val);
            }
            self.inner.fence_value(fence)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            self.state.lock().unwrap().submit_count += 1;
            self.inner.submit(desc)
        }
        fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            let mut st = self.state.lock().unwrap();
            st.wait_fence_calls.push((fence, value));
            if st.fail_wait_fence {
                return Err(GpuError::DeviceLost);
            }
            drop(st);
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.state.lock().unwrap().wait_idle_calls += 1;
            self.inner.wait_idle()
        }
        fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: SwapchainId,
            image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
        fn create_reserved_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_reserved_buffer(desc)
        }
        fn create_reserved_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_reserved_texture(desc)
        }
        fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
            self.inner.create_heap(desc)
        }
        fn destroy_heap(&self, heap: HeapId) {
            self.inner.destroy_heap(heap);
        }
        fn create_placed_buffer(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &BufferDesc,
        ) -> GpuResult<BufferId> {
            self.inner.create_placed_buffer(heap, offset, desc)
        }
        fn create_placed_texture(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &TextureDesc,
        ) -> GpuResult<TextureId> {
            self.inner.create_placed_texture(heap, offset, desc)
        }
    }

    struct MockWatchedState {
        next_dirty_pages: Vec<usize>,
        overflow: bool,
        reset_calls: usize,
        poll_calls: Vec<bool>,
    }

    struct MockWatchedMemory {
        data: Box<[u8]>,
        page_size: usize,
        mock_state: Arc<Mutex<MockWatchedState>>,
        host_state: Arc<Mutex<RecordingState>>,
    }

    impl WatchedBufferMemory for MockWatchedMemory {
        fn base_addr(&self) -> usize {
            self.data.as_ptr() as usize
        }
        fn capacity(&self) -> usize {
            self.data.len()
        }
        fn page_size(&self) -> usize {
            self.page_size
        }
        fn poll_dirty_pages(&self, reset: bool) -> DirtyPagePoll {
            self.host_state.lock().unwrap().events.push("poll_reset");
            let mut st = self.mock_state.lock().unwrap();
            st.poll_calls.push(reset);
            if st.overflow {
                return DirtyPagePoll::Overflow;
            }
            let pages: Vec<usize> = st
                .next_dirty_pages
                .drain(..)
                .map(|p| self.base_addr() + p * self.page_size)
                .collect();
            DirtyPagePoll::Pages(pages)
        }
        fn reset_dirty_pages(&self) {
            self.host_state.lock().unwrap().events.push("reset_only");
            self.mock_state.lock().unwrap().reset_calls += 1;
        }
    }

    struct MockDirtyTracker {
        page_size: usize,
        allocations: Mutex<Vec<usize>>,
        mock_state: Arc<Mutex<MockWatchedState>>,
        host_state: Arc<Mutex<RecordingState>>,
    }

    impl DirtyPageTracker for MockDirtyTracker {
        fn allocate_watched(&self, min_size: usize) -> Option<Box<dyn WatchedBufferMemory>> {
            self.allocations.lock().unwrap().push(min_size);
            Some(Box::new(MockWatchedMemory {
                data: vec![0u8; min_size].into_boxed_slice(),
                page_size: self.page_size,
                mock_state: Arc::clone(&self.mock_state),
                host_state: Arc::clone(&self.host_state),
            }))
        }
    }

    fn make_upload_buffer(
        host: Arc<dyn HostGpu>,
        tracker: &UploadTracker,
        size: u64,
    ) -> (ComPtr<ID3D12Resource>, BufferId) {
        let buf_desc = BufferDesc::new(
            size,
            BufferUsage {
                constant: true,
                ..BufferUsage::default()
            },
        )
        .in_memory(MemoryClass::Upload)
        .starting_in(GpuResourceState::Common);
        let buf_id = host.create_buffer(&buf_desc).unwrap();
        let rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: size,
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
            host,
            ResourceHandle::Buffer(buf_id),
            rd,
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Upload,
            0x1000,
            tracker,
        );
        (res, buf_id)
    }

    fn read_host_bytes(host: &RecordingHost, buf_id: BufferId, offset: u64, len: usize) -> Vec<u8> {
        let mut mapped = host.inner.map_buffer(buf_id, offset, len as u64).unwrap();
        let mut out = vec![0u8; len];
        mapped.read(0, &mut out).unwrap();
        host.inner.unmap_buffer(mapped);
        out
    }

    #[test]
    fn unmap_written_range_null_empty_subrange_and_clamp() {
        let (_h, state) = RecordingHost::new(Arc::new(Mutex::new(Vec::new())));
        let host = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        let (res, buf_id) =
            make_upload_buffer(Arc::clone(&host) as Arc<dyn HostGpu>, &tracker, 1024);

        let before = crate::trace::snapshot_upload_flush_stats();

        // 1. Unmap({0, 0}) skips flush and increments skipped_clean.
        let mut ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
        let zero = D3D12_RANGE { begin: 0, end: 0 };
        unsafe { resource_unmap(res.as_void_ptr(), 0, &zero) };
        assert!(state.lock().unwrap().map_calls.is_empty());

        // 2. Unmap(end <= begin) and Unmap(begin >= size) skip flush.
        assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
        let inverted = D3D12_RANGE {
            begin: 200,
            end: 100,
        };
        unsafe { resource_unmap(res.as_void_ptr(), 0, &inverted) };
        assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
        let past_end = D3D12_RANGE {
            begin: 2048,
            end: 4096,
        };
        unsafe { resource_unmap(res.as_void_ptr(), 0, &past_end) };
        assert!(state.lock().unwrap().map_calls.is_empty());

        // 3. Unmap({64, 192}) flushes exact subrange.
        assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
        unsafe {
            let slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), 1024);
            slice[64..192].fill(0xAB);
        }
        let sub = D3D12_RANGE {
            begin: 64,
            end: 192,
        };
        unsafe { resource_unmap(res.as_void_ptr(), 0, &sub) };
        assert_eq!(state.lock().unwrap().map_calls, vec![(buf_id, 64, 128)]);
        assert_eq!(read_host_bytes(&host, buf_id, 64, 128), vec![0xAB; 128]);
        assert_eq!(read_host_bytes(&host, buf_id, 0, 64), vec![0u8; 64]);

        // 4. Unmap({900, 5000}) clamps end to size (1024).
        state.lock().unwrap().map_calls.clear();
        assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
        unsafe {
            let slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), 1024);
            slice[900..1024].fill(0xCD);
        }
        let unclamped = D3D12_RANGE {
            begin: 900,
            end: 5000,
        };
        unsafe { resource_unmap(res.as_void_ptr(), 0, &unclamped) };
        assert_eq!(state.lock().unwrap().map_calls, vec![(buf_id, 900, 124)]);
        assert_eq!(read_host_bytes(&host, buf_id, 900, 124), vec![0xCD; 124]);

        // 5. Unmap(null) conservatively flushes full [0..size].
        state.lock().unwrap().map_calls.clear();
        assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
        unsafe {
            let slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), 1024);
            slice[0..16].fill(0xEF);
        }
        unsafe { resource_unmap(res.as_void_ptr(), 0, std::ptr::null()) };
        assert_eq!(state.lock().unwrap().map_calls, vec![(buf_id, 0, 1024)]);
        assert_eq!(read_host_bytes(&host, buf_id, 0, 16), vec![0xEF; 16]);

        let delta = crate::trace::snapshot_upload_flush_stats().saturating_sub(before);
        assert!(delta.unmap_flush_calls >= 6);
        assert!(delta.upload_flush_skipped_clean >= 3);
        assert!(delta.shadow_bytes >= 128 + 124 + 1024);
    }

    #[test]
    fn nested_map_unmap_preserves_pending_dirty_bytes() {
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        let (res, buf_id) =
            make_upload_buffer(Arc::clone(&host) as Arc<dyn HostGpu>, &tracker, 1024);

        let mut ptr1: *mut c_void = std::ptr::null_mut();
        let mut ptr2: *mut c_void = std::ptr::null_mut();
        assert_eq!(res.state.inner.map(0, &mut ptr1), S_OK);
        assert_eq!(res.state.inner.map(0, &mut ptr2), S_OK);
        assert_eq!(ptr1, ptr2);

        unsafe {
            let slice = std::slice::from_raw_parts_mut(ptr2.cast::<u8>(), 1024);
            slice[128..256].fill(0x55);
        }
        // First unmap records [128..256] without flushing yet (map_count 2 -> 1).
        let sub = D3D12_RANGE {
            begin: 128,
            end: 256,
        };
        unsafe { resource_unmap(res.as_void_ptr(), 0, &sub) };
        assert!(state.lock().unwrap().map_calls.is_empty());

        // Second unmap passes {0, 0}, but must STILL flush preserved [128..256].
        let zero = D3D12_RANGE { begin: 0, end: 0 };
        unsafe { resource_unmap(res.as_void_ptr(), 0, &zero) };
        assert_eq!(state.lock().unwrap().map_calls, vec![(buf_id, 128, 128)]);
        assert_eq!(read_host_bytes(&host, buf_id, 128, 128), vec![0x55; 128]);
    }

    #[test]
    fn persistent_watched_buffer_reset_before_read_coalesce_overflow_and_kill_switch() {
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host = RecordingHost::with_shared_state(Arc::clone(&state));
        let mock_state = Arc::new(Mutex::new(MockWatchedState {
            next_dirty_pages: Vec::new(),
            overflow: false,
            reset_calls: 0,
            poll_calls: Vec::new(),
        }));
        let dirty_tracker = Arc::new(MockDirtyTracker {
            page_size: 4096,
            allocations: Mutex::new(Vec::new()),
            mock_state: Arc::clone(&mock_state),
            host_state: Arc::clone(&state),
        });
        let tracker = UploadTracker::with_dirty_page_tracker(Some(dirty_tracker.clone()));

        // Buffers < 16 KiB must NOT request OS write watch tracking.
        let (small_res, _small_id) =
            make_upload_buffer(Arc::clone(&host) as Arc<dyn HostGpu>, &tracker, 4096);
        let mut small_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(small_res.state.inner.map(0, &mut small_ptr), S_OK);
        assert!(dirty_tracker.allocations.lock().unwrap().is_empty());
        drop(small_res);

        // 40 KiB persistent upload buffer (10 pages of 4 KiB).
        let size = 40 * 1024usize;
        let (res, buf_id) =
            make_upload_buffer(Arc::clone(&host) as Arc<dyn HostGpu>, &tracker, size as u64);
        let mut ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
        assert_eq!(*dirty_tracker.allocations.lock().unwrap(), vec![size]);

        // 1. Clean submit -> 0 host writes, skipped_clean incremented.
        let before_clean = crate::trace::snapshot_upload_flush_stats();
        tracker.flush_all_mapped().unwrap();
        assert!(state.lock().unwrap().map_calls.is_empty());
        let after_clean = crate::trace::snapshot_upload_flush_stats().saturating_sub(before_clean);
        assert!(after_clean.upload_flush_skipped_clean >= 1);

        // 2. Sparse + contiguous dirty pages [1, 2, 3, 7, 8] -> 2 coalesced spans [1..4], [7..9]
        // and strict reset-before-read ordering!
        unsafe {
            let slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), size);
            slice[4096..4 * 4096].fill(0x11);
            slice[7 * 4096..9 * 4096].fill(0x22);
        }
        {
            let mut st = state.lock().unwrap();
            st.map_calls.clear();
            st.events.clear();
            mock_state.lock().unwrap().next_dirty_pages = vec![8, 3, 1, 7, 2];
            mock_state.lock().unwrap().poll_calls.clear();
        }
        tracker.flush_all_mapped().unwrap();
        assert_eq!(mock_state.lock().unwrap().poll_calls, vec![true]);
        {
            let st = state.lock().unwrap();
            assert_eq!(st.events, vec!["poll_reset", "host_map", "host_map"]);
            assert_eq!(
                st.map_calls,
                vec![(buf_id, 4096, 12288), (buf_id, 7 * 4096, 8192)]
            );
        }
        assert_eq!(
            read_host_bytes(&host, buf_id, 4096, 12288),
            vec![0x11; 12288]
        );
        assert_eq!(
            read_host_bytes(&host, buf_id, 7 * 4096, 8192),
            vec![0x22; 8192]
        );

        // 3. Tracker overflow -> conservative full-range fallback.
        {
            let mut st = state.lock().unwrap();
            st.map_calls.clear();
            mock_state.lock().unwrap().overflow = true;
        }
        tracker.flush_all_mapped().unwrap();
        assert_eq!(
            state.lock().unwrap().map_calls,
            vec![(buf_id, 0, size as u64)]
        );
        mock_state.lock().unwrap().overflow = false;

        // 4. Nested map union with OS dirty pages on submit while map_count == 1.
        let mut ptr2: *mut c_void = std::ptr::null_mut();
        assert_eq!(res.state.inner.map(0, &mut ptr2), S_OK);
        unsafe {
            let slice = std::slice::from_raw_parts_mut(ptr2.cast::<u8>(), size);
            slice[16..64].fill(0x77);
            slice[5 * 4096..6 * 4096].fill(0x88);
        }
        let sub = D3D12_RANGE { begin: 16, end: 64 };
        unsafe { resource_unmap(res.as_void_ptr(), 0, &sub) };
        {
            state.lock().unwrap().map_calls.clear();
            mock_state.lock().unwrap().next_dirty_pages = vec![5];
        }
        tracker.flush_all_mapped().unwrap();
        assert_eq!(
            state.lock().unwrap().map_calls,
            vec![(buf_id, 16, 48), (buf_id, 5 * 4096, 4096)]
        );
        assert_eq!(read_host_bytes(&host, buf_id, 16, 48), vec![0x77; 48]);
        assert_eq!(
            read_host_bytes(&host, buf_id, 5 * 4096, 4096),
            vec![0x88; 4096]
        );

        // 5. NYXIA_UPLOAD_FORCE_FULL_FLUSH=1 kill-switch bypasses poll_dirty_pages & flushes full.
        assert!(parse_force_full_flush_env(Some(OsStr::new("1"))));
        assert!(!parse_force_full_flush_env(Some(OsStr::new("0"))));
        assert!(!parse_force_full_flush_env(None));
        tracker.set_force_full_flush(true);
        {
            let mut st = state.lock().unwrap();
            st.map_calls.clear();
            st.events.clear();
            mock_state.lock().unwrap().poll_calls.clear();
        }
        tracker.flush_all_mapped().unwrap();
        assert!(mock_state.lock().unwrap().poll_calls.is_empty());
        assert_eq!(state.lock().unwrap().events, vec!["host_map"]);
        assert_eq!(
            state.lock().unwrap().map_calls,
            vec![(buf_id, 0, size as u64)]
        );
    }

    #[test]
    fn flush_all_mapped_preserves_remaining_live_uploads_after_error() {
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();

        let (res1, id1) = make_upload_buffer(Arc::clone(&host) as Arc<dyn HostGpu>, &tracker, 512);
        let (res2, id2) = make_upload_buffer(Arc::clone(&host) as Arc<dyn HostGpu>, &tracker, 512);
        let mut p1: *mut c_void = std::ptr::null_mut();
        let mut p2: *mut c_void = std::ptr::null_mut();
        assert_eq!(res1.state.inner.map(0, &mut p1), S_OK);
        assert_eq!(res2.state.inner.map(0, &mut p2), S_OK);

        // Fail the first buffer; second must stay tracked and recover on next flush.
        state.lock().unwrap().fail_buffers.insert(id1);
        let err = tracker.flush_all_mapped().unwrap_err();
        assert!(matches!(err, GpuError::DeviceLost));
        assert_eq!(tracker.uploads.lock().unwrap().len(), 2);

        state.lock().unwrap().fail_buffers.clear();
        state.lock().unwrap().map_calls.clear();
        tracker.flush_all_mapped().unwrap();
        assert_eq!(tracker.uploads.lock().unwrap().len(), 2);
        assert_eq!(
            state.lock().unwrap().map_calls,
            vec![(id1, 0, 512), (id2, 0, 512)]
        );

        // Dropping res1 prunes only res1 on the next flush.
        drop(res1);
        state.lock().unwrap().map_calls.clear();
        tracker.flush_all_mapped().unwrap();
        assert_eq!(tracker.uploads.lock().unwrap().len(), 1);
        assert_eq!(state.lock().unwrap().map_calls, vec![(id2, 0, 512)]);
    }

    #[test]
    fn execute_command_lists_flushes_only_dirty_pages_from_watched_upload() {
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host = RecordingHost::with_shared_state(Arc::clone(&state));
        let mock_state = Arc::new(Mutex::new(MockWatchedState {
            next_dirty_pages: vec![2],
            overflow: false,
            reset_calls: 0,
            poll_calls: Vec::new(),
        }));
        let dirty_tracker = Arc::new(MockDirtyTracker {
            page_size: 4096,
            allocations: Mutex::new(Vec::new()),
            mock_state: Arc::clone(&mock_state),
            host_state: Arc::clone(&state),
        });
        let tracker = Arc::new(UploadTracker::with_dirty_page_tracker(Some(dirty_tracker)));
        let (res, buf_id) =
            make_upload_buffer(Arc::clone(&host) as Arc<dyn HostGpu>, &tracker, 32 * 1024);
        let mut ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
        unsafe {
            let slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), 32 * 1024);
            slice[2 * 4096..3 * 4096].fill(0x99);
        }

        let queue = crate::queue::new_command_queue(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            Arc::clone(&tracker),
            D3D12_COMMAND_QUEUE_DESC {
                ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
                priority: 0,
                flags: 0,
                node_mask: 0,
            },
        );
        let descriptors = Arc::new(crate::heap::DescriptorRegistry::new());
        let cl = crate::cmdlist::new_command_list(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            descriptors,
            Arc::new(crate::cmdlist::BufferAddressRegistry::default()),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("create cl");
        unsafe {
            assert_eq!(((*cl.vtbl).close)(cl.as_void_ptr()), S_OK);
            let lists = [cl.as_void_ptr()];
            ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr());
        }
        assert_eq!(
            state.lock().unwrap().map_calls,
            vec![(buf_id, 2 * 4096, 4096)]
        );
        assert_eq!(
            read_host_bytes(&host, buf_id, 2 * 4096, 4096),
            vec![0x99; 4096]
        );
    }

    fn make_guest_va_sync_query(
        base: usize,
        size: usize,
        readable: Arc<AtomicBool>,
    ) -> VirtualAllocationQueryCallback {
        Arc::new(move |addr: usize| {
            if !readable.load(Ordering::Acquire) {
                return None;
            }
            let end = base.checked_add(size)?;
            if addr < base || addr >= end {
                return None;
            }
            Some(crate::exports::GuestVirtualAllocation {
                allocation_base: base,
                allocation_size: size,
                region_base: base,
                region_size: size,
                committed: true,
                protection: 0x04, // PAGE_READWRITE
            })
        })
    }

    fn make_guest_va_sync_buffer(
        host: Arc<dyn HostGpu>,
        tracker: &UploadTracker,
        gpu_addr: u64,
        size: usize,
        sync: GuestVaSync,
    ) -> (ComPtr<ID3D12Resource>, BufferId) {
        let buf_desc = BufferDesc::new(
            size as u64,
            BufferUsage {
                constant: true,
                ..BufferUsage::default()
            },
        )
        .in_memory(MemoryClass::Upload)
        .starting_in(GpuResourceState::Common);
        let buf_id = host.create_buffer(&buf_desc).unwrap();
        let rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: size as u64,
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
        let res = new_resource_with_guest_va_sync(
            host,
            ResourceHandle::Buffer(buf_id),
            rd,
            D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Upload,
            gpu_addr,
            tracker,
            sync,
        );
        (res, buf_id)
    }

    #[test]
    fn guest_va_sync_seeded_clean_buffer_skips_map_buffer() {
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        let mut guest_mem = vec![0xA5u8; 64 * 1024];
        let readable = Arc::new(AtomicBool::new(true));
        let query =
            make_guest_va_sync_query(guest_mem.as_ptr() as usize, guest_mem.len(), readable);
        let sync = GuestVaSync::with_initial(
            guest_mem.as_ptr() as usize,
            guest_mem.len(),
            query,
            guest_mem.clone(),
        );
        let (res, _buf_id) = make_guest_va_sync_buffer(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            &tracker,
            guest_mem.as_ptr() as u64,
            guest_mem.len(),
            sync,
        );

        let outcome = res.state.inner.flush_upload_detailed().unwrap();
        assert_eq!(
            outcome,
            UploadFlushOutcome {
                buffers: 0,
                shadow_bytes: 0,
                guest_va_sync_bytes: 0,
                skipped_clean: 1,
            }
        );
        assert!(state.lock().unwrap().map_calls.is_empty());

        // Touch `guest_mem` so the allocation definitely stays live until here.
        assert_eq!(guest_mem[0], 0xA5);
        guest_mem[0] = 0xA5;
    }

    #[test]
    fn guest_va_sync_single_dirty_chunk_flushes_only_4k_then_skips_clean() {
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        let size = 64 * 1024usize;
        let mut guest_mem = vec![0x11u8; size];
        let readable = Arc::new(AtomicBool::new(true));
        let query = make_guest_va_sync_query(guest_mem.as_ptr() as usize, size, readable);
        let sync =
            GuestVaSync::with_initial(guest_mem.as_ptr() as usize, size, query, guest_mem.clone());
        let (res, buf_id) = make_guest_va_sync_buffer(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            &tracker,
            guest_mem.as_ptr() as u64,
            size,
            sync,
        );

        // Mutate a single byte inside chunk 5 ([20480..24576]).
        guest_mem[5 * 4096 + 137] = 0xFE;

        let outcome = res.state.inner.flush_upload_detailed().unwrap();
        assert_eq!(
            outcome,
            UploadFlushOutcome {
                buffers: 1,
                shadow_bytes: 0,
                guest_va_sync_bytes: 4096,
                skipped_clean: 0,
            }
        );
        assert_eq!(
            state.lock().unwrap().map_calls,
            vec![(buf_id, 5 * 4096, 4096)]
        );
        let mut expected = vec![0x11u8; 4096];
        expected[137] = 0xFE;
        assert_eq!(read_host_bytes(&host, buf_id, 5 * 4096, 4096), expected);

        // Next flush without mutations skips cleanly without mapping host memory.
        state.lock().unwrap().map_calls.clear();
        let second = res.state.inner.flush_upload_detailed().unwrap();
        assert_eq!(
            second,
            UploadFlushOutcome {
                buffers: 0,
                shadow_bytes: 0,
                guest_va_sync_bytes: 0,
                skipped_clean: 1,
            }
        );
        assert!(state.lock().unwrap().map_calls.is_empty());
    }

    #[test]
    fn guest_va_sync_multiple_non_contiguous_dirty_chunks_and_coalescing() {
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        let size = 64 * 1024usize;
        let mut guest_mem = vec![0x22u8; size];
        let readable = Arc::new(AtomicBool::new(true));
        let query = make_guest_va_sync_query(guest_mem.as_ptr() as usize, size, readable);
        let sync =
            GuestVaSync::with_initial(guest_mem.as_ptr() as usize, size, query, guest_mem.clone());
        let (res, buf_id) = make_guest_va_sync_buffer(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            &tracker,
            guest_mem.as_ptr() as u64,
            size,
            sync,
        );

        // Seed host middle bytes with a sentinel so we can verify untouched regions are never mapped.
        {
            let mut mapped = host.inner.map_buffer(buf_id, 0, size as u64).unwrap();
            mapped.write(0, &vec![0x77u8; size]).unwrap();
            host.inner.unmap_buffer(mapped);
        }

        // Mutate chunk 1 and chunk 10 (non-contiguous).
        guest_mem[4096 + 4] = 0xAA;
        guest_mem[10 * 4096 + 4095] = 0xBB;

        let outcome = res.state.inner.flush_upload_detailed().unwrap();
        assert_eq!(
            outcome,
            UploadFlushOutcome {
                buffers: 1,
                shadow_bytes: 0,
                guest_va_sync_bytes: 8192,
                skipped_clean: 0,
            }
        );
        assert_eq!(
            state.lock().unwrap().map_calls,
            vec![(buf_id, 4096, 4096), (buf_id, 10 * 4096, 4096)]
        );
        assert_eq!(read_host_bytes(&host, buf_id, 4096 + 4, 1), vec![0xAA]);
        assert_eq!(
            read_host_bytes(&host, buf_id, 10 * 4096 + 4095, 1),
            vec![0xBB]
        );
        // Untouched middle chunk stays at the sentinel value.
        assert_eq!(read_host_bytes(&host, buf_id, 5 * 4096, 16), vec![0x77; 16]);

        // Mutate two contiguous chunks (2 and 3) -> single coalesced 8 KiB map call.
        state.lock().unwrap().map_calls.clear();
        guest_mem[2 * 4096] = 0xCC;
        guest_mem[3 * 4096 + 10] = 0xDD;
        let coalesced = res.state.inner.flush_upload_detailed().unwrap();
        assert_eq!(coalesced.guest_va_sync_bytes, 8192);
        assert_eq!(
            state.lock().unwrap().map_calls,
            vec![(buf_id, 2 * 4096, 8192)]
        );
        assert_eq!(read_host_bytes(&host, buf_id, 2 * 4096, 1), vec![0xCC]);
        assert_eq!(read_host_bytes(&host, buf_id, 3 * 4096 + 10, 1), vec![0xDD]);
    }

    #[test]
    fn guest_va_sync_failed_write_retains_dirty_state_for_retry() {
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        let size = 16 * 1024usize;
        let mut guest_mem = vec![0x33u8; size];
        let readable = Arc::new(AtomicBool::new(true));
        let query = make_guest_va_sync_query(guest_mem.as_ptr() as usize, size, readable);
        let sync =
            GuestVaSync::with_initial(guest_mem.as_ptr() as usize, size, query, guest_mem.clone());
        let (res, buf_id) = make_guest_va_sync_buffer(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            &tracker,
            guest_mem.as_ptr() as u64,
            size,
            sync,
        );

        guest_mem[4096..4096 + 8].fill(0xEE);
        state.lock().unwrap().fail_buffers.insert(buf_id);
        let err = res.state.inner.flush_upload_detailed().unwrap_err();
        assert!(matches!(err, GpuError::DeviceLost));

        // Clear failure and retry: dirty chunk must still be detected and written.
        state.lock().unwrap().fail_buffers.clear();
        state.lock().unwrap().map_calls.clear();
        let outcome = res.state.inner.flush_upload_detailed().unwrap();
        assert_eq!(outcome.buffers, 1);
        assert_eq!(outcome.guest_va_sync_bytes, 4096);
        assert_eq!(outcome.skipped_clean, 0);
        assert_eq!(state.lock().unwrap().map_calls, vec![(buf_id, 4096, 4096)]);
        assert_eq!(read_host_bytes(&host, buf_id, 4096, 8), vec![0xEE; 8]);
    }

    #[test]
    fn guest_va_sync_force_full_flush_and_lazy_init() {
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        let size = 16 * 1024usize;
        let guest_mem = vec![0x44u8; size];
        let readable = Arc::new(AtomicBool::new(true));
        let query = make_guest_va_sync_query(guest_mem.as_ptr() as usize, size, readable);
        // Mismatched initial snapshot falls back to unseeded (lazy full flush on first submit).
        let sync =
            GuestVaSync::with_initial(guest_mem.as_ptr() as usize, size, query, vec![0u8; 4]);
        let (res, buf_id) = make_guest_va_sync_buffer(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            &tracker,
            guest_mem.as_ptr() as u64,
            size,
            sync,
        );

        let first = res.state.inner.flush_upload_detailed().unwrap();
        assert_eq!(first.guest_va_sync_bytes, size as u64);
        assert_eq!(
            state.lock().unwrap().map_calls,
            vec![(buf_id, 0, size as u64)]
        );

        // Now clean.
        state.lock().unwrap().map_calls.clear();
        assert_eq!(
            res.state.inner.flush_upload_detailed().unwrap(),
            UploadFlushOutcome::skipped_clean()
        );

        // Enable force_full_flush kill-switch -> flushes full buffer even when clean.
        tracker.set_force_full_flush(true);
        state.lock().unwrap().map_calls.clear();
        let forced = res.state.inner.flush_upload_detailed().unwrap();
        assert_eq!(
            forced,
            UploadFlushOutcome {
                buffers: 1,
                shadow_bytes: 0,
                guest_va_sync_bytes: size as u64,
                skipped_clean: 0,
            }
        );
        assert_eq!(
            state.lock().unwrap().map_calls,
            vec![(buf_id, 0, size as u64)]
        );
    }

    #[test]
    fn guest_va_sync_unmapped_range_skips_without_corrupting_snapshot() {
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        let size = 16 * 1024usize;
        let guest_mem = vec![0x55u8; size];
        let readable = Arc::new(AtomicBool::new(true));
        let query =
            make_guest_va_sync_query(guest_mem.as_ptr() as usize, size, Arc::clone(&readable));
        let sync =
            GuestVaSync::with_initial(guest_mem.as_ptr() as usize, size, query, guest_mem.clone());
        let (res, _buf_id) = make_guest_va_sync_buffer(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            &tracker,
            guest_mem.as_ptr() as u64,
            size,
            sync,
        );

        // Mark guest range unmapped / unreadable.
        readable.store(false, Ordering::Release);
        let unmapped = res.state.inner.flush_upload_detailed().unwrap();
        assert_eq!(unmapped, UploadFlushOutcome::default());
        assert!(state.lock().unwrap().map_calls.is_empty());

        // Restore readability with unchanged contents: snapshot must still be intact -> clean skip.
        readable.store(true, Ordering::Release);
        let restored = res.state.inner.flush_upload_detailed().unwrap();
        assert_eq!(restored, UploadFlushOutcome::skipped_clean());
        assert!(state.lock().unwrap().map_calls.is_empty());
    }

    #[test]
    fn guest_va_sync_clean_fast_path_detects_single_byte_mutations_at_bounds() {
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        // Include a non-4K tail so start, middle, and final-byte mutations cover full and partial
        // chunks.
        let size = 16 * 1024 + 137usize;
        let mut guest_mem = vec![0x6Au8; size];
        let readable = Arc::new(AtomicBool::new(true));
        let query = make_guest_va_sync_query(guest_mem.as_ptr() as usize, size, readable);
        let sync =
            GuestVaSync::with_initial(guest_mem.as_ptr() as usize, size, query, guest_mem.clone());
        let (res, buf_id) = make_guest_va_sync_buffer(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            &tracker,
            guest_mem.as_ptr() as u64,
            size,
            sync,
        );

        assert_eq!(
            res.state.inner.flush_upload_detailed().unwrap(),
            UploadFlushOutcome::skipped_clean()
        );
        assert!(state.lock().unwrap().map_calls.is_empty());

        let cases = [
            (0usize, 0x11u8, 0u64, 4096u64),
            (8 * 1024 + 73, 0x22u8, 8192u64, 4096u64),
            (size - 1, 0x33u8, 16 * 1024u64, 137u64),
        ];
        for (idx, value, expected_off, expected_len) in cases {
            state.lock().unwrap().map_calls.clear();
            guest_mem[idx] = value;

            let dirty = res.state.inner.flush_upload_detailed().unwrap();
            assert_eq!(
                dirty,
                UploadFlushOutcome {
                    buffers: 1,
                    shadow_bytes: 0,
                    guest_va_sync_bytes: expected_len,
                    skipped_clean: 0,
                }
            );
            assert_eq!(
                state.lock().unwrap().map_calls,
                vec![(buf_id, expected_off, expected_len)]
            );
            assert_eq!(read_host_bytes(&host, buf_id, idx as u64, 1), vec![value]);

            // Immediately clean again with zero host mappings.
            state.lock().unwrap().map_calls.clear();
            assert_eq!(
                res.state.inner.flush_upload_detailed().unwrap(),
                UploadFlushOutcome::skipped_clean()
            );
            assert!(state.lock().unwrap().map_calls.is_empty());
        }
    }

    #[test]
    fn write_to_subresource_b4g4r4a4_unpacks_to_b8g8r8a8() {
        use crate::types::{
            D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_SAMPLE_DESC,
        };

        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host = RecordingHost::with_shared_state(Arc::clone(&state));
        let dyn_host: Arc<dyn HostGpu> = host;
        let tracker = UploadTracker::default();
        let tex_id = dyn_host
            .create_texture(&TextureDesc::texture_2d(
                2,
                2,
                Format::B8G8R8A8Unorm,
                TextureUsage {
                    sampled: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        let rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 2,
            height: 2,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_B4G4R4A4_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: 0,
        };
        let res = new_resource(
            Arc::clone(&dyn_host),
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::B8G8R8A8Unorm,
            },
            rd,
            D3D12_HEAP_PROPERTIES {
                ty: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            0,
            MemoryClass::Device,
            0,
            &tracker,
        );

        // Two rows with non-tight source row pitch = 8 bytes (4 bytes texels + 4 bytes pad).
        let mut src = vec![0u8; 16];
        src[0..2].copy_from_slice(&0x000Fu16.to_le_bytes());
        src[2..4].copy_from_slice(&0x00F0u16.to_le_bytes());
        src[8..10].copy_from_slice(&0x0F00u16.to_le_bytes());
        src[10..12].copy_from_slice(&0xF000u16.to_le_bytes());

        let hr = unsafe {
            resource_write_to_subresource(
                res.as_void_ptr(),
                0,
                std::ptr::null(),
                src.as_ptr() as *const c_void,
                8,
                16,
            )
        };
        assert_eq!(hr, S_OK);
        let st = state.lock().unwrap();
        assert_eq!(st.captured_copies.len(), 1);
        let (copy, data) = &st.captured_copies[0];
        assert_eq!(copy.row_pitch, 256);
        assert_eq!(copy.extent, Extent3::texture_2d(2, 2));
        assert_eq!(&data[0..8], &[255, 0, 0, 0, 0, 255, 0, 0]);
        assert_eq!(&data[256..264], &[0, 0, 255, 0, 0, 0, 0, 255]);
        drop(st);

        // Row pitch smaller than width * 2 is rejected cleanly.
        let bad_hr = unsafe {
            resource_write_to_subresource(
                res.as_void_ptr(),
                0,
                std::ptr::null(),
                src.as_ptr() as *const c_void,
                2,
                16,
            )
        };
        assert_eq!(bad_hr, E_INVALIDARG);
    }

    #[test]
    fn dual_depth_uav_resolve_storage_view_format_d16s8_promotion() {
        use crate::types::{
            DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R8_UINT,
            DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R16_SINT, DXGI_FORMAT_R16_TYPELESS,
            DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_X16_TYPELESS_G8_UINT,
        };

        // Lossless promotion only for D16_UNORM_S8_UINT backed by D32FloatS8Uint.
        assert_eq!(
            DualDepthUavState::resolve_storage_view_format(
                DXGI_FORMAT_D16_UNORM_S8_UINT,
                Format::D32FloatS8Uint,
                DXGI_FORMAT_R16_UNORM,
                Format::R16Unorm,
            ),
            Format::R32Float
        );
        assert_eq!(
            DualDepthUavState::resolve_storage_view_format(
                DXGI_FORMAT_D16_UNORM_S8_UINT,
                Format::D32FloatS8Uint,
                DXGI_FORMAT_R16_UNORM_X8_TYPELESS,
                Format::R16Unorm,
            ),
            Format::R32Float
        );
        assert_eq!(
            DualDepthUavState::resolve_storage_view_format(
                DXGI_FORMAT_D16_UNORM_S8_UINT,
                Format::D32FloatS8Uint,
                DXGI_FORMAT_R16_UNORM_X8_TYPELESS,
                Format::D32FloatS8Uint,
            ),
            Format::R32Float
        );

        // Non-normalized integer/float views and stencil views are untouched.
        for (view_dxgi, view_fmt) in [
            (DXGI_FORMAT_R16_UINT, Format::R16Uint),
            (DXGI_FORMAT_R16_SINT, Format::R16Sint),
            (DXGI_FORMAT_R16_FLOAT, Format::R16Float),
            (DXGI_FORMAT_R8_UINT, Format::R8Uint),
            (DXGI_FORMAT_X16_TYPELESS_G8_UINT, Format::R8Uint),
        ] {
            assert_eq!(
                DualDepthUavState::resolve_storage_view_format(
                    DXGI_FORMAT_D16_UNORM_S8_UINT,
                    Format::D32FloatS8Uint,
                    view_dxgi,
                    view_fmt,
                ),
                view_fmt
            );
        }

        // Other guest resource formats are never promoted.
        for (res_dxgi, depth_fmt) in [
            (DXGI_FORMAT_D32_FLOAT_S8X24_UINT, Format::D32FloatS8Uint),
            (DXGI_FORMAT_R32G8X24_TYPELESS, Format::D32FloatS8Uint),
            (DXGI_FORMAT_D16_UNORM, Format::D16Unorm),
            (DXGI_FORMAT_R16_TYPELESS, Format::D16Unorm),
        ] {
            assert_eq!(
                DualDepthUavState::resolve_storage_view_format(
                    res_dxgi,
                    depth_fmt,
                    DXGI_FORMAT_R16_UNORM,
                    Format::R16Unorm,
                ),
                Format::R16Unorm
            );
        }

        // Raw ensure_storage stays strict: unpromoted R16Unorm on D32FloatS8Uint is rejected.
        let host = MockHost::new();
        let depth_id = host
            .create_texture(&TextureDesc::texture_2d(
                4,
                4,
                Format::D32FloatS8Uint,
                TextureUsage {
                    sampled: true,
                    depth_stencil: true,
                    copy_source: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        let dual = DualDepthUavState::new(
            depth_id,
            DXGI_FORMAT_D16_UNORM_S8_UINT,
            Format::D32FloatS8Uint,
            crate::types::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            4,
            4,
            1,
            1,
            GpuResourceState::Common,
        );
        assert_eq!(
            dual.ensure_storage(&host, Format::R16Unorm),
            Err("incompatible_storage_format")
        );
        let promoted = DualDepthUavState::resolve_storage_view_format(
            dual.guest_dxgi_format,
            dual.depth_format,
            DXGI_FORMAT_R16_UNORM,
            Format::R16Unorm,
        );
        assert_eq!(promoted, Format::R32Float);
        let (sid, sfmt) = dual.ensure_storage(&host, promoted).unwrap();
        assert_eq!(sfmt, Format::R32Float);
        assert_eq!(
            dual.ensure_storage(&host, Format::R32Float),
            Ok((sid, Format::R32Float))
        );
        // Same-plane depth conflict is rejected.
        assert_eq!(
            dual.ensure_storage(&host, Format::R32Uint),
            Err("storage_format_conflict")
        );
        // Different plane (stencil R8Uint) coexists cleanly alongside depth R32Float.
        let (stencil_sid, stencil_fmt) = dual.ensure_storage(&host, Format::R8Uint).unwrap();
        assert_eq!(stencil_fmt, Format::R8Uint);
        assert_ne!(stencil_sid, sid);
        assert_eq!(
            dual.ensure_storage(&host, Format::R8Uint),
            Ok((stencil_sid, Format::R8Uint))
        );
        // Same-plane stencil conflict is rejected.
        assert_eq!(
            dual.ensure_storage(&host, Format::R8Sint),
            Err("storage_format_conflict")
        );
        assert_eq!(
            dual.storage_for_aspect(TextureAspect::Depth),
            Some((sid, Format::R32Float))
        );
        assert_eq!(
            dual.storage_for_aspect(TextureAspect::Stencil),
            Some((stencil_sid, Format::R8Uint))
        );
        host.destroy_texture(stencil_sid);
        host.destroy_texture(sid);
        host.destroy_texture(depth_id);
    }

    fn readable_query_for(base: usize, len: usize) -> VirtualAllocationQueryCallback {
        Arc::new(move |addr| {
            if addr >= base && addr < base + len {
                Some(crate::exports::GuestVirtualAllocation {
                    allocation_base: base,
                    allocation_size: len,
                    region_base: base,
                    region_size: len,
                    committed: true,
                    protection: 0x04, // PAGE_READWRITE
                })
            } else {
                None
            }
        })
    }

    fn make_tex_desc(
        width: u64,
        height: u32,
        depth_or_array: u16,
        mip_levels: u16,
        format: DXGI_FORMAT,
        layout: u32,
    ) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            dimension: crate::types::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width,
            height,
            depth_or_array_size: depth_or_array,
            mip_levels,
            format,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout,
            flags: 0,
        }
    }

    fn make_placed_xbox_tex(
        host: Arc<dyn HostGpu>,
        tracker: &UploadTracker,
        guest: &[u8],
        rd: D3D12_RESOURCE_DESC,
        host_format: Format,
        initial_state: GpuResourceState,
    ) -> (ComPtr<ID3D12Resource>, TextureId) {
        let layout = compute_xbox_texture_layout(&rd).expect("valid layout");
        assert!(guest.len() >= layout.total_size);
        let tex_id = host
            .create_texture(
                &TextureDesc::texture_2d(
                    rd.width as u32,
                    rd.height,
                    host_format,
                    TextureUsage {
                        sampled: true,
                        copy_dest: true,
                        ..TextureUsage::NONE
                    },
                )
                .with_layers(u32::from(rd.depth_or_array_size).max(1))
                .with_mips(layout.mip_levels)
                .starting_in(initial_state),
            )
            .unwrap();
        let query = readable_query_for(guest.as_ptr() as usize, guest.len());
        let backing = Arc::new(XboxTextureGuestBacking::new(
            guest.as_ptr() as usize,
            layout,
            query,
            rd.format,
            host_format,
            tex_id,
            initial_state,
        ));
        let res = new_resource_with_xbox_texture_backing(
            host,
            ResourceHandle::Texture {
                id: tex_id,
                format: host_format,
            },
            rd,
            D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT),
            0,
            MemoryClass::Device,
            0,
            tracker,
            backing,
            Box::new(|| {}),
        );
        (res, tex_id)
    }

    #[test]
    fn xbox_texture_layout_linear_vs_nonlinear_and_rejections() {
        use crate::types::{
            D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_UNKNOWN,
            D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R32_TYPELESS,
        };

        let rd_linear = make_tex_desc(
            4,
            2,
            2,
            2,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
        );
        let l_xbox = compute_xbox_texture_layout(&rd_linear).unwrap();
        let mut rd_rm = rd_linear;
        rd_rm.layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        let l_rm = compute_xbox_texture_layout(&rd_rm).unwrap();
        assert_eq!(l_xbox, l_rm);
        assert_eq!(l_xbox.mip_levels, 2);
        assert_eq!(l_xbox.array_size, 2);
        assert_eq!(l_xbox.subresources.len(), 4);
        // Mip 0: 4x2 RGBA8 -> 16B raw, 256B linear pitch -> 512B.
        assert_eq!(l_xbox.subresources[0].row_bytes, 16);
        assert_eq!(l_xbox.subresources[0].row_pitch, 256);
        assert_eq!(l_xbox.subresources[0].size, 512);
        assert_eq!(l_xbox.subresources[0].offset, 0);
        // Mip 1: 2x1 RGBA8 -> 8B raw, 256B linear pitch -> 256B.
        assert_eq!(l_xbox.subresources[1].row_bytes, 8);
        assert_eq!(l_xbox.subresources[1].row_pitch, 256);
        assert_eq!(l_xbox.subresources[1].size, 256);
        assert_eq!(l_xbox.subresources[1].offset, 512);
        // Slice 1 starts at 768.
        assert_eq!(l_xbox.subresources[2].offset, 768);
        assert_eq!(l_xbox.subresources[3].offset, 768 + 512);
        assert_eq!(l_xbox.total_size, 1536);

        // Non-linear keeps tight pitch.
        let rd_nl = make_tex_desc(
            4,
            2,
            1,
            2,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_TEXTURE_LAYOUT_UNKNOWN,
        );
        let l_nl = compute_xbox_texture_layout(&rd_nl).unwrap();
        assert_eq!(l_nl.subresources[0].row_pitch, 16);
        assert_eq!(l_nl.subresources[0].size, 32);
        assert_eq!(l_nl.subresources[1].offset, 32);
        assert_eq!(l_nl.subresources[1].row_pitch, 8);
        assert_eq!(l_nl.subresources[1].size, 8);
        assert_eq!(l_nl.total_size, 40);

        // mip_levels == 0 expands full mip chain.
        let rd_auto_mip = make_tex_desc(
            4,
            4,
            1,
            0,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_TEXTURE_LAYOUT_UNKNOWN,
        );
        assert_eq!(
            compute_xbox_texture_layout(&rd_auto_mip)
                .unwrap()
                .mip_levels,
            3
        );

        // 3D texture halves depth per mip and has array_size == 1.
        let mut rd_3d = rd_auto_mip;
        rd_3d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        rd_3d.depth_or_array_size = 4;
        let l_3d = compute_xbox_texture_layout(&rd_3d).unwrap();
        assert_eq!(l_3d.array_size, 1);
        assert_eq!(l_3d.subresources[0].depth, 4);
        assert_eq!(l_3d.subresources[1].depth, 2);
        assert_eq!(l_3d.subresources[2].depth, 1);

        // Rejections: MSAA, depth-stencil flag/format, typeless, unknown format, zero width.
        let mut rd_msaa = rd_nl;
        rd_msaa.sample_desc.count = 4;
        assert!(compute_xbox_texture_layout(&rd_msaa).is_none());

        let mut rd_ds_flag = rd_nl;
        rd_ds_flag.flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        assert!(compute_xbox_texture_layout(&rd_ds_flag).is_none());

        let mut rd_ds_fmt = rd_nl;
        rd_ds_fmt.format = DXGI_FORMAT_D32_FLOAT;
        assert!(compute_xbox_texture_layout(&rd_ds_fmt).is_none());

        let mut rd_typeless = rd_nl;
        rd_typeless.format = DXGI_FORMAT_R32_TYPELESS;
        assert!(compute_xbox_texture_layout(&rd_typeless).is_none());

        let mut rd_unknown = rd_nl;
        rd_unknown.format = DXGI_FORMAT_UNKNOWN;
        assert!(compute_xbox_texture_layout(&rd_unknown).is_none());

        let mut rd_zero = rd_nl;
        rd_zero.width = 0;
        assert!(compute_xbox_texture_layout(&rd_zero).is_none());
    }

    #[test]
    fn xbox_texture_map_unmap_subresources_and_state_transitions() {
        use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_R8G8B8A8_UNORM};

        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        let rd = make_tex_desc(
            4,
            2,
            1,
            2,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
        );
        let layout = compute_xbox_texture_layout(&rd).unwrap();
        let mut guest = vec![0u8; layout.total_size];
        let base_ptr = guest.as_ptr() as usize;
        let (res, _) = make_placed_xbox_tex(
            Arc::clone(&host),
            &tracker,
            &guest,
            rd,
            Format::R8G8B8A8Unorm,
            GpuResourceState::Undefined,
        );
        let backing = res.state.inner.xbox_texture_backing.as_ref().unwrap();
        let res_ptr = res.as_void_ptr();

        // Map(0) returns base_addr; Map(1) returns base_addr + sub1.offset.
        let mut p0: *mut c_void = std::ptr::null_mut();
        let mut p1: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { ((*res.vtbl).map)(res_ptr, 0, std::ptr::null(), &mut p0) },
            S_OK
        );
        assert_eq!(p0 as usize, base_ptr);
        assert_eq!(
            unsafe { ((*res.vtbl).map)(res_ptr, 1, std::ptr::null(), &mut p1) },
            S_OK
        );
        assert_eq!(p1 as usize, base_ptr + layout.subresources[1].offset);
        assert_eq!(backing.map_count.load(Ordering::Acquire), 2);

        // Empty written range skips upload and decrements map_count.
        let empty = D3D12_RANGE { begin: 0, end: 0 };
        unsafe { ((*res.vtbl).unmap)(res_ptr, 0, &empty) };
        assert_eq!(backing.map_count.load(Ordering::Acquire), 1);
        assert!(state.lock().unwrap().captured_copies.is_empty());

        // Write sentinel bytes to mip 0 and mip 1; Unmap(0, NULL) uploads both with
        // Undefined -> CopyDest -> Common.
        guest[0..4].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
        let m1_off = layout.subresources[1].offset;
        guest[m1_off..m1_off + 4].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
        unsafe { ((*res.vtbl).unmap)(res_ptr, 0, std::ptr::null()) };
        assert_eq!(backing.map_count.load(Ordering::Acquire), 0);
        {
            let st = state.lock().unwrap();
            assert_eq!(st.captured_copies.len(), 2);
            assert_eq!(st.captured_copies[0].0.buffer_offset, 0);
            assert_eq!(&st.captured_copies[0].1[0..4], &[0x11, 0x22, 0x33, 0x44]);
            assert_eq!(st.captured_copies[1].0.buffer_offset, 512);
            assert_eq!(
                &st.captured_copies[1].1[512..516],
                &[0xAA, 0xBB, 0xCC, 0xDD]
            );
            assert_eq!(st.barriers[0].before, GpuResourceState::Undefined);
            assert_eq!(st.barriers[0].after, GpuResourceState::CopyDest);
            assert_eq!(st.barriers[2].before, GpuResourceState::CopyDest);
            assert_eq!(st.barriers[2].after, GpuResourceState::Common);
            assert_eq!(st.wait_idle_calls, 0);
        }

        // Update tracked state of subresource 1 to UnorderedAccess; Map(0) + Unmap(1, NULL)
        // must transition subresource 1 from UnorderedAccess -> CopyDest -> UnorderedAccess
        // and saturate map_count to 0.
        state.lock().unwrap().captured_copies.clear();
        state.lock().unwrap().barriers.clear();
        backing.update_tracked_state_range(Some(1), GpuResourceState::UnorderedAccess);
        assert_eq!(
            unsafe { ((*res.vtbl).map)(res_ptr, 0, std::ptr::null(), &mut p0) },
            S_OK
        );
        guest[m1_off..m1_off + 4].copy_from_slice(&[0x55, 0x66, 0x77, 0x88]);
        unsafe { ((*res.vtbl).unmap)(res_ptr, 1, std::ptr::null()) };
        assert_eq!(backing.map_count.load(Ordering::Acquire), 0);
        {
            let st = state.lock().unwrap();
            assert_eq!(st.captured_copies.len(), 1);
            assert_eq!(st.captured_copies[0].0.texture.subresource.base_mip, 1);
            assert_eq!(&st.captured_copies[0].1[0..4], &[0x55, 0x66, 0x77, 0x88]);
            assert_eq!(st.barriers[0].before, GpuResourceState::UnorderedAccess);
            assert_eq!(st.barriers[0].after, GpuResourceState::CopyDest);
            assert_eq!(st.barriers[1].before, GpuResourceState::CopyDest);
            assert_eq!(st.barriers[1].after, GpuResourceState::UnorderedAccess);
            assert_eq!(st.wait_idle_calls, 0);
        }

        // Map(0) + Unmap(0, Some(sub1_range)) selects only subresource 1.
        state.lock().unwrap().captured_copies.clear();
        state.lock().unwrap().barriers.clear();
        assert_eq!(
            unsafe { ((*res.vtbl).map)(res_ptr, 0, std::ptr::null(), &mut p0) },
            S_OK
        );
        let mip1_range = D3D12_RANGE {
            begin: m1_off,
            end: m1_off + 4,
        };
        unsafe { ((*res.vtbl).unmap)(res_ptr, 0, &mip1_range) };
        {
            let st = state.lock().unwrap();
            assert_eq!(st.captured_copies.len(), 1);
            assert_eq!(st.captured_copies[0].0.texture.subresource.base_mip, 1);
        }

        // Map(0) + Unmap(0, Some(past-end range)) falls back to subresource 0.
        state.lock().unwrap().captured_copies.clear();
        state.lock().unwrap().barriers.clear();
        assert_eq!(
            unsafe { ((*res.vtbl).map)(res_ptr, 0, std::ptr::null(), &mut p0) },
            S_OK
        );
        let local_range = D3D12_RANGE {
            begin: layout.total_size + 16,
            end: layout.total_size + 32,
        };
        unsafe { ((*res.vtbl).unmap)(res_ptr, 0, &local_range) };
        {
            let st = state.lock().unwrap();
            assert_eq!(st.captured_copies.len(), 1);
            assert_eq!(st.captured_copies[0].0.texture.subresource.base_mip, 0);
            assert_eq!(st.barriers[0].before, GpuResourceState::Common);
            assert_eq!(st.wait_idle_calls, 0);
        }
    }

    #[test]
    fn xbox_texture_map_rejects_default_out_of_range_and_uncommitted() {
        use crate::types::{D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT_R8G8B8A8_UNORM};

        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let tracker = UploadTracker::default();
        let rd = make_tex_desc(
            2,
            2,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_TEXTURE_LAYOUT_UNKNOWN,
        );
        let tex_id = host
            .create_texture(&TextureDesc::texture_2d(
                2,
                2,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    sampled: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        let default_res = new_resource(
            Arc::clone(&host),
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::R8G8B8A8Unorm,
            },
            rd,
            D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT),
            0,
            MemoryClass::Device,
            0,
            &tracker,
        );
        let mut p: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*default_res.vtbl).map)(default_res.as_void_ptr(), 0, std::ptr::null(), &mut p)
            },
            E_INVALIDARG
        );

        let guest = vec![0u8; 16];
        let (placed_res, _) = make_placed_xbox_tex(
            Arc::clone(&host),
            &tracker,
            &guest,
            rd,
            Format::R8G8B8A8Unorm,
            GpuResourceState::Common,
        );
        assert_eq!(
            unsafe {
                ((*placed_res.vtbl).map)(placed_res.as_void_ptr(), 5, std::ptr::null(), &mut p)
            },
            E_INVALIDARG
        );

        // Uncommitted query returns E_FAIL.
        let bad_tex_id = host
            .create_texture(&TextureDesc::texture_2d(
                2,
                2,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    sampled: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        let bad_backing = Arc::new(XboxTextureGuestBacking::new(
            guest.as_ptr() as usize,
            compute_xbox_texture_layout(&rd).unwrap(),
            Arc::new(|_| None),
            rd.format,
            Format::R8G8B8A8Unorm,
            bad_tex_id,
            GpuResourceState::Common,
        ));
        let bad_res = new_resource_with_xbox_texture_backing(
            Arc::clone(&host),
            ResourceHandle::Texture {
                id: bad_tex_id,
                format: Format::R8G8B8A8Unorm,
            },
            rd,
            D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT),
            0,
            MemoryClass::Device,
            0,
            &tracker,
            bad_backing,
            Box::new(|| {}),
        );
        assert_eq!(
            unsafe { ((*bad_res.vtbl).map)(bad_res.as_void_ptr(), 0, std::ptr::null(), &mut p) },
            E_FAIL
        );
    }

    #[test]
    fn xbox_texture_b4g4r4a4_map_unmap_unpacks_to_b8g8r8a8() {
        use crate::types::D3D12_TEXTURE_LAYOUT_XBOX_LINEAR;

        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        let rd = make_tex_desc(
            2,
            2,
            1,
            1,
            DXGI_FORMAT_B4G4R4A4_UNORM,
            D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
        );
        let layout = compute_xbox_texture_layout(&rd).unwrap();
        let mut guest = vec![0u8; layout.total_size];
        // Row 0: (B=0x1, G=0x2, R=0x3, A=0xF) and (B=0xA, G=0xB, R=0xC, A=0xD)
        guest[0..2].copy_from_slice(&0xF321u16.to_le_bytes());
        guest[2..4].copy_from_slice(&0xDCBAu16.to_le_bytes());
        // Row 1 at 256-byte linear pitch.
        guest[256..258].copy_from_slice(&0x8420u16.to_le_bytes());
        guest[258..260].copy_from_slice(&0xFFFFu16.to_le_bytes());

        let (res, _) = make_placed_xbox_tex(
            Arc::clone(&host),
            &tracker,
            &guest,
            rd,
            Format::B8G8R8A8Unorm,
            GpuResourceState::ShaderResource,
        );
        let mut p: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut p) },
            S_OK
        );
        unsafe { ((*res.vtbl).unmap)(res.as_void_ptr(), 0, std::ptr::null()) };

        let st = state.lock().unwrap();
        assert_eq!(st.captured_copies.len(), 1);
        let (copy, staging) = &st.captured_copies[0];
        assert_eq!(copy.row_pitch, 256);
        assert_eq!(
            &staging[0..8],
            &[0x11, 0x22, 0x33, 0xFF, 0xAA, 0xBB, 0xCC, 0xDD]
        );
        assert_eq!(
            &staging[256..264],
            &[0x00, 0x22, 0x44, 0x88, 0xFF, 0xFF, 0xFF, 0xFF]
        );
        assert_eq!(st.wait_idle_calls, 0);
    }

    #[test]
    fn xbox_texture_persistent_map_upload_tracker_flush_async() {
        use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_R8G8B8A8_UNORM};

        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        let rd = make_tex_desc(
            4,
            2,
            1,
            2,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
        );
        let layout = compute_xbox_texture_layout(&rd).unwrap();
        let mut guest = vec![0u8; layout.total_size];
        let (res, _) = make_placed_xbox_tex(
            Arc::clone(&host),
            &tracker,
            &guest,
            rd,
            Format::R8G8B8A8Unorm,
            GpuResourceState::ShaderResource,
        );

        let mut p: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut p) },
            S_OK
        );

        // Clean persistent map skips upload.
        tracker.flush_all_mapped().unwrap();
        assert!(state.lock().unwrap().captured_copies.is_empty());

        // Dirty only subresource 1; flush uploads only subresource 1 with no wait_idle.
        let m1_off = layout.subresources[1].offset;
        guest[m1_off..m1_off + 4].copy_from_slice(&[1, 2, 3, 4]);
        tracker.flush_all_mapped().unwrap();
        {
            let st = state.lock().unwrap();
            assert_eq!(st.captured_copies.len(), 1);
            assert_eq!(st.captured_copies[0].0.texture.subresource.base_mip, 1);
            assert_eq!(st.wait_idle_calls, 0);
        }

        // Subsequent flush without edits skips upload.
        tracker.flush_all_mapped().unwrap();
        assert_eq!(state.lock().unwrap().captured_copies.len(), 1);
        assert_eq!(state.lock().unwrap().wait_idle_calls, 0);
    }

    #[test]
    fn xbox_texture_staging_reap_and_drop_waits_fence_not_idle() {
        use crate::types::{D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT_R8G8B8A8_UNORM};

        let state = Arc::new(Mutex::new(RecordingState {
            override_fence_value: Some(0),
            ..Default::default()
        }));
        let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        let rd = make_tex_desc(
            2,
            2,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_TEXTURE_LAYOUT_UNKNOWN,
        );
        let guest = vec![7u8; 16];
        let (res, _) = make_placed_xbox_tex(
            Arc::clone(&host),
            &tracker,
            &guest,
            rd,
            Format::R8G8B8A8Unorm,
            GpuResourceState::Common,
        );
        let backing = Arc::clone(res.state.inner.xbox_texture_backing.as_ref().unwrap());

        backing.upload_subresources(&host, &[0]).unwrap();
        backing.upload_subresources(&host, &[0]).unwrap();
        assert!(state.lock().unwrap().destroyed_buffers.is_empty());

        // Advance completed fence value to 1: only staging buffer #1 should be reaped on upload #3.
        state.lock().unwrap().override_fence_value = Some(1);
        backing.upload_subresources(&host, &[0]).unwrap();
        let (buf0, buf1, buf2) = {
            let st = state.lock().unwrap();
            assert_eq!(st.created_buffers.len(), 3);
            assert_eq!(st.destroyed_buffers, vec![st.created_buffers[0]]);
            (
                st.created_buffers[0],
                st.created_buffers[1],
                st.created_buffers[2],
            )
        };
        let _ = buf0;
        drop(backing);
        drop(res);

        {
            let st = state.lock().unwrap();
            assert_eq!(st.wait_idle_calls, 0);
            assert_eq!(st.wait_fence_calls.len(), 1);
            assert_eq!(st.wait_fence_calls[0].1, 3);
            assert!(st.destroyed_buffers.contains(&buf1));
            assert!(st.destroyed_buffers.contains(&buf2));
            assert_eq!(st.destroyed_fences.len(), 1);
        }

        // If wait_fence fails on drop, pending staging buffers and fence stay alive.
        let fail_state = Arc::new(Mutex::new(RecordingState {
            override_fence_value: Some(0),
            fail_wait_fence: true,
            ..Default::default()
        }));
        let fail_host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&fail_state));
        let (fail_res, _) = make_placed_xbox_tex(
            Arc::clone(&fail_host),
            &tracker,
            &guest,
            rd,
            Format::R8G8B8A8Unorm,
            GpuResourceState::Common,
        );
        let fail_backing = Arc::clone(fail_res.state.inner.xbox_texture_backing.as_ref().unwrap());
        fail_backing.upload_subresources(&fail_host, &[0]).unwrap();
        drop(fail_backing);
        drop(fail_res);

        let fst = fail_state.lock().unwrap();
        assert_eq!(fst.wait_idle_calls, 0);
        assert_eq!(fst.wait_fence_calls.len(), 1);
        assert!(fst.destroyed_buffers.is_empty());
        assert!(fst.destroyed_textures.is_empty());
        assert!(fst.destroyed_fences.is_empty());
    }

    #[test]
    fn xbox_texture_r32g32b32_float_staging_uses_lcm_pitch_and_offset() {
        use crate::types::D3D12_TEXTURE_LAYOUT_XBOX_LINEAR;

        const DXGI_FORMAT_R32G32B32_FLOAT: DXGI_FORMAT = 6;
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        let rd = make_tex_desc(
            4,
            2,
            1,
            2,
            DXGI_FORMAT_R32G32B32_FLOAT,
            D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
        );
        let layout = compute_xbox_texture_layout(&rd).unwrap();
        // Guest linear layout stays 256-byte row-pitch aligned.
        assert_eq!(layout.subresources[0].row_bytes, 48);
        assert_eq!(layout.subresources[0].row_pitch, 256);
        assert_eq!(layout.subresources[1].row_bytes, 24);
        assert_eq!(layout.subresources[1].row_pitch, 256);

        let mut guest = vec![0u8; layout.total_size];
        guest[0..4].copy_from_slice(&1.0f32.to_le_bytes());
        let m1_off = layout.subresources[1].offset;
        guest[m1_off..m1_off + 4].copy_from_slice(&2.0f32.to_le_bytes());

        let (res, _) = make_placed_xbox_tex(
            Arc::clone(&host),
            &tracker,
            &guest,
            rd,
            Format::R32G32B32Float,
            GpuResourceState::Common,
        );
        let backing = Arc::clone(res.state.inner.xbox_texture_backing.as_ref().unwrap());
        backing.upload_subresources(&host, &[0, 1]).unwrap();

        let st = state.lock().unwrap();
        assert_eq!(st.captured_copies.len(), 2);
        // lcm(256, 12) = 768 for staging row_pitch; lcm(512, 12) = 1536 for staging buffer_offset.
        assert_eq!(st.captured_copies[0].0.buffer_offset, 0);
        assert_eq!(st.captured_copies[0].0.row_pitch, 768);
        assert_eq!(st.captured_copies[1].0.buffer_offset, 1536);
        assert_eq!(st.captured_copies[1].0.row_pitch, 768);
        assert_eq!(&st.captured_copies[0].1[0..4], &1.0f32.to_le_bytes());
        assert_eq!(&st.captured_copies[1].1[1536..1540], &2.0f32.to_le_bytes());
    }

    #[test]
    fn active_host_import_try_reserve_clamped_semantics() {
        const ALIGN: usize = 4096;
        let reg = ActiveHostImportRegistry::default();

        // Invalid arguments rejected.
        assert!(reg.try_reserve_clamped(0, 64, 0, ALIGN, ALIGN).is_none());
        assert!(
            reg.try_reserve_clamped(0x10_000, 0, 0x10_000, 0x11_000, ALIGN)
                .is_none()
        );
        assert!(
            reg.try_reserve_clamped(0x10_000, 64, 0x10_000, 0x12_000, 3000)
                .is_none()
        );
        assert!(
            reg.try_reserve_clamped(0x10_000, 64, 0x10_001, 0x12_000, ALIGN)
                .is_none()
        );
        assert!(
            reg.try_reserve_clamped(0x10_000, 64, 0x10_000, 0x12_001, ALIGN)
                .is_none()
        );

        // Hold lower [0x10_000, 0x11_000) and upper [0x14_000, 0x15_000) reservations.
        let lower = reg.try_reserve(0x10_000, ALIGN).expect("lower");
        let upper = reg.try_reserve(0x14_000, ALIGN).expect("upper");

        // True overlaps rejected.
        assert!(
            reg.try_reserve_clamped(0x10_F00, 0x200, 0x10_000, 0x18_000, ALIGN)
                .is_none()
        );
        assert!(
            reg.try_reserve_clamped(0x13_F00, 0x200, 0x10_000, 0x18_000, ALIGN)
                .is_none()
        );
        assert!(
            reg.try_reserve_clamped(0x10_000, 64, 0x10_000, 0x18_000, ALIGN)
                .is_none()
        );

        // Clamps strictly to [0x11_000, 0x14_000).
        let (start, end, mid) = reg
            .try_reserve_clamped(0x12_100, 256, 0x10_000, 0x18_000, ALIGN)
            .expect("clamped middle gap");
        assert_eq!((start, end), (0x11_000, 0x14_000));
        assert!(
            reg.try_reserve_clamped(0x11_000, 64, 0x11_000, 0x14_000, ALIGN)
                .is_none()
        );

        // Releasing guards restores the full range.
        drop(mid);
        drop(lower);
        drop(upper);
        let (full_s, full_e, _full) = reg
            .try_reserve_clamped(0x12_100, 256, 0x10_000, 0x18_000, ALIGN)
            .expect("full range after drop");
        assert_eq!((full_s, full_e), (0x10_000, 0x18_000));
    }

    #[test]
    fn aliased_host_import_resource_is_zero_copy_and_does_not_destroy_shared_buffer() {
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
        let slab_id = host
            .create_buffer(
                &BufferDesc::new(
                    4096,
                    BufferUsage {
                        copy_source: true,
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .expect("slab");
        let tracker = UploadTracker::default();
        let owner_token = Arc::new(0x1234_u32);
        let owner_any: Arc<dyn std::any::Any + Send + Sync> = owner_token.clone();
        let mut backing = vec![0u8; 4096];
        let guest_va = backing.as_mut_ptr() as usize + 0x980;
        let desc = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: 208,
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
        let res = new_resource_with_aliased_host_import(
            Arc::clone(&host),
            ResourceHandle::Buffer(slab_id),
            0x980,
            desc,
            D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT),
            0,
            MemoryClass::Upload,
            guest_va as u64,
            &tracker,
            guest_va,
            owner_any,
        );
        assert_eq!(Arc::strong_count(&owner_token), 2);
        assert_eq!(res.state.inner.host_buffer_offset(), 0x980);
        assert_eq!(res.state.inner.desc.width, 208);
        assert_eq!(res.state.inner.gpu_address, guest_va as u64);
        assert_eq!(
            res.state.inner.flush_upload_detailed().unwrap(),
            UploadFlushOutcome::default()
        );
        assert!(tracker.flush_all_mapped().is_ok());

        let mut mapped: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut mapped) },
            S_OK
        );
        assert_eq!(mapped as usize, guest_va);
        unsafe { ((*res.vtbl).unmap)(res.as_void_ptr(), 0, std::ptr::null()) };

        drop(res);
        assert_eq!(Arc::strong_count(&owner_token), 1);
        {
            let st = state.lock().unwrap();
            assert!(st.destroyed_buffers.is_empty());
            assert_eq!(st.wait_idle_calls, 0);
        }
        host.destroy_buffer(slab_id);
        assert_eq!(state.lock().unwrap().destroyed_buffers, vec![slab_id]);
    }

    #[test]
    fn unmapped_linear_placed_xbox_texture_auto_flushes_dirty_subresources() {
        use crate::types::{
            D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        };

        for layout_val in [
            D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
        ] {
            let state = Arc::new(Mutex::new(RecordingState::default()));
            let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
            let tracker = UploadTracker::default();
            let rd = make_tex_desc(4, 2, 1, 2, DXGI_FORMAT_R8G8B8A8_UNORM, layout_val);
            let layout = compute_xbox_texture_layout(&rd).unwrap();
            let mut guest = vec![0u8; layout.total_size];
            let (_res, _) = make_placed_xbox_tex(
                Arc::clone(&host),
                &tracker,
                &guest,
                rd,
                Format::R8G8B8A8Unorm,
                GpuResourceState::ShaderResource,
            );

            // Clean unmapped linear texture skips upload.
            tracker.flush_all_mapped().unwrap();
            assert!(state.lock().unwrap().captured_copies.is_empty());

            // Direct CPU write without Map()/Unmap() flushes only dirty subresource 1.
            let m1_off = layout.subresources[1].offset;
            guest[m1_off..m1_off + 4].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
            tracker.flush_all_mapped().unwrap();
            {
                let st = state.lock().unwrap();
                assert_eq!(st.captured_copies.len(), 1);
                assert_eq!(st.captured_copies[0].0.texture.subresource.base_mip, 1);
                assert_eq!(st.wait_idle_calls, 0);
            }

            // Re-flush with no further writes skips upload.
            tracker.flush_all_mapped().unwrap();
            assert_eq!(state.lock().unwrap().captured_copies.len(), 1);
        }
    }

    #[test]
    fn unmapped_gpu_writable_and_nonlinear_xbox_textures_do_not_auto_flush() {
        use crate::types::{
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_UNKNOWN,
            D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_R8G8B8A8_UNORM,
        };

        for (layout_val, flags) in [
            (
                D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ),
            (
                D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            ),
            (
                D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ),
            (D3D12_TEXTURE_LAYOUT_UNKNOWN, 0),
        ] {
            let state = Arc::new(Mutex::new(RecordingState::default()));
            let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
            let tracker = UploadTracker::default();
            let base_rd = make_tex_desc(4, 2, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, layout_val);
            let layout = compute_xbox_texture_layout(&base_rd).unwrap();
            let mut rd = base_rd;
            rd.flags = flags;
            let guest = vec![0x5Au8; layout.total_size];
            let tex_id = host
                .create_texture(&TextureDesc::texture_2d(
                    rd.width as u32,
                    rd.height,
                    Format::R8G8B8A8Unorm,
                    TextureUsage {
                        sampled: true,
                        copy_dest: true,
                        ..TextureUsage::NONE
                    },
                ))
                .unwrap();
            let query = readable_query_for(guest.as_ptr() as usize, guest.len());
            let backing = Arc::new(XboxTextureGuestBacking::new(
                guest.as_ptr() as usize,
                layout,
                query,
                rd.format,
                Format::R8G8B8A8Unorm,
                tex_id,
                GpuResourceState::Common,
            ));
            let _res = new_resource_with_xbox_texture_backing(
                Arc::clone(&host),
                ResourceHandle::Texture {
                    id: tex_id,
                    format: Format::R8G8B8A8Unorm,
                },
                rd,
                D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT),
                0,
                MemoryClass::Device,
                0,
                &tracker,
                backing,
                Box::new(|| {}),
            );
            tracker.flush_all_mapped().unwrap();
            assert!(
                state.lock().unwrap().captured_copies.is_empty(),
                "layout={layout_val:#x} flags={flags:#x} must NOT auto-flush when unmapped"
            );
        }
    }

    #[test]
    fn inline_xbox_texture_dirty_sync_and_drop_safety() {
        use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_R8G8B8A8_UNORM};

        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        let rd = make_tex_desc(
            4,
            2,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
        );
        let layout = compute_xbox_texture_layout(&rd).unwrap();
        let mut guest = vec![0u8; layout.total_size];
        let tex_id = host
            .create_texture(&TextureDesc::texture_2d(
                4,
                2,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    sampled: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        let query = readable_query_for(guest.as_ptr() as usize, guest.len());
        let backing = Arc::new(XboxTextureGuestBacking::new(
            guest.as_ptr() as usize,
            layout,
            query,
            rd.format,
            Format::R8G8B8A8Unorm,
            tex_id,
            GpuResourceState::ShaderResource,
        ));
        tracker.register_inline_xbox_texture(&host, &backing);

        // Clean inline texture skips upload.
        tracker.flush_all_mapped().unwrap();
        assert!(state.lock().unwrap().captured_copies.is_empty());

        // Post-registration direct CPU write flushes via UploadTracker.
        guest[0..4].copy_from_slice(&[10, 20, 30, 40]);
        tracker.flush_all_mapped().unwrap();
        assert_eq!(state.lock().unwrap().captured_copies.len(), 1);

        // Drop safety (1): destroy_host_resources marks destroyed even while backing Arc is held.
        guest[4..8].copy_from_slice(&[50, 60, 70, 80]);
        assert!(backing.destroy_host_resources(&*host));
        assert!(backing.is_destroyed());
        tracker.flush_all_mapped().unwrap();
        assert_eq!(state.lock().unwrap().captured_copies.len(), 1);

        // Drop safety (2): dropping host and backing before flush_all_mapped is a clean no-op.
        let host2: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
        let layout2 = compute_xbox_texture_layout(&rd).unwrap();
        let guest2 = vec![0x77u8; layout2.total_size];
        let tex_id2 = host2
            .create_texture(&TextureDesc::texture_2d(
                4,
                2,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    sampled: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        let query2 = readable_query_for(guest2.as_ptr() as usize, guest2.len());
        let backing2 = Arc::new(XboxTextureGuestBacking::new(
            guest2.as_ptr() as usize,
            layout2,
            query2,
            rd.format,
            Format::R8G8B8A8Unorm,
            tex_id2,
            GpuResourceState::ShaderResource,
        ));
        tracker.register_inline_xbox_texture(&host2, &backing2);
        drop(backing2);
        drop(host2);
        tracker.flush_all_mapped().unwrap();
        assert_eq!(state.lock().unwrap().captured_copies.len(), 1);
    }
}
