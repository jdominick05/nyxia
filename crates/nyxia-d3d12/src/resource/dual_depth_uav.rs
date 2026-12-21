//! Dual depth+UAV texture coherence and per-plane storage companion sync.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use gantry_host_api::command::Extent3;
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState as GpuResourceState, TextureAspect,
    TextureDesc, TextureUsage,
};
use gantry_host_api::{BufferId, GpuError, HostGpu, TextureId, TextureViewId};

use crate::types::{
    D3D12_RESOURCE_DIMENSION_TEXTURE1D, DXGI_FORMAT, DXGI_FORMAT_D16_UNORM_S8_UINT,
    DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R16_UNORM_X8_TYPELESS,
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
