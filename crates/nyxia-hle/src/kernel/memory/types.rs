use std::fmt;
use std::sync::Arc;

/// Exclusive 40-bit guest virtual address ceiling (`1 TiB`).
///
/// Guest graphics slab allocations backed by [`GuestGpuHeapAllocator`] must fit strictly below
/// this ceiling (`base + size <= GUEST_VA_LIMIT_40BIT`).
pub const GUEST_VA_LIMIT_40BIT: u64 = 1u64 << 40;

/// Eligibility mode controlling which committed `XMemVirtualAlloc` calls may route to
/// [`GuestGpuHeapAllocator`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RebarEligibilityMode {
    /// Default: `MEM_GRAPHICS` only (non-physical, `MEM_COMMIT`, `preferred == 0`).
    #[default]
    Graphics = 0,
    /// `MEM_GRAPHICS` or console page/title hints (`MEM_LARGE_PAGES | MEM_4MB_PAGES | MEM_TITLE`).
    Wide = 1,
    /// All non-physical committed `XMemVirtualAlloc` calls with `preferred == 0`.
    All = 2,
}

impl RebarEligibilityMode {
    /// Stable lowercase token suitable for environment parsing and telemetry.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Graphics => "graphics",
            Self::Wide => "wide",
            Self::All => "all",
        }
    }

    /// Parse a case-insensitive mode name (`graphics`, `wide`, `all`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("graphics") {
            Some(Self::Graphics)
        } else if trimmed.eq_ignore_ascii_case("wide") {
            Some(Self::Wide)
        } else if trimmed.eq_ignore_ascii_case("all") {
            Some(Self::All)
        } else {
            None
        }
    }

    /// Decode a stored `u8` tag (unknown values fail closed to [`Self::Graphics`]).
    #[must_use]
    pub const fn from_u8(tag: u8) -> Self {
        match tag {
            1 => Self::Wide,
            2 => Self::All,
            _ => Self::Graphics,
        }
    }

    /// Evaluate whether an `XMemVirtualAlloc` call is eligible to enter `virtual_alloc_graphics`.
    #[must_use]
    pub const fn is_eligible(
        self,
        is_graphics: bool,
        is_physical: bool,
        alloc_bits: u32,
        has_console_hint: bool,
        preferred: usize,
    ) -> bool {
        if is_physical || (alloc_bits & crate::kernel::MEM_COMMIT) == 0 || preferred != 0 {
            return false;
        }
        match self {
            Self::Graphics => is_graphics,
            Self::Wide => is_graphics || has_console_hint,
            Self::All => true,
        }
    }
}

/// Descriptor for a guest-visible GPU-coherent heap slab returned by [`GuestGpuHeapAllocator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuHeapAllocation {
    /// Host/guest-visible base virtual address (64 KiB-aligned, non-zero, within 40 bits).
    pub base: usize,
    /// Allocation size in bytes (non-zero, multiple of 64 KiB).
    pub size: usize,
    /// Opaque allocator token (e.g. packed host buffer identifier).
    pub token: u64,
    /// GPU buffer device address (BDA) corresponding to `base`.
    pub gpu_bda: u64,
}

/// Allocator interface installed on [`crate::kernel::KernelContext`] to back eligible
/// `MEM_GRAPHICS` virtual allocations with external GPU-coherent memory (such as ReBAR).
///
/// Keeps `nyxia-hle` independent of `gantry-host-api`.
pub trait GuestGpuHeapAllocator: Send + Sync {
    /// Attempt to allocate a slab of at least `size` bytes aligned to `alignment` bytes.
    ///
    /// Returns `None` to fall back cleanly to standard OS virtual memory.
    fn try_alloc(&self, size: usize, alignment: usize) -> Option<GpuHeapAllocation>;

    /// Retire a slab previously returned by [`Self::try_alloc`].
    ///
    /// Called outside the `virtual_memory` lock when the reservation is released via
    /// `MEM_RELEASE`, rejected during validation, or torn down on `KernelContext` drop.
    fn retire(&self, allocation: GpuHeapAllocation);
}

/// Origin category tracked on each guest virtual memory reservation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VirtualAllocationOrigin {
    /// Routed from `XMemVirtualAlloc` with `MEM_GRAPHICS` into an external GPU-coherent heap.
    XMemGraphics,
    /// Allocated via `XMemVirtualAlloc` on standard OS virtual memory.
    XMemVirtualAlloc,
    /// Allocated via Win32 `VirtualAlloc` (default).
    #[default]
    VirtualAlloc,
    /// Allocated via `XMemAllocDefault`.
    XMemAllocDefault,
    /// Reserved via `MEM_PHYSICAL` for Xbox physical-page aliasing.
    MemPhysical,
}

/// RAII wrapper ensuring an external GPU heap slab is retired at most once.
pub(super) struct ExternalGpuHeapBacking {
    allocation: Option<GpuHeapAllocation>,
    allocator: Arc<dyn GuestGpuHeapAllocator>,
}

impl ExternalGpuHeapBacking {
    pub(super) fn new(
        allocation: GpuHeapAllocation,
        allocator: Arc<dyn GuestGpuHeapAllocator>,
    ) -> Self {
        Self {
            allocation: Some(allocation),
            allocator,
        }
    }

    pub(super) fn take(&mut self) -> Option<(GpuHeapAllocation, Arc<dyn GuestGpuHeapAllocator>)> {
        self.allocation
            .take()
            .map(|alloc| (alloc, Arc::clone(&self.allocator)))
    }
}

impl Drop for ExternalGpuHeapBacking {
    fn drop(&mut self) {
        if let Some(alloc) = self.allocation.take() {
            self.allocator.retire(alloc);
        }
    }
}

impl fmt::Debug for ExternalGpuHeapBacking {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalGpuHeapBacking")
            .field("allocation", &self.allocation)
            .finish()
    }
}

/// Underlying backing ownership for a [`super::allocation::GuestAllocation`].
#[derive(Debug)]
pub(in crate::kernel) enum HostBackingKind {
    /// Standard OS reservation managed through `nyxia_os::HostMemory`.
    OsVirtual,
    /// Placeholder / `MEM_PHYSICAL` reservation managed through `nyxia_os::HostMemory`.
    PhysicalPlaceholder,
    /// External GPU-coherent slab owned by a [`GuestGpuHeapAllocator`]; never pass to
    /// `nyxia_os::HostMemory`.
    ExternalGpuHeap(ExternalGpuHeapBacking),
}
