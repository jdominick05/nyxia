/// GPU virtual address (64-bit).
pub type D3D12_GPU_VIRTUAL_ADDRESS = u64;

/// CPU descriptor handle (`#[repr(C)]`).
///
/// For a live descriptor heap, `ptr` is the address of the first 32-byte descriptor slot in
/// either host-owned CPU-addressable storage or a guest-owned placement range registered by
/// value. Nyxia resolves handles by pointer-value range membership only and never dereferences,
/// writes, or reinterprets placed guest descriptor bytes; applications offset and pass handles
/// through D3D12 APIs rather than interpreting descriptor contents directly. Handles are not
/// refcounted or generational and are invalid after their heap is destroyed (public D3D12
/// contract); an address-like handle value must not be used as a post-destruction identity
/// token. If a later live heap reuses a destroyed heap's CPU address (allocator reuse or an
/// explicit placement address reuse), old handle values alias the new heap (documented ABA
/// lifetime limitation).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct D3D12_CPU_DESCRIPTOR_HANDLE {
    /// Address-like opaque CPU descriptor handle value.
    pub ptr: usize,
}

/// GPU descriptor handle (`#[repr(C)]`).
///
/// Returns `0` for non-shader-visible heaps and for RTV/DSV heaps; shader-visible
/// CBV/SRV/UAV and sampler heaps return an opaque non-zero encoded token independent of
/// whether the heap's CPU backing is host-owned or guest-placed. Slot offsets use the same
/// 32-byte increment as CPU handles.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct D3D12_GPU_DESCRIPTOR_HANDLE {
    /// Opaque GPU descriptor handle value (`0` when no shader-visible handle exists).
    pub ptr: u64,
}

/// Byte range for `Map` / `Unmap`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_RANGE {
    /// Inclusive start byte offset.
    pub begin: usize,
    /// Exclusive end byte offset.
    pub end: usize,
}

/// Box region for `CopyTextureRegion`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_BOX {
    /// Left X.
    pub left: u32,
    /// Top Y.
    pub top: u32,
    /// Front Z.
    pub front: u32,
    /// Right X (exclusive).
    pub right: u32,
    /// Bottom Y (exclusive).
    pub bottom: u32,
    /// Back Z (exclusive).
    pub back: u32,
}

/// Viewport (`D3D12_VIEWPORT`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct D3D12_VIEWPORT {
    /// Left X.
    pub top_left_x: f32,
    /// Top Y.
    pub top_left_y: f32,
    /// Width.
    pub width: f32,
    /// Height.
    pub height: f32,
    /// Minimum depth.
    pub min_depth: f32,
    /// Maximum depth.
    pub max_depth: f32,
}

/// Scissor rectangle (`D3D12_RECT` / Win32 `RECT`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_RECT {
    /// Left edge.
    pub left: i32,
    /// Top edge.
    pub top: i32,
    /// Right edge.
    pub right: i32,
    /// Bottom edge.
    pub bottom: i32,
}
