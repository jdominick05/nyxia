//! `ID3D12GraphicsCommandList` / `ID3D12XboxGraphicsCommandList` COM vtables and no-op stubs.

use crate::com::{E_NOTIMPL, GUID, HRESULT, IUnknownVtbl, S_OK, unknown_vtbl};
use crate::types::{
    D3D_PRIMITIVE_TOPOLOGY, D3D12_BOX, D3D12_CLEAR_FLAGS, D3D12_COMMAND_LIST_TYPE,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_GPU_VIRTUAL_ADDRESS,
    D3D12_INDEX_BUFFER_VIEW, D3D12_RECT, D3D12_RESOURCE_BARRIER, D3D12_TEXTURE_COPY_LOCATION,
    D3D12_VERTEX_BUFFER_VIEW, D3D12_VIEWPORT, DXGI_FORMAT,
};
use std::ffi::c_void;
use std::mem::{align_of, size_of};

use super::barriers::cmd_resource_barrier;
use super::copy::{
    cmd_clear_depth_stencil_view, cmd_clear_render_target_view,
    cmd_clear_unordered_access_view_float, cmd_clear_unordered_access_view_uint,
    cmd_copy_buffer_region, cmd_copy_resource, cmd_copy_texture_region, cmd_resolve_subresource,
};
use super::draws::{
    cmd_dispatch, cmd_draw_indexed_instanced, cmd_draw_instanced, cmd_ia_set_index_buffer,
    cmd_ia_set_primitive_topology, cmd_ia_set_vertex_buffers, cmd_om_set_blend_factor,
    cmd_om_set_render_targets, cmd_om_set_stencil_ref, cmd_rs_set_scissor_rects,
    cmd_rs_set_viewports, cmd_set_pipeline_state,
};
use super::indirect::cmd_execute_indirect;
use super::queries::{cmd_begin_query, cmd_end_query, cmd_resolve_query_data};
use super::roots::{
    cmd_set_compute_root_32bit_constant, cmd_set_compute_root_32bit_constants,
    cmd_set_compute_root_constant_buffer_view, cmd_set_compute_root_descriptor_table,
    cmd_set_compute_root_shader_resource_view, cmd_set_compute_root_signature,
    cmd_set_compute_root_unordered_access_view, cmd_set_descriptor_heaps,
    cmd_set_graphics_root_32bit_constant, cmd_set_graphics_root_32bit_constants,
    cmd_set_graphics_root_constant_buffer_view, cmd_set_graphics_root_descriptor_table,
    cmd_set_graphics_root_shader_resource_view, cmd_set_graphics_root_signature,
    cmd_set_graphics_root_unordered_access_view,
};
use super::xbox_slots::{
    xbox_cmdlist_tail_slots, xbox_discovery_slots, xbox_ext_slot_00, xbox_pre_heaps_slot_27,
    xbox_pre_heaps_slot_28, xbox_pre_heaps_slot_29, xbox_pre_heaps_slot_30, xbox_pre_heaps_slot_31,
};
use super::{
    CommandListState, ID3D12GraphicsCommandList, cmd_clear_state, cmd_close, cmd_get_type,
    cmd_reset,
};

/// First vtable slot index of the nyxia-owned Xbox graphics-command-list discovery region.
///
/// Immediately follows the 60-slot (slots `0..=59`) canonical public
/// `ID3D12GraphicsCommandList` prefix from public Windows SDK 10.0.26100.0 `um/d3d12.h`.
pub const XBOX_CMDLIST_EXT_BASE_SLOT: u32 = 60;

/// Number of distinct traced discovery slots (slots `60..=255`) in the nyxia-owned tail.
pub const XBOX_CMDLIST_EXT_SLOT_COUNT: usize = 196;

/// First vtable slot index of the Xbox graphics-command-list discovery gap before
/// `SetDescriptorHeaps` (slots `27..=31`).
pub const XBOX_CMDLIST_PRE_HEAPS_BASE_SLOT: u32 = 27;

/// Number of distinct traced discovery slots in the pre-`SetDescriptorHeaps` gap (`27..=31`).
pub const XBOX_CMDLIST_PRE_HEAPS_SLOT_COUNT: usize = 5;

/// First vtable slot index of the Xbox graphics-command-list tail after `ExecuteIndirect`
/// (slots `62..=255`).
pub const XBOX_CMDLIST_TAIL_BASE_SLOT: u32 = 62;

/// Number of slots in the Xbox graphics-command-list tail (`62..=255`, preserving handlers
/// at slots `131`, `132`, and `139`).
pub const XBOX_CMDLIST_TAIL_SLOT_COUNT: usize = 194;

/// Win64 ABI signature shared by every Xbox graphics-command-list tail entry.
///
/// Used by the generic discovery stubs and the observed slot 131/132/139 handlers. The array
/// container passes `this` and three register words; the real handlers decode only the consumed
/// register positions proven by live observation and never dereference raw argument words.
pub type XboxGraphicsCommandListExtensionFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32);

/// Win64 ABI signature for observed void-returning Xbox graphics-command-list console state
/// hints (`75`, `101`, `126`, `142`) that never dereference arguments.
pub type XboxGraphicsCommandListVoidHintFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize));

/// Xbox-origin command-list tail covering slots `62..=255` (offset `0x1f0`, 1552 bytes).
///
/// Carves out exact Win64 ABI signatures for implemented Xbox slots whose parameter types or
/// arity differ from [`XboxGraphicsCommandListExtensionFn`]:
/// - slot `62` (`0x1f0`): `CopyMemoryToMemoryX` (5 args, `HRESULT`),
/// - slot `70` (`0x230`): `OMSetDepthBounds` (`(this, f32, f32)` in `xmm1`/`xmm2`),
/// - slots `75`, `101`, `126`, `142`: void console state hints,
/// - slot `80` (`0x280`): `DispatchX` (5 args, void),
/// - slot `85` (`0x2a8`): `CopyTextureRegionX` (8 args, stack args 5–8),
/// - slot `86` (`0x2b0`): `CopyResourceX` (4 args, void),
/// - slot `148` (`0x4a0`): inline command-buffer upload allocation (`(this, u64, u64) -> *mut u8`).
///
/// Preserves slots `71..=74`, `131`, `132`, `139`, `146`, and the remaining generic
/// discovery stubs across `62..=255`.
#[repr(C)]
pub struct XboxCmdlistTailVtbl {
    /// Xbox `ID3D12GraphicsCommandList::CopyMemoryToMemoryX` (slot 62, byte offset `0x1f0`).
    pub copy_memory_to_memory_x:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u64, u64, u64, u32) -> HRESULT),
    /// Tail slots `63..=69`.
    pub slots_63_69: [XboxGraphicsCommandListExtensionFn; 7],
    /// Xbox `ID3D12GraphicsCommandList1::OMSetDepthBounds` (slot 70, byte offset `0x230`).
    pub om_set_depth_bounds: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, f32, f32)),
    /// Tail slots `71..=74` (`Write32BitValueBottomOfPipeX`, `Write64BitValueBottomOfPipeX`,
    /// `Wait32BitValueX`, `Wait64BitValueX`).
    pub slots_71_74: [XboxGraphicsCommandListExtensionFn; 4],
    /// Observed console-origin void state hint (slot 75, byte offset `0x258`).
    pub state_hint_75: XboxGraphicsCommandListVoidHintFn,
    /// Tail slots `76..=79`.
    pub slots_76_79: [XboxGraphicsCommandListExtensionFn; 4],
    /// Xbox `ID3D12GraphicsCommandList::DispatchX` (slot 80, byte offset `0x280`).
    pub dispatch_x: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32, u32)),
    /// Tail slots `81..=84`.
    pub slots_81_84: [XboxGraphicsCommandListExtensionFn; 4],
    /// Xbox `ID3D12GraphicsCommandList::CopyTextureRegionX` (slot 85, byte offset `0x2a8`).
    pub copy_texture_region_x: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_TEXTURE_COPY_LOCATION,
            u32,
            u32,
            u32,
            *const D3D12_TEXTURE_COPY_LOCATION,
            *const D3D12_BOX,
            u32,
        )
    ),
    /// Xbox `ID3D12GraphicsCommandList::CopyResourceX` (slot 86, byte offset `0x2b0`).
    pub copy_resource_x:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void, u32)),
    /// Tail slots `87..=100`.
    pub slots_87_100: [XboxGraphicsCommandListExtensionFn; 14],
    /// Observed console-origin void state hint (slot 101, byte offset `0x328`).
    pub state_hint_101: XboxGraphicsCommandListVoidHintFn,
    /// Tail slots `102..=125`.
    pub slots_102_125: [XboxGraphicsCommandListExtensionFn; 24],
    /// Observed console-origin void state hint (slot 126, byte offset `0x3f0`).
    pub state_hint_126: XboxGraphicsCommandListVoidHintFn,
    /// Tail slots `127..=141` (includes observed handlers at slots `131`, `132`, `139`).
    pub slots_127_141: [XboxGraphicsCommandListExtensionFn; 15],
    /// Observed console-origin void state hint (slot 142, byte offset `0x470`).
    pub state_hint_142: XboxGraphicsCommandListVoidHintFn,
    /// Tail slots `143..=147` (includes Enhanced Barriers `Barrier` at slot `146`).
    pub slots_143_147: [XboxGraphicsCommandListExtensionFn; 5],
    /// Xbox inline command-buffer upload allocation (slot 148, byte offset `0x4a0`).
    pub inline_upload_alloc:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u64, u64) -> *mut u8),
    /// Tail slots `149..=255`.
    pub slots_149_255: [XboxGraphicsCommandListExtensionFn; 107],
}

/// `ID3D12GraphicsCommandList` Win64 COM vtable.
///
/// Slots `0..=59` are the canonical public `ID3D12GraphicsCommandList` prefix from public
/// Windows SDK 10.0.26100.0 `um/d3d12.h`: `IUnknown` (`0..=2`), `ID3D12Object` (`3..=6`),
/// `ID3D12DeviceChild` (`7`), `ID3D12CommandList` (`8`), and
/// `ID3D12GraphicsCommandList` (`9..=59`, `Close` through `ExecuteIndirect`). Slots `60..=255`
/// are a nyxia-owned tail (not a Microsoft/Xbox ABI claim): 193 distinct non-dereferencing
/// `E_NOTIMPL` discovery stubs traced once per slot under `NYXIA_TRACE_D3D12`, plus three observed
/// console-origin handlers for slots `131`, `132`, and `139` (`ResetX`) that validate live `this`
/// and bounded scalar/pointer-presence arguments without dereferencing raw argument words.
#[repr(C)]
pub struct ID3D12GraphicsCommandListVtbl {
    /// `IUnknown` base (slots `0..=2`).
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData` (public slot 3).
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateData` (public slot 4).
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateDataInterface` (public slot 5).
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetName` (public slot 6).
    pub set_name: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT),
    /// `ID3D12DeviceChild::GetDevice` (public slot 7).
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `ID3D12CommandList::GetType` (public slot 8).
    pub get_type:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> D3D12_COMMAND_LIST_TYPE),
    /// `ID3D12GraphicsCommandList::Close` (public slot 9).
    pub close: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> HRESULT),
    /// `ID3D12GraphicsCommandList::Reset` (public slot 10).
    pub reset: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void) -> HRESULT
    ),
    /// `ID3D12GraphicsCommandList::ClearState` (public slot 11).
    pub clear_state: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::DrawInstanced` (public slot 12).
    pub draw_instanced:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32, u32)),
    /// `ID3D12GraphicsCommandList::DrawIndexedInstanced` (public slot 13).
    pub draw_indexed_instanced:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32, i32, u32)),
    /// `ID3D12GraphicsCommandList::Dispatch` (public slot 14).
    pub dispatch: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32)),
    /// `ID3D12GraphicsCommandList::CopyBufferRegion` (public slot 15).
    pub copy_buffer_region: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u64, *mut c_void, u64, u64)
    ),
    /// `ID3D12GraphicsCommandList::CopyTextureRegion` (public slot 16).
    pub copy_texture_region: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_TEXTURE_COPY_LOCATION,
            u32,
            u32,
            u32,
            *const D3D12_TEXTURE_COPY_LOCATION,
            *const D3D12_BOX,
        )
    ),
    /// `ID3D12GraphicsCommandList::CopyResource` (public slot 17).
    pub copy_resource:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::CopyTiles` (public slot 18).
    ///
    /// Exact C signature: `void (ID3D12Resource*, const D3D12_TILED_RESOURCE_COORDINATE*,
    /// const D3D12_TILE_REGION_SIZE*, ID3D12Resource*, UINT64, D3D12_TILE_COPY_FLAGS)`.
    pub copy_tiles: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const c_void,
            *const c_void,
            *mut c_void,
            u64,
            u32,
        )
    ),
    /// `ID3D12GraphicsCommandList::ResolveSubresource` (public slot 19).
    ///
    /// Exact C signature: `void (ID3D12Resource*, UINT, ID3D12Resource*, UINT, DXGI_FORMAT)`.
    pub resolve_subresource: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut c_void, u32, DXGI_FORMAT)
    ),
    /// `ID3D12GraphicsCommandList::IASetPrimitiveTopology` (public slot 20).
    pub ia_set_primitive_topology:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, D3D_PRIMITIVE_TOPOLOGY)),
    /// `ID3D12GraphicsCommandList::RSSetViewports` (public slot 21).
    pub rs_set_viewports:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const D3D12_VIEWPORT)),
    /// `ID3D12GraphicsCommandList::RSSetScissorRects` (public slot 22).
    pub rs_set_scissor_rects:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const D3D12_RECT)),
    /// `ID3D12GraphicsCommandList::OMSetBlendFactor` (public slot 23).
    pub om_set_blend_factor:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const [f32; 4])),
    /// `ID3D12GraphicsCommandList::OMSetStencilRef` (public slot 24).
    pub om_set_stencil_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32)),
    /// `ID3D12GraphicsCommandList::SetPipelineState` (public slot 25).
    pub set_pipeline_state: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::ResourceBarrier` (public slot 26).
    pub resource_barrier: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *const D3D12_RESOURCE_BARRIER)
    ),
    /// `ID3D12GraphicsCommandList::ExecuteBundle` (public slot 27).
    ///
    /// Exact C signature: `void (ID3D12GraphicsCommandList*)`.
    pub execute_bundle: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::SetDescriptorHeaps` (public slot 28).
    pub set_descriptor_heaps:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const *mut c_void)),
    /// `ID3D12GraphicsCommandList::SetComputeRootSignature` (public slot 29).
    pub set_compute_root_signature:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootSignature` (public slot 30).
    pub set_graphics_root_signature:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::SetComputeRootDescriptorTable` (public slot 31).
    pub set_compute_root_descriptor_table: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_DESCRIPTOR_HANDLE)
    ),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootDescriptorTable` (public slot 32).
    pub set_graphics_root_descriptor_table: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_DESCRIPTOR_HANDLE)
    ),
    /// `ID3D12GraphicsCommandList::SetComputeRoot32BitConstant` (public slot 33).
    pub set_compute_root_32bit_constant:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRoot32BitConstant` (public slot 34).
    pub set_graphics_root_32bit_constant:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32)),
    /// `ID3D12GraphicsCommandList::SetComputeRoot32BitConstants` (public slot 35).
    pub set_compute_root_32bit_constants:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, *const c_void, u32)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRoot32BitConstants` (public slot 36).
    pub set_graphics_root_32bit_constants:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, *const c_void, u32)),
    /// `ID3D12GraphicsCommandList::SetComputeRootConstantBufferView` (public slot 37).
    pub set_compute_root_constant_buffer_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootConstantBufferView` (public slot 38).
    pub set_graphics_root_constant_buffer_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::SetComputeRootShaderResourceView` (public slot 39).
    pub set_compute_root_shader_resource_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootShaderResourceView` (public slot 40).
    pub set_graphics_root_shader_resource_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::SetComputeRootUnorderedAccessView` (public slot 41).
    pub set_compute_root_unordered_access_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootUnorderedAccessView` (public slot 42).
    pub set_graphics_root_unordered_access_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::IASetIndexBuffer` (public slot 43).
    pub ia_set_index_buffer:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const D3D12_INDEX_BUFFER_VIEW)),
    /// `ID3D12GraphicsCommandList::IASetVertexBuffers` (public slot 44).
    pub ia_set_vertex_buffers: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, u32, *const D3D12_VERTEX_BUFFER_VIEW)
    ),
    /// `ID3D12GraphicsCommandList::SOSetTargets` (public slot 45).
    ///
    /// Exact C signature: `void (UINT, UINT, const D3D12_STREAM_OUTPUT_BUFFER_VIEW*)`.
    pub so_set_targets:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, *const c_void)),
    /// `ID3D12GraphicsCommandList::OMSetRenderTargets` (public slot 46).
    pub om_set_render_targets: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *const D3D12_CPU_DESCRIPTOR_HANDLE,
            i32,
            *const D3D12_CPU_DESCRIPTOR_HANDLE,
        )
    ),
    /// `ID3D12GraphicsCommandList::ClearDepthStencilView` (public slot 47).
    pub clear_depth_stencil_view: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            D3D12_CLEAR_FLAGS,
            f32,
            u8,
            u32,
            *const D3D12_RECT,
        )
    ),
    /// `ID3D12GraphicsCommandList::ClearRenderTargetView` (public slot 48).
    pub clear_render_target_view: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            *const [f32; 4],
            u32,
            *const D3D12_RECT,
        )
    ),
    /// `ID3D12GraphicsCommandList::ClearUnorderedAccessViewUint` (public slot 49).
    ///
    /// Exact C signature: `void (D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE,
    /// ID3D12Resource*, const UINT[4], UINT, const D3D12_RECT*)`.
    pub clear_unordered_access_view_uint: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D12_GPU_DESCRIPTOR_HANDLE,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            *mut c_void,
            *const [u32; 4],
            u32,
            *const D3D12_RECT,
        )
    ),
    /// `ID3D12GraphicsCommandList::ClearUnorderedAccessViewFloat` (public slot 50).
    ///
    /// Exact C signature: `void (D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE,
    /// ID3D12Resource*, const FLOAT[4], UINT, const D3D12_RECT*)`.
    pub clear_unordered_access_view_float: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D12_GPU_DESCRIPTOR_HANDLE,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            *mut c_void,
            *const [f32; 4],
            u32,
            *const D3D12_RECT,
        )
    ),
    /// `ID3D12GraphicsCommandList::DiscardResource` (public slot 51).
    ///
    /// Exact C signature: `void (ID3D12Resource*, const D3D12_DISCARD_REGION*)`.
    pub discard_resource:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, *const c_void)),
    /// `ID3D12GraphicsCommandList::BeginQuery` (public slot 52).
    ///
    /// Exact C signature: `void (ID3D12QueryHeap*, D3D12_QUERY_TYPE, UINT)`.
    pub begin_query:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32)),
    /// `ID3D12GraphicsCommandList::EndQuery` (public slot 53).
    ///
    /// Exact C signature: `void (ID3D12QueryHeap*, D3D12_QUERY_TYPE, UINT)`.
    pub end_query:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32)),
    /// `ID3D12GraphicsCommandList::ResolveQueryData` (public slot 54).
    ///
    /// Exact C signature: `void (ID3D12QueryHeap*, D3D12_QUERY_TYPE, UINT, UINT,
    /// ID3D12Resource*, UINT64)`.
    pub resolve_query_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut c_void, u64)
    ),
    /// `ID3D12GraphicsCommandList::SetPredication` (public slot 55).
    ///
    /// Exact C signature: `void (ID3D12Resource*, UINT64, D3D12_PREDICATION_OP)`.
    pub set_predication:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u64, u32)),
    /// `ID3D12GraphicsCommandList::SetMarker` (public slot 56).
    ///
    /// Exact C signature: `void (UINT, const void*, UINT)`.
    pub set_marker:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const c_void, u32)),
    /// `ID3D12GraphicsCommandList::BeginEvent` (public slot 57).
    ///
    /// Exact C signature: `void (UINT, const void*, UINT)`.
    pub begin_event:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const c_void, u32)),
    /// `ID3D12GraphicsCommandList::EndEvent` (public slot 58).
    pub end_event: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void)),
    /// `ID3D12GraphicsCommandList::ExecuteIndirect` (public slot 59).
    ///
    /// Exact C signature: `void (ID3D12CommandSignature*, UINT, ID3D12Resource*, UINT64,
    /// ID3D12Resource*, UINT64)`.
    pub execute_indirect: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut c_void, u64, *mut c_void, u64)
    ),
    /// Nyxia-owned tail for slots `60..=255` (offset 480, 1568 bytes).
    ///
    /// 193 distinct traced `E_NOTIMPL` discovery stubs plus the observed console-origin handlers
    /// at slots `131` (index 71), `132` (index 72), and `139` (index 79, `ResetX`); slots
    /// `60..=255` outside `131`/`132`/`139` are not attributed to an official Xbox method name or
    /// IID.
    pub xbox_discovery: [XboxGraphicsCommandListExtensionFn; XBOX_CMDLIST_EXT_SLOT_COUNT],
}

/// Xbox-origin `ID3D12GraphicsCommandList` Win64 COM vtable (256 slots, 2048 bytes).
///
/// Retains the standard slots `0..=26` (`IUnknown` through `ResourceBarrier`), inserts 5 distinct
/// traced non-dereferencing discovery stubs at slots `27..=31`, shifts `SetDescriptorHeaps`
/// through `SetPredication` by `+4` slots (`32..=59`), places a distinct traced discovery stub
/// at slot `60`, places `ExecuteIndirect` at slot `61`, and keeps the tail slots `62..=255`
/// (preserving observed console-origin handlers at slots `131`, `132`, and `139` `ResetX`).
#[repr(C)]
pub struct ID3D12XboxGraphicsCommandListVtbl {
    /// `IUnknown` base (slots `0..=2`).
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData` (slot 3).
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateData` (slot 4).
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateDataInterface` (slot 5).
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetName` (slot 6).
    pub set_name: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT),
    /// `ID3D12DeviceChild::GetDevice` (slot 7).
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `ID3D12CommandList::GetType` (slot 8).
    pub get_type:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> D3D12_COMMAND_LIST_TYPE),
    /// `ID3D12GraphicsCommandList::Close` (slot 9).
    pub close: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> HRESULT),
    /// `ID3D12GraphicsCommandList::Reset` (slot 10).
    pub reset: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void) -> HRESULT
    ),
    /// `ID3D12GraphicsCommandList::ClearState` (slot 11).
    pub clear_state: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::DrawInstanced` (slot 12).
    pub draw_instanced:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32, u32)),
    /// `ID3D12GraphicsCommandList::DrawIndexedInstanced` (slot 13).
    pub draw_indexed_instanced:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32, i32, u32)),
    /// `ID3D12GraphicsCommandList::Dispatch` (slot 14).
    pub dispatch: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32)),
    /// `ID3D12GraphicsCommandList::CopyBufferRegion` (slot 15).
    pub copy_buffer_region: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u64, *mut c_void, u64, u64)
    ),
    /// `ID3D12GraphicsCommandList::CopyTextureRegion` (slot 16).
    pub copy_texture_region: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_TEXTURE_COPY_LOCATION,
            u32,
            u32,
            u32,
            *const D3D12_TEXTURE_COPY_LOCATION,
            *const D3D12_BOX,
        )
    ),
    /// `ID3D12GraphicsCommandList::CopyResource` (slot 17).
    pub copy_resource:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::CopyTiles` (slot 18).
    pub copy_tiles: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const c_void,
            *const c_void,
            *mut c_void,
            u64,
            u32,
        )
    ),
    /// `ID3D12GraphicsCommandList::ResolveSubresource` (slot 19).
    pub resolve_subresource: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut c_void, u32, DXGI_FORMAT)
    ),
    /// `ID3D12GraphicsCommandList::IASetPrimitiveTopology` (slot 20).
    pub ia_set_primitive_topology:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, D3D_PRIMITIVE_TOPOLOGY)),
    /// `ID3D12GraphicsCommandList::RSSetViewports` (slot 21).
    pub rs_set_viewports:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const D3D12_VIEWPORT)),
    /// `ID3D12GraphicsCommandList::RSSetScissorRects` (slot 22).
    pub rs_set_scissor_rects:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const D3D12_RECT)),
    /// `ID3D12GraphicsCommandList::OMSetBlendFactor` (slot 23).
    pub om_set_blend_factor:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const [f32; 4])),
    /// `ID3D12GraphicsCommandList::OMSetStencilRef` (slot 24).
    pub om_set_stencil_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32)),
    /// `ID3D12GraphicsCommandList::SetPipelineState` (slot 25).
    pub set_pipeline_state: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::ResourceBarrier` (slot 26).
    pub resource_barrier: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *const D3D12_RESOURCE_BARRIER)
    ),
    /// Traced non-dereferencing Xbox discovery stubs (slots `27..=31`).
    pub xbox_pre_heaps_discovery:
        [XboxGraphicsCommandListExtensionFn; XBOX_CMDLIST_PRE_HEAPS_SLOT_COUNT],
    /// `ID3D12GraphicsCommandList::SetDescriptorHeaps` (Xbox slot 32).
    pub set_descriptor_heaps:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const *mut c_void)),
    /// `ID3D12GraphicsCommandList::SetComputeRootSignature` (Xbox slot 33).
    pub set_compute_root_signature:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootSignature` (Xbox slot 34).
    pub set_graphics_root_signature:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void)),
    /// `ID3D12GraphicsCommandList::SetComputeRootDescriptorTable` (Xbox slot 35).
    pub set_compute_root_descriptor_table: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_DESCRIPTOR_HANDLE)
    ),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootDescriptorTable` (Xbox slot 36).
    pub set_graphics_root_descriptor_table: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_DESCRIPTOR_HANDLE)
    ),
    /// `ID3D12GraphicsCommandList::SetComputeRoot32BitConstant` (Xbox slot 37).
    pub set_compute_root_32bit_constant:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRoot32BitConstant` (Xbox slot 38).
    pub set_graphics_root_32bit_constant:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32)),
    /// `ID3D12GraphicsCommandList::SetComputeRoot32BitConstants` (Xbox slot 39).
    pub set_compute_root_32bit_constants:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, *const c_void, u32)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRoot32BitConstants` (Xbox slot 40).
    pub set_graphics_root_32bit_constants:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, *const c_void, u32)),
    /// `ID3D12GraphicsCommandList::SetComputeRootConstantBufferView` (Xbox slot 41).
    pub set_compute_root_constant_buffer_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootConstantBufferView` (Xbox slot 42).
    pub set_graphics_root_constant_buffer_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::SetComputeRootShaderResourceView` (Xbox slot 43).
    pub set_compute_root_shader_resource_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootShaderResourceView` (Xbox slot 44).
    pub set_graphics_root_shader_resource_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::SetComputeRootUnorderedAccessView` (Xbox slot 45).
    pub set_compute_root_unordered_access_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootUnorderedAccessView` (Xbox slot 46).
    pub set_graphics_root_unordered_access_view:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)),
    /// `ID3D12GraphicsCommandList::IASetIndexBuffer` (Xbox slot 47).
    pub ia_set_index_buffer:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const D3D12_INDEX_BUFFER_VIEW)),
    /// `ID3D12GraphicsCommandList::IASetVertexBuffers` (Xbox slot 48).
    pub ia_set_vertex_buffers: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, u32, *const D3D12_VERTEX_BUFFER_VIEW)
    ),
    /// `ID3D12GraphicsCommandList::SOSetTargets` (Xbox slot 49).
    pub so_set_targets:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, *const c_void)),
    /// `ID3D12GraphicsCommandList::OMSetRenderTargets` (Xbox slot 50).
    pub om_set_render_targets: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *const D3D12_CPU_DESCRIPTOR_HANDLE,
            i32,
            *const D3D12_CPU_DESCRIPTOR_HANDLE,
        )
    ),
    /// `ID3D12GraphicsCommandList::ClearDepthStencilView` (Xbox slot 51).
    pub clear_depth_stencil_view: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            D3D12_CLEAR_FLAGS,
            f32,
            u8,
            u32,
            *const D3D12_RECT,
        )
    ),
    /// `ID3D12GraphicsCommandList::ClearRenderTargetView` (Xbox slot 52).
    pub clear_render_target_view: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            *const [f32; 4],
            u32,
            *const D3D12_RECT,
        )
    ),
    /// `ID3D12GraphicsCommandList::ClearUnorderedAccessViewUint` (Xbox slot 53).
    pub clear_unordered_access_view_uint: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D12_GPU_DESCRIPTOR_HANDLE,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            *mut c_void,
            *const [u32; 4],
            u32,
            *const D3D12_RECT,
        )
    ),
    /// `ID3D12GraphicsCommandList::ClearUnorderedAccessViewFloat` (Xbox slot 54).
    pub clear_unordered_access_view_float: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D12_GPU_DESCRIPTOR_HANDLE,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            *mut c_void,
            *const [f32; 4],
            u32,
            *const D3D12_RECT,
        )
    ),
    /// `ID3D12GraphicsCommandList::DiscardResource` (Xbox slot 55).
    pub discard_resource:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, *const c_void)),
    /// `ID3D12GraphicsCommandList::BeginQuery` (Xbox slot 56).
    pub begin_query:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32)),
    /// `ID3D12GraphicsCommandList::EndQuery` (Xbox slot 57).
    pub end_query:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32)),
    /// `ID3D12GraphicsCommandList::ResolveQueryData` (Xbox slot 58).
    pub resolve_query_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut c_void, u64)
    ),
    /// `ID3D12GraphicsCommandList::SetPredication` (Xbox slot 59).
    pub set_predication:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u64, u32)),
    /// Traced non-dereferencing Xbox discovery stub (slot 60).
    pub xbox_slot_60_discovery: XboxGraphicsCommandListExtensionFn,
    /// `ID3D12GraphicsCommandList::ExecuteIndirect` (Xbox slot 61).
    pub execute_indirect: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut c_void, u64, *mut c_void, u64)
    ),
    /// Nyxia-owned tail for slots `62..=255` (offset 496 / `0x1f0`, 1552 bytes), placing
    /// `CopyMemoryToMemoryX` at slot `62`, `OMSetDepthBounds` at slot `70`, `DispatchX` at
    /// slot `80`, `CopyTextureRegionX` at slot `85`, `CopyResourceX` at slot `86`, inline
    /// command-buffer upload allocation at slot `148`, void state hints at `75`/`101`/`126`/`142`,
    /// and preserving observed console-origin handlers at slots `71`, `72`, `73`, `74`, `131`,
    /// `132`, `139` (`ResetX`), and `146` (`Barrier`).
    pub xbox_discovery: XboxCmdlistTailVtbl,
}
const _: () = {
    assert!(std::mem::offset_of!(ID3D12GraphicsCommandList, vtbl) == 0x00);
    assert!(std::mem::offset_of!(ID3D12GraphicsCommandList, state) == 0x10);
    assert!(std::mem::offset_of!(CommandListState, inline_header_scratch) == 0x00);
    assert!(std::mem::offset_of!(CommandListState, host) >= 0x800);
    assert!(size_of::<XboxCmdlistTailVtbl>() == XBOX_CMDLIST_TAIL_SLOT_COUNT * size_of::<usize>());
    assert!(std::mem::offset_of!(XboxCmdlistTailVtbl, copy_memory_to_memory_x) == 0);
    assert!(
        std::mem::offset_of!(XboxCmdlistTailVtbl, om_set_depth_bounds)
            == (70 - XBOX_CMDLIST_TAIL_BASE_SLOT as usize) * size_of::<usize>()
    );
    assert!(
        std::mem::offset_of!(XboxCmdlistTailVtbl, state_hint_75)
            == (75 - XBOX_CMDLIST_TAIL_BASE_SLOT as usize) * size_of::<usize>()
    );
    assert!(
        std::mem::offset_of!(XboxCmdlistTailVtbl, dispatch_x)
            == (80 - XBOX_CMDLIST_TAIL_BASE_SLOT as usize) * size_of::<usize>()
    );
    assert!(
        std::mem::offset_of!(XboxCmdlistTailVtbl, copy_texture_region_x)
            == (85 - XBOX_CMDLIST_TAIL_BASE_SLOT as usize) * size_of::<usize>()
    );
    assert!(
        std::mem::offset_of!(XboxCmdlistTailVtbl, copy_resource_x)
            == (86 - XBOX_CMDLIST_TAIL_BASE_SLOT as usize) * size_of::<usize>()
    );
    assert!(
        std::mem::offset_of!(XboxCmdlistTailVtbl, state_hint_101)
            == (101 - XBOX_CMDLIST_TAIL_BASE_SLOT as usize) * size_of::<usize>()
    );
    assert!(
        std::mem::offset_of!(XboxCmdlistTailVtbl, state_hint_126)
            == (126 - XBOX_CMDLIST_TAIL_BASE_SLOT as usize) * size_of::<usize>()
    );
    assert!(
        std::mem::offset_of!(XboxCmdlistTailVtbl, state_hint_142)
            == (142 - XBOX_CMDLIST_TAIL_BASE_SLOT as usize) * size_of::<usize>()
    );
    assert!(
        std::mem::offset_of!(XboxCmdlistTailVtbl, inline_upload_alloc)
            == (148 - XBOX_CMDLIST_TAIL_BASE_SLOT as usize) * size_of::<usize>()
    );
    assert!(std::mem::offset_of!(ID3D12XboxGraphicsCommandListVtbl, xbox_discovery) == 0x1f0);
    assert!(
        size_of::<ID3D12XboxGraphicsCommandListVtbl>()
            == size_of::<ID3D12GraphicsCommandListVtbl>()
    );
    assert!(size_of::<ID3D12XboxGraphicsCommandListVtbl>() == 256 * size_of::<usize>());
    assert!(
        align_of::<ID3D12XboxGraphicsCommandListVtbl>()
            == align_of::<ID3D12GraphicsCommandListVtbl>()
    );
    assert!(std::mem::offset_of!(ID3D12XboxGraphicsCommandListVtbl, unknown) == 0);
};

pub(super) static CMDLIST_VTBL: ID3D12GraphicsCommandListVtbl = ID3D12GraphicsCommandListVtbl {
    unknown: unknown_vtbl::<ID3D12GraphicsCommandListVtbl, CommandListState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: stub_get_device,
    get_type: cmd_get_type,
    close: cmd_close,
    reset: cmd_reset,
    clear_state: cmd_clear_state,
    draw_instanced: cmd_draw_instanced,
    draw_indexed_instanced: cmd_draw_indexed_instanced,
    dispatch: cmd_dispatch,
    copy_buffer_region: cmd_copy_buffer_region,
    copy_texture_region: cmd_copy_texture_region,
    copy_resource: cmd_copy_resource,
    copy_tiles: stub_copy_tiles,
    resolve_subresource: cmd_resolve_subresource,
    ia_set_primitive_topology: cmd_ia_set_primitive_topology,
    rs_set_viewports: cmd_rs_set_viewports,
    rs_set_scissor_rects: cmd_rs_set_scissor_rects,
    om_set_blend_factor: cmd_om_set_blend_factor,
    om_set_stencil_ref: cmd_om_set_stencil_ref,
    set_pipeline_state: cmd_set_pipeline_state,
    resource_barrier: cmd_resource_barrier,
    execute_bundle: stub_execute_bundle,
    set_descriptor_heaps: cmd_set_descriptor_heaps,
    set_compute_root_signature: cmd_set_compute_root_signature,
    set_graphics_root_signature: cmd_set_graphics_root_signature,
    set_compute_root_descriptor_table: cmd_set_compute_root_descriptor_table,
    set_graphics_root_descriptor_table: cmd_set_graphics_root_descriptor_table,
    set_compute_root_32bit_constant: cmd_set_compute_root_32bit_constant,
    set_graphics_root_32bit_constant: cmd_set_graphics_root_32bit_constant,
    set_compute_root_32bit_constants: cmd_set_compute_root_32bit_constants,
    set_graphics_root_32bit_constants: cmd_set_graphics_root_32bit_constants,
    set_compute_root_constant_buffer_view: cmd_set_compute_root_constant_buffer_view,
    set_graphics_root_constant_buffer_view: cmd_set_graphics_root_constant_buffer_view,
    set_compute_root_shader_resource_view: cmd_set_compute_root_shader_resource_view,
    set_graphics_root_shader_resource_view: cmd_set_graphics_root_shader_resource_view,
    set_compute_root_unordered_access_view: cmd_set_compute_root_unordered_access_view,
    set_graphics_root_unordered_access_view: cmd_set_graphics_root_unordered_access_view,
    ia_set_index_buffer: cmd_ia_set_index_buffer,
    ia_set_vertex_buffers: cmd_ia_set_vertex_buffers,
    so_set_targets: stub_so_set_targets,
    om_set_render_targets: cmd_om_set_render_targets,
    clear_depth_stencil_view: cmd_clear_depth_stencil_view,
    clear_render_target_view: cmd_clear_render_target_view,
    clear_unordered_access_view_uint: cmd_clear_unordered_access_view_uint,
    clear_unordered_access_view_float: cmd_clear_unordered_access_view_float,
    discard_resource: stub_discard_resource,
    begin_query: cmd_begin_query,
    end_query: cmd_end_query,
    resolve_query_data: cmd_resolve_query_data,
    set_predication: stub_set_predication,
    set_marker: stub_set_marker,
    begin_event: stub_begin_event,
    end_event: stub_end_event,
    execute_indirect: cmd_execute_indirect,
    xbox_discovery: xbox_discovery_slots(),
};

pub(super) static XBOX_CMDLIST_VTBL: ID3D12XboxGraphicsCommandListVtbl =
    ID3D12XboxGraphicsCommandListVtbl {
        unknown: unknown_vtbl::<ID3D12GraphicsCommandListVtbl, CommandListState>(),
        get_private_data: stub_get_private_data,
        set_private_data: stub_set_private_data,
        set_private_data_interface: stub_set_private_data_interface,
        set_name: stub_set_name,
        get_device: stub_get_device,
        get_type: cmd_get_type,
        close: cmd_close,
        reset: cmd_reset,
        clear_state: cmd_clear_state,
        draw_instanced: cmd_draw_instanced,
        draw_indexed_instanced: cmd_draw_indexed_instanced,
        dispatch: cmd_dispatch,
        copy_buffer_region: cmd_copy_buffer_region,
        copy_texture_region: cmd_copy_texture_region,
        copy_resource: cmd_copy_resource,
        copy_tiles: stub_copy_tiles,
        resolve_subresource: cmd_resolve_subresource,
        ia_set_primitive_topology: cmd_ia_set_primitive_topology,
        rs_set_viewports: cmd_rs_set_viewports,
        rs_set_scissor_rects: cmd_rs_set_scissor_rects,
        om_set_blend_factor: cmd_om_set_blend_factor,
        om_set_stencil_ref: cmd_om_set_stencil_ref,
        set_pipeline_state: cmd_set_pipeline_state,
        resource_barrier: cmd_resource_barrier,
        xbox_pre_heaps_discovery: [
            xbox_pre_heaps_slot_27,
            xbox_pre_heaps_slot_28,
            xbox_pre_heaps_slot_29,
            xbox_pre_heaps_slot_30,
            xbox_pre_heaps_slot_31,
        ],
        set_descriptor_heaps: cmd_set_descriptor_heaps,
        set_compute_root_signature: cmd_set_compute_root_signature,
        set_graphics_root_signature: cmd_set_graphics_root_signature,
        set_compute_root_descriptor_table: cmd_set_compute_root_descriptor_table,
        set_graphics_root_descriptor_table: cmd_set_graphics_root_descriptor_table,
        set_compute_root_32bit_constant: cmd_set_compute_root_32bit_constant,
        set_graphics_root_32bit_constant: cmd_set_graphics_root_32bit_constant,
        set_compute_root_32bit_constants: cmd_set_compute_root_32bit_constants,
        set_graphics_root_32bit_constants: cmd_set_graphics_root_32bit_constants,
        set_compute_root_constant_buffer_view: cmd_set_compute_root_constant_buffer_view,
        set_graphics_root_constant_buffer_view: cmd_set_graphics_root_constant_buffer_view,
        set_compute_root_shader_resource_view: cmd_set_compute_root_shader_resource_view,
        set_graphics_root_shader_resource_view: cmd_set_graphics_root_shader_resource_view,
        set_compute_root_unordered_access_view: cmd_set_compute_root_unordered_access_view,
        set_graphics_root_unordered_access_view: cmd_set_graphics_root_unordered_access_view,
        ia_set_index_buffer: cmd_ia_set_index_buffer,
        ia_set_vertex_buffers: cmd_ia_set_vertex_buffers,
        so_set_targets: stub_so_set_targets,
        om_set_render_targets: cmd_om_set_render_targets,
        clear_depth_stencil_view: cmd_clear_depth_stencil_view,
        clear_render_target_view: cmd_clear_render_target_view,
        clear_unordered_access_view_uint: cmd_clear_unordered_access_view_uint,
        clear_unordered_access_view_float: cmd_clear_unordered_access_view_float,
        discard_resource: stub_discard_resource,
        begin_query: cmd_begin_query,
        end_query: cmd_end_query,
        resolve_query_data: cmd_resolve_query_data,
        set_predication: stub_set_predication,
        xbox_slot_60_discovery: xbox_ext_slot_00,
        execute_indirect: cmd_execute_indirect,
        xbox_discovery: xbox_cmdlist_tail_slots(),
    };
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
unsafe extern "win64" fn stub_copy_tiles(
    _this: *mut c_void,
    _tiled_resource: *mut c_void,
    _tile_region_start_coordinate: *const c_void,
    _tile_region_size: *const c_void,
    _buffer: *mut c_void,
    _buffer_start_offset_in_bytes: u64,
    flags: u32,
) {
    crate::trace::record_copy_tiles_unsupported();
    crate::trace::trace_copy_tiles_unsupported(flags);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_execute_bundle(_this: *mut c_void, _command_list: *mut c_void) {
    crate::trace::record_windows_execute_bundle_call();
    crate::trace::trace_cmdlist_stub_execute_bundle();
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_so_set_targets(
    _this: *mut c_void,
    _start_slot: u32,
    _num_views: u32,
    _views: *const c_void,
) {
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_discard_resource(
    _this: *mut c_void,
    _resource: *mut c_void,
    region: *const c_void,
) {
    crate::trace::record_discard_resource_unsupported();
    crate::trace::trace_discard_resource_unsupported(!region.is_null());
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_predication(
    _this: *mut c_void,
    _buffer: *mut c_void,
    _aligned_buffer_offset: u64,
    _operation: u32,
) {
    crate::trace::trace_cmdlist_stub_set_predication();
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_marker(
    _this: *mut c_void,
    _metadata: u32,
    _data: *const c_void,
    _size: u32,
) {
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_begin_event(
    _this: *mut c_void,
    _metadata: u32,
    _data: *const c_void,
    _size: u32,
) {
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_end_event(_this: *mut c_void) {}
}
