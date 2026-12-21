use std::ffi::c_void;

use crate::com::{GUID, HRESULT, IUnknownVtbl};
use crate::types::DXGI_FORMAT;

use super::types::{DXGI_SWAP_CHAIN_DESC, DXGI_SWAP_CHAIN_DESC1};

// ============================================================================
// IDXGISwapChain3
// ============================================================================

/// `IDXGISwapChain3` Win64 COM vtable.
#[repr(C)]
pub struct IDXGISwapChain3Vtbl {
    /// `IUnknown` base.
    pub unknown: IUnknownVtbl,
    /// `IDXGIObject::SetPrivateData`.
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `IDXGIObject::SetPrivateDataInterface`.
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `IDXGIObject::GetPrivateData`.
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `IDXGIObject::GetParent`.
    pub get_parent: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGIDeviceSubObject::GetDevice`.
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGISwapChain::Present`.
    pub present: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32) -> HRESULT),
    /// `IDXGISwapChain::GetBuffer`.
    pub get_buffer: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGISwapChain::SetFullscreenState`.
    pub set_fullscreen_state:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, i32, *mut c_void) -> HRESULT),
    /// `IDXGISwapChain::GetFullscreenState`.
    pub get_fullscreen_state: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut i32, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGISwapChain::GetDesc`.
    pub get_desc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut DXGI_SWAP_CHAIN_DESC) -> HRESULT
    ),
    /// `IDXGISwapChain::ResizeBuffers`.
    pub resize_buffers: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, u32, u32, DXGI_FORMAT, u32) -> HRESULT
    ),
    /// `IDXGISwapChain::ResizeTarget`.
    pub resize_target:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const c_void) -> HRESULT),
    /// `IDXGISwapChain::GetContainingOutput`.
    pub get_containing_output:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> HRESULT),
    /// `IDXGISwapChain::GetFrameStatistics`.
    pub get_frame_statistics:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void) -> HRESULT),
    /// `IDXGISwapChain::GetLastPresentCount`.
    pub get_last_present_count:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> HRESULT),
    /// `IDXGISwapChain1::GetDesc1`.
    pub get_desc1: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut DXGI_SWAP_CHAIN_DESC1) -> HRESULT
    ),
    /// `IDXGISwapChain1::GetFullscreenDesc`.
    pub get_fullscreen_desc:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void) -> HRESULT),
    /// `IDXGISwapChain1::GetHwnd`.
    pub get_hwnd:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> HRESULT),
    /// `IDXGISwapChain1::GetCoreWindow`.
    pub get_core_window: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGISwapChain1::Present1`.
    pub present1: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, u32, *const c_void) -> HRESULT
    ),
    /// `IDXGISwapChain1::IsTemporaryMonoSupported`.
    pub is_temporary_mono_supported:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    /// `IDXGISwapChain1::GetRestrictToOutput`.
    pub get_restrict_to_output:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> HRESULT),
    /// `IDXGISwapChain1::SetBackgroundColor`.
    pub set_background_color:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const f32) -> HRESULT),
    /// `IDXGISwapChain1::GetBackgroundColor`.
    pub get_background_color:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut f32) -> HRESULT),
    /// `IDXGISwapChain1::SetRotation`.
    pub set_rotation: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32) -> HRESULT),
    /// `IDXGISwapChain1::GetRotation`.
    pub get_rotation:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> HRESULT),
    /// `IDXGISwapChain2::SetSourceSize`.
    pub set_source_size:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32) -> HRESULT),
    /// `IDXGISwapChain2::GetSourceSize`.
    pub get_source_size:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> HRESULT),
    /// `IDXGISwapChain2::SetMaximumFrameLatency`.
    pub set_maximum_frame_latency:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32) -> HRESULT),
    /// `IDXGISwapChain2::GetMaximumFrameLatency`.
    pub get_maximum_frame_latency:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> HRESULT),
    /// `IDXGISwapChain2::GetFrameLatencyWaitableObject`.
    pub get_frame_latency_waitable_object:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> *mut c_void),
    /// `IDXGISwapChain2::SetMatrixTransform`.
    pub set_matrix_transform:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const c_void) -> HRESULT),
    /// `IDXGISwapChain2::GetMatrixTransform`.
    pub get_matrix_transform:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void) -> HRESULT),
    /// `IDXGISwapChain3::GetCurrentBackBufferIndex`.
    pub get_current_back_buffer_index:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// `IDXGISwapChain3::CheckColorSpaceSupport`.
    pub check_color_space_support:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut u32) -> HRESULT),
    /// `IDXGISwapChain3::SetColorSpace1`.
    pub set_color_space1:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32) -> HRESULT),
    /// `IDXGISwapChain3::ResizeBuffers1`.
    pub resize_buffers1: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            u32,
            DXGI_FORMAT,
            u32,
            *const u32,
            *const *mut c_void,
        ) -> HRESULT
    ),
}
