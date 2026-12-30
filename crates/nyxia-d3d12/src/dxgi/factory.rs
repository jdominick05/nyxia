use std::ffi::c_void;
use std::sync::Arc;

use gantry_host_api::HostGpu;

use crate::com::{
    ComImpl, ComObject, ComPtr, E_FAIL, E_INVALIDARG, E_NOTIMPL, E_POINTER, GUID, HRESULT,
    IID_IDXGI_FACTORY, IID_IDXGI_FACTORY1, IID_IDXGI_FACTORY2, IID_IDXGI_FACTORY3,
    IID_IDXGI_FACTORY4, IID_IDXGI_OBJECT, IUnknownVtbl, S_OK, unknown_vtbl,
};
use crate::types::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN};

use super::adapter::new_adapter;
use super::frame_sink::FrameSink;
use super::stubs::{
    dxgi_stub_get_parent, dxgi_stub_get_private_data, dxgi_stub_set_private_data,
    dxgi_stub_set_private_data_interface,
};
use super::swapchain::new_swap_chain;
use super::types::{
    DXGI_ALPHA_MODE_UNSPECIFIED, DXGI_ERROR_NOT_FOUND, DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC,
    DXGI_SWAP_CHAIN_DESC1, LUID,
};

// ============================================================================
// IDXGIFactory4
// ============================================================================

/// `IDXGIFactory4` Win64 COM vtable.
#[repr(C)]
pub struct IDXGIFactory4Vtbl {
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
    /// `IDXGIFactory::EnumAdapters`.
    pub enum_adapters: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGIFactory::MakeWindowAssociation`.
    pub make_window_association:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u32) -> HRESULT),
    /// `IDXGIFactory::GetWindowAssociation`.
    pub get_window_association:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> HRESULT),
    /// `IDXGIFactory::CreateSwapChain`.
    pub create_swap_chain: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const DXGI_SWAP_CHAIN_DESC,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `IDXGIFactory::CreateSoftwareAdapter`.
    pub create_software_adapter: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGIFactory1::EnumAdapters1`.
    pub enum_adapters1: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGIFactory1::IsCurrent`.
    pub is_current: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    /// `IDXGIFactory2::IsWindowedStereoEnabled`.
    pub is_windowed_stereo_enabled:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    /// `IDXGIFactory2::CreateSwapChainForHwnd`.
    pub create_swap_chain_for_hwnd: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *mut c_void,
            *const DXGI_SWAP_CHAIN_DESC1,
            *const c_void,
            *mut c_void,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `IDXGIFactory2::CreateSwapChainForCoreWindow`.
    pub create_swap_chain_for_core_window: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *mut c_void,
            *const DXGI_SWAP_CHAIN_DESC1,
            *mut c_void,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `IDXGIFactory2::GetSharedResourceAdapterLuid`.
    pub get_shared_resource_adapter_luid: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut LUID) -> HRESULT
    ),
    /// `IDXGIFactory2::RegisterStereoStatusWindow`.
    pub register_stereo_status_window: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut u32) -> HRESULT
    ),
    /// `IDXGIFactory2::RegisterStereoStatusEvent`.
    pub register_stereo_status_event: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut u32) -> HRESULT
    ),
    /// `IDXGIFactory2::UnregisterStereoStatus`.
    pub unregister_stereo_status: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32)),
    /// `IDXGIFactory2::RegisterOcclusionStatusWindow`.
    pub register_occlusion_status_window: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut u32) -> HRESULT
    ),
    /// `IDXGIFactory2::RegisterOcclusionStatusEvent`.
    pub register_occlusion_status_event: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut u32) -> HRESULT
    ),
    /// `IDXGIFactory2::UnregisterOcclusionStatus`.
    pub unregister_occlusion_status:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32)),
    /// `IDXGIFactory2::CreateSwapChainForComposition`.
    pub create_swap_chain_for_composition: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const DXGI_SWAP_CHAIN_DESC1,
            *mut c_void,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `IDXGIFactory3::GetCreationFlags`.
    pub get_creation_flags: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// `IDXGIFactory4::EnumAdapterByLuid`.
    pub enum_adapter_by_luid: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, LUID, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGIFactory4::EnumWarpAdapter`.
    pub enum_warp_adapter: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
}

/// Inner state of `IDXGIFactory4`.
pub struct FactoryState {
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Shared cross-platform frame sink.
    pub frame_sink: Arc<FrameSink>,
    /// Creation flags passed to `CreateDXGIFactory2`.
    pub creation_flags: u32,
}

impl ComImpl for FactoryState {
    const IIDS: &'static [GUID] = &[
        IID_IDXGI_OBJECT,
        IID_IDXGI_FACTORY,
        IID_IDXGI_FACTORY1,
        IID_IDXGI_FACTORY2,
        IID_IDXGI_FACTORY3,
        IID_IDXGI_FACTORY4,
    ];
}

/// `IDXGIFactory4` COM object type.
pub type IDXGIFactory4 = ComObject<IDXGIFactory4Vtbl, FactoryState>;

static FACTORY_VTBL: IDXGIFactory4Vtbl = IDXGIFactory4Vtbl {
    unknown: unknown_vtbl::<IDXGIFactory4Vtbl, FactoryState>(),
    set_private_data: dxgi_stub_set_private_data,
    set_private_data_interface: dxgi_stub_set_private_data_interface,
    get_private_data: dxgi_stub_get_private_data,
    get_parent: dxgi_stub_get_parent,
    enum_adapters: factory_enum_adapters1,
    make_window_association: factory_make_window_association,
    get_window_association: factory_get_window_association,
    create_swap_chain: factory_create_swap_chain,
    create_software_adapter: factory_create_software_adapter,
    enum_adapters1: factory_enum_adapters1,
    is_current: factory_is_current,
    is_windowed_stereo_enabled: factory_is_windowed_stereo_enabled,
    create_swap_chain_for_hwnd: factory_create_swap_chain_for_hwnd,
    create_swap_chain_for_core_window: factory_create_swap_chain_for_core_window,
    get_shared_resource_adapter_luid: factory_get_shared_resource_adapter_luid,
    register_stereo_status_window: factory_register_stub,
    register_stereo_status_event: factory_register_event_stub,
    unregister_stereo_status: factory_unregister_stub,
    register_occlusion_status_window: factory_register_stub,
    register_occlusion_status_event: factory_register_event_stub,
    unregister_occlusion_status: factory_unregister_stub,
    create_swap_chain_for_composition: factory_create_swap_chain_for_composition,
    get_creation_flags: factory_get_creation_flags,
    enum_adapter_by_luid: factory_enum_adapter_by_luid,
    enum_warp_adapter: factory_enum_warp_adapter,
};

/// Create a clean-room `IDXGIFactory4` COM object backed by `host` and `frame_sink`.
#[must_use]
pub fn create_dxgi_factory4(
    host: Arc<dyn HostGpu>,
    frame_sink: Arc<FrameSink>,
    creation_flags: u32,
) -> ComPtr<IDXGIFactory4> {
    ComObject::new(
        &FACTORY_VTBL,
        FactoryState {
            host,
            frame_sink,
            creation_flags,
        },
    )
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_enum_adapters1(
    this: *mut c_void,
    adapter_idx: u32,
    pp_adapter: *mut *mut c_void,
) -> HRESULT {
    if pp_adapter.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_adapter = std::ptr::null_mut() };
    // SAFETY: Valid `IDXGIFactory4`.
    let Some(obj) = (unsafe { IDXGIFactory4::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if adapter_idx != 0 {
        return DXGI_ERROR_NOT_FOUND;
    }
    let adapter = new_adapter(&*obj.state.host);
    // SAFETY: Checked non-null.
    unsafe { *pp_adapter = adapter.into_raw() as *mut c_void };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_make_window_association(
    _this: *mut c_void,
    _hwnd: *mut c_void,
    _flags: u32,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_get_window_association(
    _this: *mut c_void,
    p_hwnd: *mut *mut c_void,
) -> HRESULT {
    if !p_hwnd.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *p_hwnd = std::ptr::null_mut() };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_create_swap_chain(
    this: *mut c_void,
    p_device: *mut c_void,
    p_desc: *const DXGI_SWAP_CHAIN_DESC,
    pp_swap_chain: *mut *mut c_void,
) -> HRESULT {
    if p_desc.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    let d = unsafe { &*p_desc };
    let desc1 = DXGI_SWAP_CHAIN_DESC1 {
        width: d.buffer_desc.width,
        height: d.buffer_desc.height,
        format: d.buffer_desc.format,
        stereo: 0,
        sample_desc: d.sample_desc,
        buffer_usage: d.buffer_usage,
        buffer_count: d.buffer_count,
        scaling: DXGI_SCALING_STRETCH,
        swap_effect: d.swap_effect,
        alpha_mode: DXGI_ALPHA_MODE_UNSPECIFIED,
        flags: d.flags,
    };
    unsafe {
        factory_create_swap_chain_for_hwnd(
            this,
            p_device,
            d.output_window,
            &desc1,
            std::ptr::null(),
            std::ptr::null_mut(),
            pp_swap_chain,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_create_software_adapter(
    _this: *mut c_void,
    _module: *mut c_void,
    pp_adapter: *mut *mut c_void,
) -> HRESULT {
    if !pp_adapter.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pp_adapter = std::ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_is_current(_this: *mut c_void) -> i32 {
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_is_windowed_stereo_enabled(_this: *mut c_void) -> i32 {
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_create_swap_chain_for_hwnd(
    this: *mut c_void,
    p_device: *mut c_void,
    _hwnd: *mut c_void,
    p_desc: *const DXGI_SWAP_CHAIN_DESC1,
    _p_fullscreen_desc: *const c_void,
    _p_restrict_to_output: *mut c_void,
    pp_swap_chain: *mut *mut c_void,
) -> HRESULT {
    if pp_swap_chain.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_swap_chain = std::ptr::null_mut() };
    if p_device.is_null() || p_desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Valid `IDXGIFactory4`.
    let Some(factory) = (unsafe { IDXGIFactory4::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: Checked non-null.
    let mut desc = unsafe { *p_desc };
    if desc.width == 0 {
        desc.width = 256;
    }
    if desc.height == 0 {
        desc.height = 256;
    }
    if desc.format == DXGI_FORMAT_UNKNOWN {
        desc.format = DXGI_FORMAT_R8G8B8A8_UNORM;
    }
    if desc.buffer_count == 0 {
        desc.buffer_count = 2;
    }

    let Ok(sc) = new_swap_chain(
        Arc::clone(&factory.state.host),
        Arc::clone(&factory.state.frame_sink),
        desc,
    ) else {
        return E_FAIL;
    };
    sc.state.note_queue(p_device);
    // SAFETY: Checked non-null.
    unsafe { *pp_swap_chain = sc.into_raw() as *mut c_void };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_create_swap_chain_for_core_window(
    this: *mut c_void,
    p_device: *mut c_void,
    p_window: *mut c_void,
    p_desc: *const DXGI_SWAP_CHAIN_DESC1,
    p_restrict_to_output: *mut c_void,
    pp_swap_chain: *mut *mut c_void,
) -> HRESULT {
    unsafe {
        factory_create_swap_chain_for_hwnd(
            this,
            p_device,
            p_window,
            p_desc,
            std::ptr::null(),
            p_restrict_to_output,
            pp_swap_chain,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_create_swap_chain_for_composition(
    this: *mut c_void,
    p_device: *mut c_void,
    p_desc: *const DXGI_SWAP_CHAIN_DESC1,
    p_restrict_to_output: *mut c_void,
    pp_swap_chain: *mut *mut c_void,
) -> HRESULT {
    unsafe {
        factory_create_swap_chain_for_hwnd(
            this,
            p_device,
            std::ptr::null_mut(),
            p_desc,
            std::ptr::null(),
            p_restrict_to_output,
            pp_swap_chain,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_get_shared_resource_adapter_luid(
    _this: *mut c_void,
    _h_resource: *mut c_void,
    p_luid: *mut LUID,
) -> HRESULT {
    if p_luid.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe {
        *p_luid = LUID {
            low_part: 1,
            high_part: 0,
        };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_register_stub(
    _this: *mut c_void,
    _hwnd: *mut c_void,
    _msg: u32,
    p_cookie: *mut u32,
) -> HRESULT {
    if !p_cookie.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *p_cookie = 1 };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_register_event_stub(
    _this: *mut c_void,
    _event: *mut c_void,
    p_cookie: *mut u32,
) -> HRESULT {
    if !p_cookie.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *p_cookie = 1 };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_unregister_stub(_this: *mut c_void, _cookie: u32) {}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_get_creation_flags(this: *mut c_void) -> u32 {
    // SAFETY: Valid `IDXGIFactory4`.
    unsafe { IDXGIFactory4::from_raw(this) }
        .map(|f| f.state.creation_flags)
        .unwrap_or(0)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_enum_adapter_by_luid(
    this: *mut c_void,
    _luid: LUID,
    riid: *const GUID,
    pp_adapter: *mut *mut c_void,
) -> HRESULT {
    if pp_adapter.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_adapter = std::ptr::null_mut() };
    // SAFETY: Valid `IDXGIFactory4`.
    let Some(obj) = (unsafe { IDXGIFactory4::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let adapter = new_adapter(&*obj.state.host);
    if !riid.is_null() {
        // SAFETY: Valid `IDXGIAdapter1` COM pointer.
        let hr = unsafe {
            ((*adapter.vtbl).unknown.query_interface)(adapter.as_void_ptr(), riid, pp_adapter)
        };
        drop(adapter);
        return hr;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_adapter = adapter.into_raw() as *mut c_void };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_enum_warp_adapter(
    this: *mut c_void,
    riid: *const GUID,
    pp_adapter: *mut *mut c_void,
) -> HRESULT {
    unsafe { factory_enum_adapter_by_luid(this, LUID::default(), riid, pp_adapter) }
}
}
