//! Runtime context binding and Win64 ABI export table for `d3d12.dll` and `dxgi.dll`.

use std::cell::RefCell;
use std::ffi::c_void;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex, OnceLock};

use gantry_host_api::HostGpu;

use crate::blob::create_blob;
use crate::com::{
    ComImpl, ComPtr, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_POINTER, GUID, HRESULT, IID_IUNKNOWN,
    S_FALSE, S_OK,
};
use crate::device::{DeviceState, ID3D12Device, create_device_with_event_signaler};
use crate::dxgi::{FrameSink, create_dxgi_factory4};
use crate::fence::FenceEventSignaler;
use crate::root_sig::{
    create_root_signature_deserializer, create_versioned_root_signature_deserializer,
    serialize_root_signature_desc, serialize_versioned_root_signature_desc,
};
use crate::types::{
    D3D_ROOT_SIGNATURE_VERSION_1_0, D3D12_ROOT_SIGNATURE_DESC, D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
};

/// Event signaler callback taking a Win32 `HANDLE` value (`u64`).
pub type EventSignalerCallback = Arc<dyn Fn(u64) + Send + Sync>;

/// Active D3D12/DXGI runtime state bound during guest PE32+ execution.
pub struct D3D12RuntimeContext {
    /// Host GPU backend (`VkHost` or `MockHost`).
    pub host: Arc<dyn HostGpu>,
    /// Shared cross-platform frame sink receiving `IDXGISwapChain3::Present` frames.
    pub frame_sink: Arc<FrameSink>,
    /// Optional Win32 event signaler invoked by `ID3D12Fence::SetEventOnCompletion`.
    pub event_signaler: Option<EventSignalerCallback>,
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
        })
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

fn d3d12_trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("NYXIA_TRACE_D3D12").is_some())
}

fn guid_from_bytes(bytes: [u8; 16]) -> GUID {
    GUID::new(
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u16::from_le_bytes([bytes[4], bytes[5]]),
        u16::from_le_bytes([bytes[6], bytes[7]]),
        [
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ],
    )
}

fn guid_to_bytes(guid: &GUID) -> [u8; 16] {
    let d1 = guid.data1.to_le_bytes();
    let d2 = guid.data2.to_le_bytes();
    let d3 = guid.data3.to_le_bytes();
    [
        d1[0],
        d1[1],
        d1[2],
        d1[3],
        d2[0],
        d2[1],
        d3[0],
        d3[1],
        guid.data4[0],
        guid.data4[1],
        guid.data4[2],
        guid.data4[3],
        guid.data4[4],
        guid.data4[5],
        guid.data4[6],
        guid.data4[7],
    ]
}

fn format_riid_bytes(bytes: Option<[u8; 16]>) -> String {
    let Some(bytes) = bytes else {
        return "null".to_string();
    };
    let mut out = String::with_capacity(32);
    for b in bytes {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn create_runtime_device(ctx: &D3D12RuntimeContext) -> ComPtr<ID3D12Device> {
    let fence_signaler: Option<FenceEventSignaler> =
        ctx.event_signaler.as_ref().map(|cb| -> FenceEventSignaler {
            let cb = Arc::clone(cb);
            Arc::new(move |h_event: *mut c_void| {
                if !h_event.is_null() {
                    cb(h_event as u64);
                }
            })
        });

    create_device_with_event_signaler(Arc::clone(&ctx.host), fence_signaler)
}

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
            format_riid_bytes(riid_bytes)
        );
    }
    if pp_device.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_device = std::ptr::null_mut() };
    let Some(ctx) = D3D12RuntimeContext::current() else {
        return E_FAIL;
    };

    let dev = create_runtime_device(&ctx);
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

/// Win64 ABI thunk for `d3d12_xs!D3D12XboxCreateDevice`.
///
/// # Safety
/// `riid` (when non-null) must point to a readable 16-byte COM `GUID`, and `ppv_device`
/// (when non-null) must point to a writable `*mut c_void`. `params` is not dereferenced.
pub unsafe extern "win64" fn win64_d3d12_xbox_create_device(
    adapter: *mut c_void,
    params: *const c_void,
    riid: *const [u8; 16],
    ppv_device: *mut *mut c_void,
) -> i32 {
    if d3d12_trace_enabled() {
        // SAFETY: `riid` is only dereferenced when non-null, per caller contract.
        let riid_bytes = if riid.is_null() {
            None
        } else {
            Some(unsafe { *riid })
        };
        eprintln!(
            "[nyxia-d3d12] D3D12XboxCreateDevice(adapter={adapter:p}, params={params:p}, riid={}, ppv_device={ppv_device:p})",
            format_riid_bytes(riid_bytes)
        );
    }
    if !ppv_device.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *ppv_device = std::ptr::null_mut() };
    }
    if riid.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Checked non-null.
    let iid = guid_from_bytes(unsafe { *riid });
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

    let dev = create_runtime_device(&ctx);
    // SAFETY: Valid `ID3D12Device` COM pointer, stack `iid`, and non-null `ppv_device`.
    let hr = unsafe { ((*dev.vtbl).unknown.query_interface)(dev.as_void_ptr(), &iid, ppv_device) };
    drop(dev);
    hr
}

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
            format_riid_bytes(riid_bytes)
        );
    }
    unsafe { win64_create_dxgi_factory2(0, riid, pp_factory) }
}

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
            format_riid_bytes(riid_bytes)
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
    if d3d12_trace_enabled() {
        eprintln!(
            "[nyxia-d3d12] D3D12SerializeVersionedRootSignature(p_root_signature={p_root_signature:p}, pp_blob={pp_blob:p})"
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
    if p_root_signature.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Caller guarantees valid `D3D12_VERSIONED_ROOT_SIGNATURE_DESC`.
    let desc = unsafe { &*p_root_signature };
    match unsafe { serialize_versioned_root_signature_desc(desc) } {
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
            format_riid_bytes(riid_bytes)
        );
    }
    if pp_root_signature_deserializer.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_root_signature_deserializer = std::ptr::null_mut() };
    if p_src_data.is_null() || src_data_size_in_bytes == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: Caller guarantees `p_src_data` has `src_data_size_in_bytes` readable bytes.
    let bytes =
        unsafe { std::slice::from_raw_parts(p_src_data.cast::<u8>(), src_data_size_in_bytes) };
    let Some(deser) = create_root_signature_deserializer(bytes) else {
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
            format_riid_bytes(riid_bytes)
        );
    }
    if pp_root_signature_deserializer.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_root_signature_deserializer = std::ptr::null_mut() };
    if p_src_data.is_null() || src_data_size_in_bytes == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: Caller guarantees `p_src_data` has `src_data_size_in_bytes` readable bytes.
    let bytes =
        unsafe { std::slice::from_raw_parts(p_src_data.cast::<u8>(), src_data_size_in_bytes) };
    let Some(deser) = create_versioned_root_signature_deserializer(bytes) else {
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
}
