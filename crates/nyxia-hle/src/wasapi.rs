//! Clean-room headless Windows Core Audio (WASAPI) and Spatial Audio COM HLE.
//!
//! Implemented strictly from public Microsoft Win32 SDK interfaces
//! (`mmdeviceapi.h`, `audioclient.h`, `spatialaudioclient.h`, `propsys.h`).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, Weak};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::gdk::{E_INVALIDARG, E_NOINTERFACE, E_POINTER, S_OK};
use crate::heap::HEAP_ZERO_MEMORY;
use crate::kernel::{KernelContext, abi};
use crate::win32_extra::GUID;
use crate::xaudio2::{WAVE_FORMAT_EXTENSIBLE, WAVE_FORMAT_IEEE_FLOAT, WaveFormatEx};

/// `E_OUTOFMEMORY` (`0x8007000E`).
pub const E_OUTOFMEMORY: i32 = 0x8007_000Eu32 as i32;
/// `E_ACCESSDENIED` (`0x80070005`).
pub const E_ACCESSDENIED: i32 = 0x8007_0005u32 as i32;
/// `E_NOTFOUND` (`0x80070490`).
pub const E_NOTFOUND: i32 = 0x8007_0490u32 as i32;
/// `CLASS_E_NOAGGREGATION` (`0x80040110`).
pub const CLASS_E_NOAGGREGATION: i32 = 0x8004_0110u32 as i32;
/// `AUDCLNT_E_UNSUPPORTED_FORMAT` (`0x88890008`).
pub const AUDCLNT_E_UNSUPPORTED_FORMAT: i32 = 0x8889_0008u32 as i32;
/// `SPTLAUDCLNT_E_STREAM_NOT_AVAILABLE` (`0x88890107`).
pub const SPTLAUDCLNT_E_STREAM_NOT_AVAILABLE: i32 = 0x8889_0107u32 as i32;

/// `EDataFlow::eRender`.
pub const E_DATA_FLOW_RENDER: u32 = 0;
/// `EDataFlow::eCapture`.
pub const E_DATA_FLOW_CAPTURE: u32 = 1;
/// `EDataFlow::eAll`.
pub const E_DATA_FLOW_ALL: u32 = 2;

/// `DEVICE_STATE_ACTIVE`.
pub const DEVICE_STATE_ACTIVE: u32 = 0x0000_0001;

/// `VT_BLOB`.
pub const VT_BLOB: u16 = 65;

/// `AudioObjectType_FrontLeft`.
pub const AUDIO_OBJECT_TYPE_FRONT_LEFT: u32 = 0x0000_0002;
/// `AudioObjectType_FrontRight`.
pub const AUDIO_OBJECT_TYPE_FRONT_RIGHT: u32 = 0x0000_0004;
/// `AudioObjectType_FrontCenter`.
pub const AUDIO_OBJECT_TYPE_FRONT_CENTER: u32 = 0x0000_0008;
/// `AudioObjectType_LowFrequency`.
pub const AUDIO_OBJECT_TYPE_LOW_FREQUENCY: u32 = 0x0000_0010;
/// `AudioObjectType_BackLeft`.
pub const AUDIO_OBJECT_TYPE_BACK_LEFT: u32 = 0x0000_0020;
/// `AudioObjectType_BackRight`.
pub const AUDIO_OBJECT_TYPE_BACK_RIGHT: u32 = 0x0000_0040;
/// `AudioObjectType_SideLeft`.
pub const AUDIO_OBJECT_TYPE_SIDE_LEFT: u32 = 0x0000_0080;
/// `AudioObjectType_SideRight`.
pub const AUDIO_OBJECT_TYPE_SIDE_RIGHT: u32 = 0x0000_0100;

/// Synthetic endpoint ID returned by `IMMDevice::GetId`.
pub const SYNTHETIC_RENDER_DEVICE_ID: &str = "{0.0.0.00000000}.{nyxia-headless-render}";

/// Sample rate advertised by headless WASAPI / Spatial Audio endpoints (Hz).
pub const DEFAULT_SAMPLE_RATE: u32 = 48_000;
/// Frames per 10 ms audio quantum at 48 kHz.
pub const DEFAULT_BUFFER_FRAMES: u32 = 480;
/// 10 ms in 100-nanosecond `REFERENCE_TIME` units.
pub const DEFAULT_PERIOD_HNS: i64 = 100_000;
/// Maximum dynamic spatial audio objects supported by the headless render stream.
pub const MAX_DYNAMIC_OBJECT_COUNT: u32 = 128;
/// Byte size of one mono 32-bit float 480-frame spatial object buffer (`480 * 4`).
pub const SPATIAL_OBJECT_BUFFER_BYTES: usize = (DEFAULT_BUFFER_FRAMES as usize) * 4;

const SPATIAL_PUMP_PERIOD: Duration = Duration::from_millis(10);
const MAX_DEVICE_ID_UTF16_LEN: usize = 512;
const CO_CREATE_MISS_TRACE_LIMIT: usize = 16;

static CO_CREATE_MISS_TRACES: AtomicUsize = AtomicUsize::new(0);

const fn guid(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> GUID {
    GUID {
        data1,
        data2,
        data3,
        data4,
    }
}

/// `IID_IUnknown` (`{00000000-0000-0000-C000-000000000046}`).
pub const IID_IUNKNOWN: GUID = guid(
    0x0000_0000,
    0x0000,
    0x0000,
    [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);
/// `CLSID_MMDeviceEnumerator` (`{BCDE0395-E52F-467C-8E3D-C4579291692E}`).
pub const CLSID_MM_DEVICE_ENUMERATOR: GUID = guid(
    0xBCDE_0395,
    0xE52F,
    0x467C,
    [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
);
/// `IID_IMMDeviceEnumerator` (`{A95664D2-9614-4F35-A746-DE8DB63617E6}`).
pub const IID_IMM_DEVICE_ENUMERATOR: GUID = guid(
    0xA956_64D2,
    0x9614,
    0x4F35,
    [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
);
/// `IID_IMMDeviceCollection` (`{0BD7A1BE-7A1A-44DB-8397-CC5392387B5E}`).
pub const IID_IMM_DEVICE_COLLECTION: GUID = guid(
    0x0BD7_A1BE,
    0x7A1A,
    0x44DB,
    [0x83, 0x97, 0xCC, 0x53, 0x92, 0x38, 0x7B, 0x5E],
);
/// `IID_IMMDevice` (`{D666063F-1587-4E43-81F1-B948E807363F}`).
pub const IID_IMM_DEVICE: GUID = guid(
    0xD666_063F,
    0x1587,
    0x4E43,
    [0x81, 0xF1, 0xB9, 0x48, 0xE8, 0x07, 0x36, 0x3F],
);
/// `IID_IPropertyStore` (`{886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99}`).
pub const IID_IPROPERTY_STORE: GUID = guid(
    0x886D_8EEB,
    0x8CF2,
    0x4446,
    [0x8D, 0x02, 0xCD, 0xBA, 0x1D, 0xBD, 0xCF, 0x99],
);
/// `IID_IAudioClient` (`{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}`).
pub const IID_IAUDIO_CLIENT: GUID = guid(
    0x1CB9_AD4C,
    0xDBFA,
    0x4C32,
    [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
);
/// `IID_ISpatialAudioClient` (`{BBF8E066-AAAA-49BE-9A4D-FD2A858EA27F}`).
pub const IID_ISPATIAL_AUDIO_CLIENT: GUID = guid(
    0xBBF8_E066,
    0xAAAA,
    0x49BE,
    [0x9A, 0x4D, 0xFD, 0x2A, 0x85, 0x8E, 0xA2, 0x7F],
);
/// `IID_IAudioFormatEnumerator` (`{DCDAA858-895A-4A22-A5EB-67BDA506096D}`).
pub const IID_IAUDIO_FORMAT_ENUMERATOR: GUID = guid(
    0xDCDA_A858,
    0x895A,
    0x4A22,
    [0xA5, 0xEB, 0x67, 0xBD, 0xA5, 0x06, 0x09, 0x6D],
);
/// `IID_ISpatialAudioObjectRenderStreamBase` (`{FEAAF403-C1D8-450D-AA05-E0CCEE7502A8}`).
pub const IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE: GUID = guid(
    0xFEAA_F403,
    0xC1D8,
    0x450D,
    [0xAA, 0x05, 0xE0, 0xCC, 0xEE, 0x75, 0x02, 0xA8],
);
/// `IID_ISpatialAudioObjectRenderStream` (`{BAB5F473-B423-477B-85F5-B5A332A04153}`).
pub const IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM: GUID = guid(
    0xBAB5_F473,
    0xB423,
    0x477B,
    [0x85, 0xF5, 0xB5, 0xA3, 0x32, 0xA0, 0x41, 0x53],
);
/// `IID_ISpatialAudioObjectBase` (`{CCE0B8F2-8D4D-4EFB-A8CF-3D6ECF1C30E0}`).
pub const IID_ISPATIAL_AUDIO_OBJECT_BASE: GUID = guid(
    0xCCE0_B8F2,
    0x8D4D,
    0x4EFB,
    [0xA8, 0xCF, 0x3D, 0x6E, 0xCF, 0x1C, 0x30, 0xE0],
);
/// `IID_ISpatialAudioObject` (`{DDE28967-521B-46E5-8F00-BD6F2BC8AB1D}`).
pub const IID_ISPATIAL_AUDIO_OBJECT: GUID = guid(
    0xDDE2_8967,
    0x521B,
    0x46E5,
    [0x8F, 0x00, 0xBD, 0x6F, 0x2B, 0xC8, 0xAB, 0x1D],
);
/// `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT` (`{00000003-0000-0010-8000-00AA00389B71}`).
pub const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: GUID = guid(
    0x0000_0003,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
);

/// Win32 `WAVEFORMATEXTENSIBLE` (`#[repr(C, packed(2))]`, 40 bytes).
#[repr(C, packed(2))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WaveFormatExtensible {
    /// Base `WAVEFORMATEX` header (`w_format_tag = 0xFFFE`, `cb_size = 22`).
    pub format: WaveFormatEx,
    /// Number of bits of precision in the signal.
    pub w_valid_bits_per_sample: u16,
    /// Bitmask specifying channel assignment (`0x3` = stereo L/R).
    pub dw_channel_mask: u32,
    /// Subformat GUID (`KSDATAFORMAT_SUBTYPE_IEEE_FLOAT`).
    pub sub_format: GUID,
}

/// Win32 `PROPERTYKEY` (`#[repr(C)]`, 20 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PropertyKey {
    /// Property format identifier.
    pub fmtid: GUID,
    /// Property identifier within `fmtid`.
    pub pid: u32,
}

/// Win32 `PROPVARIANT` view for `VT_BLOB` (`#[repr(C)]`, 24 bytes on Win64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PropVariant {
    /// Variant type tag (e.g. `VT_BLOB = 65`).
    pub vt: u16,
    /// Reserved.
    pub w_reserved1: u16,
    /// Reserved.
    pub w_reserved2: u16,
    /// Reserved.
    pub w_reserved3: u16,
    /// Byte length of the blob when `vt == VT_BLOB`.
    pub cb_size: u32,
    /// Reserved padding before the Win64 pointer field.
    pub _pad: u32,
    /// Pointer to blob payload bytes when `vt == VT_BLOB`.
    pub p_blob_data: *const u8,
}

/// Public `SpatialAudioObjectRenderStreamActivationParams` (`#[repr(C)]`, 40 bytes on Win64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SpatialAudioObjectRenderStreamActivationParams {
    /// Format descriptor for dynamic/static audio objects.
    pub object_format: *const WaveFormatEx,
    /// Bitmask of static speaker channels requested by the caller.
    pub static_object_type_mask: u32,
    /// Minimum number of dynamic objects requested.
    pub min_dynamic_object_count: u32,
    /// Maximum number of dynamic objects requested.
    pub max_dynamic_object_count: u32,
    /// `AUDIO_STREAM_CATEGORY` enum value.
    pub category: u32,
    /// Win32 event handle signaled every audio quantum when non-zero.
    pub event_handle: u64,
    /// Optional `ISpatialAudioObjectRenderStreamNotify*` callback pointer.
    pub notify_object: *mut c_void,
}

const _: () = {
    assert!(std::mem::size_of::<WaveFormatExtensible>() == 40);
    assert!(std::mem::offset_of!(WaveFormatExtensible, w_valid_bits_per_sample) == 0x12);
    assert!(std::mem::offset_of!(WaveFormatExtensible, dw_channel_mask) == 0x14);
    assert!(std::mem::offset_of!(WaveFormatExtensible, sub_format) == 0x18);

    assert!(std::mem::size_of::<PropVariant>() == 24);
    assert!(std::mem::offset_of!(PropVariant, cb_size) == 0x08);
    assert!(std::mem::offset_of!(PropVariant, p_blob_data) == 0x10);

    assert!(std::mem::size_of::<SpatialAudioObjectRenderStreamActivationParams>() == 40);
    assert!(
        std::mem::offset_of!(
            SpatialAudioObjectRenderStreamActivationParams,
            object_format
        ) == 0x00
    );
    assert!(
        std::mem::offset_of!(
            SpatialAudioObjectRenderStreamActivationParams,
            static_object_type_mask
        ) == 0x08
    );
    assert!(
        std::mem::offset_of!(
            SpatialAudioObjectRenderStreamActivationParams,
            min_dynamic_object_count
        ) == 0x0C
    );
    assert!(
        std::mem::offset_of!(
            SpatialAudioObjectRenderStreamActivationParams,
            max_dynamic_object_count
        ) == 0x10
    );
    assert!(std::mem::offset_of!(SpatialAudioObjectRenderStreamActivationParams, category) == 0x14);
    assert!(
        std::mem::offset_of!(SpatialAudioObjectRenderStreamActivationParams, event_handle) == 0x18
    );
    assert!(
        std::mem::offset_of!(
            SpatialAudioObjectRenderStreamActivationParams,
            notify_object
        ) == 0x20
    );
};

// ============================================================================
// Helpers
// ============================================================================

fn format_guid(g: &GUID) -> String {
    format!(
        "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        g.data1,
        g.data2,
        g.data3,
        g.data4[0],
        g.data4[1],
        g.data4[2],
        g.data4[3],
        g.data4[4],
        g.data4[5],
        g.data4[6],
        g.data4[7],
    )
}

unsafe fn read_guid(ptr: *const GUID) -> Option<GUID> {
    if ptr.is_null() {
        None
    } else {
        // SAFETY: caller ensures `ptr` points to a readable 16-byte `GUID`.
        Some(unsafe { std::ptr::read_unaligned(ptr) })
    }
}

unsafe fn write_null_ppv(ppv: *mut *mut c_void) -> bool {
    if ppv.is_null() {
        false
    } else {
        // SAFETY: caller ensures `ppv` is writable when non-null.
        unsafe { *ppv = std::ptr::null_mut() };
        true
    }
}

unsafe fn read_utf16_z(ptr: *const u16) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..MAX_DEVICE_ID_UTF16_LEN {
        // SAFETY: bounded read of a guest NUL-terminated UTF-16 string.
        let ch = unsafe { std::ptr::read_unaligned(ptr.add(i)) };
        if ch == 0 {
            return Some(String::from_utf16_lossy(&units));
        }
        units.push(ch);
    }
    None
}

unsafe fn alloc_guest_utf16_z(s: &str) -> *mut u16 {
    let mut units: Vec<u16> = s.encode_utf16().collect();
    units.push(0);
    let byte_len = units.len() * std::mem::size_of::<u16>();
    let heap = abi::win64_get_process_heap();
    let ptr = abi::win64_heap_alloc(heap, HEAP_ZERO_MEMORY, byte_len);
    if ptr == 0 {
        return std::ptr::null_mut();
    }
    let out = ptr as *mut u16;
    // SAFETY: `win64_heap_alloc` returned a writable buffer of at least `byte_len` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), out, units.len());
    }
    out
}

fn default_mono_float_format() -> WaveFormatEx {
    WaveFormatEx {
        w_format_tag: WAVE_FORMAT_IEEE_FLOAT,
        n_channels: 1,
        n_samples_per_sec: DEFAULT_SAMPLE_RATE,
        n_avg_bytes_per_sec: DEFAULT_SAMPLE_RATE * 4,
        n_block_align: 4,
        w_bits_per_sample: 32,
        cb_size: 0,
    }
}

fn default_stereo_float_extensible() -> WaveFormatExtensible {
    WaveFormatExtensible {
        format: WaveFormatEx {
            w_format_tag: WAVE_FORMAT_EXTENSIBLE,
            n_channels: 2,
            n_samples_per_sec: DEFAULT_SAMPLE_RATE,
            n_avg_bytes_per_sec: DEFAULT_SAMPLE_RATE * 8,
            n_block_align: 8,
            w_bits_per_sample: 32,
            cb_size: 22,
        },
        w_valid_bits_per_sample: 32,
        dw_channel_mask: 0x3,
        sub_format: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
    }
}

unsafe fn is_supported_spatial_format(fmt_ptr: *const WaveFormatEx) -> bool {
    // SAFETY: caller verified `fmt_ptr` is non-null and points to a valid `WAVEFORMATEX`.
    let fmt = unsafe { std::ptr::read_unaligned(fmt_ptr) };
    let tag = fmt.w_format_tag;
    let channels = fmt.n_channels;
    let rate = fmt.n_samples_per_sec;
    let bits = fmt.w_bits_per_sample;
    let cb_size = fmt.cb_size;

    if channels != 1 || rate != DEFAULT_SAMPLE_RATE || bits != 32 {
        return false;
    }
    if tag == WAVE_FORMAT_IEEE_FLOAT {
        return true;
    }
    if tag == WAVE_FORMAT_EXTENSIBLE && cb_size >= 22 {
        // SAFETY: `cb_size >= 22` guarantees a full `WAVEFORMATEXTENSIBLE` follows.
        let ext = unsafe { std::ptr::read_unaligned(fmt_ptr.cast::<WaveFormatExtensible>()) };
        let sub = ext.sub_format;
        return sub == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;
    }
    false
}

unsafe fn query_interface_impl<F>(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
    add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    matches: F,
) -> i32
where
    F: FnOnce(GUID) -> bool,
{
    // SAFETY: writes null on non-null `ppv`.
    if !unsafe { write_null_ppv(ppv) } {
        return E_POINTER;
    }
    // SAFETY: checks null before reading.
    let Some(iid) = (unsafe { read_guid(riid) }) else {
        return E_INVALIDARG;
    };
    if iid == IID_IUNKNOWN || matches(iid) {
        // SAFETY: `this` is a valid COM object for `add_ref`.
        unsafe {
            add_ref(this);
            *ppv = this;
        }
        S_OK
    } else {
        E_NOINTERFACE
    }
}

// ============================================================================
// COM Vtables
// ============================================================================

/// COM vtable for `IMMDeviceEnumerator` (8 slots).
#[repr(C)]
pub struct IMMDeviceEnumeratorVtbl {
    /// Slot 0: `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
    /// Slot 1: `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 2: `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 3: `IMMDeviceEnumerator::EnumAudioEndpoints`.
    pub enum_audio_endpoints: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32
    ),
    /// Slot 4: `IMMDeviceEnumerator::GetDefaultAudioEndpoint`.
    pub get_default_audio_endpoint: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32
    ),
    /// Slot 5: `IMMDeviceEnumerator::GetDevice`.
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const u16, *mut *mut c_void) -> i32
    ),
    /// Slot 6: `IMMDeviceEnumerator::RegisterEndpointNotificationCallback`.
    pub register_endpoint_notification_callback:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32),
    /// Slot 7: `IMMDeviceEnumerator::UnregisterEndpointNotificationCallback`.
    pub unregister_endpoint_notification_callback:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32),
}

/// COM vtable for `IMMDeviceCollection` (5 slots).
#[repr(C)]
pub struct IMMDeviceCollectionVtbl {
    /// Slot 0: `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
    /// Slot 1: `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 2: `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 3: `IMMDeviceCollection::GetCount`.
    pub get_count: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32),
    /// Slot 4: `IMMDeviceCollection::Item`.
    pub item:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32),
}

/// COM vtable for `IMMDevice` (7 slots).
#[repr(C)]
pub struct IMMDeviceVtbl {
    /// Slot 0: `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
    /// Slot 1: `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 2: `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 3: `IMMDevice::Activate`.
    pub activate: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const GUID,
            u32,
            *mut c_void,
            *mut *mut c_void,
        ) -> i32
    ),
    /// Slot 4: `IMMDevice::OpenPropertyStore`.
    pub open_property_store:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32),
    /// Slot 5: `IMMDevice::GetId`.
    pub get_id: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut u16) -> i32),
    /// Slot 6: `IMMDevice::GetState`.
    pub get_state: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32),
}

/// COM vtable for `IPropertyStore` (8 slots).
#[repr(C)]
pub struct IPropertyStoreVtbl {
    /// Slot 0: `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
    /// Slot 1: `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 2: `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 3: `IPropertyStore::GetCount`.
    pub get_count: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32),
    /// Slot 4: `IPropertyStore::GetAt`.
    pub get_at:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut PropertyKey) -> i32),
    /// Slot 5: `IPropertyStore::GetValue`.
    pub get_value: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const PropertyKey, *mut PropVariant) -> i32
    ),
    /// Slot 6: `IPropertyStore::SetValue`.
    pub set_value: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const PropertyKey, *const PropVariant) -> i32
    ),
    /// Slot 7: `IPropertyStore::Commit`.
    pub commit: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
}

/// COM vtable for `IAudioClient` (15 slots).
#[repr(C)]
pub struct IAudioClientVtbl {
    /// Slot 0: `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
    /// Slot 1: `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 2: `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 3: `IAudioClient::Initialize`.
    pub initialize: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            i64,
            i64,
            *const WaveFormatEx,
            *const GUID,
        ) -> i32
    ),
    /// Slot 4: `IAudioClient::GetBufferSize`.
    pub get_buffer_size:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32),
    /// Slot 5: `IAudioClient::GetStreamLatency`.
    pub get_stream_latency:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut i64) -> i32),
    /// Slot 6: `IAudioClient::GetCurrentPadding`.
    pub get_current_padding:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32),
    /// Slot 7: `IAudioClient::IsFormatSupported`.
    pub is_format_supported: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *const WaveFormatEx,
            *mut *mut WaveFormatEx,
        ) -> i32
    ),
    /// Slot 8: `IAudioClient::GetMixFormat`.
    pub get_mix_format:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut WaveFormatEx) -> i32),
    /// Slot 9: `IAudioClient::GetDevicePeriod`.
    pub get_device_period:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut i64, *mut i64) -> i32),
    /// Slot 10: `IAudioClient::Start`.
    pub start: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    /// Slot 11: `IAudioClient::Stop`.
    pub stop: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    /// Slot 12: `IAudioClient::Reset`.
    pub reset: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    /// Slot 13: `IAudioClient::SetEventHandle`.
    pub set_event_handle:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32),
    /// Slot 14: `IAudioClient::GetService`.
    pub get_service: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
}

/// COM vtable for `ISpatialAudioClient` (11 slots).
#[repr(C)]
pub struct ISpatialAudioClientVtbl {
    /// Slot 0: `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
    /// Slot 1: `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 2: `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 3: `ISpatialAudioClient::GetStaticObjectPosition`.
    pub get_static_object_position: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *mut f32, *mut f32, *mut f32) -> i32
    ),
    /// Slot 4: `ISpatialAudioClient::GetNativeStaticObjectTypeMask`.
    pub get_native_static_object_type_mask:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32),
    /// Slot 5: `ISpatialAudioClient::GetMaxDynamicObjectCount`.
    pub get_max_dynamic_object_count:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32),
    /// Slot 6: `ISpatialAudioClient::GetSupportedAudioObjectFormatEnumerator`.
    pub get_supported_audio_object_format_enumerator:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32),
    /// Slot 7: `ISpatialAudioClient::GetMaxFrameCount`.
    pub get_max_frame_count: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const WaveFormatEx, *mut u32) -> i32
    ),
    /// Slot 8: `ISpatialAudioClient::IsAudioObjectFormatSupported`.
    pub is_audio_object_format_supported:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const WaveFormatEx) -> i32),
    /// Slot 9: `ISpatialAudioClient::IsSpatialAudioStreamAvailable`.
    pub is_spatial_audio_stream_available: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> i32
    ),
    /// Slot 10: `ISpatialAudioClient::ActivateSpatialAudioStream`.
    pub activate_spatial_audio_stream: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const PropVariant,
            *const GUID,
            *mut *mut c_void,
        ) -> i32
    ),
}

/// COM vtable for `IAudioFormatEnumerator` (5 slots).
#[repr(C)]
pub struct IAudioFormatEnumeratorVtbl {
    /// Slot 0: `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
    /// Slot 1: `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 2: `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 3: `IAudioFormatEnumerator::GetCount`.
    pub get_count: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32),
    /// Slot 4: `IAudioFormatEnumerator::GetFormat`.
    pub get_format: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *mut *mut WaveFormatEx) -> i32
    ),
}

/// COM vtable for `ISpatialAudioObjectRenderStream` (11 slots).
#[repr(C)]
pub struct ISpatialAudioObjectRenderStreamVtbl {
    /// Slot 0: `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
    /// Slot 1: `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 2: `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 3: `ISpatialAudioObjectRenderStreamBase::GetAvailableDynamicObjectCount`.
    pub get_available_dynamic_object_count:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32),
    /// Slot 4: `ISpatialAudioObjectRenderStreamBase::GetService`.
    pub get_service: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
    /// Slot 5: `ISpatialAudioObjectRenderStreamBase::Start`.
    pub start: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    /// Slot 6: `ISpatialAudioObjectRenderStreamBase::Stop`.
    pub stop: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    /// Slot 7: `ISpatialAudioObjectRenderStreamBase::Reset`.
    pub reset: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    /// Slot 8: `ISpatialAudioObjectRenderStreamBase::BeginUpdatingAudioObjects`.
    pub begin_updating_audio_objects:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> i32),
    /// Slot 9: `ISpatialAudioObjectRenderStreamBase::EndUpdatingAudioObjects`.
    pub end_updating_audio_objects:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    /// Slot 10: `ISpatialAudioObjectRenderStream::ActivateSpatialAudioObject`.
    pub activate_spatial_audio_object:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32),
}

/// COM vtable for `ISpatialAudioObject` (9 slots).
#[repr(C)]
pub struct ISpatialAudioObjectVtbl {
    /// Slot 0: `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
    /// Slot 1: `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 2: `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 3: `ISpatialAudioObjectBase::GetBuffer`.
    pub get_buffer:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut u8, *mut u32) -> i32),
    /// Slot 4: `ISpatialAudioObjectBase::SetEndOfStream`.
    pub set_end_of_stream: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32) -> i32),
    /// Slot 5: `ISpatialAudioObjectBase::IsActive`.
    pub is_active: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut i32) -> i32),
    /// Slot 6: `ISpatialAudioObjectBase::GetAudioObjectType`.
    pub get_audio_object_type:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32),
    /// Slot 7: `ISpatialAudioObject::SetPosition`.
    pub set_position:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, f32, f32, f32) -> i32),
    /// Slot 8: `ISpatialAudioObject::SetVolume`.
    pub set_volume: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, f32) -> i32),
}

// ============================================================================
// COM Objects
// ============================================================================

#[repr(C)]
struct MMDeviceEnumeratorObject {
    vtbl: *const IMMDeviceEnumeratorVtbl,
    ref_count: AtomicU32,
}

#[repr(C)]
struct MMDeviceCollectionObject {
    vtbl: *const IMMDeviceCollectionVtbl,
    ref_count: AtomicU32,
    count: u32,
}

#[repr(C)]
struct MMDeviceObject {
    vtbl: *const IMMDeviceVtbl,
    ref_count: AtomicU32,
}

#[repr(C)]
struct PropertyStoreObject {
    vtbl: *const IPropertyStoreVtbl,
    ref_count: AtomicU32,
}

#[repr(C)]
struct AudioClientObject {
    vtbl: *const IAudioClientVtbl,
    ref_count: AtomicU32,
}

#[repr(C)]
struct SpatialAudioClientObject {
    vtbl: *const ISpatialAudioClientVtbl,
    ref_count: AtomicU32,
}

#[repr(C)]
struct AudioFormatEnumeratorObject {
    vtbl: *const IAudioFormatEnumeratorVtbl,
    ref_count: AtomicU32,
    format: Box<WaveFormatEx>,
}

struct RenderStreamState {
    started: bool,
    updating: bool,
    stop_signal: Option<Arc<(Mutex<bool>, Condvar)>>,
    pump_thread: Option<JoinHandle<()>>,
}

#[repr(C)]
struct SpatialAudioObjectRenderStreamObject {
    vtbl: *const ISpatialAudioObjectRenderStreamVtbl,
    ref_count: AtomicU32,
    max_dynamic_object_count: u32,
    event_handle: u64,
    kernel_ctx: Option<Weak<KernelContext>>,
    state: Mutex<RenderStreamState>,
}

impl SpatialAudioObjectRenderStreamObject {
    fn stop_pump(&self, clear_updating: bool) {
        let (stop_signal, pump_thread) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.started = false;
            if clear_updating {
                st.updating = false;
            }
            (st.stop_signal.take(), st.pump_thread.take())
        };
        if let Some(sig) = stop_signal {
            let (lock, cv) = &*sig;
            let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
            *stopped = true;
            cv.notify_all();
        }
        if let Some(handle) = pump_thread {
            let _ = handle.join();
        }
    }
}

impl Drop for SpatialAudioObjectRenderStreamObject {
    fn drop(&mut self) {
        self.stop_pump(true);
    }
}

#[repr(C)]
struct SpatialAudioObject {
    vtbl: *const ISpatialAudioObjectVtbl,
    ref_count: AtomicU32,
    obj_type: u32,
    active: AtomicBool,
    position: Mutex<[f32; 3]>,
    volume_bits: AtomicU32,
    buffer: Box<[u8; SPATIAL_OBJECT_BUFFER_BYTES]>,
}

// ============================================================================
// Allocation helpers
// ============================================================================

fn new_mm_device_enumerator() -> *mut c_void {
    Box::into_raw(Box::new(MMDeviceEnumeratorObject {
        vtbl: &*MM_DEVICE_ENUMERATOR_VTBL,
        ref_count: AtomicU32::new(1),
    }))
    .cast::<c_void>()
}

fn new_mm_device_collection(count: u32) -> *mut c_void {
    Box::into_raw(Box::new(MMDeviceCollectionObject {
        vtbl: &*MM_DEVICE_COLLECTION_VTBL,
        ref_count: AtomicU32::new(1),
        count,
    }))
    .cast::<c_void>()
}

fn new_mm_device() -> *mut c_void {
    Box::into_raw(Box::new(MMDeviceObject {
        vtbl: &*MM_DEVICE_VTBL,
        ref_count: AtomicU32::new(1),
    }))
    .cast::<c_void>()
}

fn new_property_store() -> *mut c_void {
    Box::into_raw(Box::new(PropertyStoreObject {
        vtbl: &*PROPERTY_STORE_VTBL,
        ref_count: AtomicU32::new(1),
    }))
    .cast::<c_void>()
}

fn new_audio_client() -> *mut c_void {
    Box::into_raw(Box::new(AudioClientObject {
        vtbl: &*AUDIO_CLIENT_VTBL,
        ref_count: AtomicU32::new(1),
    }))
    .cast::<c_void>()
}

fn new_spatial_audio_client() -> *mut c_void {
    Box::into_raw(Box::new(SpatialAudioClientObject {
        vtbl: &*SPATIAL_AUDIO_CLIENT_VTBL,
        ref_count: AtomicU32::new(1),
    }))
    .cast::<c_void>()
}

fn new_audio_format_enumerator() -> *mut c_void {
    Box::into_raw(Box::new(AudioFormatEnumeratorObject {
        vtbl: &*AUDIO_FORMAT_ENUMERATOR_VTBL,
        ref_count: AtomicU32::new(1),
        format: Box::new(default_mono_float_format()),
    }))
    .cast::<c_void>()
}

fn new_spatial_audio_render_stream(
    max_dynamic_object_count: u32,
    event_handle: u64,
    kernel_ctx: Option<Weak<KernelContext>>,
) -> *mut c_void {
    Box::into_raw(Box::new(SpatialAudioObjectRenderStreamObject {
        vtbl: &*SPATIAL_AUDIO_OBJECT_RENDER_STREAM_VTBL,
        ref_count: AtomicU32::new(1),
        max_dynamic_object_count: max_dynamic_object_count.min(MAX_DYNAMIC_OBJECT_COUNT),
        event_handle,
        kernel_ctx,
        state: Mutex::new(RenderStreamState {
            started: false,
            updating: false,
            stop_signal: None,
            pump_thread: None,
        }),
    }))
    .cast::<c_void>()
}

fn new_spatial_audio_object(obj_type: u32) -> *mut c_void {
    Box::into_raw(Box::new(SpatialAudioObject {
        vtbl: &*SPATIAL_AUDIO_OBJECT_VTBL,
        ref_count: AtomicU32::new(1),
        obj_type,
        active: AtomicBool::new(true),
        position: Mutex::new([0.0, 0.0, 0.0]),
        volume_bits: AtomicU32::new(1.0f32.to_bits()),
        buffer: Box::new([0u8; SPATIAL_OBJECT_BUFFER_BYTES]),
    }))
    .cast::<c_void>()
}

// ============================================================================
// IMMDeviceEnumerator implementation
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn enum_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: delegates to shared `IUnknown::QueryInterface` helper.
    unsafe {
        query_interface_impl(this, riid, ppv, enum_add_ref, |iid| {
            iid == IID_IMM_DEVICE_ENUMERATOR
        })
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn enum_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `MMDeviceEnumeratorObject`.
    let obj = unsafe { &*this.cast::<MMDeviceEnumeratorObject>() };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn enum_release(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `MMDeviceEnumeratorObject`.
    let obj = unsafe { &*this.cast::<MMDeviceEnumeratorObject>() };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: last reference dropped.
        drop(unsafe { Box::from_raw(this.cast::<MMDeviceEnumeratorObject>()) });
    }
    prev.saturating_sub(1)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn enum_audio_endpoints(
    _this: *mut c_void,
    data_flow: u32,
    state_mask: u32,
    pp_devices: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(pp_devices) } {
        return E_POINTER;
    }
    if data_flow > E_DATA_FLOW_ALL {
        return E_INVALIDARG;
    }
    let has_render = (data_flow == E_DATA_FLOW_RENDER || data_flow == E_DATA_FLOW_ALL)
        && (state_mask & DEVICE_STATE_ACTIVE) != 0;
    let count = u32::from(has_render);
    // SAFETY: `pp_devices` was verified non-null above.
    unsafe { *pp_devices = new_mm_device_collection(count) };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn enum_get_default_audio_endpoint(
    _this: *mut c_void,
    data_flow: u32,
    role: u32,
    pp_endpoint: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(pp_endpoint) } {
        return E_POINTER;
    }
    if data_flow > E_DATA_FLOW_ALL || role > 2 {
        return E_INVALIDARG;
    }
    if data_flow != E_DATA_FLOW_RENDER {
        return E_NOTFOUND;
    }
    // SAFETY: `pp_endpoint` was verified non-null above.
    unsafe { *pp_endpoint = new_mm_device() };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn enum_get_device(
    _this: *mut c_void,
    pwstr_id: *const u16,
    pp_device: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(pp_device) } {
        return E_POINTER;
    }
    if pwstr_id.is_null() {
        return E_POINTER;
    }
    // SAFETY: bounded UTF-16 read.
    let Some(id) = (unsafe { read_utf16_z(pwstr_id) }) else {
        return E_NOTFOUND;
    };
    if id.is_empty() || !id.eq_ignore_ascii_case(SYNTHETIC_RENDER_DEVICE_ID) {
        return E_NOTFOUND;
    }
    // SAFETY: `pp_device` was verified non-null above.
    unsafe { *pp_device = new_mm_device() };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn enum_register_notification(
    _this: *mut c_void,
    p_client: *mut c_void,
) -> i32 {
    if p_client.is_null() {
        E_POINTER
    } else {
        S_OK
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn enum_unregister_notification(
    _this: *mut c_void,
    p_client: *mut c_void,
) -> i32 {
    if p_client.is_null() {
        E_POINTER
    } else {
        S_OK
    }
}
}

// ============================================================================
// IMMDeviceCollection implementation
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn col_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: delegates to shared `IUnknown::QueryInterface` helper.
    unsafe {
        query_interface_impl(this, riid, ppv, col_add_ref, |iid| {
            iid == IID_IMM_DEVICE_COLLECTION
        })
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn col_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `MMDeviceCollectionObject`.
    let obj = unsafe { &*this.cast::<MMDeviceCollectionObject>() };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn col_release(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `MMDeviceCollectionObject`.
    let obj = unsafe { &*this.cast::<MMDeviceCollectionObject>() };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: last reference dropped.
        drop(unsafe { Box::from_raw(this.cast::<MMDeviceCollectionObject>()) });
    }
    prev.saturating_sub(1)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn col_get_count(this: *mut c_void, pc_devices: *mut u32) -> i32 {
    if pc_devices.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `MMDeviceCollectionObject`, `pc_devices` is non-null.
    let obj = unsafe { &*this.cast::<MMDeviceCollectionObject>() };
    unsafe { *pc_devices = obj.count };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn col_item(
    this: *mut c_void,
    n_device: u32,
    pp_device: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(pp_device) } {
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `MMDeviceCollectionObject`.
    let obj = unsafe { &*this.cast::<MMDeviceCollectionObject>() };
    if n_device >= obj.count {
        return E_INVALIDARG;
    }
    // SAFETY: `pp_device` was verified non-null above.
    unsafe { *pp_device = new_mm_device() };
    S_OK
}
}

// ============================================================================
// IMMDevice implementation
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn dev_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: delegates to shared `IUnknown::QueryInterface` helper.
    unsafe { query_interface_impl(this, riid, ppv, dev_add_ref, |iid| iid == IID_IMM_DEVICE) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `MMDeviceObject`.
    let obj = unsafe { &*this.cast::<MMDeviceObject>() };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_release(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `MMDeviceObject`.
    let obj = unsafe { &*this.cast::<MMDeviceObject>() };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: last reference dropped.
        drop(unsafe { Box::from_raw(this.cast::<MMDeviceObject>()) });
    }
    prev.saturating_sub(1)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_activate(
    _this: *mut c_void,
    iid: *const GUID,
    _dw_cls_ctx: u32,
    _p_activation_params: *mut c_void,
    pp_interface: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(pp_interface) } {
        return E_POINTER;
    }
    // SAFETY: checks null before reading.
    let Some(target_iid) = (unsafe { read_guid(iid) }) else {
        return E_INVALIDARG;
    };
    if target_iid == IID_IAUDIO_CLIENT {
        // SAFETY: `pp_interface` was verified non-null above.
        unsafe { *pp_interface = new_audio_client() };
        S_OK
    } else if target_iid == IID_ISPATIAL_AUDIO_CLIENT {
        // SAFETY: `pp_interface` was verified non-null above.
        unsafe { *pp_interface = new_spatial_audio_client() };
        S_OK
    } else {
        E_NOINTERFACE
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_open_property_store(
    _this: *mut c_void,
    _stgm_access: u32,
    pp_properties: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(pp_properties) } {
        return E_POINTER;
    }
    // SAFETY: `pp_properties` was verified non-null above.
    unsafe { *pp_properties = new_property_store() };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_get_id(_this: *mut c_void, ppstr_id: *mut *mut u16) -> i32 {
    if ppstr_id.is_null() {
        return E_POINTER;
    }
    // SAFETY: `ppstr_id` is non-null.
    unsafe { *ppstr_id = std::ptr::null_mut() };
    // SAFETY: allocates UTF-16 NUL-terminated ID from guest process heap.
    let ptr = unsafe { alloc_guest_utf16_z(SYNTHETIC_RENDER_DEVICE_ID) };
    if ptr.is_null() {
        return E_OUTOFMEMORY;
    }
    // SAFETY: `ppstr_id` is non-null.
    unsafe { *ppstr_id = ptr };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_get_state(_this: *mut c_void, pdw_state: *mut u32) -> i32 {
    if pdw_state.is_null() {
        return E_POINTER;
    }
    // SAFETY: `pdw_state` is non-null.
    unsafe { *pdw_state = DEVICE_STATE_ACTIVE };
    S_OK
}
}

// ============================================================================
// IPropertyStore implementation
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn prop_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: delegates to shared `IUnknown::QueryInterface` helper.
    unsafe {
        query_interface_impl(this, riid, ppv, prop_add_ref, |iid| {
            iid == IID_IPROPERTY_STORE
        })
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn prop_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `PropertyStoreObject`.
    let obj = unsafe { &*this.cast::<PropertyStoreObject>() };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn prop_release(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `PropertyStoreObject`.
    let obj = unsafe { &*this.cast::<PropertyStoreObject>() };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: last reference dropped.
        drop(unsafe { Box::from_raw(this.cast::<PropertyStoreObject>()) });
    }
    prev.saturating_sub(1)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn prop_get_count(_this: *mut c_void, pc_props: *mut u32) -> i32 {
    if pc_props.is_null() {
        return E_POINTER;
    }
    // SAFETY: `pc_props` is non-null.
    unsafe { *pc_props = 0 };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn prop_get_at(
    _this: *mut c_void,
    _i_prop: u32,
    pkey: *mut PropertyKey,
) -> i32 {
    if pkey.is_null() {
        E_POINTER
    } else {
        E_INVALIDARG
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn prop_get_value(
    _this: *mut c_void,
    key: *const PropertyKey,
    pv: *mut PropVariant,
) -> i32 {
    if key.is_null() || pv.is_null() {
        return E_POINTER;
    }
    // SAFETY: zeroes the 24-byte Win64 `PROPVARIANT` as `VT_EMPTY`.
    unsafe { std::ptr::write_bytes(pv.cast::<u8>(), 0, std::mem::size_of::<PropVariant>()) };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn prop_set_value(
    _this: *mut c_void,
    _key: *const PropertyKey,
    _propvar: *const PropVariant,
) -> i32 {
    E_ACCESSDENIED
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn prop_commit(_this: *mut c_void) -> i32 {
    S_OK
}
}

// ============================================================================
// IAudioClient implementation
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn ac_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: delegates to shared `IUnknown::QueryInterface` helper.
    unsafe {
        query_interface_impl(this, riid, ppv, ac_add_ref, |iid| {
            iid == IID_IAUDIO_CLIENT
        })
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `AudioClientObject`.
    let obj = unsafe { &*this.cast::<AudioClientObject>() };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_release(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `AudioClientObject`.
    let obj = unsafe { &*this.cast::<AudioClientObject>() };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: last reference dropped.
        drop(unsafe { Box::from_raw(this.cast::<AudioClientObject>()) });
    }
    prev.saturating_sub(1)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_initialize(
    _this: *mut c_void,
    _share_mode: u32,
    _stream_flags: u32,
    _hns_buffer_duration: i64,
    _hns_periodicity: i64,
    _p_format: *const WaveFormatEx,
    _audio_session_guid: *const GUID,
) -> i32 {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_get_buffer_size(
    _this: *mut c_void,
    p_num_buffer_frames: *mut u32,
) -> i32 {
    if p_num_buffer_frames.is_null() {
        return E_POINTER;
    }
    // SAFETY: `p_num_buffer_frames` is non-null.
    unsafe { *p_num_buffer_frames = DEFAULT_BUFFER_FRAMES };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_get_stream_latency(
    _this: *mut c_void,
    phns_latency: *mut i64,
) -> i32 {
    if phns_latency.is_null() {
        return E_POINTER;
    }
    // SAFETY: `phns_latency` is non-null.
    unsafe { *phns_latency = DEFAULT_PERIOD_HNS };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_get_current_padding(
    _this: *mut c_void,
    p_num_padding_frames: *mut u32,
) -> i32 {
    if p_num_padding_frames.is_null() {
        return E_POINTER;
    }
    // SAFETY: `p_num_padding_frames` is non-null.
    unsafe { *p_num_padding_frames = 0 };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_is_format_supported(
    _this: *mut c_void,
    _share_mode: u32,
    p_format: *const WaveFormatEx,
    pp_closest_match: *mut *mut WaveFormatEx,
) -> i32 {
    if !pp_closest_match.is_null() {
        // SAFETY: `pp_closest_match` is non-null.
        unsafe { *pp_closest_match = std::ptr::null_mut() };
    }
    if p_format.is_null() {
        return E_POINTER;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_get_mix_format(
    _this: *mut c_void,
    pp_device_format: *mut *mut WaveFormatEx,
) -> i32 {
    if pp_device_format.is_null() {
        return E_POINTER;
    }
    // SAFETY: `pp_device_format` is non-null.
    unsafe { *pp_device_format = std::ptr::null_mut() };
    let heap = abi::win64_get_process_heap();
    let ptr = abi::win64_heap_alloc(
        heap,
        HEAP_ZERO_MEMORY,
        std::mem::size_of::<WaveFormatExtensible>(),
    );
    if ptr == 0 {
        return E_OUTOFMEMORY;
    }
    let fmt = default_stereo_float_extensible();
    let out = ptr as *mut WaveFormatExtensible;
    // SAFETY: `win64_heap_alloc` returned a writable 40-byte buffer.
    unsafe {
        std::ptr::write_unaligned(out, fmt);
        *pp_device_format = out.cast::<WaveFormatEx>();
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_get_device_period(
    _this: *mut c_void,
    phns_default_device_period: *mut i64,
    phns_minimum_device_period: *mut i64,
) -> i32 {
    if phns_default_device_period.is_null() && phns_minimum_device_period.is_null() {
        return E_POINTER;
    }
    if !phns_default_device_period.is_null() {
        // SAFETY: non-null checked above.
        unsafe { *phns_default_device_period = DEFAULT_PERIOD_HNS };
    }
    if !phns_minimum_device_period.is_null() {
        // SAFETY: non-null checked above.
        unsafe { *phns_minimum_device_period = DEFAULT_PERIOD_HNS };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_start(_this: *mut c_void) -> i32 {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_stop(_this: *mut c_void) -> i32 {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_reset(_this: *mut c_void) -> i32 {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_set_event_handle(
    _this: *mut c_void,
    _event_handle: *mut c_void,
) -> i32 {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_get_service(
    _this: *mut c_void,
    _riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(ppv) } {
        return E_POINTER;
    }
    E_NOINTERFACE
}
}

// ============================================================================
// ISpatialAudioClient implementation
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn sac_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: delegates to shared `IUnknown::QueryInterface` helper.
    unsafe {
        query_interface_impl(this, riid, ppv, sac_add_ref, |iid| {
            iid == IID_ISPATIAL_AUDIO_CLIENT
        })
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sac_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `SpatialAudioClientObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioClientObject>() };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sac_release(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `SpatialAudioClientObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioClientObject>() };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: last reference dropped.
        drop(unsafe { Box::from_raw(this.cast::<SpatialAudioClientObject>()) });
    }
    prev.saturating_sub(1)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sac_get_static_object_position(
    _this: *mut c_void,
    obj_type: u32,
    x: *mut f32,
    y: *mut f32,
    z: *mut f32,
) -> i32 {
    if x.is_null() || y.is_null() || z.is_null() {
        return E_POINTER;
    }
    let (px, py, pz) = match obj_type {
        AUDIO_OBJECT_TYPE_FRONT_LEFT => (-1.0, 0.0, 1.0),
        AUDIO_OBJECT_TYPE_FRONT_RIGHT => (1.0, 0.0, 1.0),
        AUDIO_OBJECT_TYPE_FRONT_CENTER => (0.0, 0.0, 1.0),
        AUDIO_OBJECT_TYPE_LOW_FREQUENCY => (0.0, -1.0, 1.0),
        AUDIO_OBJECT_TYPE_BACK_LEFT => (-1.0, 0.0, -1.0),
        AUDIO_OBJECT_TYPE_BACK_RIGHT => (1.0, 0.0, -1.0),
        AUDIO_OBJECT_TYPE_SIDE_LEFT => (-1.0, 0.0, 0.0),
        AUDIO_OBJECT_TYPE_SIDE_RIGHT => (1.0, 0.0, 0.0),
        _ => (0.0, 0.0, 0.0),
    };
    // SAFETY: `x`, `y`, and `z` were verified non-null above.
    unsafe {
        *x = px;
        *y = py;
        *z = pz;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sac_get_native_static_object_type_mask(
    _this: *mut c_void,
    mask: *mut u32,
) -> i32 {
    if mask.is_null() {
        return E_POINTER;
    }
    // SAFETY: `mask` is non-null.
    unsafe { *mask = AUDIO_OBJECT_TYPE_FRONT_LEFT | AUDIO_OBJECT_TYPE_FRONT_RIGHT };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sac_get_max_dynamic_object_count(
    _this: *mut c_void,
    value: *mut u32,
) -> i32 {
    if value.is_null() {
        return E_POINTER;
    }
    // SAFETY: `value` is non-null.
    unsafe { *value = MAX_DYNAMIC_OBJECT_COUNT };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sac_get_supported_format_enumerator(
    _this: *mut c_void,
    enumerator: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(enumerator) } {
        return E_POINTER;
    }
    // SAFETY: `enumerator` was verified non-null above.
    unsafe { *enumerator = new_audio_format_enumerator() };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sac_get_max_frame_count(
    _this: *mut c_void,
    object_format: *const WaveFormatEx,
    frame_count_per_buffer: *mut u32,
) -> i32 {
    if object_format.is_null() || frame_count_per_buffer.is_null() {
        return E_POINTER;
    }
    // SAFETY: `frame_count_per_buffer` is non-null.
    unsafe { *frame_count_per_buffer = DEFAULT_BUFFER_FRAMES };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sac_is_audio_object_format_supported(
    _this: *mut c_void,
    object_format: *const WaveFormatEx,
) -> i32 {
    if object_format.is_null() {
        return E_POINTER;
    }
    // SAFETY: `object_format` is non-null.
    if unsafe { is_supported_spatial_format(object_format) } {
        S_OK
    } else {
        AUDCLNT_E_UNSUPPORTED_FORMAT
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sac_is_spatial_audio_stream_available(
    _this: *mut c_void,
    stream_uuid: *const GUID,
    _auxiliary_info: *const c_void,
) -> i32 {
    // SAFETY: checks null before reading.
    let Some(iid) = (unsafe { read_guid(stream_uuid) }) else {
        return E_POINTER;
    };
    if iid == IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM {
        S_OK
    } else {
        SPTLAUDCLNT_E_STREAM_NOT_AVAILABLE
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sac_activate_spatial_audio_stream(
    _this: *mut c_void,
    activation_params: *const PropVariant,
    riid: *const GUID,
    stream: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(stream) } {
        return E_POINTER;
    }
    // SAFETY: checks null before reading.
    let Some(target_iid) = (unsafe { read_guid(riid) }) else {
        return E_INVALIDARG;
    };
    if target_iid != IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM
        && target_iid != IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE
        && target_iid != IID_IUNKNOWN
    {
        return E_NOINTERFACE;
    }
    if activation_params.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `activation_params` is non-null.
    let pv = unsafe { std::ptr::read_unaligned(activation_params) };
    if pv.vt != VT_BLOB
        || (pv.cb_size as usize) < std::mem::size_of::<SpatialAudioObjectRenderStreamActivationParams>()
        || pv.p_blob_data.is_null()
    {
        return E_INVALIDARG;
    }
    // SAFETY: validated `cb_size >= 40` and non-null `p_blob_data`.
    let params = unsafe {
        std::ptr::read_unaligned(
            pv.p_blob_data
                .cast::<SpatialAudioObjectRenderStreamActivationParams>(),
        )
    };
    let kernel_ctx = KernelContext::current().map(|c| Arc::downgrade(&c));
    // SAFETY: `stream` was verified non-null above.
    unsafe {
        *stream = new_spatial_audio_render_stream(
            params.max_dynamic_object_count,
            params.event_handle,
            kernel_ctx,
        );
    }
    S_OK
}
}

// ============================================================================
// IAudioFormatEnumerator implementation
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn afe_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: delegates to shared `IUnknown::QueryInterface` helper.
    unsafe {
        query_interface_impl(this, riid, ppv, afe_add_ref, |iid| {
            iid == IID_IAUDIO_FORMAT_ENUMERATOR
        })
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn afe_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `AudioFormatEnumeratorObject`.
    let obj = unsafe { &*this.cast::<AudioFormatEnumeratorObject>() };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn afe_release(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `AudioFormatEnumeratorObject`.
    let obj = unsafe { &*this.cast::<AudioFormatEnumeratorObject>() };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: last reference dropped.
        drop(unsafe { Box::from_raw(this.cast::<AudioFormatEnumeratorObject>()) });
    }
    prev.saturating_sub(1)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn afe_get_count(_this: *mut c_void, count: *mut u32) -> i32 {
    if count.is_null() {
        return E_POINTER;
    }
    // SAFETY: `count` is non-null.
    unsafe { *count = 1 };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn afe_get_format(
    this: *mut c_void,
    index: u32,
    format: *mut *mut WaveFormatEx,
) -> i32 {
    if format.is_null() {
        return E_POINTER;
    }
    // SAFETY: `format` is non-null.
    unsafe { *format = std::ptr::null_mut() };
    if index != 0 {
        return E_INVALIDARG;
    }
    // SAFETY: `this` is a valid `AudioFormatEnumeratorObject`.
    let obj = unsafe { &mut *this.cast::<AudioFormatEnumeratorObject>() };
    // SAFETY: `format` is non-null and `obj.format` is heap-pinned for the object lifetime.
    unsafe { *format = (&raw mut *obj.format) };
    S_OK
}
}

// ============================================================================
// ISpatialAudioObjectRenderStream implementation
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn rs_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: delegates to shared `IUnknown::QueryInterface` helper.
    unsafe {
        query_interface_impl(this, riid, ppv, rs_add_ref, |iid| {
            iid == IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM
                || iid == IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE
        })
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn rs_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `SpatialAudioObjectRenderStreamObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObjectRenderStreamObject>() };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn rs_release(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `SpatialAudioObjectRenderStreamObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObjectRenderStreamObject>() };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: last reference dropped; `Drop` stops and joins any pacing thread.
        drop(unsafe { Box::from_raw(this.cast::<SpatialAudioObjectRenderStreamObject>()) });
    }
    prev.saturating_sub(1)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn rs_get_available_dynamic_object_count(
    this: *mut c_void,
    value: *mut u32,
) -> i32 {
    if value.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `SpatialAudioObjectRenderStreamObject`, `value` is non-null.
    let obj = unsafe { &*this.cast::<SpatialAudioObjectRenderStreamObject>() };
    unsafe { *value = obj.max_dynamic_object_count };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn rs_get_service(
    _this: *mut c_void,
    _riid: *const GUID,
    service: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(service) } {
        return E_POINTER;
    }
    E_NOINTERFACE
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn rs_start(this: *mut c_void) -> i32 {
    // SAFETY: `this` is a valid `SpatialAudioObjectRenderStreamObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObjectRenderStreamObject>() };
    let mut st = obj.state.lock().unwrap_or_else(|e| e.into_inner());
    if st.started {
        return S_OK;
    }
    st.started = true;
    if obj.event_handle != 0
        && let Some(ctx_weak) = obj.kernel_ctx.clone()
    {
        let event_handle = obj.event_handle;
        let stop_signal = Arc::new((Mutex::new(false), Condvar::new()));
        let stop_clone = Arc::clone(&stop_signal);
        let spawned = std::thread::Builder::new()
            .name("nyxia-spatial-audio-pump".to_string())
            .spawn(move || {
                let Some(ctx) = ctx_weak.upgrade() else {
                    return;
                };
                if ctx.set_event(event_handle).is_err() {
                    return;
                }
                let (lock, cv) = &*stop_clone;
                loop {
                    let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if *stopped {
                        break;
                    }
                    let (guard, _) = cv
                        .wait_timeout_while(stopped, SPATIAL_PUMP_PERIOD, |s| !*s)
                        .unwrap_or_else(|e| e.into_inner());
                    stopped = guard;
                    if *stopped {
                        break;
                    }
                    drop(stopped);
                    if ctx.set_event(event_handle).is_err() {
                        break;
                    }
                }
            });
        if let Ok(handle) = spawned {
            st.stop_signal = Some(stop_signal);
            st.pump_thread = Some(handle);
        }
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn rs_stop(this: *mut c_void) -> i32 {
    // SAFETY: `this` is a valid `SpatialAudioObjectRenderStreamObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObjectRenderStreamObject>() };
    obj.stop_pump(false);
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn rs_reset(this: *mut c_void) -> i32 {
    // SAFETY: `this` is a valid `SpatialAudioObjectRenderStreamObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObjectRenderStreamObject>() };
    obj.stop_pump(true);
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn rs_begin_updating_audio_objects(
    this: *mut c_void,
    available_dynamic_object_count: *mut u32,
    frame_count_per_buffer: *mut u32,
) -> i32 {
    if available_dynamic_object_count.is_null() || frame_count_per_buffer.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `SpatialAudioObjectRenderStreamObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObjectRenderStreamObject>() };
    {
        let mut st = obj.state.lock().unwrap_or_else(|e| e.into_inner());
        st.updating = true;
    }
    // SAFETY: both output pointers were verified non-null above.
    unsafe {
        *available_dynamic_object_count = obj.max_dynamic_object_count;
        *frame_count_per_buffer = DEFAULT_BUFFER_FRAMES;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn rs_end_updating_audio_objects(this: *mut c_void) -> i32 {
    // SAFETY: `this` is a valid `SpatialAudioObjectRenderStreamObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObjectRenderStreamObject>() };
    let mut st = obj.state.lock().unwrap_or_else(|e| e.into_inner());
    st.updating = false;
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn rs_activate_spatial_audio_object(
    _this: *mut c_void,
    obj_type: u32,
    audio_object: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(audio_object) } {
        return E_POINTER;
    }
    // SAFETY: `audio_object` was verified non-null above.
    unsafe { *audio_object = new_spatial_audio_object(obj_type) };
    S_OK
}
}

// ============================================================================
// ISpatialAudioObject implementation
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn so_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: delegates to shared `IUnknown::QueryInterface` helper.
    unsafe {
        query_interface_impl(this, riid, ppv, so_add_ref, |iid| {
            iid == IID_ISPATIAL_AUDIO_OBJECT || iid == IID_ISPATIAL_AUDIO_OBJECT_BASE
        })
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn so_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `SpatialAudioObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObject>() };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn so_release(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `SpatialAudioObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObject>() };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: last reference dropped.
        drop(unsafe { Box::from_raw(this.cast::<SpatialAudioObject>()) });
    }
    prev.saturating_sub(1)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn so_get_buffer(
    this: *mut c_void,
    buffer: *mut *mut u8,
    buffer_length: *mut u32,
) -> i32 {
    if buffer.is_null() || buffer_length.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `SpatialAudioObject`; both out pointers are non-null.
    let obj = unsafe { &mut *this.cast::<SpatialAudioObject>() };
    unsafe {
        *buffer = obj.buffer.as_mut_ptr();
        *buffer_length = SPATIAL_OBJECT_BUFFER_BYTES as u32;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn so_set_end_of_stream(this: *mut c_void, _frame_count: u32) -> i32 {
    // SAFETY: `this` is a valid `SpatialAudioObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObject>() };
    obj.active.store(false, Ordering::Release);
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn so_is_active(this: *mut c_void, is_active: *mut i32) -> i32 {
    if is_active.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `SpatialAudioObject`, `is_active` is non-null.
    let obj = unsafe { &*this.cast::<SpatialAudioObject>() };
    unsafe { *is_active = i32::from(obj.active.load(Ordering::Acquire)) };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn so_get_audio_object_type(
    this: *mut c_void,
    audio_object_type: *mut u32,
) -> i32 {
    if audio_object_type.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `SpatialAudioObject`, `audio_object_type` is non-null.
    let obj = unsafe { &*this.cast::<SpatialAudioObject>() };
    unsafe { *audio_object_type = obj.obj_type };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn so_set_position(this: *mut c_void, x: f32, y: f32, z: f32) -> i32 {
    // SAFETY: `this` is a valid `SpatialAudioObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObject>() };
    let mut pos = obj.position.lock().unwrap_or_else(|e| e.into_inner());
    *pos = [x, y, z];
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn so_set_volume(this: *mut c_void, volume: f32) -> i32 {
    if !volume.is_finite() {
        return E_INVALIDARG;
    }
    // SAFETY: `this` is a valid `SpatialAudioObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObject>() };
    obj.volume_bits
        .store(volume.clamp(0.0, 1.0).to_bits(), Ordering::Release);
    S_OK
}
}

// ============================================================================
// Wrapped static vtables (Slot-0 TLS bridge safe)
// ============================================================================

static MM_DEVICE_ENUMERATOR_VTBL: LazyLock<IMMDeviceEnumeratorVtbl> = LazyLock::new(|| {
    let mut v = IMMDeviceEnumeratorVtbl {
        query_interface: enum_query_interface,
        add_ref: enum_add_ref,
        release: enum_release,
        enum_audio_endpoints,
        get_default_audio_endpoint: enum_get_default_audio_endpoint,
        get_device: enum_get_device,
        register_endpoint_notification_callback: enum_register_notification,
        unregister_endpoint_notification_callback: enum_unregister_notification,
    };
    // SAFETY: `IMMDeviceEnumeratorVtbl` is `#[repr(C)]` containing only fn pointers.
    unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
    v
});

static MM_DEVICE_COLLECTION_VTBL: LazyLock<IMMDeviceCollectionVtbl> = LazyLock::new(|| {
    let mut v = IMMDeviceCollectionVtbl {
        query_interface: col_query_interface,
        add_ref: col_add_ref,
        release: col_release,
        get_count: col_get_count,
        item: col_item,
    };
    // SAFETY: `IMMDeviceCollectionVtbl` is `#[repr(C)]` containing only fn pointers.
    unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
    v
});

static MM_DEVICE_VTBL: LazyLock<IMMDeviceVtbl> = LazyLock::new(|| {
    let mut v = IMMDeviceVtbl {
        query_interface: dev_query_interface,
        add_ref: dev_add_ref,
        release: dev_release,
        activate: dev_activate,
        open_property_store: dev_open_property_store,
        get_id: dev_get_id,
        get_state: dev_get_state,
    };
    // SAFETY: `IMMDeviceVtbl` is `#[repr(C)]` containing only fn pointers.
    unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
    v
});

static PROPERTY_STORE_VTBL: LazyLock<IPropertyStoreVtbl> = LazyLock::new(|| {
    let mut v = IPropertyStoreVtbl {
        query_interface: prop_query_interface,
        add_ref: prop_add_ref,
        release: prop_release,
        get_count: prop_get_count,
        get_at: prop_get_at,
        get_value: prop_get_value,
        set_value: prop_set_value,
        commit: prop_commit,
    };
    // SAFETY: `IPropertyStoreVtbl` is `#[repr(C)]` containing only fn pointers.
    unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
    v
});

static AUDIO_CLIENT_VTBL: LazyLock<IAudioClientVtbl> = LazyLock::new(|| {
    let mut v = IAudioClientVtbl {
        query_interface: ac_query_interface,
        add_ref: ac_add_ref,
        release: ac_release,
        initialize: ac_initialize,
        get_buffer_size: ac_get_buffer_size,
        get_stream_latency: ac_get_stream_latency,
        get_current_padding: ac_get_current_padding,
        is_format_supported: ac_is_format_supported,
        get_mix_format: ac_get_mix_format,
        get_device_period: ac_get_device_period,
        start: ac_start,
        stop: ac_stop,
        reset: ac_reset,
        set_event_handle: ac_set_event_handle,
        get_service: ac_get_service,
    };
    // SAFETY: `IAudioClientVtbl` is `#[repr(C)]` containing only fn pointers.
    unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
    v
});

static SPATIAL_AUDIO_CLIENT_VTBL: LazyLock<ISpatialAudioClientVtbl> = LazyLock::new(|| {
    let mut v = ISpatialAudioClientVtbl {
        query_interface: sac_query_interface,
        add_ref: sac_add_ref,
        release: sac_release,
        get_static_object_position: sac_get_static_object_position,
        get_native_static_object_type_mask: sac_get_native_static_object_type_mask,
        get_max_dynamic_object_count: sac_get_max_dynamic_object_count,
        get_supported_audio_object_format_enumerator: sac_get_supported_format_enumerator,
        get_max_frame_count: sac_get_max_frame_count,
        is_audio_object_format_supported: sac_is_audio_object_format_supported,
        is_spatial_audio_stream_available: sac_is_spatial_audio_stream_available,
        activate_spatial_audio_stream: sac_activate_spatial_audio_stream,
    };
    // SAFETY: `ISpatialAudioClientVtbl` is `#[repr(C)]` containing only fn pointers.
    unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
    v
});

static AUDIO_FORMAT_ENUMERATOR_VTBL: LazyLock<IAudioFormatEnumeratorVtbl> = LazyLock::new(|| {
    let mut v = IAudioFormatEnumeratorVtbl {
        query_interface: afe_query_interface,
        add_ref: afe_add_ref,
        release: afe_release,
        get_count: afe_get_count,
        get_format: afe_get_format,
    };
    // SAFETY: `IAudioFormatEnumeratorVtbl` is `#[repr(C)]` containing only fn pointers.
    unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
    v
});

static SPATIAL_AUDIO_OBJECT_RENDER_STREAM_VTBL: LazyLock<ISpatialAudioObjectRenderStreamVtbl> =
    LazyLock::new(|| {
        let mut v = ISpatialAudioObjectRenderStreamVtbl {
            query_interface: rs_query_interface,
            add_ref: rs_add_ref,
            release: rs_release,
            get_available_dynamic_object_count: rs_get_available_dynamic_object_count,
            get_service: rs_get_service,
            start: rs_start,
            stop: rs_stop,
            reset: rs_reset,
            begin_updating_audio_objects: rs_begin_updating_audio_objects,
            end_updating_audio_objects: rs_end_updating_audio_objects,
            activate_spatial_audio_object: rs_activate_spatial_audio_object,
        };
        // SAFETY: `ISpatialAudioObjectRenderStreamVtbl` is `#[repr(C)]` containing only fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    });

static SPATIAL_AUDIO_OBJECT_VTBL: LazyLock<ISpatialAudioObjectVtbl> = LazyLock::new(|| {
    let mut v = ISpatialAudioObjectVtbl {
        query_interface: so_query_interface,
        add_ref: so_add_ref,
        release: so_release,
        get_buffer: so_get_buffer,
        set_end_of_stream: so_set_end_of_stream,
        is_active: so_is_active,
        get_audio_object_type: so_get_audio_object_type,
        set_position: so_set_position,
        set_volume: so_set_volume,
    };
    // SAFETY: `ISpatialAudioObjectVtbl` is `#[repr(C)]` containing only fn pointers.
    unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
    v
});

// ============================================================================
// CoCreateInstance entry point
// ============================================================================

/// Attempt to instantiate a clean-room WASAPI COM class from `CoCreateInstance`.
///
/// Returns `Some(hr)` when `clsid` is handled by this module (including
/// `E_NOINTERFACE` mismatches), or `None` when `clsid` is unknown.
///
/// # Safety
///
/// `ppv` must be valid for writing a pointer if non-null.
pub(crate) unsafe fn try_co_create_instance(
    clsid: GUID,
    riid: GUID,
    ppv: *mut *mut c_void,
) -> Option<i32> {
    if clsid == CLSID_MM_DEVICE_ENUMERATOR {
        if riid == IID_IMM_DEVICE_ENUMERATOR || riid == IID_IUNKNOWN {
            // SAFETY: caller validated `ppv` non-null.
            unsafe { *ppv = new_mm_device_enumerator() };
            crate::trace::record_hle_call(format!(
                "CoCreateInstance(CLSID_MMDeviceEnumerator, {}) -> S_OK",
                format_guid(&riid)
            ));
            Some(S_OK)
        } else {
            crate::trace::record_hle_call(format!(
                "CoCreateInstance(CLSID_MMDeviceEnumerator, {}) -> E_NOINTERFACE",
                format_guid(&riid)
            ));
            Some(E_NOINTERFACE)
        }
    } else {
        if CO_CREATE_MISS_TRACES.fetch_add(1, Ordering::Relaxed) < CO_CREATE_MISS_TRACE_LIMIT {
            crate::trace::record_hle_call(format!(
                "CoCreateInstance({}, {}) -> REGDB_E_CLASSNOTREG",
                format_guid(&clsid),
                format_guid(&riid)
            ));
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    struct TestKernelGuard {
        _guard: crate::kernel::KernelGuard,
        ctx: Arc<KernelContext>,
        dir: PathBuf,
    }

    impl TestKernelGuard {
        fn new(label: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "nyxia_wasapi_{label}_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let vfs: Arc<dyn nyxia_vfs::TitleVfs> =
                Arc::new(nyxia_vfs::LooseDirVfs::open(&dir).unwrap());
            let ctx = KernelContext::new(
                vfs,
                nyxia_os::default_memory().into(),
                nyxia_os::default_clock().into(),
            );
            let guard = KernelContext::enter(&ctx);
            Self {
                _guard: guard,
                ctx,
                dir,
            }
        }
    }

    impl Drop for TestKernelGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[repr(C)]
    struct ComHeader<V> {
        vtbl: *const V,
    }

    unsafe fn vtbl_of<'a, V>(obj: *mut c_void) -> &'a V {
        // SAFETY: caller guarantees `obj` is a valid COM object with vtable `V`.
        unsafe { &*(*obj.cast::<ComHeader<V>>()).vtbl }
    }

    #[test]
    fn co_create_instance_validation_and_dispatch() {
        let mut ppv: *mut c_void;
        unsafe {
            assert_eq!(
                crate::win32_extra::win64_co_create_instance(
                    &CLSID_MM_DEVICE_ENUMERATOR,
                    std::ptr::null_mut(),
                    1,
                    &IID_IMM_DEVICE_ENUMERATOR,
                    std::ptr::null_mut(),
                ),
                E_POINTER
            );

            ppv = 0x1234usize as *mut c_void;
            assert_eq!(
                crate::win32_extra::win64_co_create_instance(
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    1,
                    &IID_IMM_DEVICE_ENUMERATOR,
                    &mut ppv,
                ),
                E_INVALIDARG
            );
            assert!(ppv.is_null());

            ppv = 0x1234usize as *mut c_void;
            assert_eq!(
                crate::win32_extra::win64_co_create_instance(
                    &CLSID_MM_DEVICE_ENUMERATOR,
                    std::ptr::null_mut(),
                    1,
                    std::ptr::null(),
                    &mut ppv,
                ),
                E_INVALIDARG
            );
            assert!(ppv.is_null());

            ppv = 0x1234usize as *mut c_void;
            assert_eq!(
                crate::win32_extra::win64_co_create_instance(
                    &CLSID_MM_DEVICE_ENUMERATOR,
                    0x1000usize as *mut c_void,
                    1,
                    &IID_IMM_DEVICE_ENUMERATOR,
                    &mut ppv,
                ),
                CLASS_E_NOAGGREGATION
            );
            assert!(ppv.is_null());

            assert_eq!(
                crate::win32_extra::win64_co_create_instance(
                    &CLSID_MM_DEVICE_ENUMERATOR,
                    std::ptr::null_mut(),
                    1,
                    &IID_IAUDIO_CLIENT,
                    &mut ppv,
                ),
                E_NOINTERFACE
            );
            assert!(ppv.is_null());

            let unknown_clsid = guid(0x1111_2222, 0x3333, 0x4444, [0x55; 8]);
            assert_eq!(
                crate::win32_extra::win64_co_create_instance(
                    &unknown_clsid,
                    std::ptr::null_mut(),
                    1,
                    &IID_IUNKNOWN,
                    &mut ppv,
                ),
                0x8004_0154u32 as i32
            );

            assert_eq!(
                crate::win32_extra::win64_co_create_instance(
                    &CLSID_MM_DEVICE_ENUMERATOR,
                    std::ptr::null_mut(),
                    1,
                    &IID_IUNKNOWN,
                    &mut ppv,
                ),
                S_OK
            );
            assert!(!ppv.is_null());
            let vtbl = vtbl_of::<IMMDeviceEnumeratorVtbl>(ppv);
            assert_eq!((vtbl.add_ref)(ppv), 2);
            assert_eq!((vtbl.release)(ppv), 1);
            assert_eq!((vtbl.release)(ppv), 0);
        }
    }

    #[test]
    fn mmdevice_enumeration_property_store_and_audio_client() {
        let _k = TestKernelGuard::new("mmdev");
        let mut enum_ptr: *mut c_void = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                crate::win32_extra::win64_co_create_instance(
                    &CLSID_MM_DEVICE_ENUMERATOR,
                    std::ptr::null_mut(),
                    1,
                    &IID_IMM_DEVICE_ENUMERATOR,
                    &mut enum_ptr,
                ),
                S_OK
            );
            let ev = vtbl_of::<IMMDeviceEnumeratorVtbl>(enum_ptr);

            // Invalid data_flow
            let mut col: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (ev.enum_audio_endpoints)(enum_ptr, 3, 1, &mut col),
                E_INVALIDARG
            );

            // Capture endpoints -> count 0
            assert_eq!(
                (ev.enum_audio_endpoints)(
                    enum_ptr,
                    E_DATA_FLOW_CAPTURE,
                    DEVICE_STATE_ACTIVE,
                    &mut col
                ),
                S_OK
            );
            let cv = vtbl_of::<IMMDeviceCollectionVtbl>(col);
            let mut count = 99u32;
            assert_eq!((cv.get_count)(col, &mut count), S_OK);
            assert_eq!(count, 0);
            let mut dev: *mut c_void = std::ptr::null_mut();
            assert_eq!((cv.item)(col, 0, &mut dev), E_INVALIDARG);
            assert_eq!((cv.release)(col), 0);

            // Render endpoints with ACTIVE mask -> count 1
            assert_eq!(
                (ev.enum_audio_endpoints)(enum_ptr, E_DATA_FLOW_ALL, DEVICE_STATE_ACTIVE, &mut col),
                S_OK
            );
            let cv = vtbl_of::<IMMDeviceCollectionVtbl>(col);
            assert_eq!((cv.get_count)(col, &mut count), S_OK);
            assert_eq!(count, 1);
            assert_eq!((cv.item)(col, 1, &mut dev), E_INVALIDARG);
            assert_eq!((cv.item)(col, 0, &mut dev), S_OK);
            assert_eq!((cv.release)(col), 0);

            // GetDefaultAudioEndpoint error paths
            let mut def_dev: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (ev.get_default_audio_endpoint)(enum_ptr, E_DATA_FLOW_CAPTURE, 0, &mut def_dev),
                E_NOTFOUND
            );
            assert_eq!(
                (ev.get_default_audio_endpoint)(enum_ptr, E_DATA_FLOW_RENDER, 3, &mut def_dev),
                E_INVALIDARG
            );
            assert_eq!(
                (ev.register_endpoint_notification_callback)(enum_ptr, std::ptr::null_mut()),
                E_POINTER
            );
            assert_eq!(
                (ev.register_endpoint_notification_callback)(enum_ptr, 0x1000usize as *mut c_void),
                S_OK
            );
            assert_eq!(
                (ev.unregister_endpoint_notification_callback)(
                    enum_ptr,
                    0x1000usize as *mut c_void
                ),
                S_OK
            );

            // IMMDevice::GetId + CoTaskMemFree round-trip + GetDevice lookup
            let dv = vtbl_of::<IMMDeviceVtbl>(dev);
            let mut state = 0u32;
            assert_eq!((dv.get_state)(dev, &mut state), S_OK);
            assert_eq!(state, DEVICE_STATE_ACTIVE);

            let mut id_ptr: *mut u16 = std::ptr::null_mut();
            assert_eq!((dv.get_id)(dev, &mut id_ptr), S_OK);
            assert!(!id_ptr.is_null());
            let id = read_utf16_z(id_ptr).unwrap();
            assert_eq!(id, SYNTHETIC_RENDER_DEVICE_ID);

            let mut found_dev: *mut c_void = std::ptr::null_mut();
            assert_eq!((ev.get_device)(enum_ptr, id_ptr, &mut found_dev), S_OK);
            assert!(!found_dev.is_null());
            assert_eq!((vtbl_of::<IMMDeviceVtbl>(found_dev).release)(found_dev), 0);
            let empty = [0u16];
            assert_eq!(
                (ev.get_device)(enum_ptr, empty.as_ptr(), &mut found_dev),
                E_NOTFOUND
            );
            assert_eq!(
                (ev.get_device)(enum_ptr, std::ptr::null(), &mut found_dev),
                E_POINTER
            );
            assert_eq!(
                abi::win64_heap_free(abi::win64_get_process_heap(), 0, id_ptr as usize),
                1
            );

            // IPropertyStore
            let mut props: *mut c_void = std::ptr::null_mut();
            assert_eq!((dv.open_property_store)(dev, 0, &mut props), S_OK);
            let pv = vtbl_of::<IPropertyStoreVtbl>(props);
            let mut pcount = 5u32;
            assert_eq!((pv.get_count)(props, &mut pcount), S_OK);
            assert_eq!(pcount, 0);
            let mut pkey = PropertyKey::default();
            assert_eq!((pv.get_at)(props, 0, &mut pkey), E_INVALIDARG);
            let mut propvar = PropVariant {
                vt: 42,
                w_reserved1: 1,
                w_reserved2: 2,
                w_reserved3: 3,
                cb_size: 99,
                _pad: 0,
                p_blob_data: 0xdeadusize as *const u8,
            };
            assert_eq!((pv.get_value)(props, &pkey, &mut propvar), S_OK);
            assert_eq!(propvar.vt, 0);
            assert_eq!(propvar.cb_size, 0);
            assert!(propvar.p_blob_data.is_null());
            assert_eq!((pv.set_value)(props, &pkey, &propvar), E_ACCESSDENIED);
            assert_eq!((pv.commit)(props), S_OK);
            assert_eq!((pv.release)(props), 0);

            // IAudioClient
            let mut ac: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (dv.activate)(dev, &IID_IAUDIO_CLIENT, 1, std::ptr::null_mut(), &mut ac),
                S_OK
            );
            let av = vtbl_of::<IAudioClientVtbl>(ac);
            let mut mix_fmt: *mut WaveFormatEx = std::ptr::null_mut();
            assert_eq!((av.get_mix_format)(ac, &mut mix_fmt), S_OK);
            assert!(!mix_fmt.is_null());
            let ext = std::ptr::read_unaligned(mix_fmt.cast::<WaveFormatExtensible>());
            let tag = ext.format.w_format_tag;
            let channels = ext.format.n_channels;
            let rate = ext.format.n_samples_per_sec;
            let avg = ext.format.n_avg_bytes_per_sec;
            let align = ext.format.n_block_align;
            let bits = ext.format.w_bits_per_sample;
            let cb = ext.format.cb_size;
            let valid = ext.w_valid_bits_per_sample;
            let mask = ext.dw_channel_mask;
            let sub = ext.sub_format;
            assert_eq!(tag, WAVE_FORMAT_EXTENSIBLE);
            assert_eq!(channels, 2);
            assert_eq!(rate, 48_000);
            assert_eq!(avg, 384_000);
            assert_eq!(align, 8);
            assert_eq!(bits, 32);
            assert_eq!(cb, 22);
            assert_eq!(valid, 32);
            assert_eq!(mask, 3);
            assert_eq!(sub, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT);
            assert_eq!(
                (av.is_format_supported)(ac, 0, mix_fmt, std::ptr::null_mut()),
                S_OK
            );
            assert_eq!(
                (av.initialize)(ac, 0, 0, DEFAULT_PERIOD_HNS, 0, mix_fmt, std::ptr::null()),
                S_OK
            );
            let mut frames = 0u32;
            let mut lat = 0i64;
            let mut pad = 9u32;
            let mut pdef = 0i64;
            let mut pmin = 0i64;
            assert_eq!((av.get_buffer_size)(ac, &mut frames), S_OK);
            assert_eq!(frames, 480);
            assert_eq!((av.get_stream_latency)(ac, &mut lat), S_OK);
            assert_eq!(lat, 100_000);
            assert_eq!((av.get_current_padding)(ac, &mut pad), S_OK);
            assert_eq!(pad, 0);
            assert_eq!((av.get_device_period)(ac, &mut pdef, &mut pmin), S_OK);
            assert_eq!((pdef, pmin), (100_000, 100_000));
            assert_eq!((av.start)(ac), S_OK);
            assert_eq!((av.stop)(ac), S_OK);
            assert_eq!((av.reset)(ac), S_OK);
            assert_eq!((av.set_event_handle)(ac, std::ptr::null_mut()), S_OK);
            let mut svc: *mut c_void = std::ptr::null_mut();
            assert_eq!((av.get_service)(ac, &IID_IUNKNOWN, &mut svc), E_NOINTERFACE);
            assert_eq!(
                abi::win64_heap_free(abi::win64_get_process_heap(), 0, mix_fmt as usize),
                1
            );
            assert_eq!((av.release)(ac), 0);

            assert_eq!((dv.release)(dev), 0);
            assert_eq!((ev.release)(enum_ptr), 0);
        }
    }

    #[test]
    fn spatial_audio_client_format_stream_pacing_and_object() {
        let k = TestKernelGuard::new("spatial");
        let event_handle = k.ctx.create_event(false, false);
        assert_ne!(event_handle, 0);

        unsafe {
            let mut enum_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                crate::win32_extra::win64_co_create_instance(
                    &CLSID_MM_DEVICE_ENUMERATOR,
                    std::ptr::null_mut(),
                    1,
                    &IID_IMM_DEVICE_ENUMERATOR,
                    &mut enum_ptr,
                ),
                S_OK
            );
            let ev = vtbl_of::<IMMDeviceEnumeratorVtbl>(enum_ptr);
            let mut dev: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (ev.get_default_audio_endpoint)(enum_ptr, E_DATA_FLOW_RENDER, 0, &mut dev),
                S_OK
            );
            let dv = vtbl_of::<IMMDeviceVtbl>(dev);

            let mut sac: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (dv.activate)(
                    dev,
                    &IID_ISPATIAL_AUDIO_CLIENT,
                    1,
                    std::ptr::null_mut(),
                    &mut sac,
                ),
                S_OK
            );
            let sv = vtbl_of::<ISpatialAudioClientVtbl>(sac);

            let (mut x, mut y, mut z) = (0.0f32, 0.0f32, 0.0f32);
            assert_eq!(
                (sv.get_static_object_position)(
                    sac,
                    AUDIO_OBJECT_TYPE_FRONT_LEFT,
                    &mut x,
                    &mut y,
                    &mut z,
                ),
                S_OK
            );
            assert_eq!((x, y, z), (-1.0, 0.0, 1.0));
            assert_eq!(
                (sv.get_static_object_position)(
                    sac,
                    AUDIO_OBJECT_TYPE_FRONT_RIGHT,
                    &mut x,
                    &mut y,
                    &mut z,
                ),
                S_OK
            );
            assert_eq!((x, y, z), (1.0, 0.0, 1.0));

            let mut mask = 0u32;
            assert_eq!(
                (sv.get_native_static_object_type_mask)(sac, &mut mask),
                S_OK
            );
            assert_eq!(mask, 0x6);

            let mut max_dyn = 0u32;
            assert_eq!((sv.get_max_dynamic_object_count)(sac, &mut max_dyn), S_OK);
            assert_eq!(max_dyn, 128);

            // Format enumerator
            let mut fmt_enum: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (sv.get_supported_audio_object_format_enumerator)(sac, &mut fmt_enum),
                S_OK
            );
            let fev = vtbl_of::<IAudioFormatEnumeratorVtbl>(fmt_enum);
            let mut fcount = 0u32;
            assert_eq!((fev.get_count)(fmt_enum, &mut fcount), S_OK);
            assert_eq!(fcount, 1);
            let mut fmt_ptr: *mut WaveFormatEx = std::ptr::null_mut();
            assert_eq!((fev.get_format)(fmt_enum, 1, &mut fmt_ptr), E_INVALIDARG);
            assert_eq!((fev.get_format)(fmt_enum, 0, &mut fmt_ptr), S_OK);
            assert!(!fmt_ptr.is_null());

            let mut max_frames = 0u32;
            assert_eq!(
                (sv.get_max_frame_count)(sac, fmt_ptr, &mut max_frames),
                S_OK
            );
            assert_eq!(max_frames, 480);

            assert_eq!((sv.is_audio_object_format_supported)(sac, fmt_ptr), S_OK);
            let stereo = default_stereo_float_extensible();
            assert_eq!(
                (sv.is_audio_object_format_supported)(sac, &stereo.format),
                AUDCLNT_E_UNSUPPORTED_FORMAT
            );

            assert_eq!(
                (sv.is_spatial_audio_stream_available)(
                    sac,
                    &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM,
                    std::ptr::null(),
                ),
                S_OK
            );
            assert_eq!(
                (sv.is_spatial_audio_stream_available)(sac, &IID_IAUDIO_CLIENT, std::ptr::null()),
                SPTLAUDCLNT_E_STREAM_NOT_AVAILABLE
            );

            // Invalid activation params
            let mut stream: *mut c_void = std::ptr::null_mut();
            let bad_pv = PropVariant {
                vt: 0,
                w_reserved1: 0,
                w_reserved2: 0,
                w_reserved3: 0,
                cb_size: 0,
                _pad: 0,
                p_blob_data: std::ptr::null(),
            };
            assert_eq!(
                (sv.activate_spatial_audio_stream)(
                    sac,
                    &bad_pv,
                    &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM,
                    &mut stream,
                ),
                E_INVALIDARG
            );

            let params = SpatialAudioObjectRenderStreamActivationParams {
                object_format: fmt_ptr,
                static_object_type_mask: 0x6,
                min_dynamic_object_count: 0,
                max_dynamic_object_count: 256, // capped at 128
                category: 0,
                event_handle,
                notify_object: std::ptr::null_mut(),
            };
            let pv = PropVariant {
                vt: VT_BLOB,
                w_reserved1: 0,
                w_reserved2: 0,
                w_reserved3: 0,
                cb_size: std::mem::size_of::<SpatialAudioObjectRenderStreamActivationParams>()
                    as u32,
                _pad: 0,
                p_blob_data: (&raw const params).cast::<u8>(),
            };
            assert_eq!(
                (sv.activate_spatial_audio_stream)(
                    sac,
                    &pv,
                    &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM,
                    &mut stream,
                ),
                S_OK
            );
            assert!(!stream.is_null());

            let rsv = vtbl_of::<ISpatialAudioObjectRenderStreamVtbl>(stream);
            let mut avail = 0u32;
            assert_eq!(
                (rsv.get_available_dynamic_object_count)(stream, &mut avail),
                S_OK
            );
            assert_eq!(avail, 128);

            // Start spawns pacing thread and signals event immediately + every 10 ms.
            assert_eq!((rsv.start)(stream), S_OK);
            assert_eq!((rsv.start)(stream), S_OK); // idempotent
            assert_eq!(k.ctx.wait_for_single_object(event_handle, 500), 0);
            // Second signal confirms periodic pacing.
            assert_eq!(k.ctx.wait_for_single_object(event_handle, 500), 0);

            // Update cycle + spatial audio object
            let (mut upd_avail, mut upd_frames) = (0u32, 0u32);
            assert_eq!(
                (rsv.begin_updating_audio_objects)(stream, &mut upd_avail, &mut upd_frames),
                S_OK
            );
            assert_eq!((upd_avail, upd_frames), (128, 480));

            let mut obj: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (rsv.activate_spatial_audio_object)(stream, 0, &mut obj),
                S_OK
            );
            let sov = vtbl_of::<ISpatialAudioObjectVtbl>(obj);
            let mut buf_ptr: *mut u8 = std::ptr::null_mut();
            let mut buf_len = 0u32;
            assert_eq!((sov.get_buffer)(obj, &mut buf_ptr, &mut buf_len), S_OK);
            assert!(!buf_ptr.is_null());
            assert_eq!(buf_len, 1920);
            let mut is_active = 0i32;
            assert_eq!((sov.is_active)(obj, &mut is_active), S_OK);
            assert_eq!(is_active, 1);
            let mut otype = 99u32;
            assert_eq!((sov.get_audio_object_type)(obj, &mut otype), S_OK);
            assert_eq!(otype, 0);
            assert_eq!((sov.set_position)(obj, 1.0, 2.0, -3.0), S_OK);
            assert_eq!((sov.set_volume)(obj, 0.5), S_OK);
            assert_eq!((sov.set_volume)(obj, f32::NAN), E_INVALIDARG);
            assert_eq!((sov.set_end_of_stream)(obj, 240), S_OK);
            assert_eq!((sov.is_active)(obj, &mut is_active), S_OK);
            assert_eq!(is_active, 0);
            assert_eq!((sov.release)(obj), 0);

            assert_eq!((rsv.end_updating_audio_objects)(stream), S_OK);
            assert_eq!((rsv.stop)(stream), S_OK);
            assert_eq!((rsv.reset)(stream), S_OK);
            assert_eq!((rsv.release)(stream), 0);

            // Start a second stream via base IID and release it directly without Stop().
            let mut base_stream: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (sv.activate_spatial_audio_stream)(
                    sac,
                    &pv,
                    &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE,
                    &mut base_stream,
                ),
                S_OK
            );
            let brsv = vtbl_of::<ISpatialAudioObjectRenderStreamVtbl>(base_stream);
            let mut qi_out: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (brsv.query_interface)(
                    base_stream,
                    &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM,
                    &mut qi_out
                ),
                S_OK
            );
            assert_eq!((brsv.release)(qi_out), 1);
            assert_eq!((brsv.start)(base_stream), S_OK);
            assert_eq!(k.ctx.wait_for_single_object(event_handle, 500), 0);
            assert_eq!((brsv.release)(base_stream), 0);

            assert_eq!((fev.release)(fmt_enum), 0);
            assert_eq!((sv.release)(sac), 0);
            assert_eq!((dv.release)(dev), 0);
            assert_eq!((ev.release)(enum_ptr), 0);
        }
    }
}
