use std::ffi::c_void;

use crate::win32_extra::GUID;
use crate::xaudio2::WaveFormatEx;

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

pub(super) const fn guid(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> GUID {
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
