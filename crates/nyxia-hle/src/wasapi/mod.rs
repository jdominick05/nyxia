//! Clean-room headless Windows Core Audio (WASAPI) and Spatial Audio COM HLE.
//!
//! Implemented strictly from public Microsoft Win32 SDK interfaces
//! (`mmdeviceapi.h`, `audioclient.h`, `spatialaudioclient.h`, `propsys.h`).

mod audio_client;
mod factory;
mod helpers;
mod mmdevice;
mod spatial;
mod types;

#[cfg(test)]
mod tests;

pub use self::audio_client::IAudioClientVtbl;
pub(crate) use self::factory::try_co_create_instance;
pub use self::mmdevice::{
    IMMDeviceCollectionVtbl, IMMDeviceEnumeratorVtbl, IMMDeviceVtbl, IPropertyStoreVtbl,
};
pub use self::spatial::{
    IAudioFormatEnumeratorVtbl, ISpatialAudioClientVtbl, ISpatialAudioObjectRenderStreamVtbl,
    ISpatialAudioObjectVtbl,
};
pub use self::types::{
    AUDCLNT_E_UNSUPPORTED_FORMAT, AUDIO_OBJECT_TYPE_BACK_LEFT, AUDIO_OBJECT_TYPE_BACK_RIGHT,
    AUDIO_OBJECT_TYPE_FRONT_CENTER, AUDIO_OBJECT_TYPE_FRONT_LEFT, AUDIO_OBJECT_TYPE_FRONT_RIGHT,
    AUDIO_OBJECT_TYPE_LOW_FREQUENCY, AUDIO_OBJECT_TYPE_SIDE_LEFT, AUDIO_OBJECT_TYPE_SIDE_RIGHT,
    CLASS_E_NOAGGREGATION, CLSID_MM_DEVICE_ENUMERATOR, DEFAULT_BUFFER_FRAMES, DEFAULT_PERIOD_HNS,
    DEFAULT_SAMPLE_RATE, DEVICE_STATE_ACTIVE, E_ACCESSDENIED, E_DATA_FLOW_ALL, E_DATA_FLOW_CAPTURE,
    E_DATA_FLOW_RENDER, E_NOTFOUND, E_OUTOFMEMORY, IID_IAUDIO_CLIENT, IID_IAUDIO_FORMAT_ENUMERATOR,
    IID_IMM_DEVICE, IID_IMM_DEVICE_COLLECTION, IID_IMM_DEVICE_ENUMERATOR, IID_IPROPERTY_STORE,
    IID_ISPATIAL_AUDIO_CLIENT, IID_ISPATIAL_AUDIO_OBJECT, IID_ISPATIAL_AUDIO_OBJECT_BASE,
    IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE,
    IID_IUNKNOWN, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, MAX_DYNAMIC_OBJECT_COUNT, PropVariant,
    PropertyKey, SPATIAL_OBJECT_BUFFER_BYTES, SPTLAUDCLNT_E_STREAM_NOT_AVAILABLE,
    SYNTHETIC_RENDER_DEVICE_ID, SpatialAudioObjectRenderStreamActivationParams, VT_BLOB,
    WaveFormatExtensible,
};

#[cfg(test)]
use std::ffi::c_void;
#[cfg(test)]
use std::sync::Arc;

#[cfg(test)]
use crate::gdk::{E_INVALIDARG, E_NOINTERFACE, E_POINTER, S_OK};
#[cfg(test)]
use crate::kernel::{KernelContext, abi};
#[cfg(test)]
use crate::xaudio2::{WAVE_FORMAT_EXTENSIBLE, WaveFormatEx};

#[cfg(test)]
use self::helpers::{default_stereo_float_extensible, read_utf16_z};
#[cfg(test)]
use self::types::guid;
