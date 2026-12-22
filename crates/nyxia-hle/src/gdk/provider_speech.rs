//! Clean-room offline `XSpeechSynthesizer` provider (`IXSpeechProvider`) matching
//! the public Microsoft GDK `XSpeechSynthesizer.h` contract.

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64};
use std::sync::{LazyLock, Mutex};

use super::common::{
    E_HANDLE, E_INSUFFICIENT_BUFFER, E_INVALIDARG, E_POINTER, IID_XSPEECH_PROVIDER,
    PROVIDER_XSPEECH, S_OK, alloc_provider_token, com_add_ref_count, com_query_interface_multi,
    com_release_obj, remove_provider_token,
};
use crate::dstorage::E_NOTIMPL;

/// Opaque handle to an `XSpeechSynthesizer` instance.
pub type XSpeechSynthesizerHandle = *mut c_void;
/// Opaque handle to an `XSpeechSynthesizer` audio stream.
pub type XSpeechSynthesizerStreamHandle = *mut c_void;

/// `XSpeechSynthesizerVoiceGender` matching the public Microsoft GDK `XSpeechSynthesizer.h` enum (`uint32_t`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XSpeechSynthesizerVoiceGender {
    /// Female voice (`0`).
    Female = 0,
    /// Male voice (`1`).
    Male = 1,
}

/// Clean-room `XSpeechSynthesizerVoiceInformation` matching the public Win64 GDK layout (40 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XSpeechSynthesizerVoiceInformation {
    /// NUL-terminated description based on the voice's attributes (`+0x00`).
    pub description: *const u8,
    /// NUL-terminated human-readable display name (`+0x08`).
    pub display_name: *const u8,
    /// Voice gender (`XSpeechSynthesizerVoiceGender`, `+0x10`).
    pub gender: u32,
    /// NUL-terminated unique voice identifier (`+0x18`).
    pub voice_id: *const u8,
    /// NUL-terminated BCP-47 language tag (e.g., `"en-US"`, `+0x20`).
    pub language: *const u8,
}

/// `XSpeechSynthesizerInstalledVoicesCallback` signature (`extern "win64"`).
pub type XSpeechSynthesizerInstalledVoicesCallback = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        information: *const XSpeechSynthesizerVoiceInformation,
        context: *mut c_void,
    ) -> bool
);

/// Minimal valid 44-byte RIFF/WAVE PCM header (mono, 16-bit, 16 kHz, 0 data bytes).
pub const XSPEECH_SILENT_WAV_BYTES: [u8; 44] = [
    b'R', b'I', b'F', b'F', // ChunkID
    0x24, 0x00, 0x00, 0x00, // ChunkSize = 36 (44 - 8)
    b'W', b'A', b'V', b'E', // Format
    b'f', b'm', b't', b' ', // Subchunk1ID
    0x10, 0x00, 0x00, 0x00, // Subchunk1Size = 16 (PCM)
    0x01, 0x00, // AudioFormat = 1 (PCM)
    0x01, 0x00, // NumChannels = 1 (mono)
    0x80, 0x3E, 0x00, 0x00, // SampleRate = 16000 Hz
    0x00, 0x7D, 0x00, 0x00, // ByteRate = 32000 (16000 * 1 * 2)
    0x02, 0x00, // BlockAlign = 2 (1 * 2)
    0x10, 0x00, // BitsPerSample = 16
    b'd', b'a', b't', b'a', // Subchunk2ID
    0x00, 0x00, 0x00, 0x00, // Subchunk2Size = 0
];

/// Synthetic offline voice description (NUL-terminated).
pub const XSPEECH_SYNTHETIC_VOICE_DESCRIPTION: &[u8] = b"Nyxia Default Voice (Offline)\0";
/// Synthetic offline voice display name (NUL-terminated).
pub const XSPEECH_SYNTHETIC_VOICE_DISPLAY_NAME: &[u8] = b"Nyxia Default Voice\0";
/// Synthetic offline voice identifier (NUL-terminated).
pub const XSPEECH_SYNTHETIC_VOICE_ID: &[u8] = b"nyxia-default-en-US\0";
/// Synthetic offline voice language tag (NUL-terminated).
pub const XSPEECH_SYNTHETIC_VOICE_LANGUAGE: &[u8] = b"en-US\0";

/// COM vtable for the `XSpeechSynthesizer` `QueryApiImpl` provider (22 slots, `0..=21`).
#[repr(C)]
pub struct IXSpeechProviderVtbl {
    /// `IUnknown::QueryInterface` (slot 0, `+0x00`).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1, `+0x08`).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2, `+0x10`).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// Reserved unimplemented slot (slot 3, `+0x18`).
    pub reserved_3: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// Reserved unimplemented slot (slot 4, `+0x20`).
    pub reserved_4: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// Reserved unimplemented slot (slot 5, `+0x28`).
    pub reserved_5: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// Reserved unimplemented slot (slot 6, `+0x30`).
    pub reserved_6: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// Reserved unimplemented slot (slot 7, `+0x38`).
    pub reserved_7: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// `EnumerateInstalledVoices` (slot 8, `+0x40`).
    pub enumerate_installed_voices: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            context: *mut c_void,
            callback: Option<XSpeechSynthesizerInstalledVoicesCallback>,
        ) -> i32
    ),
    /// `Create` (slot 9, `+0x48`).
    pub create: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            synth_out: *mut XSpeechSynthesizerHandle,
        ) -> i32
    ),
    /// `CloseHandle` (slot 10, `+0x50`).
    pub close_handle: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, synth: XSpeechSynthesizerHandle) -> i32
    ),
    /// `SetDefaultVoice` (slot 11, `+0x58`).
    pub set_default_voice: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, synth: XSpeechSynthesizerHandle) -> i32
    ),
    /// `SetCustomVoice` (slot 12, `+0x60`).
    pub set_custom_voice: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            synth: XSpeechSynthesizerHandle,
            voice_id: *const u8,
        ) -> i32
    ),
    /// `CreateStreamFromText` (slot 13, `+0x68`).
    pub create_stream_from_text: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            synth: XSpeechSynthesizerHandle,
            text: *const u8,
            stream_out: *mut XSpeechSynthesizerStreamHandle,
        ) -> i32
    ),
    /// `CloseStreamHandle` (slot 14, `+0x70`).
    pub close_stream_handle: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, stream: XSpeechSynthesizerStreamHandle) -> i32
    ),
    /// `GetStreamDataSize` (slot 15, `+0x78`).
    pub get_stream_data_size: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            stream: XSpeechSynthesizerStreamHandle,
            buffer_size_out: *mut usize,
        ) -> i32
    ),
    /// `GetStreamData` (slot 16, `+0x80`).
    pub get_stream_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            stream: XSpeechSynthesizerStreamHandle,
            buffer_size: usize,
            buffer: *mut u8,
            buffer_used_out: *mut usize,
        ) -> i32
    ),
    /// Reserved unimplemented slot (slot 17, `+0x88`).
    pub reserved_17: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// Reserved unimplemented slot (slot 18, `+0x90`).
    pub reserved_18: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// Reserved unimplemented slot (slot 19, `+0x98`).
    pub reserved_19: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// Reserved unimplemented slot (slot 20, `+0xA0`).
    pub reserved_20: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// `CreateStreamFromSsml` (slot 21, `+0xA8`).
    pub create_stream_from_ssml: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            synth: XSpeechSynthesizerHandle,
            ssml: *const u8,
            stream_out: *mut XSpeechSynthesizerStreamHandle,
        ) -> i32
    ),
}

#[repr(C)]
pub(super) struct XSpeechProviderObject {
    pub(super) lp_vtbl: *const IXSpeechProviderVtbl,
    pub(super) refcount: AtomicU32,
}

static NEXT_SYNTH_TOKEN: AtomicU64 = AtomicU64::new(0x5350_0001);
static SYNTH_TOKENS: LazyLock<Mutex<HashSet<u64>>> = LazyLock::new(|| Mutex::new(HashSet::new()));
static NEXT_STREAM_TOKEN: AtomicU64 = AtomicU64::new(0x5351_0001);
static STREAM_TOKENS: LazyLock<Mutex<HashSet<u64>>> = LazyLock::new(|| Mutex::new(HashSet::new()));

fn is_valid_synth(handle: XSpeechSynthesizerHandle) -> bool {
    let token = handle as usize as u64;
    token != 0
        && SYNTH_TOKENS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&token)
}

fn is_valid_stream(handle: XSpeechSynthesizerStreamHandle) -> bool {
    let token = handle as usize as u64;
    token != 0
        && STREAM_TOKENS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&token)
}

unsafe fn alloc_silent_stream(
    synth: XSpeechSynthesizerHandle,
    input: *const u8,
    stream_out: *mut XSpeechSynthesizerStreamHandle,
) -> i32 {
    if stream_out.is_null() {
        return E_POINTER;
    }
    // SAFETY: `stream_out` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(stream_out, std::ptr::null_mut());
    }
    if !is_valid_synth(synth) {
        return E_HANDLE;
    }
    if input.is_null() {
        return E_INVALIDARG;
    }
    let token = alloc_provider_token(&NEXT_STREAM_TOKEN, &STREAM_TOKENS);
    // SAFETY: `stream_out` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(stream_out, token as usize as XSpeechSynthesizerStreamHandle);
    }
    S_OK
}

nyxia_guest_fn! {
/// `XSpeechSynthesizerEnumerateInstalledVoices(context, callback) -> HRESULT`.
///
/// # Safety
///
/// `callback` (if present) must match [`XSpeechSynthesizerInstalledVoicesCallback`].
pub unsafe extern "win64" fn win64_xspeech_synthesizer_enumerate_installed_voices(
    context: *mut c_void,
    callback: Option<XSpeechSynthesizerInstalledVoicesCallback>,
) -> i32 {
    let Some(cb) = callback else {
        return E_INVALIDARG;
    };
    if !crate::error::may_invoke_guest_callback(cb as usize) {
        return S_OK;
    }
    let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
    let info = XSpeechSynthesizerVoiceInformation {
        description: XSPEECH_SYNTHETIC_VOICE_DESCRIPTION.as_ptr(),
        display_name: XSPEECH_SYNTHETIC_VOICE_DISPLAY_NAME.as_ptr(),
        gender: XSpeechSynthesizerVoiceGender::Female as u32,
        voice_id: XSPEECH_SYNTHETIC_VOICE_ID.as_ptr(),
        language: XSPEECH_SYNTHETIC_VOICE_LANGUAGE.as_ptr(),
    };
    // SAFETY: `cb` is validated as invocable and all string pointers reference `'static` bytes.
    let _ = unsafe { cb(&info, context) };
    S_OK
}
}

nyxia_guest_fn! {
/// `XSpeechSynthesizerCreate(synth_out) -> HRESULT`.
///
/// # Safety
///
/// `synth_out` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xspeech_synthesizer_create(
    synth_out: *mut XSpeechSynthesizerHandle,
) -> i32 {
    if synth_out.is_null() {
        return E_POINTER;
    }
    let token = alloc_provider_token(&NEXT_SYNTH_TOKEN, &SYNTH_TOKENS);
    // SAFETY: `synth_out` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(synth_out, token as usize as XSpeechSynthesizerHandle);
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XSpeechSynthesizerCloseHandle(synth) -> HRESULT`.
pub extern "win64" fn win64_xspeech_synthesizer_close_handle(
    synth: XSpeechSynthesizerHandle,
) -> i32 {
    if remove_provider_token(&SYNTH_TOKENS, synth as usize as u64) {
        S_OK
    } else {
        E_HANDLE
    }
}
}

nyxia_guest_fn! {
/// `XSpeechSynthesizerSetDefaultVoice(synth) -> HRESULT`.
pub extern "win64" fn win64_xspeech_synthesizer_set_default_voice(
    synth: XSpeechSynthesizerHandle,
) -> i32 {
    if is_valid_synth(synth) {
        S_OK
    } else {
        E_HANDLE
    }
}
}

nyxia_guest_fn! {
/// `XSpeechSynthesizerSetCustomVoice(synth, voice_id) -> HRESULT`.
///
/// # Safety
///
/// `voice_id` (if non-null) must point to at least one readable byte (NUL-terminated string).
pub unsafe extern "win64" fn win64_xspeech_synthesizer_set_custom_voice(
    synth: XSpeechSynthesizerHandle,
    voice_id: *const u8,
) -> i32 {
    if !is_valid_synth(synth) {
        return E_HANDLE;
    }
    if voice_id.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: caller guarantees `voice_id` is readable when non-null.
    if unsafe { *voice_id } == 0 {
        return E_INVALIDARG;
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XSpeechSynthesizerCreateStreamFromText(synth, text, stream_out) -> HRESULT`.
///
/// # Safety
///
/// `stream_out` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xspeech_synthesizer_create_stream_from_text(
    synth: XSpeechSynthesizerHandle,
    text: *const u8,
    stream_out: *mut XSpeechSynthesizerStreamHandle,
) -> i32 {
    // SAFETY: delegates validation and silent WAV stream allocation.
    unsafe { alloc_silent_stream(synth, text, stream_out) }
}
}

nyxia_guest_fn! {
/// `XSpeechSynthesizerCloseStreamHandle(stream) -> HRESULT`.
pub extern "win64" fn win64_xspeech_synthesizer_close_stream_handle(
    stream: XSpeechSynthesizerStreamHandle,
) -> i32 {
    if remove_provider_token(&STREAM_TOKENS, stream as usize as u64) {
        S_OK
    } else {
        E_HANDLE
    }
}
}

nyxia_guest_fn! {
/// `XSpeechSynthesizerGetStreamDataSize(stream, buffer_size_out) -> HRESULT`.
///
/// # Safety
///
/// `buffer_size_out` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xspeech_synthesizer_get_stream_data_size(
    stream: XSpeechSynthesizerStreamHandle,
    buffer_size_out: *mut usize,
) -> i32 {
    if buffer_size_out.is_null() {
        return E_POINTER;
    }
    // SAFETY: `buffer_size_out` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(buffer_size_out, 0);
    }
    if !is_valid_stream(stream) {
        return E_HANDLE;
    }
    // SAFETY: `buffer_size_out` is non-null and writable.
    unsafe {
        std::ptr::write_unaligned(buffer_size_out, XSPEECH_SILENT_WAV_BYTES.len());
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XSpeechSynthesizerGetStreamData(stream, buffer_size, buffer, buffer_used_out) -> HRESULT`.
///
/// # Safety
///
/// `buffer` (if non-null) must be writable for `buffer_size` bytes, and
/// `buffer_used_out` (if non-null) must be writable.
pub unsafe extern "win64" fn win64_xspeech_synthesizer_get_stream_data(
    stream: XSpeechSynthesizerStreamHandle,
    buffer_size: usize,
    buffer: *mut u8,
    buffer_used_out: *mut usize,
) -> i32 {
    if !is_valid_stream(stream) {
        if !buffer_used_out.is_null() {
            // SAFETY: `buffer_used_out` is non-null and writable.
            unsafe {
                std::ptr::write_unaligned(buffer_used_out, 0);
            }
        }
        return E_HANDLE;
    }
    if !buffer_used_out.is_null() {
        // SAFETY: `buffer_used_out` is non-null and writable.
        unsafe {
            std::ptr::write_unaligned(buffer_used_out, XSPEECH_SILENT_WAV_BYTES.len());
        }
    }
    if buffer.is_null() || buffer_size < XSPEECH_SILENT_WAV_BYTES.len() {
        return E_INSUFFICIENT_BUFFER;
    }
    // SAFETY: `buffer` is non-null with capacity >= `XSPEECH_SILENT_WAV_BYTES.len()`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            XSPEECH_SILENT_WAV_BYTES.as_ptr(),
            buffer,
            XSPEECH_SILENT_WAV_BYTES.len(),
        );
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XSpeechSynthesizerCreateStreamFromSsml(synth, ssml, stream_out) -> HRESULT`.
///
/// # Safety
///
/// `stream_out` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xspeech_synthesizer_create_stream_from_ssml(
    synth: XSpeechSynthesizerHandle,
    ssml: *const u8,
    stream_out: *mut XSpeechSynthesizerStreamHandle,
) -> i32 {
    // SAFETY: delegates validation and silent WAV stream allocation.
    unsafe { alloc_silent_stream(synth, ssml, stream_out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xspeech_provider_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    // SAFETY: `ppv` is non-null and writable.
    unsafe {
        *ppv = std::ptr::null_mut();
    }
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `this` points to a live `XSpeechProviderObject`.
    let obj = unsafe { &*(this as *const XSpeechProviderObject) };
    // SAFETY: `ppv` and `riid` are validated inside `com_query_interface_multi`.
    unsafe {
        com_query_interface_multi(
            this,
            &obj.refcount,
            &[IID_XSPEECH_PROVIDER, PROVIDER_XSPEECH],
            riid,
            ppv,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xspeech_provider_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` points to a live `XSpeechProviderObject`.
    let obj = unsafe { &*(this as *const XSpeechProviderObject) };
    com_add_ref_count(&obj.refcount)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xspeech_provider_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = this as *mut XSpeechProviderObject;
    // SAFETY: `obj` points to a live `XSpeechProviderObject`.
    let refcount_ptr = unsafe { std::ptr::addr_of!((*obj).refcount) };
    // SAFETY: `obj` was allocated as `Box<XSpeechProviderObject>`.
    unsafe { com_release_obj(obj, refcount_ptr) }
}
}

macro_rules! xspeech_unimpl_slot {
    ($fn_name:ident, $label:expr) => {
        nyxia_guest_fn! {
            unsafe extern "win64" fn $fn_name(_this: *mut c_void) -> i32 {
                if crate::trace::hle_trace_stderr_enabled()
                    && crate::trace::should_trace_capped(
                        crate::trace::HleTraceCategory::GdkProviderUnimpl,
                    )
                {
                    crate::trace::record_hle_call($label);
                }
                E_NOTIMPL
            }
        }
    };
}

xspeech_unimpl_slot!(
    xspeech_provider_reserved_3,
    "IXSpeechProvider::Slot3() -> E_NOTIMPL"
);
xspeech_unimpl_slot!(
    xspeech_provider_reserved_4,
    "IXSpeechProvider::Slot4() -> E_NOTIMPL"
);
xspeech_unimpl_slot!(
    xspeech_provider_reserved_5,
    "IXSpeechProvider::Slot5() -> E_NOTIMPL"
);
xspeech_unimpl_slot!(
    xspeech_provider_reserved_6,
    "IXSpeechProvider::Slot6() -> E_NOTIMPL"
);
xspeech_unimpl_slot!(
    xspeech_provider_reserved_7,
    "IXSpeechProvider::Slot7() -> E_NOTIMPL"
);
xspeech_unimpl_slot!(
    xspeech_provider_reserved_17,
    "IXSpeechProvider::Slot17() -> E_NOTIMPL"
);
xspeech_unimpl_slot!(
    xspeech_provider_reserved_18,
    "IXSpeechProvider::Slot18() -> E_NOTIMPL"
);
xspeech_unimpl_slot!(
    xspeech_provider_reserved_19,
    "IXSpeechProvider::Slot19() -> E_NOTIMPL"
);
xspeech_unimpl_slot!(
    xspeech_provider_reserved_20,
    "IXSpeechProvider::Slot20() -> E_NOTIMPL"
);

nyxia_guest_fn! {
unsafe extern "win64" fn xspeech_provider_enumerate_installed_voices(
    this: *mut c_void,
    context: *mut c_void,
    callback: Option<XSpeechSynthesizerInstalledVoicesCallback>,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xspeech_synthesizer_enumerate_installed_voices`.
    unsafe { win64_xspeech_synthesizer_enumerate_installed_voices(context, callback) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xspeech_provider_create(
    this: *mut c_void,
    synth_out: *mut XSpeechSynthesizerHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xspeech_synthesizer_create`.
    unsafe { win64_xspeech_synthesizer_create(synth_out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xspeech_provider_close_handle(
    this: *mut c_void,
    synth: XSpeechSynthesizerHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    win64_xspeech_synthesizer_close_handle(synth)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xspeech_provider_set_default_voice(
    this: *mut c_void,
    synth: XSpeechSynthesizerHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    win64_xspeech_synthesizer_set_default_voice(synth)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xspeech_provider_set_custom_voice(
    this: *mut c_void,
    synth: XSpeechSynthesizerHandle,
    voice_id: *const u8,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xspeech_synthesizer_set_custom_voice`.
    unsafe { win64_xspeech_synthesizer_set_custom_voice(synth, voice_id) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xspeech_provider_create_stream_from_text(
    this: *mut c_void,
    synth: XSpeechSynthesizerHandle,
    text: *const u8,
    stream_out: *mut XSpeechSynthesizerStreamHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xspeech_synthesizer_create_stream_from_text`.
    unsafe { win64_xspeech_synthesizer_create_stream_from_text(synth, text, stream_out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xspeech_provider_close_stream_handle(
    this: *mut c_void,
    stream: XSpeechSynthesizerStreamHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    win64_xspeech_synthesizer_close_stream_handle(stream)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xspeech_provider_get_stream_data_size(
    this: *mut c_void,
    stream: XSpeechSynthesizerStreamHandle,
    buffer_size_out: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xspeech_synthesizer_get_stream_data_size`.
    unsafe { win64_xspeech_synthesizer_get_stream_data_size(stream, buffer_size_out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xspeech_provider_get_stream_data(
    this: *mut c_void,
    stream: XSpeechSynthesizerStreamHandle,
    buffer_size: usize,
    buffer: *mut u8,
    buffer_used_out: *mut usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xspeech_synthesizer_get_stream_data`.
    unsafe {
        win64_xspeech_synthesizer_get_stream_data(stream, buffer_size, buffer, buffer_used_out)
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xspeech_provider_create_stream_from_ssml(
    this: *mut c_void,
    synth: XSpeechSynthesizerHandle,
    ssml: *const u8,
    stream_out: *mut XSpeechSynthesizerStreamHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xspeech_synthesizer_create_stream_from_ssml`.
    unsafe { win64_xspeech_synthesizer_create_stream_from_ssml(synth, ssml, stream_out) }
}
}

pub(super) fn xspeech_provider_vtbl() -> &'static IXSpeechProviderVtbl {
    static VTBL: LazyLock<IXSpeechProviderVtbl> = LazyLock::new(|| {
        let mut v = IXSpeechProviderVtbl {
            query_interface: xspeech_provider_query_interface,
            add_ref: xspeech_provider_add_ref,
            release: xspeech_provider_release,
            reserved_3: xspeech_provider_reserved_3,
            reserved_4: xspeech_provider_reserved_4,
            reserved_5: xspeech_provider_reserved_5,
            reserved_6: xspeech_provider_reserved_6,
            reserved_7: xspeech_provider_reserved_7,
            enumerate_installed_voices: xspeech_provider_enumerate_installed_voices,
            create: xspeech_provider_create,
            close_handle: xspeech_provider_close_handle,
            set_default_voice: xspeech_provider_set_default_voice,
            set_custom_voice: xspeech_provider_set_custom_voice,
            create_stream_from_text: xspeech_provider_create_stream_from_text,
            close_stream_handle: xspeech_provider_close_stream_handle,
            get_stream_data_size: xspeech_provider_get_stream_data_size,
            get_stream_data: xspeech_provider_get_stream_data,
            reserved_17: xspeech_provider_reserved_17,
            reserved_18: xspeech_provider_reserved_18,
            reserved_19: xspeech_provider_reserved_19,
            reserved_20: xspeech_provider_reserved_20,
            create_stream_from_ssml: xspeech_provider_create_stream_from_ssml,
        };
        // SAFETY: `IXSpeechProviderVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    });
    &VTBL
}
