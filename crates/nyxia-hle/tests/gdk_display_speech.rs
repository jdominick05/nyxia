use std::ffi::{CStr, CString, c_void};
use std::mem::{offset_of, size_of};

use nyxia_hle::ExportRegistry;
use nyxia_hle::dstorage::{E_NOTIMPL, IID_IUNKNOWN};
use nyxia_hle::gdk::{
    E_HANDLE, E_INSUFFICIENT_BUFFER, E_INVALIDARG, E_NOINTERFACE, E_POINTER, IID_XDISPLAY_PROVIDER,
    IID_XSPEECH_PROVIDER, IXDisplayProviderVtbl, IXSpeechProviderVtbl, PROVIDER_XDISPLAY,
    PROVIDER_XSPEECH, S_OK, XAsyncBlock, XDisplayHdrModeInfo, XDisplayHdrModePreference,
    XDisplayHdrModeResult, XDisplayTimeoutDeferralHandle, XGameSaveContainerHandle,
    XGameSaveProviderHandle, XGameSaveUpdateHandle, XSPEECH_SILENT_WAV_BYTES,
    XSpeechSynthesizerHandle, XSpeechSynthesizerStreamHandle, XSpeechSynthesizerVoiceGender,
    XSpeechSynthesizerVoiceInformation, XUserHandle, register_gdk_exports, win64_query_api_impl,
    win64_xdisplay_acquire_timeout_deferral, win64_xdisplay_close_timeout_deferral_handle,
    win64_xdisplay_try_enable_hdr_mode, win64_xgame_save_close_container,
    win64_xgame_save_close_provider, win64_xgame_save_close_update,
    win64_xgame_save_create_container, win64_xgame_save_create_update,
    win64_xgame_save_enumerate_container_info, win64_xgame_save_enumerate_container_info_by_name,
    win64_xgame_save_initialize_provider_async, win64_xgame_save_initialize_provider_result,
    win64_xgame_save_read_blob_data, win64_xgame_save_read_blob_data_async,
    win64_xgame_save_read_blob_data_result, win64_xgame_save_submit_blob_write,
    win64_xgame_save_submit_update, win64_xgame_save_submit_update_async,
    win64_xgame_save_submit_update_result, win64_xspeech_synthesizer_close_handle,
    win64_xspeech_synthesizer_close_stream_handle, win64_xspeech_synthesizer_create,
    win64_xspeech_synthesizer_create_stream_from_ssml,
    win64_xspeech_synthesizer_create_stream_from_text,
    win64_xspeech_synthesizer_enumerate_installed_voices,
    win64_xspeech_synthesizer_get_stream_data, win64_xspeech_synthesizer_get_stream_data_size,
    win64_xspeech_synthesizer_set_custom_voice, win64_xspeech_synthesizer_set_default_voice,
    win64_xuser_add_async, win64_xuser_add_result, win64_xuser_close_handle,
};
use nyxia_hle::nyxia_guest_fn;
use nyxia_hle::pe::ImportSymbol;

#[repr(C)]
struct ComObject<V> {
    lp_vtbl: *const V,
}

fn unknown_guid() -> [u8; 16] {
    [
        0x78, 0x56, 0x34, 0x12, 0xBC, 0x9A, 0xF0, 0xDE, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x88,
    ]
}

fn assert_valid_silent_wav(bytes: &[u8]) {
    assert_eq!(bytes.len(), 44);
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 36);
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(&bytes[12..16], b"fmt ");
    assert_eq!(u32::from_le_bytes(bytes[16..20].try_into().unwrap()), 16);
    assert_eq!(u16::from_le_bytes(bytes[20..22].try_into().unwrap()), 1);
    assert_eq!(u16::from_le_bytes(bytes[22..24].try_into().unwrap()), 1);
    assert_eq!(&bytes[36..40], b"data");
    assert_eq!(u32::from_le_bytes(bytes[40..44].try_into().unwrap()), 0);
}

#[derive(Default)]
struct CapturedVoices {
    voices: Vec<(String, String, u32, String, String)>,
}

nyxia_guest_fn! {
unsafe extern "win64" fn capture_voice_cb(
    info: *const XSpeechSynthesizerVoiceInformation,
    context: *mut c_void,
) -> bool {
    let state = unsafe { &mut *(context as *mut CapturedVoices) };
    let info = unsafe { &*info };
    let desc = unsafe { CStr::from_ptr(info.description as *const _) }
        .to_string_lossy()
        .into_owned();
    let display = unsafe { CStr::from_ptr(info.display_name as *const _) }
        .to_string_lossy()
        .into_owned();
    let voice_id = unsafe { CStr::from_ptr(info.voice_id as *const _) }
        .to_string_lossy()
        .into_owned();
    let lang = unsafe { CStr::from_ptr(info.language as *const _) }
        .to_string_lossy()
        .into_owned();
    state
        .voices
        .push((desc, display, info.gender, voice_id, lang));
    true
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn noop_container_cb(
    _info: *const nyxia_hle::gdk::XGameSaveContainerInfo,
    _context: *mut c_void,
) -> bool {
    true
}
}

#[test]
fn display_and_speech_abi_layouts_and_vtable_offsets() {
    assert_eq!(XDisplayHdrModePreference::PreferHdr as u32, 0);
    assert_eq!(XDisplayHdrModePreference::PreferRefreshRate as u32, 1);
    assert_eq!(XDisplayHdrModeResult::Unknown as u32, 0);
    assert_eq!(XDisplayHdrModeResult::Enabled as u32, 1);
    assert_eq!(XDisplayHdrModeResult::Disabled as u32, 2);

    assert_eq!(size_of::<XDisplayHdrModeInfo>(), 12);
    assert_eq!(offset_of!(XDisplayHdrModeInfo, min_tone_map_luminance), 0);
    assert_eq!(offset_of!(XDisplayHdrModeInfo, max_tone_map_luminance), 4);
    assert_eq!(
        offset_of!(XDisplayHdrModeInfo, max_full_frame_tone_map_luminance),
        8
    );

    assert_eq!(size_of::<IXDisplayProviderVtbl>(), 8 * size_of::<usize>());
    assert_eq!(offset_of!(IXDisplayProviderVtbl, query_interface), 0x00);
    assert_eq!(offset_of!(IXDisplayProviderVtbl, add_ref), 0x08);
    assert_eq!(offset_of!(IXDisplayProviderVtbl, release), 0x10);
    assert_eq!(
        offset_of!(IXDisplayProviderVtbl, acquire_timeout_deferral),
        0x18
    );
    assert_eq!(offset_of!(IXDisplayProviderVtbl, try_enable_hdr_mode), 0x20);
    assert_eq!(
        offset_of!(IXDisplayProviderVtbl, close_timeout_deferral_handle),
        0x28
    );
    assert_eq!(offset_of!(IXDisplayProviderVtbl, reserved_6), 0x30);
    assert_eq!(offset_of!(IXDisplayProviderVtbl, reserved_7), 0x38);

    assert_eq!(XSpeechSynthesizerVoiceGender::Female as u32, 0);
    assert_eq!(XSpeechSynthesizerVoiceGender::Male as u32, 1);

    assert_eq!(size_of::<XSpeechSynthesizerVoiceInformation>(), 40);
    assert_eq!(
        offset_of!(XSpeechSynthesizerVoiceInformation, description),
        0x00
    );
    assert_eq!(
        offset_of!(XSpeechSynthesizerVoiceInformation, display_name),
        0x08
    );
    assert_eq!(offset_of!(XSpeechSynthesizerVoiceInformation, gender), 0x10);
    assert_eq!(
        offset_of!(XSpeechSynthesizerVoiceInformation, voice_id),
        0x18
    );
    assert_eq!(
        offset_of!(XSpeechSynthesizerVoiceInformation, language),
        0x20
    );

    assert_eq!(size_of::<IXSpeechProviderVtbl>(), 22 * size_of::<usize>());
    assert_eq!(offset_of!(IXSpeechProviderVtbl, query_interface), 0x00);
    assert_eq!(offset_of!(IXSpeechProviderVtbl, add_ref), 0x08);
    assert_eq!(offset_of!(IXSpeechProviderVtbl, release), 0x10);
    assert_eq!(offset_of!(IXSpeechProviderVtbl, reserved_3), 0x18);
    assert_eq!(offset_of!(IXSpeechProviderVtbl, reserved_7), 0x38);
    assert_eq!(
        offset_of!(IXSpeechProviderVtbl, enumerate_installed_voices),
        0x40
    );
    assert_eq!(offset_of!(IXSpeechProviderVtbl, create), 0x48);
    assert_eq!(offset_of!(IXSpeechProviderVtbl, close_handle), 0x50);
    assert_eq!(offset_of!(IXSpeechProviderVtbl, set_default_voice), 0x58);
    assert_eq!(offset_of!(IXSpeechProviderVtbl, set_custom_voice), 0x60);
    assert_eq!(
        offset_of!(IXSpeechProviderVtbl, create_stream_from_text),
        0x68
    );
    assert_eq!(offset_of!(IXSpeechProviderVtbl, close_stream_handle), 0x70);
    assert_eq!(offset_of!(IXSpeechProviderVtbl, get_stream_data_size), 0x78);
    assert_eq!(offset_of!(IXSpeechProviderVtbl, get_stream_data), 0x80);
    assert_eq!(offset_of!(IXSpeechProviderVtbl, reserved_17), 0x88);
    assert_eq!(offset_of!(IXSpeechProviderVtbl, reserved_20), 0xA0);
    assert_eq!(
        offset_of!(IXSpeechProviderVtbl, create_stream_from_ssml),
        0xA8
    );
}

#[test]
fn display_and_speech_exports_are_registered() {
    let mut reg = ExportRegistry::new();
    register_gdk_exports(&mut reg);

    let names = [
        "XDisplayAcquireTimeoutDeferral",
        "XDisplayTryEnableHdrMode",
        "XDisplayCloseTimeoutDeferralHandle",
        "XSpeechSynthesizerEnumerateInstalledVoices",
        "XSpeechSynthesizerCreate",
        "XSpeechSynthesizerCloseHandle",
        "XSpeechSynthesizerSetDefaultVoice",
        "XSpeechSynthesizerSetCustomVoice",
        "XSpeechSynthesizerCreateStreamFromText",
        "XSpeechSynthesizerCloseStreamHandle",
        "XSpeechSynthesizerGetStreamDataSize",
        "XSpeechSynthesizerGetStreamData",
        "XSpeechSynthesizerCreateStreamFromSsml",
    ];
    for name in names {
        let sym = ImportSymbol::Name {
            hint: 0,
            name: name.to_string(),
        };
        assert!(
            reg.resolve("xgameruntime", &sym).is_some(),
            "missing xgameruntime export {name}"
        );
        assert!(
            reg.resolve("xgameplatform", &sym).is_some(),
            "missing xgameplatform alias export {name}"
        );
    }
}

#[test]
fn xdisplay_provider_qi_refcount_and_methods() {
    for iid in [IID_XDISPLAY_PROVIDER, PROVIDER_XDISPLAY, IID_IUNKNOWN] {
        let mut obj: *mut c_void = std::ptr::null_mut();
        let hr = unsafe { win64_query_api_impl(&PROVIDER_XDISPLAY, &iid, &mut obj) };
        assert_eq!(hr, S_OK);
        assert!(!obj.is_null());

        let vtbl = unsafe { &*(*(obj as *const ComObject<IXDisplayProviderVtbl>)).lp_vtbl };

        let mut qi_out = 0x1234usize as *mut c_void;
        let bogus = unknown_guid();
        assert_eq!(
            unsafe { (vtbl.query_interface)(obj, bogus.as_ptr(), &mut qi_out) },
            E_NOINTERFACE
        );
        assert!(qi_out.is_null());
        assert_eq!(
            unsafe {
                (vtbl.query_interface)(obj, IID_XDISPLAY_PROVIDER.as_ptr(), std::ptr::null_mut())
            },
            E_POINTER
        );
        assert_eq!(
            unsafe {
                (vtbl.query_interface)(
                    std::ptr::null_mut(),
                    IID_XDISPLAY_PROVIDER.as_ptr(),
                    &mut qi_out,
                )
            },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe { (vtbl.query_interface)(obj, IID_XDISPLAY_PROVIDER.as_ptr(), &mut qi_out) },
            S_OK
        );
        assert_eq!(qi_out, obj);

        let mut h1: XDisplayTimeoutDeferralHandle = std::ptr::null_mut();
        let mut h2: XDisplayTimeoutDeferralHandle = std::ptr::null_mut();
        assert_eq!(
            unsafe { (vtbl.acquire_timeout_deferral)(std::ptr::null_mut(), &mut h1) },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe { (vtbl.acquire_timeout_deferral)(obj, std::ptr::null_mut()) },
            E_POINTER
        );
        assert_eq!(
            unsafe { (vtbl.acquire_timeout_deferral)(obj, &mut h1) },
            S_OK
        );
        assert_eq!(
            unsafe { (vtbl.acquire_timeout_deferral)(obj, &mut h2) },
            S_OK
        );
        assert!(!h1.is_null());
        assert!(!h2.is_null());
        assert_ne!(h1, h2);

        let mut hdr_info = XDisplayHdrModeInfo {
            min_tone_map_luminance: 1.0,
            max_tone_map_luminance: 1000.0,
            max_full_frame_tone_map_luminance: 400.0,
        };
        assert_eq!(
            unsafe {
                (vtbl.try_enable_hdr_mode)(
                    std::ptr::null_mut(),
                    XDisplayHdrModePreference::PreferHdr as u32,
                    &mut hdr_info,
                )
            },
            XDisplayHdrModeResult::Unknown as u32
        );
        assert_eq!(hdr_info, XDisplayHdrModeInfo::default());

        hdr_info.max_tone_map_luminance = 500.0;
        assert_eq!(
            unsafe {
                (vtbl.try_enable_hdr_mode)(
                    obj,
                    XDisplayHdrModePreference::PreferHdr as u32,
                    &mut hdr_info,
                )
            },
            XDisplayHdrModeResult::Disabled as u32
        );
        assert_eq!(hdr_info, XDisplayHdrModeInfo::default());
        assert_eq!(
            unsafe {
                (vtbl.try_enable_hdr_mode)(
                    obj,
                    XDisplayHdrModePreference::PreferRefreshRate as u32,
                    std::ptr::null_mut(),
                )
            },
            XDisplayHdrModeResult::Disabled as u32
        );

        unsafe {
            (vtbl.close_timeout_deferral_handle)(std::ptr::null_mut(), h1);
            (vtbl.close_timeout_deferral_handle)(obj, h1);
            (vtbl.close_timeout_deferral_handle)(obj, h1);
            (vtbl.close_timeout_deferral_handle)(obj, h2);
            (vtbl.close_timeout_deferral_handle)(obj, std::ptr::null_mut());
            assert_eq!((vtbl.reserved_6)(obj), E_NOTIMPL);
            assert_eq!((vtbl.reserved_7)(obj), E_NOTIMPL);
        }

        assert_eq!(unsafe { (vtbl.add_ref)(obj) }, 3);
        assert_eq!(unsafe { (vtbl.release)(qi_out) }, 2);
        assert_eq!(unsafe { (vtbl.release)(obj) }, 1);
        assert_eq!(unsafe { (vtbl.release)(obj) }, 0);
    }

    // Flat export smoke check.
    let mut handle: XDisplayTimeoutDeferralHandle = std::ptr::null_mut();
    let mut info = XDisplayHdrModeInfo {
        min_tone_map_luminance: 0.5,
        max_tone_map_luminance: 800.0,
        max_full_frame_tone_map_luminance: 200.0,
    };
    unsafe {
        assert_eq!(win64_xdisplay_acquire_timeout_deferral(&mut handle), S_OK);
        assert!(!handle.is_null());
        assert_eq!(
            win64_xdisplay_try_enable_hdr_mode(
                XDisplayHdrModePreference::PreferHdr as u32,
                &mut info,
            ),
            XDisplayHdrModeResult::Disabled as u32
        );
        assert_eq!(info, XDisplayHdrModeInfo::default());
        win64_xdisplay_close_timeout_deferral_handle(handle);
    }
}

#[test]
fn xspeech_provider_qi_refcount_voices_and_silent_wav_streams() {
    assert_valid_silent_wav(&XSPEECH_SILENT_WAV_BYTES);

    for iid in [IID_XSPEECH_PROVIDER, PROVIDER_XSPEECH, IID_IUNKNOWN] {
        let mut obj: *mut c_void = std::ptr::null_mut();
        let hr = unsafe { win64_query_api_impl(&PROVIDER_XSPEECH, &iid, &mut obj) };
        assert_eq!(hr, S_OK);
        assert!(!obj.is_null());

        let vtbl = unsafe { &*(*(obj as *const ComObject<IXSpeechProviderVtbl>)).lp_vtbl };

        let mut qi_out = 0xDEADusize as *mut c_void;
        let bogus = unknown_guid();
        assert_eq!(
            unsafe { (vtbl.query_interface)(obj, bogus.as_ptr(), &mut qi_out) },
            E_NOINTERFACE
        );
        assert!(qi_out.is_null());
        assert_eq!(
            unsafe { (vtbl.query_interface)(obj, IID_XSPEECH_PROVIDER.as_ptr(), &mut qi_out) },
            S_OK
        );
        assert_eq!(qi_out, obj);

        // Reserved unimplemented slots return E_NOTIMPL.
        unsafe {
            assert_eq!((vtbl.reserved_3)(obj), E_NOTIMPL);
            assert_eq!((vtbl.reserved_4)(obj), E_NOTIMPL);
            assert_eq!((vtbl.reserved_5)(obj), E_NOTIMPL);
            assert_eq!((vtbl.reserved_6)(obj), E_NOTIMPL);
            assert_eq!((vtbl.reserved_7)(obj), E_NOTIMPL);
            assert_eq!((vtbl.reserved_17)(obj), E_NOTIMPL);
            assert_eq!((vtbl.reserved_18)(obj), E_NOTIMPL);
            assert_eq!((vtbl.reserved_19)(obj), E_NOTIMPL);
            assert_eq!((vtbl.reserved_20)(obj), E_NOTIMPL);
        }

        // EnumerateInstalledVoices.
        let mut captured = CapturedVoices::default();
        assert_eq!(
            unsafe {
                (vtbl.enumerate_installed_voices)(obj, &mut captured as *mut _ as *mut c_void, None)
            },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe {
                (vtbl.enumerate_installed_voices)(
                    obj,
                    &mut captured as *mut _ as *mut c_void,
                    Some(capture_voice_cb),
                )
            },
            S_OK
        );
        assert_eq!(captured.voices.len(), 1);
        assert_eq!(captured.voices[0].1, "Nyxia Default Voice");
        assert_eq!(
            captured.voices[0].2,
            XSpeechSynthesizerVoiceGender::Female as u32
        );
        assert_eq!(captured.voices[0].3, "nyxia-default-en-US");
        assert_eq!(captured.voices[0].4, "en-US");

        // Create, voice selection, text & SSML streams.
        let mut synth: XSpeechSynthesizerHandle = std::ptr::null_mut();
        assert_eq!(
            unsafe { (vtbl.create)(std::ptr::null_mut(), &mut synth) },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe { (vtbl.create)(obj, std::ptr::null_mut()) },
            E_POINTER
        );
        assert_eq!(unsafe { (vtbl.create)(obj, &mut synth) }, S_OK);
        assert!(!synth.is_null());

        assert_eq!(
            unsafe { (vtbl.set_default_voice)(obj, std::ptr::null_mut()) },
            E_HANDLE
        );
        assert_eq!(unsafe { (vtbl.set_default_voice)(obj, synth) }, S_OK);

        let voice_id = CString::new("nyxia-default-en-US").unwrap();
        let empty = CString::new("").unwrap();
        assert_eq!(
            unsafe { (vtbl.set_custom_voice)(obj, std::ptr::null_mut(), voice_id.as_ptr() as _) },
            E_HANDLE
        );
        assert_eq!(
            unsafe { (vtbl.set_custom_voice)(obj, synth, std::ptr::null()) },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe { (vtbl.set_custom_voice)(obj, synth, empty.as_ptr() as _) },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe { (vtbl.set_custom_voice)(obj, synth, voice_id.as_ptr() as _) },
            S_OK
        );

        let text = CString::new("Hello").unwrap();
        let ssml = CString::new("<speak>Hello</speak>").unwrap();
        let mut text_stream: XSpeechSynthesizerStreamHandle = std::ptr::null_mut();
        let mut ssml_stream: XSpeechSynthesizerStreamHandle = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (vtbl.create_stream_from_text)(obj, synth, text.as_ptr() as _, std::ptr::null_mut())
            },
            E_POINTER
        );
        assert_eq!(
            unsafe {
                (vtbl.create_stream_from_text)(
                    obj,
                    std::ptr::null_mut(),
                    text.as_ptr() as _,
                    &mut text_stream,
                )
            },
            E_HANDLE
        );
        assert_eq!(
            unsafe {
                (vtbl.create_stream_from_text)(obj, synth, std::ptr::null(), &mut text_stream)
            },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe {
                (vtbl.create_stream_from_text)(obj, synth, text.as_ptr() as _, &mut text_stream)
            },
            S_OK
        );
        assert_eq!(
            unsafe {
                (vtbl.create_stream_from_ssml)(obj, synth, ssml.as_ptr() as _, &mut ssml_stream)
            },
            S_OK
        );
        assert!(!text_stream.is_null());
        assert!(!ssml_stream.is_null());
        assert_ne!(text_stream, ssml_stream);

        // Cross-handle rejection.
        assert_eq!(unsafe { (vtbl.close_handle)(obj, text_stream) }, E_HANDLE);
        assert_eq!(unsafe { (vtbl.close_stream_handle)(obj, synth) }, E_HANDLE);

        for stream in [text_stream, ssml_stream] {
            let mut size = 0usize;
            assert_eq!(
                unsafe { (vtbl.get_stream_data_size)(obj, stream, std::ptr::null_mut()) },
                E_POINTER
            );
            assert_eq!(
                unsafe { (vtbl.get_stream_data_size)(obj, stream, &mut size) },
                S_OK
            );
            assert_eq!(size, 44);

            let mut small = [0xAAu8; 16];
            let mut used = 0usize;
            assert_eq!(
                unsafe {
                    (vtbl.get_stream_data)(obj, stream, small.len(), small.as_mut_ptr(), &mut used)
                },
                E_INSUFFICIENT_BUFFER
            );
            assert_eq!(used, 44);
            assert_eq!(small, [0xAAu8; 16]);

            let mut buf = [0u8; 64];
            used = 0;
            assert_eq!(
                unsafe {
                    (vtbl.get_stream_data)(obj, stream, buf.len(), buf.as_mut_ptr(), &mut used)
                },
                S_OK
            );
            assert_eq!(used, 44);
            assert_valid_silent_wav(&buf[..used]);
            assert_eq!(&buf[..used], &XSPEECH_SILENT_WAV_BYTES);

            assert_eq!(unsafe { (vtbl.close_stream_handle)(obj, stream) }, S_OK);
            assert_eq!(unsafe { (vtbl.close_stream_handle)(obj, stream) }, E_HANDLE);

            used = 99;
            assert_eq!(
                unsafe {
                    (vtbl.get_stream_data)(obj, stream, buf.len(), buf.as_mut_ptr(), &mut used)
                },
                E_HANDLE
            );
            assert_eq!(used, 0);
            assert_eq!(
                unsafe { (vtbl.get_stream_data_size)(obj, stream, &mut size) },
                E_HANDLE
            );
        }

        assert_eq!(unsafe { (vtbl.close_handle)(obj, synth) }, S_OK);
        assert_eq!(unsafe { (vtbl.close_handle)(obj, synth) }, E_HANDLE);

        assert_eq!(unsafe { (vtbl.add_ref)(obj) }, 3);
        assert_eq!(unsafe { (vtbl.release)(qi_out) }, 2);
        assert_eq!(unsafe { (vtbl.release)(obj) }, 1);
        assert_eq!(unsafe { (vtbl.release)(obj) }, 0);
    }

    // Flat exports smoke check.
    let mut captured = CapturedVoices::default();
    let mut synth: XSpeechSynthesizerHandle = std::ptr::null_mut();
    let mut stream: XSpeechSynthesizerStreamHandle = std::ptr::null_mut();
    let mut size = 0usize;
    let mut used = 0usize;
    let mut wav = [0u8; 44];
    let text = CString::new("hi").unwrap();
    let ssml = CString::new("<speak>hi</speak>").unwrap();
    let voice_id = CString::new("nyxia-default-en-US").unwrap();
    unsafe {
        assert_eq!(
            win64_xspeech_synthesizer_enumerate_installed_voices(
                &mut captured as *mut _ as *mut c_void,
                Some(capture_voice_cb),
            ),
            S_OK
        );
        assert_eq!(captured.voices.len(), 1);
        assert_eq!(win64_xspeech_synthesizer_create(&mut synth), S_OK);
        assert_eq!(win64_xspeech_synthesizer_set_default_voice(synth), S_OK);
        assert_eq!(
            win64_xspeech_synthesizer_set_custom_voice(synth, voice_id.as_ptr() as _),
            S_OK
        );
        assert_eq!(
            win64_xspeech_synthesizer_create_stream_from_text(
                synth,
                text.as_ptr() as _,
                &mut stream,
            ),
            S_OK
        );
        assert_eq!(
            win64_xspeech_synthesizer_get_stream_data_size(stream, &mut size),
            S_OK
        );
        assert_eq!(size, 44);
        assert_eq!(
            win64_xspeech_synthesizer_get_stream_data(
                stream,
                wav.len(),
                wav.as_mut_ptr(),
                &mut used,
            ),
            S_OK
        );
        assert_eq!(used, 44);
        assert_valid_silent_wav(&wav);
        assert_eq!(win64_xspeech_synthesizer_close_stream_handle(stream), S_OK);
        assert_eq!(
            win64_xspeech_synthesizer_create_stream_from_ssml(
                synth,
                ssml.as_ptr() as _,
                &mut stream,
            ),
            S_OK
        );
        assert_eq!(win64_xspeech_synthesizer_close_stream_handle(stream), S_OK);
        assert_eq!(win64_xspeech_synthesizer_close_handle(synth), S_OK);
    }
}

#[test]
fn gamesave_method_tracing_is_gated_and_logs_errors() {
    let prev = nyxia_hle::hle_trace_stderr_enabled();
    let mut user_block = XAsyncBlock::default();
    let mut user: XUserHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(win64_xuser_add_async(0, &mut user_block), S_OK);
        assert_eq!(win64_xuser_add_result(&mut user_block, &mut user), S_OK);
    }
    let scid = CString::new("00000000-0000-0000-0000-000000000637").unwrap();
    let container_name = CString::new("trace_slot").unwrap();
    let blob_name = CString::new("state").unwrap();
    let blob_ptrs = [blob_name.as_ptr() as *const u8];

    // Disabled tracing emits zero entries.
    nyxia_hle::set_hle_trace_stderr(false);
    nyxia_hle::clear_hle_trace();
    let mut init_block = XAsyncBlock::default();
    let mut provider: XGameSaveProviderHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            win64_xgame_save_initialize_provider_async(
                user,
                scid.as_ptr() as *const u8,
                false,
                &mut init_block,
            ),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_initialize_provider_result(&mut init_block, &mut provider),
            S_OK
        );
        let mut container: XGameSaveContainerHandle = std::ptr::null_mut();
        assert_eq!(
            win64_xgame_save_create_container(
                provider,
                container_name.as_ptr() as *const u8,
                &mut container,
            ),
            S_OK
        );
        win64_xgame_save_close_container(container);
        win64_xgame_save_close_provider(provider);
    }
    assert!(
        !nyxia_hle::recent_hle_calls(64)
            .iter()
            .any(|line| line.contains("XGameSave")),
        "expected no XGameSave trace entries when hle_trace_stderr is disabled"
    );

    // Enabled tracing records async init, container, enum, blob read, update submit, and hr < 0.
    nyxia_hle::set_hle_trace_stderr(true);
    nyxia_hle::clear_hle_trace();
    unsafe {
        assert_eq!(
            win64_xgame_save_initialize_provider_async(
                user,
                scid.as_ptr() as *const u8,
                false,
                &mut init_block,
            ),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_initialize_provider_result(&mut init_block, &mut provider),
            S_OK
        );
        let mut container: XGameSaveContainerHandle = std::ptr::null_mut();
        assert_eq!(
            win64_xgame_save_create_container(
                provider,
                container_name.as_ptr() as *const u8,
                &mut container,
            ),
            S_OK
        );
        let mut upd: XGameSaveUpdateHandle = std::ptr::null_mut();
        assert_eq!(
            win64_xgame_save_create_update(container, std::ptr::null(), &mut upd),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_submit_blob_write(
                upd,
                blob_name.as_ptr() as *const u8,
                b"ok".as_ptr(),
                2
            ),
            S_OK
        );
        assert_eq!(win64_xgame_save_submit_update(upd), S_OK);
        win64_xgame_save_close_update(upd);

        let mut upd2: XGameSaveUpdateHandle = std::ptr::null_mut();
        let mut upd_block = XAsyncBlock::default();
        assert_eq!(
            win64_xgame_save_create_update(container, std::ptr::null(), &mut upd2),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_submit_update_async(upd2, &mut upd_block),
            S_OK
        );
        assert_eq!(win64_xgame_save_submit_update_result(&mut upd_block), S_OK);
        win64_xgame_save_close_update(upd2);

        assert_eq!(
            win64_xgame_save_enumerate_container_info(
                provider,
                std::ptr::null_mut(),
                Some(noop_container_cb),
            ),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_enumerate_container_info_by_name(
                provider,
                container_name.as_ptr() as *const u8,
                std::ptr::null_mut(),
                Some(noop_container_cb),
            ),
            S_OK
        );

        let mut count = 1u32;
        let mut buf = [0u8; 64];
        assert_eq!(
            win64_xgame_save_read_blob_data(
                container,
                blob_ptrs.as_ptr(),
                &mut count,
                buf.len(),
                buf.as_mut_ptr().cast(),
            ),
            S_OK
        );
        let mut read_block = XAsyncBlock::default();
        assert_eq!(
            win64_xgame_save_read_blob_data_async(
                container,
                blob_ptrs.as_ptr(),
                1,
                &mut read_block
            ),
            S_OK
        );
        let mut out_count = 0u32;
        assert_eq!(
            win64_xgame_save_read_blob_data_result(
                &mut read_block,
                buf.len(),
                buf.as_mut_ptr().cast(),
                &mut out_count,
            ),
            S_OK
        );

        // Trigger a failing HRESULT (E_POINTER / E_HANDLE).
        assert_eq!(
            win64_xgame_save_create_container(
                std::ptr::null_mut(),
                container_name.as_ptr() as *const u8,
                &mut container,
            ),
            E_HANDLE
        );

        win64_xgame_save_close_container(container);
        win64_xgame_save_close_provider(provider);
    }

    let entries = nyxia_hle::recent_hle_calls(64);
    for expected in [
        "XGameSaveInitializeProviderAsync()",
        "XGameSaveInitializeProviderResult()",
        "XGameSaveCreateContainer(name_len=10)",
        "XGameSaveEnumerateContainerInfo(count=1)",
        "XGameSaveEnumerateContainerInfoByName(prefix_len=10, count=1)",
        "XGameSaveReadBlobData(count=1)",
        "XGameSaveReadBlobDataAsync(count=1",
        "XGameSaveReadBlobDataResult(count=1)",
        "XGameSaveSubmitUpdate(",
        "XGameSaveSubmitUpdateAsync(",
        "XGameSaveSubmitUpdateResult()",
        "XGameSaveCreateContainer -> 0x80070006",
    ] {
        assert!(
            entries.iter().any(|line| line.contains(expected)),
            "missing expected trace entry {expected:?} in {entries:#?}"
        );
    }

    nyxia_hle::clear_hle_trace();
    nyxia_hle::set_hle_trace_stderr(prev);
    win64_xuser_close_handle(user);
}
