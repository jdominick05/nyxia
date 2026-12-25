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
            (ev.enum_audio_endpoints)(enum_ptr, E_DATA_FLOW_CAPTURE, DEVICE_STATE_ACTIVE, &mut col),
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
            (ev.unregister_endpoint_notification_callback)(enum_ptr, 0x1000usize as *mut c_void),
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
            cb_size: std::mem::size_of::<SpatialAudioObjectRenderStreamActivationParams>() as u32,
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
