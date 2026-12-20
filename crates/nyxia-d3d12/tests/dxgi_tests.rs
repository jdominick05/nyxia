//! Unit and mock integration tests for DXGI swapchain, `FrameSink`, and D3D12/DXGI exports.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;
use nyxia_d3d12::com::{
    IID_ID3D12COMMAND_QUEUE, IID_ID3D12DEVICE, IID_ID3D12FENCE, IID_ID3D12RESOURCE,
    IID_IDXGI_ADAPTER1, IID_IDXGI_FACTORY4, IID_IDXGI_SWAP_CHAIN3, IUnknownVtbl, S_OK,
};
use nyxia_d3d12::dxgi::{
    DXGI_ADAPTER_DESC1, DXGI_ALPHA_MODE_UNSPECIFIED, DXGI_ERROR_NOT_FOUND, DXGI_SCALING_STRETCH,
    DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT,
    IDXGIAdapter1, IDXGIFactory4, IDXGISwapChain3, PresentedFrame,
};
use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_FENCE_FLAG_NONE,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
};
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, ID3D12Device, d3d12_export_table, win64_create_dxgi_factory1,
    win64_create_dxgi_factory2, win64_d3d12_create_device, win64_d3d12_serialize_root_signature,
    win64_d3d12_xbox_create_device,
};

unsafe fn com_release(ptr: *mut c_void) {
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) };
}

#[test]
fn frame_sink_publish_latest_and_wait() {
    let sink = Arc::new(FrameSink::new());
    assert_eq!(sink.frame_count(), 0);
    assert!(sink.latest_frame().is_none());
    assert!(sink.wait_for_frame(1, Duration::from_millis(10)).is_none());

    let sink_bg = Arc::clone(&sink);
    let handle = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(15));
        sink_bg.publish(PresentedFrame {
            width: 4,
            height: 4,
            rgba8: vec![0xAA; 4 * 4 * 4],
            frame_index: 0,
            elapsed_ms: 1.5,
        });
    });

    let frame = sink
        .wait_for_frame(1, Duration::from_secs(2))
        .expect("wait_for_frame should wake on publish");
    assert_eq!(frame.width, 4);
    assert_eq!(frame.height, 4);
    assert_eq!(frame.rgba8.len(), 64);
    assert_eq!(sink.frame_count(), 1);
    handle.join().unwrap();
}

#[test]
fn dxgi_factory_adapter_swapchain_and_export_table_on_mock_host() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let sink = Arc::new(FrameSink::new());
    let signaled = Arc::new(AtomicU64::new(0));
    let signaled_cb = Arc::clone(&signaled);

    let ctx = D3D12RuntimeContext::new(
        Arc::clone(&host),
        Arc::clone(&sink),
        Some(Arc::new(move |h| {
            signaled_cb.store(h, Ordering::SeqCst);
        })),
    );
    let _guard = ctx.enter();

    // Verify export table entries match the Win64 thunks.
    let table = d3d12_export_table();
    assert_eq!(table.len(), 14);
    assert!(table.contains(&(
        "d3d12.dll",
        "D3D12CreateDevice",
        win64_d3d12_create_device as *const () as usize
    )));
    assert!(table.contains(&(
        "d3d12_xs",
        "D3D12XboxCreateDevice",
        win64_d3d12_xbox_create_device as *const () as usize
    )));
    assert!(table.contains(&(
        "d3d12_xs",
        "D3D12CreateDevice",
        win64_d3d12_create_device as *const () as usize
    )));
    assert!(table.contains(&(
        "d3d12_xs",
        "D3D12SerializeRootSignature",
        win64_d3d12_serialize_root_signature as *const () as usize
    )));
    assert!(table.contains(&(
        "dxgi.dll",
        "CreateDXGIFactory1",
        win64_create_dxgi_factory1 as *const () as usize
    )));
    assert!(table.contains(&(
        "dxgi.dll",
        "CreateDXGIFactory2",
        win64_create_dxgi_factory2 as *const () as usize
    )));

    unsafe {
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_create_device(
                std::ptr::null_mut(),
                0xB000,
                &IID_ID3D12DEVICE,
                &mut dev_ptr
            ),
            S_OK
        );
        assert!(!dev_ptr.is_null());
        let dev_vt = &*(*(dev_ptr as *const ID3D12Device)).vtbl;

        // Verify fence event signaler is wired through D3D12RuntimeContext.
        let mut fence_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dev_vt.create_fence)(
                dev_ptr,
                0,
                D3D12_FENCE_FLAG_NONE,
                &IID_ID3D12FENCE,
                &mut fence_ptr
            ),
            S_OK
        );
        let fence_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!((fence_vt.signal)(fence_ptr, 1), S_OK);
        assert_eq!(
            (fence_vt.set_event_on_completion)(fence_ptr, 1, 0x1234usize as *mut c_void),
            S_OK
        );
        assert_eq!(signaled.load(Ordering::SeqCst), 0x1234);

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        assert_eq!(
            (dev_vt.create_command_queue)(
                dev_ptr,
                &qdesc,
                &IID_ID3D12COMMAND_QUEUE,
                &mut queue_ptr
            ),
            S_OK
        );

        let mut factory_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_create_dxgi_factory2(0, &IID_IDXGI_FACTORY4, &mut factory_ptr),
            S_OK
        );
        let factory_vt = &*(*(factory_ptr as *const IDXGIFactory4)).vtbl;

        // EnumAdapters1(0) succeeds, EnumAdapters1(1) returns DXGI_ERROR_NOT_FOUND.
        let mut adapter_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (factory_vt.enum_adapters1)(factory_ptr, 0, &mut adapter_ptr),
            S_OK
        );
        let mut adapter_out: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            ((*(*(adapter_ptr as *const IDXGIAdapter1)).vtbl)
                .unknown
                .query_interface)(adapter_ptr, &IID_IDXGI_ADAPTER1, &mut adapter_out),
            S_OK
        );
        let mut adesc = std::mem::zeroed::<DXGI_ADAPTER_DESC1>();
        assert_eq!(
            ((*(*(adapter_out as *const IDXGIAdapter1)).vtbl).get_desc1)(adapter_out, &mut adesc),
            S_OK
        );
        let mut dummy_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (factory_vt.enum_adapters1)(factory_ptr, 1, &mut dummy_ptr),
            DXGI_ERROR_NOT_FOUND
        );
        com_release(adapter_out);
        com_release(adapter_ptr);

        // CreateSwapChainForHwnd
        let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
            width: 64,
            height: 64,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            stereo: 0,
            sample_desc: DXGI_SAMPLE_DESC::default(),
            buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            buffer_count: 2,
            scaling: DXGI_SCALING_STRETCH,
            swap_effect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            alpha_mode: DXGI_ALPHA_MODE_UNSPECIFIED,
            flags: 0,
        };
        let mut sc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (factory_vt.create_swap_chain_for_hwnd)(
                factory_ptr,
                queue_ptr,
                std::ptr::null_mut(),
                &sc_desc,
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut sc_ptr
            ),
            S_OK
        );
        let mut sc3_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            ((*(*(sc_ptr as *const IDXGISwapChain3)).vtbl)
                .unknown
                .query_interface)(sc_ptr, &IID_IDXGI_SWAP_CHAIN3, &mut sc3_ptr),
            S_OK
        );
        com_release(sc_ptr);

        let sc_vt = &*(*(sc3_ptr as *const IDXGISwapChain3)).vtbl;
        assert_eq!((sc_vt.get_current_back_buffer_index)(sc3_ptr), 0);

        let mut got_desc = std::mem::zeroed::<DXGI_SWAP_CHAIN_DESC1>();
        assert_eq!((sc_vt.get_desc1)(sc3_ptr, &mut got_desc), S_OK);
        assert_eq!(got_desc.width, 64);
        assert_eq!(got_desc.height, 64);

        let mut bb0: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (sc_vt.get_buffer)(sc3_ptr, 0, &IID_ID3D12RESOURCE, &mut bb0),
            S_OK
        );
        assert!(!bb0.is_null());
        com_release(bb0);

        // Present frame 0 with one-shot first-frame capture -> synchronous RGBA8 publish.
        sink.enable_first_frame_capture();
        assert_eq!((sc_vt.present)(sc3_ptr, 0, 0), S_OK);
        assert_eq!((sc_vt.get_current_back_buffer_index)(sc3_ptr), 1);
        assert_eq!(sink.frame_count(), 1);
        let frame = sink.latest_frame().expect("frame 0 published");
        assert_eq!(frame.width, 64);
        assert_eq!(frame.height, 64);
        assert_eq!(frame.rgba8.len(), 64 * 64 * 4);
        assert_eq!(frame.frame_index, 0);

        // ResizeBuffers resets index to 0 and updates GetDesc1.
        assert_eq!(
            (sc_vt.resize_buffers)(sc3_ptr, 3, 128, 96, DXGI_FORMAT_R8G8B8A8_UNORM, 0),
            S_OK
        );
        assert_eq!((sc_vt.get_current_back_buffer_index)(sc3_ptr), 0);
        assert_eq!((sc_vt.get_desc1)(sc3_ptr, &mut got_desc), S_OK);
        assert_eq!(got_desc.width, 128);
        assert_eq!(got_desc.height, 96);
        assert_eq!(got_desc.buffer_count, 3);

        // Continuous readback guard uses async 2-slot ring; flush drains frame 1 in order.
        let _rb = sink.acquire_continuous_readback();
        assert_eq!((sc_vt.present)(sc3_ptr, 0, 0), S_OK);
        (*(sc3_ptr as *const IDXGISwapChain3))
            .state
            .flush_readback()
            .expect("flush async readback");
        let frame1 = sink.latest_frame().expect("frame 1 published");
        assert_eq!(frame1.width, 128);
        assert_eq!(frame1.height, 96);
        assert_eq!(frame1.rgba8.len(), 128 * 96 * 4);
        assert_eq!(frame1.frame_index, 1);

        com_release(sc3_ptr);
        com_release(factory_ptr);
        com_release(queue_ptr);
        com_release(fence_ptr);
        com_release(dev_ptr);
    }
}
