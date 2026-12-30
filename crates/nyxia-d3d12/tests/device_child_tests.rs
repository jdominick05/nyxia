//! `ID3D12DeviceChild::GetDevice` on the objects a device makes. All inputs are synthetic.

use std::ffi::c_void;
use std::mem::transmute;
use std::sync::{Arc, Barrier, mpsc};
use std::time::Duration;

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;
use nyxia_d3d12::com::{
    E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_POINTER, GUID, HRESULT,
    IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12COMMAND_QUEUE, IID_ID3D12DESCRIPTOR_HEAP,
    IID_ID3D12DEVICE, IID_ID3D12DEVICE11, IID_ID3D12FENCE, IID_ID3D12GRAPHICS_COMMAND_LIST,
    IID_ID3D12PIPELINE_STATE, IID_ID3D12RESOURCE, IID_ID3D12ROOT_SIGNATURE, IID_IDXGI_FACTORY4,
    IUnknownVtbl, S_OK,
};
use nyxia_d3d12::device::{ID3D12Device, ID3D12DeviceSlot62Fn, create_device};
use nyxia_d3d12::dxgi::{DXGI_SWAP_CHAIN_DESC1, IDXGIFactory4, IDXGISwapChain3};
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::trace::{guid_to_bytes, snapshot_gpu_execution_milestones};
use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC,
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATE_COMMON, D3D12_SHADER_BYTECODE,
    DXGI_FORMAT_R8G8B8A8_UNORM,
};
use nyxia_d3d12::xbox_device::XboxDeviceExtensionFn;
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, nyxia_guest_fn_ptr, win64_create_dxgi_factory2,
    win64_d3d12_xbox_create_device,
};

const FILL_CS_DXIL: &[u8] = include_bytes!("fixtures/fill_cs_6_0.dxil");

type CreatePipeline = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(*mut c_void, *const c_void, *const GUID, *mut *mut c_void) -> HRESULT
);

type GetDevice = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
);

/// `GetDevice` sits in slot 7 of `ID3D12DeviceChild` and of `IDXGIDeviceSubObject`.
unsafe fn get_device(object: *mut c_void, iid: &GUID) -> (HRESULT, *mut c_void) {
    let mut out: *mut c_void = std::ptr::dangling_mut();
    // SAFETY: `object` is a live COM object with at least eight vtable slots.
    let hr = unsafe {
        let vtbl = *(object as *const *const usize);
        let call = transmute::<usize, GetDevice>(*vtbl.add(7));
        call(object, iid, &mut out)
    };
    (hr, out)
}

unsafe fn release(object: *mut c_void) -> u32 {
    // SAFETY: A live COM object released once.
    unsafe {
        let vtbl = *(object as *const *const IUnknownVtbl);
        ((*vtbl).release)(object)
    }
}

/// `object` answers with `device`, and neither it nor its answer keeps a reference.
unsafe fn check_child(device: &ID3D12Device, object: *mut c_void, name: &str) {
    assert!(!object.is_null(), "{name}");
    let held = device.ref_count();
    // SAFETY: `object` is a live child of `device`.
    unsafe {
        let (hr, out) = get_device(object, &IID_ID3D12DEVICE);
        assert_eq!(hr, S_OK, "{name}");
        assert_eq!(out, device as *const ID3D12Device as *mut c_void, "{name}");
        assert_eq!(device.ref_count(), held + 1, "{name} gives a reference");
        release(out);

        let (hr, out) = get_device(object, &IID_ID3D12FENCE);
        assert_eq!(hr, E_NOINTERFACE, "{name}");
        assert!(out.is_null(), "{name}");

        release(object);
    }
    assert_eq!(device.ref_count(), held, "{name}");
}

#[test]
fn objects_made_by_a_device_answer_get_device() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(host);
    let dp = dev.as_void_ptr();
    let alone = dev.ref_count();
    // SAFETY: A live device with matching vtable calls and writable outputs.
    unsafe {
        let vt = &*dev.vtbl;
        let mut out: *mut c_void = std::ptr::null_mut();

        let queue_desc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        assert_eq!(
            (vt.create_command_queue)(dp, &queue_desc, &IID_ID3D12COMMAND_QUEUE, &mut out),
            S_OK
        );
        check_child(&dev, out, "command queue");

        let mut allocator: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (vt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut allocator
            ),
            S_OK
        );
        assert_eq!(
            (vt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                allocator,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut out
            ),
            S_OK
        );
        check_child(&dev, out, "command list");
        check_child(&dev, allocator, "command allocator");

        assert_eq!(
            (vt.create_fence)(dp, 0, 0, &IID_ID3D12FENCE, &mut out),
            S_OK
        );
        check_child(&dev, out, "fence");

        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            num_descriptors: 4,
            ..Default::default()
        };
        assert_eq!(
            (vt.create_descriptor_heap)(dp, &heap_desc, &IID_ID3D12DESCRIPTOR_HEAP, &mut out),
            S_OK
        );
        check_child(&dev, out, "descriptor heap");

        let properties = D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let resource = D3D12_RESOURCE_DESC::buffer(256, 0);
        assert_eq!(
            (vt.create_committed_resource)(
                dp,
                &properties,
                0,
                &resource,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out
            ),
            S_OK
        );
        let (hr, none) = get_device(out, &IID_ID3D12DEVICE);
        assert_eq!(hr, S_OK);
        release(none);
        assert_eq!(get_device(out, &IID_ID3D12FENCE).0, E_NOINTERFACE);
        let vtbl = *(out as *const *const usize);
        let call = transmute::<usize, GetDevice>(*vtbl.add(7));
        assert_eq!(
            call(out, &IID_ID3D12DEVICE, std::ptr::null_mut()),
            E_POINTER
        );
        let mut zeroed: *mut c_void = std::ptr::dangling_mut();
        assert_eq!(call(out, std::ptr::null(), &mut zeroed), E_INVALIDARG);
        assert!(zeroed.is_null());
        check_child(&dev, out, "committed resource");

        let nyrs = NyrsRootSignature {
            parameters: vec![RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            }],
            static_samplers: Vec::new(),
        }
        .encode();
        let mut root_signature: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (vt.create_root_signature)(
                dp,
                0,
                nyrs.as_ptr().cast(),
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut root_signature
            ),
            S_OK
        );
        let pipeline = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: FILL_CS_DXIL.as_ptr().cast(),
                byte_length: FILL_CS_DXIL.len(),
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        let before = snapshot_gpu_execution_milestones();
        assert_eq!(
            (vt.create_compute_pipeline_state)(dp, &pipeline, &IID_ID3D12PIPELINE_STATE, &mut out),
            S_OK
        );
        let calls = snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(
            calls.pso_calls_compute_desc, 1,
            "the creation path is counted"
        );
        check_child(&dev, out, "pipeline state");
        release(root_signature);
    }
    assert_eq!(dev.ref_count(), alone);
}

/// The link to the device keeps nothing alive: the last release still ends the device, and an
/// object that outlived it says so.
#[test]
fn an_object_that_outlives_its_device_gets_no_device() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(host);
    let mut fence: *mut c_void = std::ptr::null_mut();
    // SAFETY: A live device with a matching vtable call and a writable output.
    unsafe {
        assert_eq!(
            ((*dev.vtbl).create_fence)(dev.as_void_ptr(), 0, 0, &IID_ID3D12FENCE, &mut fence),
            S_OK
        );
    }
    assert_eq!(dev.ref_count(), 1, "the fence holds no reference");
    drop(dev);
    // A later device, possibly at the same address, is not the fence's device.
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let other = create_device(host);
    // SAFETY: The fence is still live.
    unsafe {
        let (hr, out) = get_device(fence, &IID_ID3D12DEVICE);
        assert_eq!(hr, E_FAIL);
        assert!(out.is_null());
        release(fence);
    }
    assert_eq!(other.ref_count(), 1);
}

/// A swap chain is asked for with a command queue, and `GetDevice` on it and on its back buffers
/// answers with that queue's device, which programs that hook presentation ask for. The public
/// pages of `IDXGIDeviceSubObject::GetDevice` do not say what a Direct3D 12 swap chain does when
/// asked for the queue: here the queue's interface is one the device does not offer.
#[test]
fn a_swap_chain_and_its_buffers_answer_with_the_device() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let context = D3D12RuntimeContext::new(Arc::clone(&host), Arc::new(FrameSink::new()), None);
    let _entered = context.enter();
    let dev = create_device(host);
    // SAFETY: Live objects with matching vtable calls and writable outputs.
    unsafe {
        let vt = &*dev.vtbl;
        let mut queue: *mut c_void = std::ptr::null_mut();
        let queue_desc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        assert_eq!(
            (vt.create_command_queue)(
                dev.as_void_ptr(),
                &queue_desc,
                &IID_ID3D12COMMAND_QUEUE,
                &mut queue
            ),
            S_OK
        );
        let mut factory: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_create_dxgi_factory2(0, &IID_IDXGI_FACTORY4, &mut factory),
            S_OK
        );
        let factory_vt = &*(*(factory as *const IDXGIFactory4)).vtbl;
        let desc = DXGI_SWAP_CHAIN_DESC1 {
            width: 64,
            height: 64,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            buffer_count: 2,
            ..Default::default()
        };
        let mut chain: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (factory_vt.create_swap_chain_for_hwnd)(
                factory,
                queue,
                std::ptr::null_mut(),
                &desc,
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut chain
            ),
            S_OK
        );

        let (hr, out) = get_device(chain, &IID_ID3D12DEVICE);
        assert_eq!(hr, S_OK);
        assert_eq!(out, dev.as_void_ptr());
        release(out);
        assert_eq!(get_device(chain, &IID_ID3D12COMMAND_QUEUE).0, E_NOINTERFACE);
        let vtbl = *(chain as *const *const usize);
        let call = transmute::<usize, GetDevice>(*vtbl.add(7));
        let mut storage = [0usize; 2];
        let misaligned = storage
            .as_mut_ptr()
            .cast::<u8>()
            .add(1)
            .cast::<*mut c_void>();
        assert_eq!(call(chain, &IID_ID3D12DEVICE, misaligned), E_INVALIDARG);
        assert_eq!(storage, [0; 2]);

        let chain_vt = &*(*(chain as *const IDXGISwapChain3)).vtbl;
        let mut buffer: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (chain_vt.get_buffer)(chain, 0, &IID_ID3D12RESOURCE, &mut buffer),
            S_OK
        );
        let (hr, out) = get_device(buffer, &IID_ID3D12DEVICE);
        assert_eq!(hr, S_OK);
        assert_eq!(out, dev.as_void_ptr());
        release(out);

        // The swap chain keeps no queue alive, and answers the same without it.
        assert_eq!(release(queue), 0);
        let (hr, out) = get_device(chain, &IID_ID3D12DEVICE);
        assert_eq!(hr, S_OK);
        release(out);
        release(buffer);
        release(chain);
        release(factory);

        // A swap chain asked for with something that is no queue keeps nothing.
        let mut factory: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_create_dxgi_factory2(0, &IID_IDXGI_FACTORY4, &mut factory),
            S_OK
        );
        let mut chain: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (factory_vt.create_swap_chain_for_hwnd)(
                factory,
                std::ptr::without_provenance_mut(0x1000),
                std::ptr::null_mut(),
                &desc,
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut chain
            ),
            S_OK
        );
        assert_eq!(get_device(chain, &IID_ID3D12COMMAND_QUEUE).0, E_NOTIMPL);
        release(chain);
        release(factory);
    }
    assert_eq!(dev.ref_count(), 1);
}

/// A swap chain and a back buffer that outlive the device get none.
#[test]
fn a_swap_chain_that_outlives_its_device_gets_no_device() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let context = D3D12RuntimeContext::new(Arc::clone(&host), Arc::new(FrameSink::new()), None);
    let _entered = context.enter();
    let dev = create_device(host);
    // SAFETY: Live objects with matching vtable calls and writable outputs.
    unsafe {
        let mut queue: *mut c_void = std::ptr::null_mut();
        let queue_desc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        assert_eq!(
            ((*dev.vtbl).create_command_queue)(
                dev.as_void_ptr(),
                &queue_desc,
                &IID_ID3D12COMMAND_QUEUE,
                &mut queue
            ),
            S_OK
        );
        let mut factory: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_create_dxgi_factory2(0, &IID_IDXGI_FACTORY4, &mut factory),
            S_OK
        );
        let desc = DXGI_SWAP_CHAIN_DESC1 {
            width: 64,
            height: 64,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            buffer_count: 2,
            ..Default::default()
        };
        let mut chain: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            ((*(*(factory as *const IDXGIFactory4)).vtbl).create_swap_chain_for_hwnd)(
                factory,
                queue,
                std::ptr::null_mut(),
                &desc,
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut chain
            ),
            S_OK
        );
        let chain_vt = &*(*(chain as *const IDXGISwapChain3)).vtbl;
        let mut buffer: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (chain_vt.get_buffer)(chain, 0, &IID_ID3D12RESOURCE, &mut buffer),
            S_OK
        );
        release(queue);
        release(factory);
        drop(dev);
        for object in [chain, buffer] {
            let (hr, out) = get_device(object, &IID_ID3D12DEVICE);
            assert_eq!(hr, E_FAIL);
            assert!(out.is_null());
        }
        release(buffer);
        release(chain);
    }
}

/// Threads ask an object for its device while the last reference on the device goes. Each asks a
/// bounded number of times, gets the device or none, and finishes.
#[test]
fn get_device_while_the_device_is_released() {
    const ROUNDS: usize = 50;
    const THREADS: usize = 4;
    for _ in 0..ROUNDS {
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let dev = create_device(host);
        let mut fence: *mut c_void = std::ptr::null_mut();
        // SAFETY: A live device with a matching vtable call and a writable output.
        unsafe {
            assert_eq!(
                ((*dev.vtbl).create_fence)(dev.as_void_ptr(), 0, 0, &IID_ID3D12FENCE, &mut fence),
                S_OK
            );
        }
        let address = fence as usize;
        let gate = Arc::new(Barrier::new(THREADS + 1));
        let (done, finished) = mpsc::channel();
        let workers: Vec<_> = (0..THREADS)
            .map(|_| {
                let gate = Arc::clone(&gate);
                let done = done.clone();
                std::thread::spawn(move || {
                    gate.wait();
                    for _ in 0..200 {
                        // SAFETY: The fence outlives the threads.
                        let (hr, out) =
                            unsafe { get_device(address as *mut c_void, &IID_ID3D12DEVICE) };
                        if hr == E_FAIL {
                            break;
                        }
                        assert_eq!(hr, S_OK);
                        // SAFETY: The answer is a reference of this thread.
                        unsafe { release(out) };
                    }
                    done.send(()).expect("the test waits");
                })
            })
            .collect();
        drop(done);
        gate.wait();
        drop(dev);
        for _ in 0..THREADS {
            finished
                .recv_timeout(Duration::from_secs(30))
                .expect("a thread hangs or failed");
        }
        for worker in workers {
            worker.join().expect("a thread failed");
        }
        // SAFETY: The fence is still live and released once.
        unsafe {
            assert_eq!(get_device(fence, &IID_ID3D12DEVICE).0, E_FAIL);
            release(fence);
        }
    }
}

/// Every way of making a pipeline is counted, also a call that is refused. Compute descriptions
/// are counted in the test above that makes one.
#[test]
fn each_way_of_making_a_pipeline_is_counted() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let context = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None);
    let _entered = context.enter();
    let mut dev: *mut c_void = std::ptr::null_mut();
    let riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut out: *mut c_void = std::ptr::null_mut();
    let before = snapshot_gpu_execution_milestones();
    // SAFETY: A live Xbox device; every slot gets null descriptions, which it refuses.
    unsafe {
        assert_eq!(
            win64_d3d12_xbox_create_device(std::ptr::null_mut(), std::ptr::null(), &riid, &mut dev),
            S_OK
        );
        let vtbl = *(dev as *const *const usize);
        for slot in [10, 47] {
            let call = transmute::<usize, CreatePipeline>(*vtbl.add(slot));
            let hr = call(dev, std::ptr::null(), &IID_ID3D12PIPELINE_STATE, &mut out);
            assert!(hr < 0, "slot {slot}");
        }
        let compute_x = transmute::<usize, ID3D12DeviceSlot62Fn>(*vtbl.add(62));
        assert!(compute_x(dev, 0, 0, 0, 0, 0) < 0);
        let stream_x = transmute::<usize, XboxDeviceExtensionFn>(*vtbl.add(86));
        assert!(stream_x(dev, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) < 0);
        release(dev);
    }
    let calls = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(calls.pso_calls_graphics_desc, 1);
    assert_eq!(calls.pso_calls_stream, 1);
    assert_eq!(calls.pso_calls_compute_x, 1);
    assert_eq!(calls.pso_calls_stream_x, 1);
}
