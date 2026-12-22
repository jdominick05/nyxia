//! Clean-room synthetic tests for M8J: `ID3D12Device3::OpenExistingHeapFromAddress` (slot 48),
//! its guest virtual-allocation query bridge, descriptor properties, and placed-resource use.

use nyxia_d3d12::nyxia_guest_fn_ptr;
use std::ffi::c_void;
use std::mem::{size_of, transmute};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::HostGpu;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::error::{GpuError, GpuResult};
use gantry_host_api::handle::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
    HeapId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MappedRange, MemoryClass, MemoryHeapDesc, TextureDesc, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

use nyxia_d3d12::com::{
    E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, GUID, HRESULT,
    IID_ID3D12COMMAND_QUEUE, IID_ID3D12DEVICE11, IID_ID3D12HEAP, IID_ID3D12RESOURCE, IID_IUNKNOWN,
    IUnknownVtbl, S_OK,
};
use nyxia_d3d12::device::{DeviceOrigin, ID3D12Device, create_device};
use nyxia_d3d12::heap::ID3D12Heap;
use nyxia_d3d12::queue::{ID3D12CommandQueue, XBOX_QUEUE_GET_DESC_DISCOVERY_INDEX};
use nyxia_d3d12::resource::ID3D12Resource;
use nyxia_d3d12::trace::guid_to_bytes;
use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_QUEUE_DESC, D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE,
    D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
    D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
    D3D12_FEATURE_DATA_EXISTING_HEAPS, D3D12_FEATURE_EXISTING_HEAPS, D3D12_HEAP_DESC,
    D3D12_HEAP_FLAG_SHARED, D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0, D3D12_MEMORY_POOL_L1, D3D12_MEMORY_POOL_UNKNOWN,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ,
};
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, GuestVirtualAllocation, VirtualAllocationQueryCallback,
    win64_d3d12_create_device, win64_d3d12_xbox_create_device,
};

const TEST_ADDRESS: usize = 0x2000_0000;

fn bogus_guid() -> GUID {
    GUID::new(0x0123_4567, 0x89ab, 0xcdef, [1, 2, 3, 4, 5, 6, 7, 8])
}

fn full_geometry() -> GuestVirtualAllocation {
    GuestVirtualAllocation {
        allocation_base: TEST_ADDRESS,
        allocation_size: 64 * 1024,
        region_base: TEST_ADDRESS,
        region_size: 64 * 1024,
        committed: true,
        protection: 0x04, // PAGE_READWRITE
        is_physical: false,
    }
}

fn query_for(
    queried: usize,
    geom: Option<GuestVirtualAllocation>,
) -> VirtualAllocationQueryCallback {
    Arc::new(move |addr| if addr == queried { geom } else { None })
}

fn host_dyn(host: &Arc<HeapTestHost>) -> Arc<dyn HostGpu> {
    let cloned: Arc<HeapTestHost> = Arc::clone(host);
    let dyn_host: Arc<dyn HostGpu> = cloned;
    dyn_host
}

fn expected_heap_desc() -> D3D12_HEAP_DESC {
    D3D12_HEAP_DESC {
        size_in_bytes: 64 * 1024,
        properties: D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_CUSTOM,
            cpu_page_property: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            memory_pool_preference: D3D12_MEMORY_POOL_L0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        },
        alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
        flags: D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER,
    }
}

type OpenExistingHeapFn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(*mut c_void, *const c_void, *const GUID, *mut *mut c_void) -> HRESULT
);

fn open_existing_heap_fn(dev_ptr: *mut c_void) -> OpenExistingHeapFn {
    // SAFETY: `dev_ptr` is a live `ID3D12Device` COM pointer.
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    unsafe { (*dev.vtbl).open_existing_heap_from_address }
}

fn make_ctx(
    host: Arc<dyn HostGpu>,
    query: Option<VirtualAllocationQueryCallback>,
) -> Arc<D3D12RuntimeContext> {
    let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None);
    match query {
        Some(query) => ctx.with_virtual_allocation_query(query),
        None => ctx,
    }
}

fn create_runtime_device_ptr(ctx: &Arc<D3D12RuntimeContext>) -> *mut c_void {
    // Windows-origin device (`D3D12CreateDevice`): public slot 48 is
    // `ID3D12Device3::OpenExistingHeapFromAddress`.
    assert_eq!(
        D3D12RuntimeContext::current()
            .map(|current| Arc::ptr_eq(&current, ctx))
            .unwrap_or(false),
        true,
        "runtime context must be entered before creating its device"
    );
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: `IID_ID3D12DEVICE11` is a static GUID and `dev_ptr` is a valid writable out pointer.
    let hr = unsafe {
        win64_d3d12_create_device(
            std::ptr::null_mut(),
            0xB000,
            &IID_ID3D12DEVICE11,
            &mut dev_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!dev_ptr.is_null());
    dev_ptr
}

fn create_xbox_runtime_device_ptr(ctx: &Arc<D3D12RuntimeContext>) -> *mut c_void {
    // Xbox-origin device (`D3D12XboxCreateDevice`): slot 48 is the console queue-creation
    // extension (`CreateCommandQueueX`).
    assert_eq!(
        D3D12RuntimeContext::current()
            .map(|current| Arc::ptr_eq(&current, ctx))
            .unwrap_or(false),
        true,
        "runtime context must be entered before creating its device"
    );
    let riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: `riid` is a stack 16-byte IID and `dev_ptr` is a valid writable out pointer.
    let hr = unsafe {
        win64_d3d12_xbox_create_device(std::ptr::null_mut(), std::ptr::null(), &riid, &mut dev_ptr)
    };
    assert_eq!(hr, S_OK);
    assert!(!dev_ptr.is_null());
    dev_ptr
}

unsafe fn com_release(ptr: *mut c_void) -> u32 {
    // SAFETY: Caller passes a live COM object pointer whose first word is a vtable pointer.
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) }
}

fn com_qi(ptr: *mut c_void, iid: &GUID, out: &mut *mut c_void) -> HRESULT {
    // SAFETY: `ptr` is a live COM object pointer whose first word is a vtable pointer.
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).query_interface)(ptr, iid, out) }
}

fn heap_ref_count(ptr: *mut c_void) -> u32 {
    // SAFETY: `ptr` is a live `ID3D12Heap` COM pointer.
    let heap = unsafe { &*(ptr as *const ID3D12Heap) };
    heap.ref_count()
}

fn queue_desc(queue_ptr: *mut c_void) -> D3D12_COMMAND_QUEUE_DESC {
    // SAFETY: `queue_ptr` is a live `ID3D12CommandQueue` COM pointer.
    let queue = unsafe { &*(queue_ptr as *const ID3D12CommandQueue) };
    let mut desc = D3D12_COMMAND_QUEUE_DESC::default();
    let get_desc = match queue.state.device_origin {
        DeviceOrigin::Windows => unsafe { (*queue.vtbl).get_desc.get_desc },
        DeviceOrigin::Xbox => unsafe {
            (*queue.vtbl).xbox_discovery.slots[XBOX_QUEUE_GET_DESC_DISCOVERY_INDEX].get_desc
        },
    };
    let ret = unsafe { get_desc(queue_ptr, std::ptr::from_mut(&mut desc).cast()) };
    assert_eq!(ret, std::ptr::from_mut(&mut desc));
    desc
}

fn check_existing_heaps(
    dev_ptr: *mut c_void,
    size: u32,
) -> (HRESULT, D3D12_FEATURE_DATA_EXISTING_HEAPS) {
    // SAFETY: `dev_ptr` is a live `ID3D12Device` COM pointer.
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let mut data = D3D12_FEATURE_DATA_EXISTING_HEAPS { supported: -1 };
    let hr = unsafe {
        ((*dev.vtbl).check_feature_support)(
            dev_ptr,
            D3D12_FEATURE_EXISTING_HEAPS,
            std::ptr::from_mut(&mut data).cast(),
            size,
        )
    };
    (hr, data)
}

fn slot48_call(
    host: Arc<HeapTestHost>,
    queried: usize,
    geom: Option<GuestVirtualAllocation>,
    p_address: *const c_void,
    riid: *const GUID,
) -> (HRESULT, *mut c_void, Arc<HeapTestHost>) {
    let ctx = make_ctx(host_dyn(&host), Some(query_for(queried, geom)));
    let _guard = ctx.enter();
    let dev_ptr = create_runtime_device_ptr(&ctx);
    let open = open_existing_heap_fn(dev_ptr);
    let mut heap_ptr = 0x7777usize as *mut c_void;
    let hr = unsafe { open(dev_ptr, p_address, riid, &mut heap_ptr) };
    // SAFETY: `dev_ptr` is a live device pointer released once.
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    (hr, heap_ptr, host)
}

#[test]
fn open_existing_heap_from_address_returns_tracked_heap_and_destroys_once() {
    let host = Arc::new(HeapTestHost::new(true));
    let ctx = make_ctx(
        host_dyn(&host),
        Some(query_for(TEST_ADDRESS, Some(full_geometry()))),
    );
    let _guard = ctx.enter();
    let dev_ptr = create_runtime_device_ptr(&ctx);
    let open = open_existing_heap_fn(dev_ptr);

    let mut heap_ptr = 0x1234usize as *mut c_void;
    let hr = unsafe {
        open(
            dev_ptr,
            TEST_ADDRESS as *const c_void,
            &IID_ID3D12HEAP,
            &mut heap_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!heap_ptr.is_null());
    assert_ne!(heap_ptr, 0x1234usize as *mut c_void);

    // ID3D12Heap::GetDesc returns the constructed diagnostic system-memory descriptor.
    let mut heap_desc = D3D12_HEAP_DESC::default();
    let heap_desc_ret = unsafe {
        let heap = &*(heap_ptr as *const ID3D12Heap);
        ((*heap.vtbl).get_desc)(heap_ptr, std::ptr::from_mut(&mut heap_desc).cast())
    };
    assert_eq!(heap_desc_ret, std::ptr::from_mut(&mut heap_desc));
    assert_eq!(heap_desc, expected_heap_desc());
    assert_eq!(
        *host.created.lock().unwrap(),
        [MemoryHeapDesc {
            size: 64 * 1024,
            memory: MemoryClass::Upload,
            alignment: 64 * 1024,
        }]
    );
    let created_ids = host.created_ids.lock().unwrap().clone();
    assert_eq!(created_ids.len(), 1);
    assert!(host.destroyed.lock().unwrap().is_empty());
    assert_eq!(heap_ref_count(heap_ptr), 1);

    // QI IID_ID3D12HEAP -> same pointer, refcount 2, Release -> 1.
    let mut qi_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(com_qi(heap_ptr, &IID_ID3D12HEAP, &mut qi_ptr), S_OK);
    assert_eq!(qi_ptr, heap_ptr);
    assert_eq!(heap_ref_count(heap_ptr), 2);
    assert_eq!(unsafe { com_release(qi_ptr) }, 1);
    assert_eq!(heap_ref_count(heap_ptr), 1);

    // QI IID_IUnknown -> same pointer, Release -> 1.
    let mut qi_unknown: *mut c_void = std::ptr::null_mut();
    assert_eq!(com_qi(heap_ptr, &IID_IUNKNOWN, &mut qi_unknown), S_OK);
    assert_eq!(qi_unknown, heap_ptr);
    assert_eq!(heap_ref_count(heap_ptr), 2);
    assert_eq!(unsafe { com_release(qi_unknown) }, 1);
    assert_eq!(heap_ref_count(heap_ptr), 1);

    // Unsupported IID -> E_NOINTERFACE, null out, refcount unchanged.
    let bogus = bogus_guid();
    let mut qi_bogus = 0x5678usize as *mut c_void;
    assert_eq!(com_qi(heap_ptr, &bogus, &mut qi_bogus), E_NOINTERFACE);
    assert!(qi_bogus.is_null());
    assert_eq!(heap_ref_count(heap_ptr), 1);

    // Final Release destroys the COM heap once and calls host.destroy_heap exactly once.
    assert_eq!(unsafe { com_release(heap_ptr) }, 0);
    assert_eq!(*host.destroyed.lock().unwrap(), created_ids.as_slice());

    // Raw slot-48 dispatch through `*vtbl.add(48)` with the real typed ABI.
    let raw_vtbl = unsafe { *(dev_ptr as *const *const usize) };
    let raw_slot48: OpenExistingHeapFn = unsafe { transmute(*raw_vtbl.add(48)) };
    let mut raw_heap = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            raw_slot48(
                dev_ptr,
                TEST_ADDRESS as *const c_void,
                &IID_ID3D12HEAP,
                &mut raw_heap,
            )
        },
        S_OK
    );
    assert!(!raw_heap.is_null());
    assert_eq!(unsafe { com_release(raw_heap) }, 0);
    assert_eq!(
        *host.destroyed.lock().unwrap(),
        host.created_ids.lock().unwrap().clone()
    );

    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
}

#[test]
fn open_existing_heap_null_riid_returns_raw_heap_pointer() {
    let host = Arc::new(HeapTestHost::new(true));
    let ctx = make_ctx(
        host_dyn(&host),
        Some(query_for(TEST_ADDRESS, Some(full_geometry()))),
    );
    let _guard = ctx.enter();
    let dev_ptr = create_runtime_device_ptr(&ctx);
    let open = open_existing_heap_fn(dev_ptr);

    let mut heap_ptr = std::ptr::null_mut();
    let hr = unsafe {
        open(
            dev_ptr,
            TEST_ADDRESS as *const c_void,
            std::ptr::null(),
            &mut heap_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!heap_ptr.is_null());
    let mut heap_desc = D3D12_HEAP_DESC::default();
    let heap_desc_ret = unsafe {
        let heap = &*(heap_ptr as *const ID3D12Heap);
        ((*heap.vtbl).get_desc)(heap_ptr, std::ptr::from_mut(&mut heap_desc).cast())
    };
    assert_eq!(heap_desc_ret, std::ptr::from_mut(&mut heap_desc));
    assert_eq!(heap_desc, expected_heap_desc());
    assert_eq!(unsafe { com_release(heap_ptr) }, 0);
    assert_eq!(
        *host.destroyed.lock().unwrap(),
        host.created_ids.lock().unwrap().clone()
    );
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
}

#[test]
fn heap_and_resource_get_desc_dual_convention_sret_and_refusals() {
    let host = Arc::new(HeapTestHost::new(true));
    let ctx = make_ctx(
        host_dyn(&host),
        Some(query_for(TEST_ADDRESS, Some(full_geometry()))),
    );
    let _guard = ctx.enter();
    let dev_ptr = create_runtime_device_ptr(&ctx);
    let open = open_existing_heap_fn(dev_ptr);

    let mut heap1 = std::ptr::null_mut();
    let mut heap2 = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            open(
                dev_ptr,
                TEST_ADDRESS as *const c_void,
                &IID_ID3D12HEAP,
                &mut heap1,
            )
        },
        S_OK
    );
    assert_eq!(
        unsafe {
            open(
                dev_ptr,
                TEST_ADDRESS as *const c_void,
                &IID_ID3D12HEAP,
                &mut heap2,
            )
        },
        S_OK
    );

    let heap_vtbl = unsafe { (*(heap1 as *const ID3D12Heap)).vtbl };
    let heap1_vtbl_word = unsafe { *(heap1 as *const usize) };
    let heap2_vtbl_word = unsafe { *(heap2 as *const usize) };
    let heap_sentinel = D3D12_HEAP_DESC {
        size_in_bytes: 0xA5A5_A5A5_A5A5_A5A5,
        properties: D3D12_HEAP_PROPERTIES {
            ty: 0x5A,
            cpu_page_property: 0x5B,
            memory_pool_preference: 0x5C,
            creation_node_mask: 0x5D,
            visible_node_mask: 0x5E,
        },
        alignment: 0xDEAD_BEEF_CAFE_BABE,
        flags: 0x1234_5678,
    };

    unsafe {
        // ID3D12Heap MSVC C++ member convention: (this, out).
        let mut out_msvc = heap_sentinel;
        let ret = ((*heap_vtbl).get_desc)(heap1, std::ptr::from_mut(&mut out_msvc).cast());
        assert_eq!(ret, std::ptr::from_mut(&mut out_msvc));
        assert_eq!(out_msvc, expected_heap_desc());
        assert_eq!(*(heap1 as *const usize), heap1_vtbl_word);
        assert_eq!(heap_ref_count(heap1), 1);

        // ID3D12Heap C/Rust sret-first convention: (out, this).
        let mut out_sret = heap_sentinel;
        let ret = ((*heap_vtbl).get_desc)(std::ptr::from_mut(&mut out_sret).cast(), heap1);
        assert_eq!(ret, std::ptr::from_mut(&mut out_sret));
        assert_eq!(out_sret, expected_heap_desc());
        assert_eq!(*(heap1 as *const usize), heap1_vtbl_word);
        assert_eq!(heap_ref_count(heap1), 1);

        // ID3D12Heap refusals.
        let mut untouched = heap_sentinel;
        assert!(
            ((*heap_vtbl).get_desc)(
                std::ptr::null_mut(),
                std::ptr::from_mut(&mut untouched).cast()
            )
            .is_null()
        );
        assert_eq!(untouched, heap_sentinel);
        assert!(((*heap_vtbl).get_desc)(heap1, std::ptr::null_mut()).is_null());
        assert!(((*heap_vtbl).get_desc)(std::ptr::null_mut(), heap1).is_null());

        let mut buf = [0xA5u8; size_of::<D3D12_HEAP_DESC>() + 8];
        let misaligned = buf.as_mut_ptr().add(1);
        assert!(((*heap_vtbl).get_desc)(heap1, misaligned.cast()).is_null());
        assert!(((*heap_vtbl).get_desc)(misaligned.cast(), heap1).is_null());
        assert!(buf.iter().all(|&b| b == 0xA5));

        assert!(((*heap_vtbl).get_desc)(heap1, heap1).is_null());
        assert!(((*heap_vtbl).get_desc)(heap1, heap2).is_null());
        assert!(((*heap_vtbl).get_desc)(heap2, heap1).is_null());
        assert_eq!(*(heap1 as *const usize), heap1_vtbl_word);
        assert_eq!(*(heap2 as *const usize), heap2_vtbl_word);
        assert_eq!(heap_ref_count(heap1), 1);
        assert_eq!(heap_ref_count(heap2), 1);
    }

    // Create two placed ID3D12Resources and test ID3D12Resource::GetDesc dual-convention sret.
    let res1_desc = D3D12_RESOURCE_DESC::buffer(256, D3D12_RESOURCE_FLAG_NONE);
    let res2_desc = D3D12_RESOURCE_DESC::buffer(512, D3D12_RESOURCE_FLAG_NONE);
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let mut res1 = std::ptr::null_mut();
    let mut res2 = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_placed_resource)(
                dev_ptr,
                heap1,
                0,
                &res1_desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut res1,
            )
        },
        S_OK
    );
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_placed_resource)(
                dev_ptr,
                heap2,
                0,
                &res2_desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut res2,
            )
        },
        S_OK
    );

    let res_vtbl = unsafe { (*(res1 as *const ID3D12Resource)).vtbl };
    let res1_vtbl_word = unsafe { *(res1 as *const usize) };
    let res2_vtbl_word = unsafe { *(res2 as *const usize) };
    let res1_rc = unsafe { (*(res1 as *const ID3D12Resource)).ref_count() };
    let res2_rc = unsafe { (*(res2 as *const ID3D12Resource)).ref_count() };
    let res_sentinel = D3D12_RESOURCE_DESC::buffer(0xA5A5_A5A5, 0x5A5A);

    unsafe {
        // ID3D12Resource MSVC C++ member convention: (this, out).
        let mut out_msvc = res_sentinel;
        let ret = ((*res_vtbl).get_desc)(res1, std::ptr::from_mut(&mut out_msvc).cast());
        assert_eq!(ret, std::ptr::from_mut(&mut out_msvc));
        assert_eq!(out_msvc, res1_desc);
        assert_eq!(*(res1 as *const usize), res1_vtbl_word);
        assert_eq!((*(res1 as *const ID3D12Resource)).ref_count(), res1_rc);

        // ID3D12Resource C/Rust sret-first convention: (out, this).
        let mut out_sret = res_sentinel;
        let ret = ((*res_vtbl).get_desc)(std::ptr::from_mut(&mut out_sret).cast(), res1);
        assert_eq!(ret, std::ptr::from_mut(&mut out_sret));
        assert_eq!(out_sret, res1_desc);
        assert_eq!(*(res1 as *const usize), res1_vtbl_word);
        assert_eq!((*(res1 as *const ID3D12Resource)).ref_count(), res1_rc);

        // ID3D12Resource refusals.
        let mut untouched = res_sentinel;
        assert!(
            ((*res_vtbl).get_desc)(
                std::ptr::null_mut(),
                std::ptr::from_mut(&mut untouched).cast()
            )
            .is_null()
        );
        assert_eq!(untouched, res_sentinel);
        assert!(((*res_vtbl).get_desc)(res1, std::ptr::null_mut()).is_null());
        assert!(((*res_vtbl).get_desc)(std::ptr::null_mut(), res1).is_null());

        let mut buf = [0xA5u8; size_of::<D3D12_RESOURCE_DESC>() + 8];
        let misaligned = buf.as_mut_ptr().add(1);
        assert!(((*res_vtbl).get_desc)(res1, misaligned.cast()).is_null());
        assert!(((*res_vtbl).get_desc)(misaligned.cast(), res1).is_null());
        assert!(buf.iter().all(|&b| b == 0xA5));

        assert!(((*res_vtbl).get_desc)(res1, res1).is_null());
        assert!(((*res_vtbl).get_desc)(res1, res2).is_null());
        assert!(((*res_vtbl).get_desc)(res2, res1).is_null());
        assert_eq!(*(res1 as *const usize), res1_vtbl_word);
        assert_eq!(*(res2 as *const usize), res2_vtbl_word);
        assert_eq!((*(res1 as *const ID3D12Resource)).ref_count(), res1_rc);
        assert_eq!((*(res2 as *const ID3D12Resource)).ref_count(), res2_rc);

        // Dropped objects are unregistered and refused.
        assert_eq!(com_release(res2), 0);
        let mut stale_res_out = res_sentinel;
        assert!(
            ((*res_vtbl).get_desc)(res2, std::ptr::from_mut(&mut stale_res_out).cast()).is_null()
        );
        assert!(
            ((*res_vtbl).get_desc)(std::ptr::from_mut(&mut stale_res_out).cast(), res2).is_null()
        );
        assert_eq!(stale_res_out, res_sentinel);

        assert_eq!(com_release(res1), 0);
        assert_eq!(com_release(heap2), 0);
        let mut stale_heap_out = heap_sentinel;
        assert!(
            ((*heap_vtbl).get_desc)(heap2, std::ptr::from_mut(&mut stale_heap_out).cast())
                .is_null()
        );
        assert!(
            ((*heap_vtbl).get_desc)(std::ptr::from_mut(&mut stale_heap_out).cast(), heap2)
                .is_null()
        );
        assert_eq!(stale_heap_out, heap_sentinel);

        assert_eq!(com_release(heap1), 0);
        assert_eq!(com_release(dev_ptr), 0);
    }
}

#[test]
fn open_existing_heap_unsupported_riid_destroys_local_heap() {
    let host = Arc::new(HeapTestHost::new(true));
    let ctx = make_ctx(
        host_dyn(&host),
        Some(query_for(TEST_ADDRESS, Some(full_geometry()))),
    );
    let _guard = ctx.enter();
    let dev_ptr = create_runtime_device_ptr(&ctx);
    let open = open_existing_heap_fn(dev_ptr);

    let mut heap_ptr = 0x1111usize as *mut c_void;
    assert_eq!(
        unsafe {
            open(
                dev_ptr,
                TEST_ADDRESS as *const c_void,
                &bogus_guid(),
                &mut heap_ptr,
            )
        },
        E_NOINTERFACE
    );
    assert!(heap_ptr.is_null());
    assert_eq!(host.created.lock().unwrap().len(), 1);
    let created_ids = host.created_ids.lock().unwrap();
    assert_eq!(created_ids.len(), 1);
    assert_eq!(*host.destroyed.lock().unwrap(), *created_ids);
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
}

#[test]
fn open_existing_heap_rejects_interior_offset() {
    let interior = TEST_ADDRESS + 0x1000;
    let host = Arc::new(HeapTestHost::new(true));
    let (hr, heap_ptr, host) = slot48_call(
        host,
        interior,
        Some(full_geometry()),
        interior as *const c_void,
        &IID_ID3D12HEAP,
    );
    assert_eq!(hr, E_INVALIDARG);
    assert!(heap_ptr.is_null());
    assert!(host.created.lock().unwrap().is_empty());
    assert!(host.destroyed.lock().unwrap().is_empty());
}

#[test]
fn open_existing_heap_rejects_unknown_address() {
    let host = Arc::new(HeapTestHost::new(true));
    let (hr, heap_ptr, host) = slot48_call(
        host,
        TEST_ADDRESS,
        None,
        TEST_ADDRESS as *const c_void,
        &IID_ID3D12HEAP,
    );
    assert_eq!(hr, E_INVALIDARG);
    assert!(heap_ptr.is_null());
    assert!(host.created.lock().unwrap().is_empty());
    assert!(host.destroyed.lock().unwrap().is_empty());
}

#[test]
fn open_existing_heap_rejects_uncommitted_allocation() {
    let geom = GuestVirtualAllocation {
        committed: false,
        ..full_geometry()
    };
    let host = Arc::new(HeapTestHost::new(true));
    let (hr, heap_ptr, host) = slot48_call(
        host,
        TEST_ADDRESS,
        Some(geom),
        TEST_ADDRESS as *const c_void,
        &IID_ID3D12HEAP,
    );
    assert_eq!(hr, E_INVALIDARG);
    assert!(heap_ptr.is_null());
    assert!(host.created.lock().unwrap().is_empty());
    assert!(host.destroyed.lock().unwrap().is_empty());
}

#[test]
fn open_existing_heap_handles_null_arguments_and_invalid_device() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_for = Arc::clone(&calls);
    let geom = full_geometry();
    let query: VirtualAllocationQueryCallback = Arc::new(move |addr| {
        calls_for.fetch_add(1, Ordering::Relaxed);
        if addr == TEST_ADDRESS {
            Some(geom)
        } else {
            None
        }
    });
    let host = Arc::new(HeapTestHost::new(true));
    let ctx = make_ctx(host_dyn(&host), Some(query));
    let _guard = ctx.enter();
    let dev_ptr = create_runtime_device_ptr(&ctx);
    let open = open_existing_heap_fn(dev_ptr);

    // Null ppvHeap -> E_POINTER before any other validation.
    assert_eq!(
        unsafe {
            open(
                dev_ptr,
                TEST_ADDRESS as *const c_void,
                &IID_ID3D12HEAP,
                std::ptr::null_mut(),
            )
        },
        E_POINTER
    );

    // Null pAddress with valid out -> E_INVALIDARG and prefilled out zeroed.
    let mut heap_ptr = 0x2222usize as *mut c_void;
    assert_eq!(
        unsafe { open(dev_ptr, std::ptr::null(), &IID_ID3D12HEAP, &mut heap_ptr,) },
        E_INVALIDARG
    );
    assert!(heap_ptr.is_null());

    // Null this -> E_INVALIDARG, out zeroed, never dereferenced.
    heap_ptr = 0x3333usize as *mut c_void;
    assert_eq!(
        unsafe {
            open(
                std::ptr::null_mut(),
                TEST_ADDRESS as *const c_void,
                &IID_ID3D12HEAP,
                &mut heap_ptr,
            )
        },
        E_INVALIDARG
    );
    assert!(heap_ptr.is_null());

    // Non-device sentinel this -> E_INVALIDARG via the live-device registry gate.
    heap_ptr = 0x4444usize as *mut c_void;
    assert_eq!(
        unsafe {
            open(
                0x1000usize as *mut c_void,
                TEST_ADDRESS as *const c_void,
                &IID_ID3D12HEAP,
                &mut heap_ptr,
            )
        },
        E_INVALIDARG
    );
    assert!(heap_ptr.is_null());

    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert!(host.created.lock().unwrap().is_empty());
    assert!(host.destroyed.lock().unwrap().is_empty());
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
}

#[test]
fn open_existing_heap_without_callback_returns_notimpl() {
    // Runtime context created without `.with_virtual_allocation_query(...)`.
    {
        let host = Arc::new(HeapTestHost::new(true));
        let ctx = make_ctx(host_dyn(&host), None);
        let _guard = ctx.enter();
        let dev_ptr = create_runtime_device_ptr(&ctx);
        let open = open_existing_heap_fn(dev_ptr);
        let mut heap_ptr = 0x5555usize as *mut c_void;
        assert_eq!(
            unsafe {
                open(
                    dev_ptr,
                    TEST_ADDRESS as *const c_void,
                    &IID_ID3D12HEAP,
                    &mut heap_ptr,
                )
            },
            E_NOTIMPL
        );
        assert!(heap_ptr.is_null());
        assert!(host.created.lock().unwrap().is_empty());
        assert!(host.destroyed.lock().unwrap().is_empty());
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }

    // Direct `create_device` constructor has no query callback either.
    {
        let host = Arc::new(HeapTestHost::new(true));
        let dev = create_device(host_dyn(&host));
        let dev_ptr = dev.as_void_ptr();
        let open = open_existing_heap_fn(dev_ptr);
        let mut heap_ptr = 0x6666usize as *mut c_void;
        assert_eq!(
            unsafe {
                open(
                    dev_ptr,
                    TEST_ADDRESS as *const c_void,
                    &IID_ID3D12HEAP,
                    &mut heap_ptr,
                )
            },
            E_NOTIMPL
        );
        assert!(heap_ptr.is_null());
        assert!(host.created.lock().unwrap().is_empty());
        assert!(host.destroyed.lock().unwrap().is_empty());
        drop(dev);
    }
}

#[test]
fn open_existing_heap_requires_placed_resource_capability() {
    // Plain MockHost reports placed_resources == false.
    {
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let ctx = make_ctx(host, Some(query_for(TEST_ADDRESS, Some(full_geometry()))));
        let _guard = ctx.enter();
        let dev_ptr = create_runtime_device_ptr(&ctx);
        let open = open_existing_heap_fn(dev_ptr);
        let mut heap_ptr = 0x7777usize as *mut c_void;
        assert_eq!(
            unsafe {
                open(
                    dev_ptr,
                    TEST_ADDRESS as *const c_void,
                    &IID_ID3D12HEAP,
                    &mut heap_ptr,
                )
            },
            E_NOTIMPL
        );
        assert!(heap_ptr.is_null());
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }

    // HeapTestHost with placed_resources disabled proves the host is never called.
    {
        let host = Arc::new(HeapTestHost::new(false));
        let (hr, heap_ptr, host) = slot48_call(
            host,
            TEST_ADDRESS,
            Some(full_geometry()),
            TEST_ADDRESS as *const c_void,
            &IID_ID3D12HEAP,
        );
        assert_eq!(hr, E_NOTIMPL);
        assert!(heap_ptr.is_null());
        assert!(host.created.lock().unwrap().is_empty());
        assert!(host.destroyed.lock().unwrap().is_empty());
    }
}

#[test]
fn open_existing_heap_maps_host_create_heap_errors() {
    let cases = [
        (GpuError::OutOfMemory, E_OUTOFMEMORY),
        (GpuError::Unsupported("placed resources"), E_NOTIMPL),
        (GpuError::InvalidArgument("synthetic heap failure"), E_FAIL),
    ];
    for (injected, expected) in cases {
        let host = Arc::new(HeapTestHost::new(true));
        host.set_create_heap_failure(Some(injected));
        let (hr, heap_ptr, host) = slot48_call(
            host,
            TEST_ADDRESS,
            Some(full_geometry()),
            TEST_ADDRESS as *const c_void,
            &IID_ID3D12HEAP,
        );
        assert_eq!(hr, expected);
        assert!(heap_ptr.is_null());
        assert_eq!(host.created.lock().unwrap().len(), 1);
        assert!(host.created_ids.lock().unwrap().is_empty());
        assert!(host.destroyed.lock().unwrap().is_empty());
    }
}

#[test]
fn open_existing_heap_rejects_huge_and_malformed_geometry_before_host_call() {
    let max_buffer_bytes = MockHost::new().features().max_buffer_bytes;
    assert_ne!(max_buffer_bytes, 0);

    let huge = GuestVirtualAllocation {
        allocation_size: usize::try_from(max_buffer_bytes + 64 * 1024).unwrap(),
        ..full_geometry()
    };
    let (hr, heap_ptr, host) = slot48_call(
        Arc::new(HeapTestHost::new(true)),
        TEST_ADDRESS,
        Some(huge),
        TEST_ADDRESS as *const c_void,
        &IID_ID3D12HEAP,
    );
    assert_eq!(hr, E_OUTOFMEMORY);
    assert!(heap_ptr.is_null());
    assert!(host.created.lock().unwrap().is_empty());

    let over_i64 = GuestVirtualAllocation {
        allocation_size: usize::try_from((i64::MAX as u64 / (64 * 1024) + 1) * (64 * 1024))
            .unwrap(),
        ..full_geometry()
    };
    let (hr, heap_ptr, host) = slot48_call(
        Arc::new(HeapTestHost::new(true)),
        TEST_ADDRESS,
        Some(over_i64),
        TEST_ADDRESS as *const c_void,
        &IID_ID3D12HEAP,
    );
    assert_eq!(hr, E_OUTOFMEMORY);
    assert!(heap_ptr.is_null());
    assert!(host.created.lock().unwrap().is_empty());

    let misaligned = GuestVirtualAllocation {
        allocation_size: 64 * 1024 + 1,
        ..full_geometry()
    };
    let (hr, heap_ptr, host) = slot48_call(
        Arc::new(HeapTestHost::new(true)),
        TEST_ADDRESS,
        Some(misaligned),
        TEST_ADDRESS as *const c_void,
        &IID_ID3D12HEAP,
    );
    assert_eq!(hr, E_INVALIDARG);
    assert!(heap_ptr.is_null());
    assert!(host.created.lock().unwrap().is_empty());

    let zero_size = GuestVirtualAllocation {
        allocation_size: 0,
        ..full_geometry()
    };
    let (hr, heap_ptr, host) = slot48_call(
        Arc::new(HeapTestHost::new(true)),
        TEST_ADDRESS,
        Some(zero_size),
        TEST_ADDRESS as *const c_void,
        &IID_ID3D12HEAP,
    );
    assert_eq!(hr, E_INVALIDARG);
    assert!(heap_ptr.is_null());
    assert!(host.created.lock().unwrap().is_empty());
}

#[test]
fn open_existing_heap_supports_placed_buffers() {
    let host = Arc::new(HeapTestHost::new(true));
    let ctx = make_ctx(
        host_dyn(&host),
        Some(query_for(TEST_ADDRESS, Some(full_geometry()))),
    );
    let _guard = ctx.enter();
    let dev_ptr = create_runtime_device_ptr(&ctx);
    let open = open_existing_heap_fn(dev_ptr);
    let mut heap_ptr = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            open(
                dev_ptr,
                TEST_ADDRESS as *const c_void,
                &IID_ID3D12HEAP,
                &mut heap_ptr,
            )
        },
        S_OK
    );
    assert!(!heap_ptr.is_null());

    let res_desc = D3D12_RESOURCE_DESC::buffer(256, D3D12_RESOURCE_FLAG_NONE);
    let mut res_ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: `dev_ptr` is a live device, `heap_ptr` a live heap from slot 48, `res_desc` a
    // stack descriptor, and `res_ptr` a valid out pointer.
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let hr = unsafe {
        ((*dev.vtbl).create_placed_resource)(
            dev_ptr,
            heap_ptr,
            0,
            &res_desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut res_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!res_ptr.is_null());

    {
        let placed = host.placed_buffers.lock().unwrap();
        assert_eq!(placed.len(), 1);
        let created_ids = host.created_ids.lock().unwrap();
        assert_eq!(created_ids.len(), 1);
        assert_eq!(placed[0].0, created_ids[0]);
        assert_eq!(placed[0].1, 0);
        assert_eq!(placed[0].2.memory, MemoryClass::Upload);
        assert_eq!(placed[0].2.size, 256);
    }

    // SAFETY: `res_ptr` is a live `ID3D12Resource` COM pointer.
    let res = unsafe { &*(res_ptr as *const ID3D12Resource) };
    let mut got_desc = D3D12_RESOURCE_DESC::buffer(0, 0);
    let got_desc_ret =
        unsafe { ((*res.vtbl).get_desc)(res_ptr, std::ptr::from_mut(&mut got_desc).cast()) };
    assert_eq!(got_desc_ret, std::ptr::from_mut(&mut got_desc));
    assert_eq!(got_desc, res_desc);

    let mut props = D3D12_HEAP_PROPERTIES::default();
    let mut heap_flags = u32::MAX;
    assert_eq!(
        unsafe { ((*res.vtbl).get_heap_properties)(res_ptr, &mut props, &mut heap_flags) },
        S_OK
    );
    assert_eq!(props, expected_heap_desc().properties);
    // Placed resource reports the bound diagnostic heap's 0x21 flags, not an unknown zero.
    assert_eq!(heap_flags, 0x21);
    assert_eq!(
        heap_flags,
        D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER
    );

    assert_eq!(unsafe { com_release(res_ptr) }, 0);
    assert_eq!(unsafe { com_release(heap_ptr) }, 0);
    let created_ids = host.created_ids.lock().unwrap();
    assert_eq!(*host.destroyed.lock().unwrap(), *created_ids);
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
}

#[test]
fn check_feature_support_reports_existing_heap_support() {
    let size = size_of::<D3D12_FEATURE_DATA_EXISTING_HEAPS>() as u32;

    // HeapTestHost (placed_resources = true) with a virtual-allocation query -> TRUE.
    {
        let host = Arc::new(HeapTestHost::new(true));
        let ctx = make_ctx(
            host_dyn(&host),
            Some(query_for(TEST_ADDRESS, Some(full_geometry()))),
        );
        let _guard = ctx.enter();
        let dev_ptr = create_runtime_device_ptr(&ctx);
        let (hr, data) = check_existing_heaps(dev_ptr, size);
        assert_eq!(hr, S_OK);
        assert_eq!(data.supported, 1);
        let (hr_wrong_zero, _) = check_existing_heaps(dev_ptr, 0);
        assert_eq!(hr_wrong_zero, E_INVALIDARG);
        let (hr_wrong_size, _) = check_existing_heaps(dev_ptr, size - 1);
        assert_eq!(hr_wrong_size, E_INVALIDARG);
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }

    // Direct MockHost device without a query callback -> FALSE.
    {
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let dev = create_device(host);
        let (hr, data) = check_existing_heaps(dev.as_void_ptr(), size);
        assert_eq!(hr, S_OK);
        assert_eq!(data.supported, 0);
    }

    // MockHost with a query callback still lacks placed_resources -> FALSE.
    {
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let ctx = make_ctx(host, Some(query_for(TEST_ADDRESS, Some(full_geometry()))));
        let _guard = ctx.enter();
        let dev_ptr = create_runtime_device_ptr(&ctx);
        let (hr, data) = check_existing_heaps(dev_ptr, size);
        assert_eq!(hr, S_OK);
        assert_eq!(data.supported, 0);
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }

    // Xbox-origin device never exposes the Windows slot-48 heap handler, even with a
    // capable host and an installed allocation query -> FALSE.
    {
        let host = Arc::new(HeapTestHost::new(true));
        let ctx = make_ctx(
            host_dyn(&host),
            Some(query_for(TEST_ADDRESS, Some(full_geometry()))),
        );
        let _guard = ctx.enter();
        let dev_ptr = create_xbox_runtime_device_ptr(&ctx);
        let (hr, data) = check_existing_heaps(dev_ptr, size);
        assert_eq!(hr, S_OK);
        assert_eq!(data.supported, 0);
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }
}

#[test]
fn xbox_slot48_create_command_queue_preserves_desc_and_skips_heap_handler() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_for = Arc::clone(&calls);
    let geom = full_geometry();
    let query: VirtualAllocationQueryCallback = Arc::new(move |addr| {
        calls_for.fetch_add(1, Ordering::Relaxed);
        (addr == TEST_ADDRESS).then_some(geom)
    });
    // placed_resources = false: a Windows heap handler would refuse with E_NOTIMPL and
    // consult the query callback; the Xbox slot-48 queue path must do neither.
    let host = Arc::new(HeapTestHost::new(false));
    let ctx = make_ctx(host_dyn(&host), Some(query));
    let _guard = ctx.enter();
    let dev_ptr = create_xbox_runtime_device_ptr(&ctx);
    let slot48 = open_existing_heap_fn(dev_ptr);

    let desc = D3D12_COMMAND_QUEUE_DESC {
        ty: D3D12_COMMAND_LIST_TYPE_COPY,
        priority: 7,
        flags: 0x1,
        node_mask: 0x5,
    };
    let mut queue_ptr = 0x1234usize as *mut c_void;
    assert_eq!(
        unsafe {
            slot48(
                dev_ptr,
                std::ptr::from_ref(&desc).cast(),
                &IID_ID3D12COMMAND_QUEUE,
                &mut queue_ptr,
            )
        },
        S_OK
    );
    assert!(!queue_ptr.is_null());
    assert_ne!(queue_ptr, 0x1234usize as *mut c_void);
    assert_eq!(queue_desc(queue_ptr), desc);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert!(host.created.lock().unwrap().is_empty());
    assert!(host.destroyed.lock().unwrap().is_empty());

    // QI convention supports the queue IID and normal refcount release.
    let mut qi_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        com_qi(queue_ptr, &IID_ID3D12COMMAND_QUEUE, &mut qi_ptr),
        S_OK
    );
    assert_eq!(qi_ptr, queue_ptr);
    let queue = unsafe { &*(queue_ptr as *const ID3D12CommandQueue) };
    assert_eq!(queue.ref_count(), 2);
    assert_eq!(unsafe { com_release(qi_ptr) }, 1);
    assert_eq!(unsafe { com_release(queue_ptr) }, 0);

    // Zeroed descriptor is accepted and round-trips through GetDesc.
    let zero_desc = D3D12_COMMAND_QUEUE_DESC::default();
    let mut zero_queue: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            slot48(
                dev_ptr,
                std::ptr::from_ref(&zero_desc).cast(),
                &IID_ID3D12COMMAND_QUEUE,
                &mut zero_queue,
            )
        },
        S_OK
    );
    assert!(!zero_queue.is_null());
    assert_eq!(queue_desc(zero_queue), zero_desc);
    assert_eq!(unsafe { com_release(zero_queue) }, 0);

    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert!(host.created.lock().unwrap().is_empty());
    assert!(host.destroyed.lock().unwrap().is_empty());
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
}

#[test]
fn xbox_slot48_validation_and_riid_conventions() {
    let host = Arc::new(HeapTestHost::new(true));
    let ctx = make_ctx(
        host_dyn(&host),
        Some(query_for(TEST_ADDRESS, Some(full_geometry()))),
    );
    let _guard = ctx.enter();
    let dev_ptr = create_xbox_runtime_device_ptr(&ctx);
    let slot48 = open_existing_heap_fn(dev_ptr);
    let desc = D3D12_COMMAND_QUEUE_DESC {
        ty: 1,
        priority: 3,
        flags: 0x1,
        node_mask: 0x2,
    };
    let desc_ptr = std::ptr::from_ref(&desc).cast::<c_void>();

    // Null ppv_queue -> E_POINTER without dereferencing desc or riid.
    assert_eq!(
        unsafe {
            slot48(
                dev_ptr,
                desc_ptr,
                &IID_ID3D12COMMAND_QUEUE,
                std::ptr::null_mut(),
            )
        },
        E_POINTER
    );

    // Null desc pointer with valid out -> E_INVALIDARG and out zeroed.
    let mut out = 0x2222usize as *mut c_void;
    assert_eq!(
        unsafe {
            slot48(
                dev_ptr,
                std::ptr::null(),
                &IID_ID3D12COMMAND_QUEUE,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert!(out.is_null());

    // Null and non-device sentinel `this` fail at the registry gate before desc/riid reads.
    let sentinel_desc = 0x1000usize as *const c_void;
    out = 0x3333usize as *mut c_void;
    assert_eq!(
        unsafe {
            slot48(
                std::ptr::null_mut(),
                sentinel_desc,
                std::ptr::null(),
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert!(out.is_null());
    out = 0x4444usize as *mut c_void;
    assert_eq!(
        unsafe {
            slot48(
                0x1000usize as *mut c_void,
                sentinel_desc,
                std::ptr::null(),
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert!(out.is_null());

    // Null riid -> raw queue pointer S_OK (return_com_interface convention).
    let mut raw_queue = 0x5555usize as *mut c_void;
    assert_eq!(
        unsafe { slot48(dev_ptr, desc_ptr, std::ptr::null(), &mut raw_queue) },
        S_OK
    );
    assert!(!raw_queue.is_null());
    assert_eq!(queue_desc(raw_queue), desc);
    assert_eq!(unsafe { com_release(raw_queue) }, 0);

    // Unsupported and non-queue riids -> E_NOINTERFACE, out zeroed, no queue leaked.
    for iid in [bogus_guid(), IID_ID3D12HEAP] {
        let mut queue_ptr = 0x6666usize as *mut c_void;
        assert_eq!(
            unsafe { slot48(dev_ptr, desc_ptr, &iid, &mut queue_ptr) },
            E_NOINTERFACE
        );
        assert!(queue_ptr.is_null());
    }
    assert!(host.created.lock().unwrap().is_empty());
    assert!(host.destroyed.lock().unwrap().is_empty());
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
}

#[test]
fn slot48_dispatch_is_selected_by_device_origin() {
    let host = Arc::new(HeapTestHost::new(true));
    let desc = D3D12_COMMAND_QUEUE_DESC {
        ty: 1,
        priority: 4,
        flags: 0x1,
        node_mask: 0x1,
    };

    // Windows-origin device: slot 48 is OpenExistingHeapFromAddress. A stack descriptor
    // pointer is not a tracked guest allocation, so it is rejected and never creates a queue.
    {
        let ctx = make_ctx(
            host_dyn(&host),
            Some(query_for(TEST_ADDRESS, Some(full_geometry()))),
        );
        let _guard = ctx.enter();
        let dev_ptr = create_runtime_device_ptr(&ctx);
        let slot48 = open_existing_heap_fn(dev_ptr);
        let mut out = 0x7777usize as *mut c_void;
        assert_eq!(
            unsafe {
                slot48(
                    dev_ptr,
                    std::ptr::from_ref(&desc).cast(),
                    &IID_ID3D12COMMAND_QUEUE,
                    &mut out,
                )
            },
            E_INVALIDARG
        );
        assert!(out.is_null());
        assert!(host.created.lock().unwrap().is_empty());
        assert!(host.destroyed.lock().unwrap().is_empty());
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }

    // Xbox-origin device: the same descriptor pointer creates a queue.
    {
        let ctx = make_ctx(
            host_dyn(&host),
            Some(query_for(TEST_ADDRESS, Some(full_geometry()))),
        );
        let _guard = ctx.enter();
        let dev_ptr = create_xbox_runtime_device_ptr(&ctx);
        let slot48 = open_existing_heap_fn(dev_ptr);
        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                slot48(
                    dev_ptr,
                    std::ptr::from_ref(&desc).cast(),
                    &IID_ID3D12COMMAND_QUEUE,
                    &mut queue_ptr,
                )
            },
            S_OK
        );
        assert!(!queue_ptr.is_null());
        assert_eq!(queue_desc(queue_ptr), desc);
        assert_eq!(unsafe { com_release(queue_ptr) }, 0);
        assert!(host.created.lock().unwrap().is_empty());
        assert!(host.destroyed.lock().unwrap().is_empty());
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }
}

#[test]
fn open_existing_heap_constants_match_public_sdk_values() {
    assert_eq!(D3D12_CPU_PAGE_PROPERTY_UNKNOWN, 0);
    assert_eq!(D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE, 1);
    assert_eq!(D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE, 2);
    assert_eq!(D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, 3);
    assert_eq!(D3D12_MEMORY_POOL_UNKNOWN, 0);
    assert_eq!(D3D12_MEMORY_POOL_L0, 1);
    assert_eq!(D3D12_MEMORY_POOL_L1, 2);
    assert_eq!(D3D12_HEAP_FLAG_SHARED, 0x1);
    assert_eq!(D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER, 0x20);
    assert_eq!(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, 65_536);
    assert_eq!(D3D12_FEATURE_EXISTING_HEAPS, 22);
    assert_eq!(size_of::<D3D12_FEATURE_DATA_EXISTING_HEAPS>(), 4);
}

/// Test-only `HostGpu` wrapper around `MockHost` that records heap and placed-buffer calls.
struct HeapTestHost {
    inner: MockHost,
    features: Features,
    created: Mutex<Vec<MemoryHeapDesc>>,
    created_ids: Mutex<Vec<HeapId>>,
    destroyed: Mutex<Vec<HeapId>>,
    placed_buffers: Mutex<Vec<(HeapId, u64, BufferDesc)>>,
    fail_create_heap: Mutex<Option<GpuError>>,
    next_heap_index: AtomicU32,
    next_buffer_index: AtomicU32,
}

impl HeapTestHost {
    fn new(placed_resources: bool) -> Self {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.placed_resources = placed_resources;
        Self {
            inner,
            features,
            created: Mutex::new(Vec::new()),
            created_ids: Mutex::new(Vec::new()),
            destroyed: Mutex::new(Vec::new()),
            placed_buffers: Mutex::new(Vec::new()),
            fail_create_heap: Mutex::new(None),
            next_heap_index: AtomicU32::new(0),
            next_buffer_index: AtomicU32::new(0),
        }
    }

    fn set_create_heap_failure(&self, error: Option<GpuError>) {
        *self.fail_create_heap.lock().unwrap() = error;
    }
}

impl HostGpu for HeapTestHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }

    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
    }

    fn features(&self) -> &Features {
        &self.features
    }

    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_buffer(desc)
    }

    fn destroy_buffer(&self, buffer: BufferId) {
        let _ = buffer;
    }

    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        self.inner.buffer_desc(buffer)
    }

    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        Ok(0x1000_0000 + u64::from(buffer.index()) * 0x1_0000)
    }

    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        self.inner.map_buffer(buffer, offset, size)
    }

    fn unmap_buffer(&self, range: MappedRange<'_>) {
        self.inner.unmap_buffer(range);
    }

    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }

    fn destroy_texture(&self, texture: TextureId) {
        self.inner.destroy_texture(texture);
    }

    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        self.inner.texture_desc(texture)
    }

    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.inner.create_texture_view(desc)
    }

    fn destroy_texture_view(&self, view: TextureViewId) {
        self.inner.destroy_texture_view(view);
    }

    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }

    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap);
    }

    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
    }

    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }

    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }

    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
    }

    fn destroy_root_signature(&self, signature: RootSignatureId) {
        self.inner.destroy_root_signature(signature);
    }

    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }

    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline);
    }

    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }

    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        self.inner.destroy_compute_pipeline(pipeline);
    }

    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.inner.create_command_list(kind)
    }

    fn destroy_command_list(&self, list: CommandListId) {
        self.inner.destroy_command_list(list);
    }

    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(list)
    }

    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(list)
    }

    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.reset_command_list(list)
    }

    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.inner.barriers(list, barriers)
    }

    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.inner.copy_buffer(list, copy)
    }

    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.inner.copy_texture(list, copy)
    }

    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_buffer_to_texture(list, copy)
    }

    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture_to_buffer(list, copy)
    }

    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(list, view, color)
    }

    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(list, view, depth, stencil)
    }

    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(list, desc)
    }

    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(list)
    }

    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }

    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(list, scissors)
    }

    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_graphics_pipeline(list, pipeline)
    }

    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_compute_pipeline(list, pipeline)
    }

    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.inner.set_root_constants(list, constants)
    }

    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.inner.set_root_descriptor(list, descriptor)
    }

    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.inner.set_descriptor_table(list, table)
    }

    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(list, first_slot, views)
    }

    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.inner.set_index_buffer(list, view)
    }

    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.inner.draw(list, args)
    }

    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.inner.draw_indexed(list, args)
    }

    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.inner.dispatch(list, args)
    }

    fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
        self.inner.create_fence(initial_value)
    }

    fn destroy_fence(&self, fence: FenceId) {
        self.inner.destroy_fence(fence);
    }

    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        self.inner.fence_value(fence)
    }

    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        self.inner.submit(desc)
    }

    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.inner.wait_fence(fence, value, timeout_ns)
    }

    fn wait_idle(&self) -> GpuResult<()> {
        self.inner.wait_idle()
    }

    fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        self.inner.create_swapchain(desc)
    }

    fn destroy_swapchain(&self, swapchain: SwapchainId) {
        self.inner.destroy_swapchain(swapchain);
    }

    fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
        self.inner.swapchain_info(swapchain)
    }

    fn acquire_next_image(
        &self,
        swapchain: SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage> {
        self.inner.acquire_next_image(swapchain, timeout_ns)
    }

    fn present(&self, swapchain: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
        self.inner.present(swapchain, image)
    }

    fn resize_swapchain(
        &self,
        swapchain: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<SwapchainInfo> {
        self.inner.resize_swapchain(swapchain, width, height)
    }

    fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
        self.created.lock().unwrap().push(*desc);
        if let Some(error) = *self.fail_create_heap.lock().unwrap() {
            return Err(error);
        }
        let index = self.next_heap_index.fetch_add(1, Ordering::Relaxed);
        let id = HeapId::new(index, 1);
        self.created_ids.lock().unwrap().push(id);
        Ok(id)
    }

    fn destroy_heap(&self, heap: HeapId) {
        self.destroyed.lock().unwrap().push(heap);
    }

    fn create_placed_buffer(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &BufferDesc,
    ) -> GpuResult<BufferId> {
        {
            let created_ids = self.created_ids.lock().unwrap();
            let destroyed = self.destroyed.lock().unwrap();
            assert!(
                created_ids.contains(&heap) && !destroyed.contains(&heap),
                "placed buffer must reference a live created heap"
            );
        }
        self.placed_buffers
            .lock()
            .unwrap()
            .push((heap, offset, *desc));
        let index = self.next_buffer_index.fetch_add(1, Ordering::Relaxed);
        Ok(BufferId::new(index, 1))
    }
}
