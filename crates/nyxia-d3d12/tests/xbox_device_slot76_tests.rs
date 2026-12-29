//! Xbox-origin device slot 76: the short shape (the seven arguments of
//! `CreateCommittedResource`) beside the long `CreateCommittedResource3` one.
//!
//! All descriptors, pointers and host values are synthetic.

use std::ffi::c_void;
use std::mem::transmute;
use std::sync::{Arc, Mutex};

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;
use nyxia_d3d12::com::{
    E_INVALIDARG, E_NOTIMPL, E_POINTER, GUID, IID_ID3D12DEVICE_CHILD, IID_ID3D12DEVICE11,
    IID_ID3D12OBJECT, IID_ID3D12PAGEABLE, IID_ID3D12RESOURCE, IID_IUNKNOWN, IUnknownVtbl, S_FALSE,
    S_OK,
};
use nyxia_d3d12::trace::guid_to_bytes;
use nyxia_d3d12::types::{
    D3D12_BARRIER_LAYOUT_COMMON, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_S, DXGI_FORMAT_R8G8B8A8_UNORM,
};
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, GuestAllocationOutcome, GuestResourceAllocator,
    nyxia_guest_fn_ptr, win64_d3d12_xbox_create_device,
};

const GPU_FLAGS: u32 =
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
/// What a word that the short caller never passed might hold.
const JUNK: usize = 0x0BAD_0BAD_0BAD_0BA8;
const SENTINEL: usize = 0x5EED_5EED_5EED_5EED;
/// Whether the host can say what a pointer may be used for. Without that, every short call is
/// refused, and no test hands in a bad pointer that the long shape would read.
const HOST_PROBES: bool = cfg!(any(windows, target_os = "linux"));
static READ_ONLY_OUT: [usize; 1] = [SENTINEL];

/// Slot 76 as eleven machine words.
type Slot76Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ) -> i32
);
type GetDescFn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(*mut c_void, *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC
);

/// Backs each creation with real memory and records its size.
#[derive(Default)]
struct RecordingAllocator {
    taken: Mutex<Vec<Vec<u8>>>,
}

impl GuestResourceAllocator for RecordingAllocator {
    fn allocate(&self, size: usize, _attributes: u64) -> GuestAllocationOutcome {
        let memory = vec![0u8; size];
        let address = memory.as_ptr() as usize;
        self.taken.lock().unwrap().push(memory);
        GuestAllocationOutcome::Allocated(address)
    }

    fn free(&self, _address: usize, _attributes: u64) {}
}

unsafe fn slot(object: *mut c_void, index: usize) -> usize {
    // SAFETY: the caller passes a live COM object and an index inside its table.
    unsafe { *(*(object as *const *const usize)).add(index) }
}

unsafe fn release(object: *mut c_void) {
    // SAFETY: the caller passes a live COM object.
    unsafe {
        let vtbl = *(object as *const *const IUnknownVtbl);
        ((*vtbl).release)(object);
    }
}

/// Run `test` with an Xbox-origin device whose committed resources take guest memory.
fn with_device(test: impl FnOnce(*mut c_void, &RecordingAllocator)) {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let allocator = Arc::new(RecordingAllocator::default());
    let context = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None)
        .with_guest_resource_allocator(allocator.clone());
    let _entered = context.enter();
    let iid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut device: *mut c_void = std::ptr::null_mut();
    // SAFETY: a 16-byte IID and a writable out pointer.
    let hr = unsafe {
        win64_d3d12_xbox_create_device(std::ptr::null_mut(), std::ptr::null(), &iid, &mut device)
    };
    assert_eq!(hr, S_OK);
    test(device, &allocator);
    // SAFETY: the device is live and released once.
    unsafe { release(device) };
}

fn default_heap() -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        ty: D3D12_HEAP_TYPE_DEFAULT,
        ..D3D12_HEAP_PROPERTIES::default()
    }
}

/// 1920x1080 RGBA8, render target and unordered access, layout `0x101`.
fn target_desc() -> D3D12_RESOURCE_DESC {
    let mut desc =
        D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_R8G8B8A8_UNORM, 1920, 1080, GPU_FLAGS);
    desc.layout = D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_S;
    desc
}

/// Call slot 76 with arguments 2 to 4 valid and `words` as arguments 5 to 11.
fn call(device: *mut c_void, desc: *const c_void, words: [usize; 7]) -> i32 {
    let heap = default_heap();
    let [a5, a6, a7, a8, a9, a10, a11] = words;
    // SAFETY: slot 76 takes eleven machine words, and `heap` and `desc` are live for the call.
    unsafe {
        let create = transmute::<usize, Slot76Fn>(slot(device, 76));
        create(
            device,
            std::ptr::from_ref(&heap) as usize,
            0,
            desc as usize,
            a5,
            a6,
            a7,
            a8,
            a9,
            a10,
            a11,
        )
    }
}

/// The short shape, with `riid` and `out` as arguments 7 and 8 and junk after them.
fn short(device: *mut c_void, riid: &GUID, out: usize, untouched: &mut usize) -> i32 {
    let desc = target_desc();
    call(
        device,
        std::ptr::from_ref(&desc).cast(),
        [
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS as usize,
            0,
            std::ptr::from_ref(riid) as usize,
            out,
            JUNK,
            JUNK,
            std::ptr::from_mut(untouched) as usize,
        ],
    )
}

#[test]
fn the_short_shape_creates_the_texture() {
    if !HOST_PROBES {
        return;
    }
    with_device(|device, allocator| {
        let mut out: *mut c_void = std::ptr::null_mut();
        let mut untouched = SENTINEL;
        let hr = short(
            device,
            &IID_ID3D12RESOURCE,
            std::ptr::from_mut(&mut out) as usize,
            &mut untouched,
        );
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        assert_eq!(untouched, SENTINEL, "argument 11 was never passed");
        assert_eq!(allocator.taken.lock().unwrap().len(), 1);

        let mut desc = D3D12_RESOURCE_DESC::buffer(1, 0);
        // SAFETY: slot 10 of a live resource is `GetDesc`, and `desc` is writable.
        unsafe {
            let get_desc = transmute::<usize, GetDescFn>(slot(out, 10));
            get_desc(out, &mut desc);
            release(out);
        }
        assert_eq!(desc, target_desc());
    });
}

#[test]
fn a_short_call_with_any_resource_interface_id_is_short() {
    if !HOST_PROBES {
        return;
    }
    with_device(|device, allocator| {
        let riids = [
            IID_IUNKNOWN,
            IID_ID3D12OBJECT,
            IID_ID3D12DEVICE_CHILD,
            IID_ID3D12PAGEABLE,
        ];
        for riid in &riids {
            let mut out: *mut c_void = std::ptr::null_mut();
            let mut untouched = SENTINEL;
            let out_word = std::ptr::from_mut(&mut out) as usize;
            assert_eq!(short(device, riid, out_word, &mut untouched), S_OK);
            assert!(!out.is_null());
            assert_eq!(untouched, SENTINEL, "argument 11 was never passed");
            // SAFETY: the creation succeeded, so `out` is live.
            unsafe { release(out) };
        }
        assert_eq!(allocator.taken.lock().unwrap().len(), riids.len());
    });
}

#[test]
fn a_short_call_with_a_bad_out_pointer_writes_nothing() {
    with_device(|device, allocator| {
        let mut words = [SENTINEL; 2];
        let misaligned = words.as_mut_ptr() as usize + 1;
        let read_only = READ_ONLY_OUT.as_ptr() as usize;
        for out in [0, 0x10, misaligned, read_only] {
            if (out == 0x10 || out == read_only) && !HOST_PROBES {
                continue;
            }
            let mut untouched = SENTINEL;
            let hr = short(device, &IID_ID3D12RESOURCE, out, &mut untouched);
            assert_eq!(hr, E_POINTER, "out pointer {out:#x}");
            assert_eq!(untouched, SENTINEL, "out pointer {out:#x}");
        }
        assert_eq!(words, [SENTINEL; 2]);
        assert_eq!(std::hint::black_box(&READ_ONLY_OUT), &[SENTINEL]);
        assert!(allocator.taken.lock().unwrap().is_empty());
    });
}

#[test]
fn the_long_shape_behaves_as_before() {
    with_device(|device, allocator| {
        let desc =
            D3D12_RESOURCE_DESC1::texture_2d(DXGI_FORMAT_R8G8B8A8_UNORM, 1920, 1080, GPU_FLAGS);
        let desc = std::ptr::from_ref(&desc).cast::<c_void>();
        let formats = [DXGI_FORMAT_R8G8B8A8_UNORM];
        let mut out: *mut c_void = std::ptr::null_mut();
        let out_word = std::ptr::from_mut(&mut out) as usize;
        let riid = std::ptr::from_ref(&IID_ID3D12RESOURCE) as usize;
        let layout = D3D12_BARRIER_LAYOUT_COMMON as usize;
        let long = |session: usize, count: usize, formats: usize, out: usize| {
            call(
                device,
                desc,
                [layout, 0, session, count, formats, riid, out],
            )
        };

        // A `UINT` count: the upper half of its word is not part of it.
        assert_eq!(long(0, 0xFFFF_FFFF_0000_0000, 0, out_word), S_OK);
        assert!(!out.is_null());
        // SAFETY: the creation succeeded, so `out` is live.
        unsafe { release(out) };
        assert_eq!(long(0, 0, 0, 0), S_FALSE);
        assert_eq!(long(0, 1, 0, out_word), E_INVALIDARG);
        assert_eq!(long(0, 1, formats.as_ptr() as usize, out_word), E_NOTIMPL);

        // A protected session: something readable that is not a resource IID, or nothing
        // readable at all. Neither turns the call into the short shape. Where the host cannot
        // say which it is, the call is refused and nothing is written.
        let session = std::ptr::from_ref(&IID_ID3D12DEVICE11) as usize;
        for session in [session, 0x10] {
            out = std::ptr::dangling_mut();
            let out_word = std::ptr::from_mut(&mut out) as usize;
            let hr = long(session, 0, 0, out_word);
            if HOST_PROBES {
                assert_eq!(hr, E_NOTIMPL, "{session:#x}");
                assert!(out.is_null());
            } else {
                assert_eq!(hr, E_POINTER, "{session:#x}");
                assert_eq!(out, std::ptr::dangling_mut());
            }
        }
        assert_eq!(allocator.taken.lock().unwrap().len(), 1);
    });
}
