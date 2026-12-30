//! Clean-room Win64 COM vtable ABI, GUIDs, HRESULTs, and refcounted object wrapper.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::mem::{align_of, size_of};
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, Ordering, fence};
use std::sync::{Mutex, OnceLock};

/// Win32 / COM `HRESULT` status code.
pub type HRESULT = i32;

/// Operation succeeded.
pub const S_OK: HRESULT = 0;
/// Operation succeeded with non-fatal false/partial status.
pub const S_FALSE: HRESULT = 1;
/// Requested interface is not supported.
pub const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
/// Null pointer passed where a valid pointer was required.
pub const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
/// Unspecified failure.
pub const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
/// One or more arguments are invalid.
pub const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;
/// Out of memory.
pub const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
/// Not implemented.
pub const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
/// GPU device instance has been suspended or removed.
pub const DXGI_ERROR_DEVICE_REMOVED: HRESULT = 0x887A_0005_u32 as i32;

/// Returns `true` when `hr` indicates success (`hr >= 0`).
#[inline]
pub const fn succeeded(hr: HRESULT) -> bool {
    hr >= 0
}

/// Returns `true` when `hr` indicates failure (`hr < 0`).
#[inline]
pub const fn failed(hr: HRESULT) -> bool {
    hr < 0
}

/// Win64 COM `GUID` (`#[repr(C)]`, 16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GUID {
    /// First 32-bit group.
    pub data1: u32,
    /// Second 16-bit group.
    pub data2: u16,
    /// Third 16-bit group.
    pub data3: u16,
    /// Final 8-byte sequence.
    pub data4: [u8; 8],
}

impl GUID {
    /// Construct a `GUID` from its canonical fields.
    pub const fn new(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> Self {
        Self {
            data1,
            data2,
            data3,
            data4,
        }
    }
}

/// `IID_IUnknown` (`{00000000-0000-0000-C000-000000000046}`).
pub const IID_IUNKNOWN: GUID = GUID::new(
    0x0000_0000,
    0x0000,
    0x0000,
    [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);

/// `IID_ID3D12Object` (`{c4fec28f-7966-4e95-9f94-f431cb56c3b8}`).
pub const IID_ID3D12OBJECT: GUID = GUID::new(
    0xc4fe_c28f,
    0x7966,
    0x4e95,
    [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
);

/// `IID_ID3D12DeviceChild` (`{905db94b-a00c-4140-9df5-2b64ca9ea357}`).
pub const IID_ID3D12DEVICE_CHILD: GUID = GUID::new(
    0x905d_b94b,
    0xa00c,
    0x4140,
    [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
);

/// `IID_ID3D12Pageable` (`{63ee58fb-1268-4835-86da-f008ce62f0d6}`).
pub const IID_ID3D12PAGEABLE: GUID = GUID::new(
    0x63ee_58fb,
    0x1268,
    0x4835,
    [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
);

/// `IID_ID3D12Device` (`{189819f1-1db6-4b57-be54-1821339b85f7}`).
pub const IID_ID3D12DEVICE: GUID = GUID::new(
    0x1898_19f1,
    0x1db6,
    0x4b57,
    [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
);

/// `IID_ID3D12Device1` (`{77acce80-638e-4e65-8895-c1f23386863e}`).
pub const IID_ID3D12DEVICE1: GUID = GUID::new(
    0x77ac_ce80,
    0x638e,
    0x4e65,
    [0x88, 0x95, 0xc1, 0xf2, 0x33, 0x86, 0x86, 0x3e],
);

/// `IID_ID3D12Device2` (`{30baa41e-b15b-475c-a0bb-1af5c5b64328}`).
pub const IID_ID3D12DEVICE2: GUID = GUID::new(
    0x30ba_a41e,
    0xb15b,
    0x475c,
    [0xa0, 0xbb, 0x1a, 0xf5, 0xc5, 0xb6, 0x43, 0x28],
);

/// `IID_ID3D12Device3` (`{81dadc15-2bad-4392-93c5-101345c4aa98}`).
pub const IID_ID3D12DEVICE3: GUID = GUID::new(
    0x81da_dc15,
    0x2bad,
    0x4392,
    [0x93, 0xc5, 0x10, 0x13, 0x45, 0xc4, 0xaa, 0x98],
);

/// `IID_ID3D12Device4` (`{e865df17-a9ee-46f9-a463-3098315aa2e5}`).
pub const IID_ID3D12DEVICE4: GUID = GUID::new(
    0xe865_df17,
    0xa9ee,
    0x46f9,
    [0xa4, 0x63, 0x30, 0x98, 0x31, 0x5a, 0xa2, 0xe5],
);

/// `IID_ID3D12Device5` (`{8b4f173b-2fea-4b80-8f58-4307191ab95d}`).
pub const IID_ID3D12DEVICE5: GUID = GUID::new(
    0x8b4f_173b,
    0x2fea,
    0x4b80,
    [0x8f, 0x58, 0x43, 0x07, 0x19, 0x1a, 0xb9, 0x5d],
);

/// `IID_ID3D12Device6` (`{c70b221b-40e4-4a17-89af-025a0727a6dc}`).
pub const IID_ID3D12DEVICE6: GUID = GUID::new(
    0xc70b_221b,
    0x40e4,
    0x4a17,
    [0x89, 0xaf, 0x02, 0x5a, 0x07, 0x27, 0xa6, 0xdc],
);

/// `IID_ID3D12Device7` (`{5c014b53-68a1-4b9b-8bd1-dd6046b9358b}`).
pub const IID_ID3D12DEVICE7: GUID = GUID::new(
    0x5c01_4b53,
    0x68a1,
    0x4b9b,
    [0x8b, 0xd1, 0xdd, 0x60, 0x46, 0xb9, 0x35, 0x8b],
);

/// `IID_ID3D12Device8` (`{9218e6bb-f944-4f7e-a75c-b1b2c7b701f3}`).
pub const IID_ID3D12DEVICE8: GUID = GUID::new(
    0x9218_e6bb,
    0xf944,
    0x4f7e,
    [0xa7, 0x5c, 0xb1, 0xb2, 0xc7, 0xb7, 0x01, 0xf3],
);

/// `IID_ID3D12Device9` (`{4c80e962-f032-4f60-bc9e-ebc2cfa1d83c}`).
pub const IID_ID3D12DEVICE9: GUID = GUID::new(
    0x4c80_e962,
    0xf032,
    0x4f60,
    [0xbc, 0x9e, 0xeb, 0xc2, 0xcf, 0xa1, 0xd8, 0x3c],
);

/// `IID_ID3D12Device10` (`{517f8718-aa66-49f9-b02b-a7ab89c06031}`).
pub const IID_ID3D12DEVICE10: GUID = GUID::new(
    0x517f_8718,
    0xaa66,
    0x49f9,
    [0xb0, 0x2b, 0xa7, 0xab, 0x89, 0xc0, 0x60, 0x31],
);

/// `IID_ID3D12Device11` (`{5405c344-d457-444e-b4dd-2366e45aee39}`).
pub const IID_ID3D12DEVICE11: GUID = GUID::new(
    0x5405_c344,
    0xd457,
    0x444e,
    [0xb4, 0xdd, 0x23, 0x66, 0xe4, 0x5a, 0xee, 0x39],
);

/// `IID_ID3D12Resource` (`{696442be-a72e-4059-bc79-5b5c98040fad}`).
pub const IID_ID3D12RESOURCE: GUID = GUID::new(
    0x6964_42be,
    0xa72e,
    0x4059,
    [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
);

/// `IID_ID3D12DescriptorHeap` (`{8efb471d-616c-4f49-90f7-127bb763fa51}`).
pub const IID_ID3D12DESCRIPTOR_HEAP: GUID = GUID::new(
    0x8efb_471d,
    0x616c,
    0x4f49,
    [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
);

/// `IID_ID3D12CommandAllocator` (`{6102dee4-af59-4b09-b999-b44d73f09b24}`).
pub const IID_ID3D12COMMAND_ALLOCATOR: GUID = GUID::new(
    0x6102_dee4,
    0xaf59,
    0x4b09,
    [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
);

/// `IID_ID3D12CommandList` (`{7116d91c-e7e4-47ce-b8c6-ec8168f437e5}`).
pub const IID_ID3D12COMMAND_LIST: GUID = GUID::new(
    0x7116_d91c,
    0xe7e4,
    0x47ce,
    [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
);

/// `IID_ID3D12GraphicsCommandList` (`{5b160d0f-ac1b-4185-8ba8-b3ae42a5a455}`).
pub const IID_ID3D12GRAPHICS_COMMAND_LIST: GUID = GUID::new(
    0x5b16_0d0f,
    0xac1b,
    0x4185,
    [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
);

/// Console command-list interface IID observed in live slot-73 `CreateCommandListX` requests.
///
/// The public Windows SDK `d3d12.h` does not define this interface IID; the observed value shares
/// its `data1` prefix with public `IID_ID3D12GraphicsCommandList6` but is distinct. Objects that
/// implement `IID_ID3D12GraphicsCommandList` answer this console alias in `QueryInterface`.
pub const IID_ID3D12_XBOX_GRAPHICS_COMMAND_LIST: GUID = GUID::new(
    0xc382_7890,
    0x4024,
    0x474c,
    [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
);

/// `IID_ID3D12CommandQueue` (`{0ec870a6-5d7e-4c22-8cfc-5baae07616ed}`).
pub const IID_ID3D12COMMAND_QUEUE: GUID = GUID::new(
    0x0ec8_70a6,
    0x5d7e,
    0x4c22,
    [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
);

/// `IID_ID3D12Fence` (`{0a753dcf-c4d8-4b91-adf6-be5a60d95a76}`).
pub const IID_ID3D12FENCE: GUID = GUID::new(
    0x0a75_3dcf,
    0xc4d8,
    0x4b91,
    [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
);

/// `IID_ID3D12RootSignature` (`{c54a6b66-72df-4ee8-8be5-a946a1429214}`).
pub const IID_ID3D12ROOT_SIGNATURE: GUID = GUID::new(
    0xc54a_6b66,
    0x72df,
    0x4ee8,
    [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14],
);

/// `IID_ID3D12PipelineState` (`{765a30f3-f624-4c6f-a828-ace948622445}`).
pub const IID_ID3D12PIPELINE_STATE: GUID = GUID::new(
    0x765a_30f3,
    0xf624,
    0x4c6f,
    [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
);

/// `IID_ID3D12Heap` (`{6b3b2502-6e51-45b3-90ee-9884265e8df3}`).
pub const IID_ID3D12HEAP: GUID = GUID::new(
    0x6b3b_2502,
    0x6e51,
    0x45b3,
    [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
);

/// `IID_ID3D12QueryHeap` (`{0d9658ae-ed45-469e-a61d-970ec583cab4}`).
pub const IID_ID3D12QUERY_HEAP: GUID = GUID::new(
    0x0d96_58ae,
    0xed45,
    0x469e,
    [0xa6, 0x1d, 0x97, 0x0e, 0xc5, 0x83, 0xca, 0xb4],
);

/// `IID_ID3D12CommandSignature` (`{c36a797c-ec80-4f0a-8985-a7b2475082d1}`).
pub const IID_ID3D12COMMAND_SIGNATURE: GUID = GUID::new(
    0xc36a_797c,
    0xec80,
    0x4f0a,
    [0x89, 0x85, 0xa7, 0xb2, 0x47, 0x50, 0x82, 0xd1],
);

/// `IID_ID3D12ShaderCacheSession` (`{28e2495d-0f64-4ae4-a6ec-129255dc49a8}`).
pub const IID_ID3D12SHADER_CACHE_SESSION: GUID = GUID::new(
    0x28e2_495d,
    0x0f64,
    0x4ae4,
    [0xa6, 0xec, 0x12, 0x92, 0x55, 0xdc, 0x49, 0xa8],
);

/// `IID_ID3DBlob` / `IID_ID3D10Blob` (`{8ba5fb08-5195-40e2-ac58-0d989c3a0102}`).
pub const IID_ID3DBLOB: GUID = GUID::new(
    0x8ba5_fb08,
    0x5195,
    0x40e2,
    [0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02],
);

/// Alias for [`IID_ID3DBLOB`].
pub const IID_ID3D10BLOB: GUID = IID_ID3DBLOB;

/// `IID_IDXGIObject` (`{aec22fb8-76f3-4639-9be0-28eb43a67a2e}`).
pub const IID_IDXGI_OBJECT: GUID = GUID::new(
    0xaec2_2fb8,
    0x76f3,
    0x4639,
    [0x9b, 0xe0, 0x28, 0xeb, 0x43, 0xa6, 0x7a, 0x2e],
);

/// `IID_IDXGIDeviceSubObject` (`{3d3e0379-f9de-4d58-bb6c-18d62992f1a6}`).
pub const IID_IDXGI_DEVICE_SUB_OBJECT: GUID = GUID::new(
    0x3d3e_0379,
    0xf9de,
    0x4d58,
    [0xbb, 0x6c, 0x18, 0xd6, 0x29, 0x92, 0xf1, 0xa6],
);

/// `IID_IDXGIAdapter` (`{2411e7e1-12ac-4ccf-bd14-9798e8534dc0}`).
pub const IID_IDXGI_ADAPTER: GUID = GUID::new(
    0x2411_e7e1,
    0x12ac,
    0x4ccf,
    [0xbd, 0x14, 0x97, 0x98, 0xe8, 0x53, 0x4d, 0xc0],
);

/// `IID_IDXGIAdapter1` (`{29038f61-3839-4626-91fd-086879011a05}`).
pub const IID_IDXGI_ADAPTER1: GUID = GUID::new(
    0x2903_8f61,
    0x3839,
    0x4626,
    [0x91, 0xfd, 0x08, 0x68, 0x79, 0x01, 0x1a, 0x05],
);

/// `IID_IDXGIFactory` (`{7b7166ec-21c7-44ae-b21a-c9ae321ae369}`).
pub const IID_IDXGI_FACTORY: GUID = GUID::new(
    0x7b71_66ec,
    0x21c7,
    0x44ae,
    [0xb2, 0x1a, 0xc9, 0xae, 0x32, 0x1a, 0xe3, 0x69],
);

/// `IID_IDXGIFactory1` (`{770aae78-f26f-4dba-a829-253c83d1b387}`).
pub const IID_IDXGI_FACTORY1: GUID = GUID::new(
    0x770a_ae78,
    0xf26f,
    0x4dba,
    [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
);

/// `IID_IDXGIFactory2` (`{50c83a1c-e072-4c48-87b0-3630fa36a6d0}`).
pub const IID_IDXGI_FACTORY2: GUID = GUID::new(
    0x50c8_3a1c,
    0xe072,
    0x4c48,
    [0x87, 0xb0, 0x36, 0x30, 0xfa, 0x36, 0xa6, 0xd0],
);

/// `IID_IDXGIFactory3` (`{25483823-cd46-4c7d-86ca-47aa95b837bd}`).
pub const IID_IDXGI_FACTORY3: GUID = GUID::new(
    0x2548_3823,
    0xcd46,
    0x4c7d,
    [0x86, 0xca, 0x47, 0xaa, 0x95, 0xb8, 0x37, 0xbd],
);

/// `IID_IDXGIFactory4` (`{1bc6ea02-ef36-464f-bf0c-21ca39e5168a}`).
pub const IID_IDXGI_FACTORY4: GUID = GUID::new(
    0x1bc6_ea02,
    0xef36,
    0x464f,
    [0xbf, 0x0c, 0x21, 0xca, 0x39, 0xe5, 0x16, 0x8a],
);

/// `IID_IDXGISwapChain` (`{310d36a0-d2e7-4c0a-aa04-6a9d23b8886a}`).
pub const IID_IDXGI_SWAP_CHAIN: GUID = GUID::new(
    0x310d_36a0,
    0xd2e7,
    0x4c0a,
    [0xaa, 0x04, 0x6a, 0x9d, 0x23, 0xb8, 0x88, 0x6a],
);

/// `IID_IDXGISwapChain1` (`{790a45f7-0d42-4876-983a-0a55cfe6f4aa}`).
pub const IID_IDXGI_SWAP_CHAIN1: GUID = GUID::new(
    0x790a_45f7,
    0x0d42,
    0x4876,
    [0x98, 0x3a, 0x0a, 0x55, 0xcf, 0xe6, 0xf4, 0xaa],
);

/// `IID_IDXGISwapChain2` (`{a8be2ac4-199f-4946-b331-79599fb98de7}`).
pub const IID_IDXGI_SWAP_CHAIN2: GUID = GUID::new(
    0xa8be_2ac4,
    0x199f,
    0x4946,
    [0xb3, 0x31, 0x79, 0x59, 0x9f, 0xb9, 0x8d, 0xe7],
);

/// `IID_IDXGISwapChain3` (`{94d99bdb-f1f8-4ab0-b236-7da0170edab1}`).
pub const IID_IDXGI_SWAP_CHAIN3: GUID = GUID::new(
    0x94d9_9bdb,
    0xf1f8,
    0x4ab0,
    [0xb2, 0x36, 0x7d, 0xa0, 0x17, 0x0e, 0xda, 0xb1],
);

/// Base `IUnknown` vtable (`extern "win64"`).
#[repr(C)]
pub struct IUnknownVtbl {
    /// `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
}

/// Marker trait for COM object state types that declare supported interface IIDs.
pub trait ComImpl: Sized {
    /// Interface IIDs supported by `Self` (in addition to `IID_IUNKNOWN`).
    const IIDS: &'static [GUID];
}

mod sealed {
    pub trait Sealed {}
}

/// Marker trait for `#[repr(C)]` COM vtable structs composed exclusively of
/// `usize`-sized function pointers.
///
/// # Safety
///
/// Implementors must be `#[repr(C)]` structs with `align_of::<Self>() == align_of::<usize>()`,
/// non-zero `size_of::<Self>()` that is a multiple of `size_of::<usize>()`, and contain
/// exclusively function-pointer slots (or nested `ComVtable` structs).
pub unsafe trait ComVtable: sealed::Sealed + 'static {}

macro_rules! impl_com_vtable {
    ($($vtbl:ty),* $(,)?) => {
        $(
            impl sealed::Sealed for $vtbl {}
            // SAFETY: Every listed vtable is a `#[repr(C)]` struct of `extern "win64"` fn pointers
            // (and nested `IUnknownVtbl`).
            unsafe impl ComVtable for $vtbl {}
        )*
    };
}

impl_com_vtable!(
    IUnknownVtbl,
    crate::allocator::ID3D12CommandAllocatorVtbl,
    crate::blob::ID3DBlobVtbl,
    crate::cmdlist::ID3D12GraphicsCommandListVtbl,
    // SAFETY: `#[repr(C)]`, `align_of == align_of::<usize>()`, size `8 * 8 = 64`, and all 8
    // elements are `extern "win64"` function pointers (with nested `IUnknownVtbl`).
    crate::command_signature::ID3D12CommandSignatureVtbl,
    crate::device::ID3D12DeviceVtbl,
    crate::dxgi::IDXGIAdapter1Vtbl,
    crate::dxgi::IDXGIFactory4Vtbl,
    crate::dxgi::IDXGISwapChain3Vtbl,
    crate::fence::ID3D12FenceVtbl,
    crate::heap::ID3D12DescriptorHeapVtbl,
    crate::heap::ID3D12HeapVtbl,
    crate::pipeline::ID3D12PipelineStateVtbl,
    // SAFETY: `#[repr(C)]`, `align_of == align_of::<usize>()`, size `8 * 8 = 64`, and all 8
    // elements are `extern "win64"` function pointers (with nested `IUnknownVtbl`).
    crate::query_heap::ID3D12QueryHeapVtbl,
    crate::queue::ID3D12CommandQueueVtbl,
    crate::resource::ID3D12ResourceVtbl,
    crate::root_sig::ID3D12RootSignatureVtbl,
    crate::root_sig::ID3D12RootSignatureDeserializerVtbl,
    crate::root_sig::ID3D12VersionedRootSignatureDeserializerVtbl,
    // SAFETY: `#[repr(C)]`, `align_of == align_of::<usize>()`, size `12 * 8 = 96`, and all 12
    // elements are `extern "win64"` function pointers (with nested `IUnknownVtbl`).
    crate::shader_cache::ID3D12ShaderCacheSessionVtbl,
    // SAFETY: `#[repr(C)]`, `align_of == align_of::<usize>()`, size `64 * 8 = 512`, and all 64
    // elements are `extern "win64"` function pointers.
    crate::xbox_device::ID3D12DeviceXboxDiscoveryVtbl,
);

/// Batch wrapper callback applied once in-place to the function-pointer slots of a COM vtable.
pub type ComVtableSlotWrapper = fn(&mut [usize]);

static VTABLE_SLOT_WRAPPER: OnceLock<ComVtableSlotWrapper> = OnceLock::new();
static WRAPPED_VTBL_CACHE: OnceLock<Mutex<HashMap<(usize, usize, usize), usize>>> = OnceLock::new();

/// Register the process-wide COM vtable slot wrapper used by [`ComObject::new`].
///
/// First registration wins; subsequent calls are no-ops.
pub fn set_com_vtable_slot_wrapper(wrapper: ComVtableSlotWrapper) {
    let _ = VTABLE_SLOT_WRAPPER.set(wrapper);
}

fn wrap_vtbl_with<V: ComVtable>(vtbl: &'static V, wrapper: ComVtableSlotWrapper) -> *const V {
    let vtbl_addr = vtbl as *const V as usize;
    assert!(
        size_of::<V>() > 0 && size_of::<V>().is_multiple_of(size_of::<usize>()),
        "COM vtable type must have non-zero size that is a multiple of size_of::<usize>()"
    );
    assert_eq!(
        align_of::<V>(),
        align_of::<usize>(),
        "COM vtable type alignment must match usize"
    );
    assert_eq!(
        vtbl_addr % align_of::<usize>(),
        0,
        "COM vtable pointer must be usize-aligned"
    );

    let key = (vtbl_addr, size_of::<V>(), wrapper as usize);
    let cache = WRAPPED_VTBL_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&cached) = guard.get(&key) {
            return cached as *const V;
        }
    }

    let count = size_of::<V>() / size_of::<usize>();
    // SAFETY: `V: ComVtable` is a static `#[repr(C)]` vtable of `count` `usize`-sized fn pointers,
    // verified above for non-zero `usize`-multiple size and `usize` alignment.
    let src = unsafe { std::slice::from_raw_parts((vtbl as *const V).cast::<usize>(), count) };
    let mut slots = src.to_vec();
    let guards = crate::vtable_guard::guard_slots::<V>();
    slots.extend_from_slice(&guards);
    wrapper(&mut slots);
    for (slot, &orig) in slots.iter_mut().zip(src.iter().chain(&guards)) {
        if orig == 0 {
            *slot = 0;
        } else if *slot == 0 {
            *slot = orig;
        }
    }

    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    let ptr = match guard.entry(key) {
        Entry::Occupied(entry) => *entry.get(),
        Entry::Vacant(entry) => {
            let leaked = Box::into_raw(slots.into_boxed_slice()) as *const usize as usize;
            entry.insert(leaked);
            leaked
        }
    };
    ptr as *const V
}

/// Layout-compatible COM object header + vtable pointer + state.
///
/// The first field is always `*const V`, matching the Win64 COM ABI where an
/// interface pointer points directly to a pointer to its vtable.
#[repr(C)]
pub struct ComObject<V: 'static, S: ComImpl> {
    /// Pointer to the static vtable whose first field is [`IUnknownVtbl`].
    pub vtbl: *const V,
    refcount: AtomicU32,
    /// Inner object state.
    pub state: S,
}

impl<V: 'static, S: ComImpl> ComObject<V, S> {
    /// Allocate a new COM object on the heap with initial refcount `1`.
    pub fn new(vtbl: &'static V, state: S) -> ComPtr<Self>
    where
        V: ComVtable,
    {
        let vtbl_ptr = match VTABLE_SLOT_WRAPPER.get() {
            Some(&w) => wrap_vtbl_with(vtbl, w),
            None => vtbl as *const V,
        };
        let boxed = Box::new(Self {
            vtbl: vtbl_ptr,
            refcount: AtomicU32::new(1),
            state,
        });
        // SAFETY: `Box::into_raw` returns a non-null aligned pointer with refcount 1.
        unsafe { ComPtr::from_raw_owned(Box::into_raw(boxed)) }
    }

    /// Return the current strong reference count (primarily for diagnostics/tests).
    pub fn ref_count(&self) -> u32 {
        self.refcount.load(Ordering::Acquire)
    }

    /// Take a reference unless the last one is already gone.
    ///
    /// # Safety
    /// The memory of the object at `this` must still be allocated.
    pub(crate) unsafe fn try_add_ref(this: *mut c_void) -> Option<ComPtr<Self>> {
        // SAFETY: The caller keeps the object allocated. Only the count is borrowed: the state
        // may be in the middle of being dropped.
        let count = unsafe { &*(&raw const (*this.cast::<Self>()).refcount) };
        count
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                if n == 0 { None } else { n.checked_add(1) }
            })
            .ok()?;
        // SAFETY: The reference just taken is owned by the returned pointer.
        Some(unsafe { ComPtr::from_raw_owned(this as *mut Self) })
    }

    /// Recover a shared reference to the inner [`ComObject`] from a raw COM pointer.
    ///
    /// # Safety
    /// `this` must be a valid, live `*mut ComObject<V, S>` whose refcount is `>= 1`.
    pub unsafe fn from_raw<'a>(this: *mut c_void) -> Option<&'a Self> {
        if this.is_null() {
            return None;
        }
        // SAFETY: Caller guarantees `this` points to a valid live `ComObject<V, S>`.
        Some(unsafe { &*(this as *const Self) })
    }

    nyxia_guest_fn! {
    /// Increment reference count (`IUnknown::AddRef`).
    ///
    /// # Safety
    /// `this` must be a valid pointer to `ComObject<V, S>` with refcount `>= 1`.
    pub unsafe extern "win64" fn add_ref(this: *mut c_void) -> u32 {
            if this.is_null() {
                return 0;
            }
            // SAFETY: Caller guarantees `this` is a valid live `ComObject<V, S>`.
            let obj = unsafe { &*(this as *const Self) };
            obj.refcount.fetch_add(1, Ordering::Relaxed) + 1
        }
    }

    nyxia_guest_fn! {
    /// Decrement reference count and drop on 0 (`IUnknown::Release`).
    ///
    /// # Safety
    /// `this` must be a valid pointer to `ComObject<V, S>` with refcount `>= 1`.
    pub unsafe extern "win64" fn release(this: *mut c_void) -> u32 {
            if this.is_null() {
                return 0;
            }
            let this = this as *mut Self;
            // SAFETY: Caller guarantees `this` is a valid live `ComObject<V, S>`. Only the count
            // is borrowed, which is never borrowed mutably.
            let prev = unsafe { (*(&raw const (*this).refcount)).fetch_sub(1, Ordering::Release) };
            if prev == 1 {
                fence(Ordering::Acquire);
                // The state goes first, on its own: a device unregisters itself while it drops,
                // and until then another thread may still read its count.
                //
                // SAFETY: Refcount reached 0, so this thread owns the state and, after it, the
                // memory, which is freed without dropping anything again.
                unsafe {
                    std::ptr::drop_in_place(&raw mut (*this).state);
                    drop(Box::from_raw(this.cast::<std::mem::ManuallyDrop<Self>>()));
                }
                0
            } else {
                prev - 1
            }
        }
    }

    nyxia_guest_fn! {
    /// Query for an interface IID (`IUnknown::QueryInterface`).
    ///
    /// # Safety
    /// `this` must be a valid live `ComObject<V, S>`; `riid` and `ppv_object` must be
    /// valid pointers if non-null.
    pub unsafe extern "win64" fn query_interface(
            this: *mut c_void,
            riid: *const GUID,
            ppv_object: *mut *mut c_void,
        ) -> HRESULT {
            if ppv_object.is_null() {
                return E_POINTER;
            }
            // SAFETY: `ppv_object` was checked non-null.
            unsafe { *ppv_object = std::ptr::null_mut() };
            if this.is_null() || riid.is_null() {
                return E_INVALIDARG;
            }
            // SAFETY: `riid` was checked non-null.
            let iid = unsafe { *riid };
            let console_command_list_alias = iid == IID_ID3D12_XBOX_GRAPHICS_COMMAND_LIST
                && S::IIDS.contains(&IID_ID3D12GRAPHICS_COMMAND_LIST);
            let hr = if iid == IID_IUNKNOWN || S::IIDS.contains(&iid) || console_command_list_alias {
                // SAFETY: `this` is valid and live.
                unsafe { Self::add_ref(this) };
                // SAFETY: `ppv_object` is valid.
                unsafe { *ppv_object = this };
                S_OK
            } else {
                E_NOINTERFACE
            };
            crate::trace::trace_query_interface(this, &iid, hr);
            hr
        }
    }
}

/// Owned RAII smart pointer for a COM object whose layout begins with `*const IUnknownVtbl`.
pub struct ComPtr<T> {
    ptr: NonNull<T>,
    _marker: PhantomData<T>,
}

// SAFETY: `ComObject<V, S>` uses atomic reference counting; `ComPtr<T>` is `Send` when `T: Sync + Send`.
unsafe impl<T: Send + Sync> Send for ComPtr<T> {}
// SAFETY: `ComObject<V, S>` uses atomic reference counting; `ComPtr<T>` is `Sync` when `T: Sync + Send`.
unsafe impl<T: Send + Sync> Sync for ComPtr<T> {}

impl<T> ComPtr<T> {
    /// Wrap a raw COM pointer that already owns one reference (`refcount >= 1`).
    ///
    /// # Safety
    /// `ptr` must be non-null, properly aligned, and point to a COM object whose
    /// first field is a `*const IUnknownVtbl` (or a vtable beginning with `IUnknownVtbl`).
    pub unsafe fn from_raw_owned(ptr: *mut T) -> Self {
        Self {
            ptr: NonNull::new(ptr).expect("ComPtr::from_raw_owned called with null"),
            _marker: PhantomData,
        }
    }

    /// Wrap a borrowed raw COM pointer by calling `AddRef`.
    ///
    /// # Safety
    /// `ptr` must be null or point to a valid live COM object.
    pub unsafe fn from_raw_addref(ptr: *mut T) -> Option<Self> {
        let non_null = NonNull::new(ptr)?;
        // SAFETY: `non_null` points to a COM object whose first field is `*const IUnknownVtbl`.
        unsafe {
            let vtbl = *(non_null.as_ptr() as *const *const IUnknownVtbl);
            ((*vtbl).add_ref)(non_null.as_ptr() as *mut c_void);
        }
        Some(Self {
            ptr: non_null,
            _marker: PhantomData,
        })
    }

    /// Return the underlying raw pointer without modifying the refcount.
    pub fn as_ptr(&self) -> *mut T {
        self.ptr.as_ptr()
    }

    /// Return the underlying raw `*mut c_void` pointer without modifying the refcount.
    pub fn as_void_ptr(&self) -> *mut c_void {
        self.ptr.as_ptr() as *mut c_void
    }

    /// Consume `self` and transfer ownership of the reference to the caller.
    pub fn into_raw(self) -> *mut T {
        let ptr = self.ptr.as_ptr();
        std::mem::forget(self);
        ptr
    }
}

impl<T> Deref for ComPtr<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        // SAFETY: `ComPtr` holds a live reference to `self.ptr`.
        unsafe { self.ptr.as_ref() }
    }
}

impl<T> Clone for ComPtr<T> {
    fn clone(&self) -> Self {
        // SAFETY: `self.ptr` is live and its vtable begins with `IUnknownVtbl`.
        unsafe {
            let vtbl = *(self.ptr.as_ptr() as *const *const IUnknownVtbl);
            ((*vtbl).add_ref)(self.ptr.as_ptr() as *mut c_void);
        }
        Self {
            ptr: self.ptr,
            _marker: PhantomData,
        }
    }
}

impl<T> Drop for ComPtr<T> {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` is live and owns one reference; releasing it is valid.
        unsafe {
            let vtbl = *(self.ptr.as_ptr() as *const *const IUnknownVtbl);
            ((*vtbl).release)(self.ptr.as_ptr() as *mut c_void);
        }
    }
}

/// Build the `IUnknownVtbl` prefix for a `ComObject<V, S>` type.
pub const fn unknown_vtbl<V: 'static, S: ComImpl>() -> IUnknownVtbl {
    IUnknownVtbl {
        query_interface: ComObject::<V, S>::query_interface,
        add_ref: ComObject::<V, S>::add_ref,
        release: ComObject::<V, S>::release,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyState;

    impl ComImpl for DummyState {
        const IIDS: &'static [GUID] = &[];
    }

    #[repr(C)]
    struct TestFourSlotVtbl {
        unknown: IUnknownVtbl,
        extra: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    }

    impl super::sealed::Sealed for TestFourSlotVtbl {}
    // SAFETY: `TestFourSlotVtbl` is a `#[repr(C)]` struct of 4 `extern "win64"` fn pointers.
    unsafe impl ComVtable for TestFourSlotVtbl {}

    nyxia_guest_fn! {
    unsafe extern "win64" fn dummy_extra(_this: *mut c_void) -> u32 {
            42
        }
    }

    static TEST_FOUR_SLOT_VTBL: TestFourSlotVtbl = TestFourSlotVtbl {
        unknown: unknown_vtbl::<TestFourSlotVtbl, DummyState>(),
        extra: dummy_extra,
    };

    static TEST_UNKNOWN_VTBL: IUnknownVtbl = unknown_vtbl::<IUnknownVtbl, DummyState>();

    fn wrapper_add_one(slots: &mut [usize]) {
        for slot in slots {
            if *slot != 0 {
                *slot = slot.wrapping_add(1);
            }
        }
    }

    fn wrapper_xor_tag(slots: &mut [usize]) {
        for slot in slots {
            if *slot != 0 {
                *slot ^= 0x1000;
            }
        }
    }

    fn wrapper_returns_zero(slots: &mut [usize]) {
        for slot in slots {
            *slot = 0;
        }
    }

    static BATCH_WRAP_CALLS: AtomicU32 = AtomicU32::new(0);
    static BATCH_WRAP_LAST_LEN: AtomicU32 = AtomicU32::new(0);

    fn counting_batch_wrapper(slots: &mut [usize]) {
        BATCH_WRAP_CALLS.fetch_add(1, Ordering::SeqCst);
        BATCH_WRAP_LAST_LEN.store(slots.len() as u32, Ordering::SeqCst);
        for slot in slots {
            if *slot != 0 {
                *slot = slot.wrapping_add(0x20);
            }
        }
    }

    #[test]
    fn wrap_vtbl_with_transforms_all_slots_and_caches_per_wrapper() {
        let first = wrap_vtbl_with(&TEST_UNKNOWN_VTBL, wrapper_add_one);
        let second = wrap_vtbl_with(&TEST_UNKNOWN_VTBL, wrapper_add_one);
        assert_eq!(
            first, second,
            "repeated calls with the same (vtbl, wrapper) must hit cache"
        );
        assert_ne!(
            first as usize, &TEST_UNKNOWN_VTBL as *const IUnknownVtbl as usize,
            "wrapped vtable must be distinct from the static original"
        );

        let distinct = wrap_vtbl_with(&TEST_UNKNOWN_VTBL, wrapper_xor_tag);
        assert_ne!(
            first, distinct,
            "distinct wrappers must not alias the same cached vtable"
        );

        // SAFETY: `first` and `distinct` point to valid boxed `IUnknownVtbl`-sized slot arrays.
        unsafe {
            let orig_slots = std::slice::from_raw_parts(
                (&TEST_UNKNOWN_VTBL as *const IUnknownVtbl).cast::<usize>(),
                3,
            );
            let first_slots = std::slice::from_raw_parts(first.cast::<usize>(), 3);
            let distinct_slots = std::slice::from_raw_parts(distinct.cast::<usize>(), 3);
            for i in 0..3 {
                assert_eq!(first_slots[i], orig_slots[i].wrapping_add(1));
                assert_eq!(distinct_slots[i], orig_slots[i] ^ 0x1000);
            }
        }

        let fallback = wrap_vtbl_with(&TEST_UNKNOWN_VTBL, wrapper_returns_zero);
        // SAFETY: `fallback` points to a valid boxed `IUnknownVtbl`-sized slot array.
        unsafe {
            let orig_slots = std::slice::from_raw_parts(
                (&TEST_UNKNOWN_VTBL as *const IUnknownVtbl).cast::<usize>(),
                3,
            );
            let fallback_slots = std::slice::from_raw_parts(fallback.cast::<usize>(), 3);
            assert_eq!(
                fallback_slots, orig_slots,
                "zero output from batch wrapper must preserve original non-zero slots"
            );
        }
    }

    #[test]
    fn wrap_vtbl_with_invokes_batch_wrapper_once_per_vtable() {
        BATCH_WRAP_CALLS.store(0, Ordering::SeqCst);
        BATCH_WRAP_LAST_LEN.store(0, Ordering::SeqCst);

        let first = wrap_vtbl_with(&TEST_FOUR_SLOT_VTBL, counting_batch_wrapper);
        assert_eq!(
            BATCH_WRAP_CALLS.load(Ordering::SeqCst),
            1,
            "batch wrapper must be invoked exactly once per vtable"
        );
        assert_eq!(
            BATCH_WRAP_LAST_LEN.load(Ordering::SeqCst),
            4 + crate::vtable_guard::GUARD_SLOTS as u32
        );

        let second = wrap_vtbl_with(&TEST_FOUR_SLOT_VTBL, counting_batch_wrapper);
        assert_eq!(first, second);
        assert_eq!(
            BATCH_WRAP_CALLS.load(Ordering::SeqCst),
            1,
            "cached vtable lookup must not re-invoke batch wrapper"
        );

        // SAFETY: `first` points to a valid boxed 4-slot vtable.
        unsafe {
            let orig_slots = std::slice::from_raw_parts(
                (&TEST_FOUR_SLOT_VTBL as *const TestFourSlotVtbl).cast::<usize>(),
                4,
            );
            let wrapped_slots = std::slice::from_raw_parts(first.cast::<usize>(), 4);
            for i in 0..4 {
                assert_eq!(wrapped_slots[i], orig_slots[i].wrapping_add(0x20));
            }
        }
    }

    fn leave_as_is(_slots: &mut [usize]) {}

    #[test]
    fn a_call_past_the_end_of_a_copied_vtable_answers_not_implemented() {
        fn check<V: ComVtable>(copy: *const V) {
            let copy = copy.cast::<usize>();
            let methods = size_of::<V>() / size_of::<usize>();
            for past in [0, crate::vtable_guard::GUARD_SLOTS - 1] {
                // SAFETY: the copy holds its methods and then `GUARD_SLOTS` guards, each a guest
                // function that does not read its argument.
                unsafe {
                    let slot = copy.add(methods + past).read();
                    let guard: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u64) =
                        std::mem::transmute(slot);
                    // Not an object, as for a method that returns a large value.
                    assert_eq!(guard(std::ptr::without_provenance_mut(1)), 0x8000_4001);
                }
                assert!(crate::vtable_guard::was_reported::<V>(past));
            }
        }
        check(wrap_vtbl_with(&TEST_UNKNOWN_VTBL, leave_as_is));
        assert!(!crate::vtable_guard::was_reported::<TestFourSlotVtbl>(0));
        check(wrap_vtbl_with(&TEST_FOUR_SLOT_VTBL, leave_as_is));
    }

    #[test]
    fn wrap_vtbl_with_does_not_alias_prefix_at_same_address() {
        assert_eq!(
            (&TEST_FOUR_SLOT_VTBL as *const TestFourSlotVtbl as usize),
            (&TEST_FOUR_SLOT_VTBL.unknown as *const IUnknownVtbl as usize),
        );

        let full_wrapped = wrap_vtbl_with(&TEST_FOUR_SLOT_VTBL, wrapper_add_one);
        let prefix_wrapped = wrap_vtbl_with(&TEST_FOUR_SLOT_VTBL.unknown, wrapper_add_one);
        assert_ne!(
            full_wrapped as usize, prefix_wrapped as usize,
            "full vtable and its IUnknownVtbl prefix at the same address must not alias in cache"
        );

        // SAFETY: `full_wrapped` has 4 slots and `prefix_wrapped` has 3 slots.
        unsafe {
            let orig_full = std::slice::from_raw_parts(
                (&TEST_FOUR_SLOT_VTBL as *const TestFourSlotVtbl).cast::<usize>(),
                4,
            );
            let wrapped_full = std::slice::from_raw_parts(full_wrapped.cast::<usize>(), 4);
            let wrapped_prefix = std::slice::from_raw_parts(prefix_wrapped.cast::<usize>(), 3);
            for i in 0..4 {
                assert_eq!(wrapped_full[i], orig_full[i].wrapping_add(1));
            }
            for i in 0..3 {
                assert_eq!(wrapped_prefix[i], orig_full[i].wrapping_add(1));
            }
        }
    }
}
