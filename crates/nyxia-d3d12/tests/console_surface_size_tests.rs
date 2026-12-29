//! Every answer that states the size of a console texture agrees, and a creation takes that
//! size from the guest allocator: the allocation queries (slots 25 and 108), committed-resource
//! creation (slot 127) and the XG texture computer.
//!
//! All descriptors and host values are synthetic.

use std::ffi::c_void;
use std::mem::transmute;
use std::sync::{Arc, Mutex};

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;
use nyxia_d3d12::com::{E_INVALIDARG, IID_ID3D12DEVICE11, IID_ID3D12RESOURCE, IUnknownVtbl, S_OK};
use nyxia_d3d12::trace::{format_allocation_info_desc_trace, guid_to_bytes};
use nyxia_d3d12::types::{
    D3D12_BARRIER_LAYOUT_COMMON, D3D12_HEAP_FLAG_ALLOW_DISPLAY, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_ALLOCATION_INFO,
    D3D12_RESOURCE_ALLOCATION_INFO1, D3D12_RESOURCE_DESC, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM,
};
use nyxia_d3d12::xbox_device::{XboxDeviceExtensionFn, XboxDeviceSretAllocInfo1Fn};
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, GuestAllocationOutcome, GuestResourceAllocator,
    nyxia_guest_fn_ptr, win64_d3d12_xbox_create_device,
};
use nyxia_hle::{ExportRegistry, ImportSymbol, register_gamecore_exports};

const RENDER_TARGET: u32 = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
const UNORDERED_ACCESS: u32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
const R16G16B16A16_FLOAT: DXGI_FORMAT = 10;
const R32G8X24_TYPELESS: DXGI_FORMAT = 19;
const D32_FLOAT_S8X24_UINT: DXGI_FORMAT = 20;
// Public `D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL`.
const DEPTH_STENCIL: u32 = 0x2;
const BLOCK_64K: u64 = 0x1_0000;

struct Case {
    name: &'static str,
    width: u64,
    height: u32,
    format: DXGI_FORMAT,
    flags: u32,
    layout: u32,
    mips: u16,
    samples: u32,
    /// Bytes, after the 64 KiB placement alignment.
    size: u64,
}

impl Case {
    fn mips(self, mips: u16) -> Self {
        Self { mips, ..self }
    }

    fn samples(self, samples: u32) -> Self {
        Self { samples, ..self }
    }

    /// The texture computer lays a mip chain and several samples out by itself.
    fn computer_follows_the_rule(&self) -> bool {
        self.mips == 1 && self.samples == 1
    }
}

fn case(
    name: &'static str,
    (width, height): (u64, u32),
    format: DXGI_FORMAT,
    flags: u32,
    layout: u32,
    size: u64,
) -> Case {
    Case {
        name,
        width,
        height,
        format,
        flags,
        layout,
        mips: 1,
        samples: 1,
        size,
    }
}

fn cases() -> Vec<Case> {
    const RGBA8: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;
    let gpu = RENDER_TARGET | UNORDERED_ACCESS;
    let (uhd, qhd, fhd) = ((3840, 2160), (2560, 1440), (1920, 1080));
    vec![
        case("4K target", uhd, RGBA8, gpu, 0, 30 * 17 * BLOCK_64K),
        case(
            "1440p target",
            qhd,
            RGBA8,
            RENDER_TARGET,
            0,
            240 * BLOCK_64K,
        ),
        case(
            "1440p storage",
            qhd,
            RGBA8,
            UNORDERED_ACCESS,
            0,
            240 * BLOCK_64K,
        ),
        case("1080p target", fhd, RGBA8, gpu, 0, 15 * 9 * BLOCK_64K),
        case(
            "1080p float",
            fhd,
            R16G16B16A16_FLOAT,
            RENDER_TARGET,
            0,
            255 * BLOCK_64K,
        ),
        case("1080p sampled", fhd, RGBA8, 0, 0, 0x80_0000),
        case("1080p 256 B blocks", fhd, RGBA8, 0, 0x102, 0x7F_0000),
        case("1080p 4 KiB blocks", fhd, RGBA8, 0, 0x105, 0x80_0000),
        case(
            "1080p 64 KiB blocks",
            fhd,
            RGBA8,
            RENDER_TARGET,
            0x109,
            135 * BLOCK_64K,
        ),
        case("4K linear", uhd, RGBA8, UNORDERED_ACCESS, 0x100, 0x1FB_0000),
        // A 4-byte depth plane and a 1-byte stencil plane.
        case(
            "4K depth and stencil",
            uhd,
            R32G8X24_TYPELESS,
            DEPTH_STENCIL,
            0,
            (30 * 17 + 15 * 9) * BLOCK_64K,
        ),
        case(
            "1440p depth and stencil",
            qhd,
            D32_FLOAT_S8X24_UINT,
            DEPTH_STENCIL,
            0,
            (20 * 12 + 10 * 6) * BLOCK_64K,
        ),
        case(
            "small depth and stencil",
            (64, 64),
            D32_FLOAT_S8X24_UINT,
            DEPTH_STENCIL,
            0,
            2 * BLOCK_64K,
        ),
        // Two mips of 4 and of 1 bytes, each plane on 64 KiB: 159 and 40 blocks.
        case(
            "1080p depth and stencil with mips",
            fhd,
            D32_FLOAT_S8X24_UINT,
            DEPTH_STENCIL,
            0,
            (159 + 40) * BLOCK_64K,
        )
        .mips(2),
        // Four samples of 4 and of 1 bytes: 507 and 127 blocks.
        case(
            "1080p depth and stencil, four samples",
            fhd,
            D32_FLOAT_S8X24_UINT,
            DEPTH_STENCIL,
            0,
            (507 + 127) * BLOCK_64K,
        )
        .samples(4),
        // Rows of 7,680 and, padded to 256, 2,048 bytes.
        case(
            "1080p linear depth and stencil",
            fhd,
            D32_FLOAT_S8X24_UINT,
            DEPTH_STENCIL,
            0x100,
            161 * BLOCK_64K,
        ),
    ]
}

/// Records what each creation asks for, and backs it with real memory.
#[derive(Default)]
struct RecordingAllocator {
    taken: Mutex<Vec<(usize, Vec<u8>)>>,
}

impl GuestResourceAllocator for RecordingAllocator {
    fn allocate(&self, size: usize, _attributes: u64) -> GuestAllocationOutcome {
        let memory = vec![0u8; size];
        let address = memory.as_ptr() as usize;
        self.taken.lock().unwrap().push((size, memory));
        GuestAllocationOutcome::Allocated(address)
    }

    fn free(&self, _address: usize, _attributes: u64) {}
}

unsafe fn release(object: *mut c_void) {
    // SAFETY: the caller passes a live COM object.
    unsafe {
        let vtbl = *(object as *const *const IUnknownVtbl);
        ((*vtbl).release)(object);
    }
}

unsafe fn device_slot(device: *mut c_void, slot: usize) -> usize {
    // SAFETY: the caller passes a live device and a slot inside its table.
    unsafe { *(*(device as *const *const usize)).add(slot) }
}

type AllocationInfoFn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        u32,
        u32,
        *const D3D12_RESOURCE_DESC,
    ) -> *mut D3D12_RESOURCE_ALLOCATION_INFO
);

fn slot_25(device: *mut c_void, desc: &D3D12_RESOURCE_DESC) -> u64 {
    let mut out = D3D12_RESOURCE_ALLOCATION_INFO::default();
    // SAFETY: slot 25 has this shape, and every pointer is live for the call.
    unsafe {
        let query = transmute::<usize, AllocationInfoFn>(device_slot(device, 25));
        query(device, std::ptr::from_mut(&mut out).cast(), 0, 1, desc);
    }
    out.size_in_bytes
}

fn slot_108(device: *mut c_void, desc: &D3D12_RESOURCE_DESC) -> u64 {
    let mut out = D3D12_RESOURCE_ALLOCATION_INFO::default();
    let mut info = [D3D12_RESOURCE_ALLOCATION_INFO1::default()];
    // SAFETY: slot 108 has this shape, and every pointer is live for the call.
    unsafe {
        let query = transmute::<usize, XboxDeviceSretAllocInfo1Fn>(device_slot(device, 108));
        query(
            device,
            std::ptr::from_mut(&mut out).cast(),
            0,
            1,
            desc,
            info.as_mut_ptr(),
        );
    }
    out.size_in_bytes
}

/// Create the texture through slot 127 and return what it took from the allocator.
fn slot_127(
    device: *mut c_void,
    allocator: &RecordingAllocator,
    desc: &D3D12_RESOURCE_DESC,
    heap_flags: u32,
) -> u64 {
    let heap = D3D12_HEAP_PROPERTIES {
        ty: D3D12_HEAP_TYPE_DEFAULT,
        creation_node_mask: 1,
        visible_node_mask: 1,
        ..D3D12_HEAP_PROPERTIES::default()
    };
    let iid = guid_to_bytes(&IID_ID3D12RESOURCE);
    let mut resource: *mut c_void = std::ptr::null_mut();
    // SAFETY: slot 127 takes eleven machine words, and every pointer is live for the call.
    let hr = unsafe {
        let create = transmute::<usize, XboxDeviceExtensionFn>(device_slot(device, 127));
        create(
            device,
            std::ptr::from_ref(&heap) as usize,
            heap_flags as usize,
            std::ptr::from_ref(desc) as usize,
            D3D12_BARRIER_LAYOUT_COMMON as usize,
            0,
            0,
            0,
            0,
            iid.as_ptr() as usize,
            std::ptr::from_mut(&mut resource) as usize,
        )
    };
    assert_ne!(hr, E_INVALIDARG, "slot 127 refused {desc:?}");
    assert_eq!(hr, S_OK);
    let size = allocator.taken.lock().unwrap().last().unwrap().0;
    // SAFETY: the creation succeeded, so `resource` is live.
    unsafe { release(resource) };
    size as u64
}

/// The public `XG_RESOURCE_DESC`.
#[repr(C)]
struct XgDesc {
    dimension: u32,
    pad: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    tile_mode: u32,
    misc_flags: u32,
}

fn xg(registry: &ExportRegistry, desc: &D3D12_RESOURCE_DESC) -> u64 {
    type CreateFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const XgDesc, *mut *mut c_void) -> i32);
    type SizeFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u64);
    type ReleaseFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32);
    let symbol = ImportSymbol::Name {
        hint: 0,
        name: "XGCreateTextureComputer".to_owned(),
    };
    let address = registry.resolve("xg_xs", &symbol).unwrap();
    let xg_desc = XgDesc {
        dimension: desc.dimension,
        pad: 0,
        alignment: desc.alignment,
        width: desc.width,
        height: desc.height,
        depth_or_array_size: desc.depth_or_array_size,
        mip_levels: desc.mip_levels,
        format: desc.format,
        sample_count: desc.sample_desc.count,
        sample_quality: 0,
        tile_mode: desc.layout,
        misc_flags: desc.flags,
    };
    let mut computer: *mut c_void = std::ptr::null_mut();
    // SAFETY: the export has the public shape; `IXGTextureAddressComputer` keeps `Release` in
    // slot 1 and `GetResourceSizeBytes` in slot 3. It has no `QueryInterface`, so the
    // `IUnknown` helper must not be used on it: slot 2 is `GetResourceLayout`, which writes
    // a layout through whatever its second argument register holds.
    unsafe {
        let create = transmute::<usize, CreateFn>(address);
        assert_eq!(create(&xg_desc, &mut computer), S_OK);
        let vtbl = *(computer as *const *const usize);
        let size = transmute::<usize, SizeFn>(*vtbl.add(3))(computer);
        let release_computer = transmute::<usize, ReleaseFn>(*vtbl.add(1));
        assert_eq!(
            release_computer(computer),
            0,
            "the computer's last reference"
        );
        size
    }
}

#[test]
fn every_size_answer_and_every_creation_agree() {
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
    let mut registry = ExportRegistry::new();
    register_gamecore_exports(&mut registry);

    for case in cases() {
        let mut desc =
            D3D12_RESOURCE_DESC::texture_2d(case.format, case.width, case.height, case.flags);
        desc.layout = case.layout;
        desc.mip_levels = case.mips;
        desc.sample_desc.count = case.samples;
        let name = case.name;
        assert_eq!(slot_25(device, &desc), case.size, "slot 25, {name}");
        assert_eq!(slot_108(device, &desc), case.size, "slot 108, {name}");
        if case.computer_follows_the_rule() {
            assert_eq!(xg(&registry, &desc), case.size, "XG computer, {name}");
        }
        // A texture is created with the driver's layout only.
        if case.layout == 0 {
            let taken = slot_127(device, &allocator, &desc, D3D12_HEAP_FLAG_NONE);
            assert_eq!(taken, case.size, "slot 127, {name}");
            let displayable =
                case.format == DXGI_FORMAT_R8G8B8A8_UNORM && case.flags & RENDER_TARGET != 0;
            if displayable {
                let taken = slot_127(device, &allocator, &desc, D3D12_HEAP_FLAG_ALLOW_DISPLAY);
                assert_eq!(taken, case.size, "slot 127 display, {name}");
            }
        }
    }
    // SAFETY: the device is live and released once.
    unsafe { release(device) };
}

#[test]
fn an_allocation_query_line_states_the_descriptor_and_the_answer() {
    let desc = D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_R8G8B8A8_UNORM, 64, 32, RENDER_TARGET);
    let line = format_allocation_info_desc_trace(25, 0, 2, &desc, Some((0x1_0000, 0x1_0000)));
    assert!(line.starts_with("[nyxia-d3d12] AllocationInfo(slot=25, desc 1/2: dim=3 width=64"));
    assert!(line.ends_with("-> size=0x10000, align=0x10000"), "{line}");
    assert!(format_allocation_info_desc_trace(108, 1, 2, &desc, None).ends_with("-> refused"));
}
