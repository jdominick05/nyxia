use super::*;
use std::cell::RefCell;
use std::ffi::c_void;
use std::fs;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::native_surface::NativeWindowTarget;
use crate::pipeline_cache::{PipelineCacheSaver, ShaderCacheSaver};
use crate::upscale::FrameCapMode;
use gantry_host_api::pipeline::ShaderStage;
use gantry_host_api::swapchain::PresentMode;
use gantry_host_api::{GpuError, HostGpu};
use nyxia_d3d12::shader::ShaderCache;
use nyxia_d3d12::{
    D3D12RuntimeContext, EventSignalerCallback, FrameSink, GuestAllocationOutcome, SessionHostGpu,
    d3d12_export_table,
};
use nyxia_hle::nyxia_guest_fn_ptr;
use nyxia_hle::pe::{
    IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
    IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE, PeImage,
};
use nyxia_hle::{KernelContext, nyxia_guest_fn};
use nyxia_os::{HostClock, HostMemory, default_clock, default_memory};
use nyxia_vfs::{LayeredVfs, LooseDirVfs, SzvdReader, TitleVfs};
#[cfg(all(windows, target_arch = "x86_64"))]
use nyxia_vfs::{SzvdOptions, SzvdWriter};

#[test]
fn homebrew_nyxs_compiles_to_spirv_cleanly() {
    let nyxs = build_homebrew_compute_nyxs();
    let cache = ShaderCache::new();
    let compiled = cache
        .get_or_compile(&nyxs, ShaderStage::Compute)
        .expect("homebrew NYXS must compile via gfx10-spv");
    assert!(!compiled.is_empty());
}

#[test]
fn homebrew_guest_pe_parses_cleanly() {
    let pe_bytes = build_homebrew_guest_pe();
    let pe = PeImage::parse(&pe_bytes).expect("homebrew guest PE32+ must parse");
    assert_eq!(pe.imports.len(), 4);
}

#[test]
fn parses_microsoft_game_config_executable() {
    let tmp = TempDir::new("cfg-parse").unwrap();
    let xml =
        r#"<Game><ExecutableList><Executable Name="Game\MyTitle.exe"/></ExecutableList></Game>"#;
    fs::create_dir_all(tmp.path().join("Game")).unwrap();
    fs::write(tmp.path().join("MicrosoftGame.config"), xml).unwrap();
    fs::write(tmp.path().join("Game").join("MyTitle.exe"), b"MZ").unwrap();
    let vfs = LooseDirVfs::open(tmp.path()).unwrap();
    assert_eq!(
        resolve_guest_executable(&vfs, None).unwrap(),
        "Game/MyTitle.exe"
    );
    assert_eq!(
        resolve_guest_executable(&vfs, Some("bin/Alt.exe")).unwrap(),
        "bin/Alt.exe"
    );
}

#[test]
fn kernel_virtual_allocation_query_reports_full_allocation_geometry() {
    use gantry_host_api::mock::MockHost;
    use nyxia_hle::kernel::{MEM_COMMIT, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};

    let tmp = TempDir::new("heap-query").unwrap();
    let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(tmp.path()).unwrap());
    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn HostClock> = Arc::from(default_clock());
    let kernel = KernelContext::new(vfs, mem, clock);

    let addr = kernel.virtual_alloc(0, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(addr, 0);

    let query = kernel_virtual_allocation_query(&kernel);
    let info = query(addr).expect("tracked allocation must be reported");
    assert_eq!(info.allocation_base, addr);
    assert_eq!(info.allocation_size, 65536);
    assert_eq!(info.region_base, addr);
    assert_eq!(info.region_size, 8192);
    assert!(info.committed);
    assert_eq!(info.protection, PAGE_READWRITE);

    // Interior offsets keep the full allocation base/size so the bridge can reject them.
    let interior = query(addr + 4096).expect("interior page is inside the allocation");
    assert_eq!(interior.allocation_base, addr);
    assert_eq!(interior.allocation_size, 65536);
    assert_eq!(interior.region_base, addr);
    assert_eq!(interior.region_size, 8192);
    assert!(interior.committed);
    assert_eq!(interior.protection, PAGE_READWRITE);

    assert!(query(0).is_none());
    assert!(query(usize::MAX).is_none());

    // Reserved-only regions are reported as uncommitted through the real kernel tracker.
    let reserved = kernel.virtual_alloc(0, 8192, MEM_RESERVE, PAGE_READWRITE);
    assert_ne!(reserved, 0);
    let reserved_info = query(reserved).expect("reserved allocation must be tracked");
    assert_eq!(reserved_info.allocation_base, reserved);
    assert_eq!(reserved_info.allocation_size, 65536);
    assert_eq!(reserved_info.region_base, reserved);
    assert_eq!(reserved_info.region_size, 65536);
    assert!(!reserved_info.committed);
    assert_eq!(reserved_info.protection, PAGE_NOACCESS);

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None)
        .with_virtual_allocation_query(Arc::clone(&query))
        .with_guest_resource_allocator(kernel_guest_resource_allocator(&kernel));
    assert!(ctx.virtual_allocation_query.is_some());
    assert!(ctx.resource_allocator.is_some());
    assert!(query(reserved).is_some());
}

#[cfg(target_arch = "x86_64")]
#[test]
fn homebrew_pe_executes_on_mock_host() {
    use gantry_host_api::mock::MockHost;

    let tmp = TempDir::new("mock-hb").unwrap();
    let szvd_path = tmp.path().join("hb.szvd");
    build_homebrew_szvd(&szvd_path).unwrap();
    let reader: Arc<dyn TitleVfs> = Arc::new(SzvdReader::open(&szvd_path).unwrap());
    let vfs = Arc::new(LayeredVfs::new(vec![reader]).unwrap());

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let sink = Arc::new(FrameSink::new());
    sink.enable_first_frame_capture();
    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn HostClock> = Arc::from(default_clock());
    let kernel = KernelContext::new(Arc::clone(&vfs) as Arc<dyn TitleVfs>, mem, clock);
    for &(module, symbol, addr) in d3d12_export_table() {
        kernel.modules().register_export(module, symbol, addr);
    }
    let k_ev = Arc::clone(&kernel);
    let d3d_ctx = build_d3d12_runtime_context(
        host,
        Arc::clone(&sink),
        Some(Arc::new(move |h| {
            let _ = k_ev.set_event(h);
        })),
        &kernel,
    );
    let _kg = KernelContext::enter(&kernel);
    let _dg = d3d_ctx.enter();

    let loaded = unsafe { kernel.load_module("nyxia_demo.exe", None) }.unwrap();
    let sink_stop = Arc::clone(&sink);
    let h = std::thread::spawn(move || {
        let _ = sink_stop.wait_for_frame(1, Duration::from_secs(5));
        sink_stop.request_stop();
    });
    let code = unsafe { loaded.call_entry_u64(0) }.unwrap();
    h.join().unwrap();
    assert_eq!(code, 0);
    let frame = sink.latest_frame().expect("frame 0");
    assert_eq!(frame.width, DEMO_WIDTH);
    assert_eq!(frame.height, DEMO_HEIGHT);
    drop(loaded);
    // SAFETY: Guest entry returned cleanly on this thread; unmap so subsequent tests
    // in the same process can reuse the synthetic homebrew ImageBase.
    unsafe { kernel.unload_modules() };
}

// -----------------------------------------------------------------------
// Guest XMem committed-resource allocator adapter and wiring tests
// -----------------------------------------------------------------------

struct AppHookState {
    alloc_result: usize,
    alloc_calls: Vec<(usize, u64)>,
    free_calls: Vec<(usize, u64)>,
}

thread_local! {
    static APP_HOOK_STATE: RefCell<AppHookState> = RefCell::new(AppHookState {
        alloc_result: 0,
        alloc_calls: Vec::new(),
        free_calls: Vec::new(),
    });
}

nyxia_guest_fn! {
unsafe extern "win64" fn app_test_alloc_hook(size: usize, attributes: u64) -> *mut c_void {
        APP_HOOK_STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            state.alloc_calls.push((size, attributes));
            state.alloc_result as *mut c_void
        })
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn app_test_free_hook(address: *mut c_void, attributes: u64) {
        APP_HOOK_STATE.with(|cell| {
            cell.borrow_mut()
                .free_calls
                .push((address as usize, attributes));
        });
    }
}

fn app_test_reset(alloc_result: usize) {
    APP_HOOK_STATE.with(|cell| {
        *cell.borrow_mut() = AppHookState {
            alloc_result,
            alloc_calls: Vec::new(),
            free_calls: Vec::new(),
        };
    });
}

fn app_test_snapshot() -> (Vec<(usize, u64)>, Vec<(usize, u64)>) {
    APP_HOOK_STATE.with(|cell| {
        let state = cell.borrow();
        (state.alloc_calls.clone(), state.free_calls.clone())
    })
}

/// Minimal synthetic PE32+ with a data export named `__XMemAllocationHooks__`
/// whose 16-byte table holds the supplied synthetic host hook addresses.
fn build_app_hook_pe(table: (u64, u64)) -> Vec<u8> {
    const SECTION_RVA: u32 = 0x1000;
    const SECTION_SIZE: u32 = 0x4000;
    const IMAGE_SIZE: u32 = SECTION_RVA + SECTION_SIZE;
    const SECTION_FILE: usize = 0x200;
    let mut img = vec![0u8; SECTION_FILE + SECTION_SIZE as usize];
    img[0..2].copy_from_slice(b"MZ");
    img[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    img[0x80..0x84].copy_from_slice(b"PE\0\0");
    let coff = 0x84usize;
    img[coff..coff + 2].copy_from_slice(&0x8664u16.to_le_bytes());
    img[coff + 2..coff + 4].copy_from_slice(&1u16.to_le_bytes());
    img[coff + 16..coff + 18].copy_from_slice(&0xF0u16.to_le_bytes());
    img[coff + 18..coff + 20].copy_from_slice(&0x0022u16.to_le_bytes());
    let image_base = {
        static NEXT_IMAGE_BASE: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0x0001_5000_0000);
        NEXT_IMAGE_BASE.fetch_add(0x0010_0000, std::sync::atomic::Ordering::Relaxed)
    };
    let opt = coff + 20;
    img[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
    img[opt + 24..opt + 32].copy_from_slice(&image_base.to_le_bytes());
    img[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
    img[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes());
    img[opt + 56..opt + 60].copy_from_slice(&IMAGE_SIZE.to_le_bytes());
    img[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes());
    img[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes());
    img[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
    let sec = opt + 0xF0;
    img[sec..sec + 8].copy_from_slice(b".rdata\0\0");
    img[sec + 8..sec + 12].copy_from_slice(&SECTION_SIZE.to_le_bytes());
    img[sec + 12..sec + 16].copy_from_slice(&SECTION_RVA.to_le_bytes());
    img[sec + 16..sec + 20].copy_from_slice(&SECTION_SIZE.to_le_bytes());
    img[sec + 20..sec + 24].copy_from_slice(&(SECTION_FILE as u32).to_le_bytes());
    img[sec + 36..sec + 40]
        .copy_from_slice(&(IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE).to_le_bytes());

    let rva_to_file = |rva: u32| SECTION_FILE + (rva - SECTION_RVA) as usize;
    let export_rva = 0x1100u32;
    let table_rva = 0x1200u32;
    let dir = opt + 112;
    img[dir..dir + 4].copy_from_slice(&export_rva.to_le_bytes());
    img[dir + 4..dir + 8].copy_from_slice(&0x100u32.to_le_bytes());
    let e = rva_to_file(export_rva);
    img[e + 12..e + 16].copy_from_slice(&0x11C0u32.to_le_bytes());
    img[e + 16..e + 20].copy_from_slice(&1u32.to_le_bytes());
    img[e + 20..e + 24].copy_from_slice(&1u32.to_le_bytes());
    img[e + 24..e + 28].copy_from_slice(&1u32.to_le_bytes());
    img[e + 28..e + 32].copy_from_slice(&0x1128u32.to_le_bytes());
    img[e + 32..e + 36].copy_from_slice(&0x112C_u32.to_le_bytes());
    img[e + 36..e + 40].copy_from_slice(&0x1130u32.to_le_bytes());
    let name_off = rva_to_file(0x1140);
    let name = b"__XMemAllocationHooks__";
    img[name_off..name_off + name.len()].copy_from_slice(name);
    img[name_off + name.len()] = 0;
    let funcs = rva_to_file(0x1128);
    img[funcs..funcs + 4].copy_from_slice(&table_rva.to_le_bytes());
    let names = rva_to_file(0x112C);
    img[names..names + 4].copy_from_slice(&0x1140u32.to_le_bytes());
    let ords = rva_to_file(0x1130);
    img[ords..ords + 2].copy_from_slice(&0u16.to_le_bytes());
    let dll_off = rva_to_file(0x11C0);
    let dll = b"synthetic-app.dll\0";
    img[dll_off..dll_off + dll.len()].copy_from_slice(dll);
    let table_off = rva_to_file(table_rva);
    img[table_off..table_off + 8].copy_from_slice(&table.0.to_le_bytes());
    img[table_off + 8..table_off + 16].copy_from_slice(&table.1.to_le_bytes());
    img
}

#[test]
fn guest_resource_allocator_adapter_maps_hle_outcomes() {
    let tmp = TempDir::new("adapter-map").unwrap();
    fs::write(
        tmp.path().join("hookmod.exe"),
        build_app_hook_pe((
            app_test_alloc_hook as *const () as usize as u64,
            app_test_free_hook as *const () as usize as u64,
        )),
    )
    .unwrap();
    let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(tmp.path()).unwrap());
    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn HostClock> = Arc::from(default_clock());
    let kernel = KernelContext::new(vfs, mem, clock);
    let _kg = KernelContext::enter(&kernel);
    app_test_reset(0);

    let adapter = kernel_guest_resource_allocator(&kernel);
    // No modules loaded -> no hooks resolved -> Absent maps to Skipped; free is a no-op.
    assert_eq!(
        adapter.allocate(4096, 0x4000),
        GuestAllocationOutcome::Skipped
    );
    adapter.free(0x1234_5678, 0x4000);
    let (allocs, frees) = app_test_snapshot();
    assert!(allocs.is_empty());
    assert!(frees.is_empty());

    // SAFETY: fixture module has no code entry, imports, or TLS callbacks.
    let _loaded = unsafe { kernel.load_module("hookmod.exe", None) }.unwrap();

    let guest_ptr = 0x0000_0000_6600_0000usize;
    app_test_reset(guest_ptr);
    assert_eq!(
        adapter.allocate(4096, 0x0080_4000),
        GuestAllocationOutcome::Allocated(guest_ptr)
    );
    adapter.free(guest_ptr, 0x0080_4000);
    let (allocs, frees) = app_test_snapshot();
    assert_eq!(allocs, vec![(4096, 0x0080_4000)]);
    assert_eq!(frees, vec![(guest_ptr, 0x0080_4000)]);

    // Null hook return maps to Failed and is not followed by a free.
    app_test_reset(0);
    assert_eq!(
        adapter.allocate(8192, 0x4000),
        GuestAllocationOutcome::Failed
    );
    let (allocs, frees) = app_test_snapshot();
    assert_eq!(allocs, vec![(8192, 0x4000)]);
    assert!(frees.is_empty());

    // Unload removes the hook pair -> Skipped without invoking stale callbacks.
    // SAFETY: synthetic fixture has no callbacks.
    unsafe { kernel.unload_modules() };
    app_test_reset(0x0000_0000_6700_0000);
    assert_eq!(
        adapter.allocate(4096, 0x4000),
        GuestAllocationOutcome::Skipped
    );
    let (allocs, frees) = app_test_snapshot();
    assert!(allocs.is_empty());
    assert!(frees.is_empty());
}

#[test]
fn d3d_context_builder_composes_and_committed_resource_calls_title_hooks() {
    let tmp = TempDir::new("app-hooks-d3d").unwrap();
    fs::write(
        tmp.path().join("title.exe"),
        build_app_hook_pe((
            app_test_alloc_hook as *const () as usize as u64,
            app_test_free_hook as *const () as usize as u64,
        )),
    )
    .unwrap();
    let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(tmp.path()).unwrap());
    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn HostClock> = Arc::from(default_clock());
    let kernel = KernelContext::new(vfs, mem, clock);
    let _kg = KernelContext::enter(&kernel);

    let query = kernel_virtual_allocation_query(&kernel);
    let adapter = kernel_guest_resource_allocator(&kernel);
    let host: Arc<dyn HostGpu> = Arc::new(gantry_host_api::mock::MockHost::new());
    let event: EventSignalerCallback = Arc::new(|_| {});

    // Builders compose in either order and preserve every field.
    let ctx_a = D3D12RuntimeContext::new(
        Arc::clone(&host),
        Arc::new(FrameSink::new()),
        Some(Arc::clone(&event)),
    )
    .with_virtual_allocation_query(Arc::clone(&query))
    .with_guest_resource_allocator(Arc::clone(&adapter));
    assert!(ctx_a.virtual_allocation_query.is_some());
    assert!(ctx_a.resource_allocator.is_some());
    assert!(ctx_a.event_signaler.is_some());
    assert!(Arc::ptr_eq(&ctx_a.host, &host));
    let ctx_b = D3D12RuntimeContext::new(
        Arc::clone(&host),
        Arc::new(FrameSink::new()),
        Some(Arc::clone(&event)),
    )
    .with_guest_resource_allocator(Arc::clone(&adapter))
    .with_virtual_allocation_query(Arc::clone(&query));
    assert!(ctx_b.virtual_allocation_query.is_some());
    assert!(ctx_b.resource_allocator.is_some());
    assert!(ctx_b.event_signaler.is_some());
    assert!(Arc::ptr_eq(&ctx_b.host, &host));

    // Helper used by runtime/boot-probe installs both callbacks.
    let d3d_ctx = build_d3d12_runtime_context(
        Arc::clone(&host),
        Arc::new(FrameSink::new()),
        Some(Arc::clone(&event)),
        &kernel,
    );
    assert!(d3d_ctx.virtual_allocation_query.is_some());
    assert!(d3d_ctx.resource_allocator.is_some());
    assert!(d3d_ctx.event_signaler.is_some());

    // Load synthetic title hook table and create a device through the built context.
    // SAFETY: fixture module has no code entry, imports, or TLS callbacks.
    let _title = unsafe { kernel.load_module("title.exe", None) }.unwrap();
    let hook_ptr = 0x0000_0000_7700_0000usize;
    app_test_reset(hook_ptr);

    let _dg = d3d_ctx.enter();
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: static synthetic IID and writable out pointer under active context.
    let dev_hr = unsafe {
        nyxia_d3d12::win64_d3d12_create_device(
            std::ptr::null_mut(),
            0xB000,
            &nyxia_d3d12::com::IID_ID3D12DEVICE,
            &mut dev_ptr,
        )
    };
    assert_eq!(dev_hr, 0);
    assert!(!dev_ptr.is_null());

    type AppSlot27Fn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const nyxia_d3d12::types::D3D12_HEAP_PROPERTIES,
            u32,
            *const nyxia_d3d12::types::D3D12_RESOURCE_DESC,
            u32,
            *const c_void,
            *const nyxia_d3d12::com::GUID,
            *mut *mut c_void,
        ) -> i32
    );
    let vtbl = unsafe { *(dev_ptr as *const *const usize) };
    let raw_slot27 = unsafe { *vtbl.add(27) };
    let slot27: AppSlot27Fn = unsafe { std::mem::transmute(raw_slot27) };
    let hp =
        nyxia_d3d12::types::D3D12_HEAP_PROPERTIES::new(nyxia_d3d12::types::D3D12_HEAP_TYPE_UPLOAD);
    let desc = nyxia_d3d12::types::D3D12_RESOURCE_DESC::buffer(4096, 0);
    let mut res: *mut c_void = std::ptr::null_mut();
    // SAFETY: synthetic committed buffer request with valid stack descriptors/out.
    let hr = unsafe {
        slot27(
            dev_ptr,
            &hp,
            0,
            &desc,
            0,
            std::ptr::null(),
            &nyxia_d3d12::com::IID_ID3D12RESOURCE,
            &mut res,
        )
    };
    assert_eq!(hr, 0);
    assert!(!res.is_null());
    let attrs = nyxia_d3d12::types::d3d12_guest_committed_resource_attributes(65_536);
    assert_eq!(attrs, (128u64 << 16) | 0x4000);
    let (allocs, frees) = app_test_snapshot();
    assert_eq!(allocs, vec![(65_536, attrs)]);
    assert!(frees.is_empty());

    // Final release invokes the title free hook once with identical pointer/attrs.
    let unk = unsafe { *(res as *const *const nyxia_d3d12::com::IUnknownVtbl) };
    let release = unsafe { (*unk).release };
    assert_eq!(unsafe { release(res) }, 0);
    let (_allocs, frees) = app_test_snapshot();
    assert_eq!(frees, vec![(hook_ptr, attrs)]);

    let dev_unk = unsafe { *(dev_ptr as *const *const nyxia_d3d12::com::IUnknownVtbl) };
    let release_dev = unsafe { (*dev_unk).release };
    assert_eq!(unsafe { release_dev(dev_ptr) }, 0);
    drop(_dg);

    // Title without hooks: adapter returns Skipped and existing host path succeeds
    // without touching any hook callback.
    let tmp_plain = TempDir::new("app-no-hooks").unwrap();
    let vfs_plain: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(tmp_plain.path()).unwrap());
    let kernel_plain = KernelContext::new(
        vfs_plain,
        Arc::from(default_memory()),
        Arc::from(default_clock()),
    );
    let _kg_plain = KernelContext::enter(&kernel_plain);
    let plain_adapter = kernel_guest_resource_allocator(&kernel_plain);
    assert_eq!(
        plain_adapter.allocate(4096, 0x4000),
        GuestAllocationOutcome::Skipped
    );
    let plain_ctx = build_d3d12_runtime_context(
        Arc::new(gantry_host_api::mock::MockHost::new()),
        Arc::new(FrameSink::new()),
        None,
        &kernel_plain,
    );
    let _dg_plain = plain_ctx.enter();
    let mut plain_dev: *mut c_void = std::ptr::null_mut();
    // SAFETY: static synthetic IID and writable out pointer under active context.
    let dev_hr = unsafe {
        nyxia_d3d12::win64_d3d12_create_device(
            std::ptr::null_mut(),
            0xB000,
            &nyxia_d3d12::com::IID_ID3D12DEVICE,
            &mut plain_dev,
        )
    };
    assert_eq!(dev_hr, 0);
    let vtbl = unsafe { *(plain_dev as *const *const usize) };
    let raw_slot27 = unsafe { *vtbl.add(27) };
    let slot27: AppSlot27Fn = unsafe { std::mem::transmute(raw_slot27) };
    let mut plain_res: *mut c_void = std::ptr::null_mut();
    // SAFETY: synthetic committed buffer request with valid stack descriptors/out.
    let hr = unsafe {
        slot27(
            plain_dev,
            &hp,
            0,
            &desc,
            0,
            std::ptr::null(),
            &nyxia_d3d12::com::IID_ID3D12RESOURCE,
            &mut plain_res,
        )
    };
    assert_eq!(hr, 0);
    assert!(!plain_res.is_null());
    let (allocs_after, frees_after) = app_test_snapshot();
    assert_eq!(allocs_after, vec![(65_536, attrs)]);
    assert_eq!(frees_after, vec![(hook_ptr, attrs)]);
    let plain_unk = unsafe { *(plain_res as *const *const nyxia_d3d12::com::IUnknownVtbl) };
    let release_plain = unsafe { (*plain_unk).release };
    assert_eq!(unsafe { release_plain(plain_res) }, 0);
    let dev_unk = unsafe { *(plain_dev as *const *const nyxia_d3d12::com::IUnknownVtbl) };
    let release_dev = unsafe { (*dev_unk).release };
    assert_eq!(unsafe { release_dev(plain_dev) }, 0);
    // No-hook title left hook callback logs untouched.
    let (allocs_final, frees_final) = app_test_snapshot();
    assert_eq!(allocs_final, allocs_after);
    assert_eq!(frees_final, frees_after);
    app_test_reset(0);
}

// -----------------------------------------------------------------------
// GUI LaunchSession parity tests (zero GPU, clean-room synthetic fixtures)
// -----------------------------------------------------------------------

struct CountingMockHost {
    inner: gantry_host_api::mock::MockHost,
    features_override: Option<gantry_host_api::device::Features>,
    device_memory_budget_override: Option<u64>,
    memory_budget_usage_override: Option<gantry_host_api::device::MemoryBudgetUsage>,
    wait_idle_calls: Arc<AtomicUsize>,
    events: Arc<Mutex<Vec<&'static str>>>,
    write_descriptor_runs_calls:
        Arc<Mutex<Vec<(gantry_host_api::DescriptorHeapId, Vec<(u32, usize)>)>>>,
    dropped: Arc<AtomicBool>,
}

impl CountingMockHost {
    fn create() -> (Arc<dyn HostGpu>, Arc<AtomicUsize>, Arc<AtomicBool>) {
        let wait_idle_calls = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let host: Arc<dyn HostGpu> = Arc::new(Self {
            inner: gantry_host_api::mock::MockHost::new(),
            features_override: None,
            device_memory_budget_override: None,
            memory_budget_usage_override: None,
            wait_idle_calls: Arc::clone(&wait_idle_calls),
            events: Arc::new(Mutex::new(Vec::new())),
            write_descriptor_runs_calls: Arc::new(Mutex::new(Vec::new())),
            dropped: Arc::clone(&dropped),
        });
        (host, wait_idle_calls, dropped)
    }

    fn create_without_swapchain() -> Arc<dyn HostGpu> {
        let mut features = gantry_host_api::device::Features::minimal();
        features.single_plane_swapchain = false;
        Arc::new(Self {
            inner: gantry_host_api::mock::MockHost::new(),
            features_override: Some(features),
            device_memory_budget_override: None,
            memory_budget_usage_override: None,
            wait_idle_calls: Arc::new(AtomicUsize::new(0)),
            events: Arc::new(Mutex::new(Vec::new())),
            write_descriptor_runs_calls: Arc::new(Mutex::new(Vec::new())),
            dropped: Arc::new(AtomicBool::new(false)),
        })
    }

    fn create_with_swapchain() -> (Arc<dyn HostGpu>, Arc<Mutex<Vec<&'static str>>>) {
        let mut features = gantry_host_api::device::Features::minimal();
        features.single_plane_swapchain = true;
        let events = Arc::new(Mutex::new(Vec::new()));
        let host: Arc<dyn HostGpu> = Arc::new(Self {
            inner: gantry_host_api::mock::MockHost::new(),
            features_override: Some(features),
            device_memory_budget_override: None,
            memory_budget_usage_override: None,
            wait_idle_calls: Arc::new(AtomicUsize::new(0)),
            events: Arc::clone(&events),
            write_descriptor_runs_calls: Arc::new(Mutex::new(Vec::new())),
            dropped: Arc::new(AtomicBool::new(false)),
        });
        (host, events)
    }

    fn create_with_memory_telemetry(
        device_memory_budget: u64,
        memory_budget_usage: Option<gantry_host_api::device::MemoryBudgetUsage>,
    ) -> Arc<dyn HostGpu> {
        Arc::new(Self {
            inner: gantry_host_api::mock::MockHost::new(),
            features_override: None,
            device_memory_budget_override: Some(device_memory_budget),
            memory_budget_usage_override: memory_budget_usage,
            wait_idle_calls: Arc::new(AtomicUsize::new(0)),
            events: Arc::new(Mutex::new(Vec::new())),
            write_descriptor_runs_calls: Arc::new(Mutex::new(Vec::new())),
            dropped: Arc::new(AtomicBool::new(false)),
        })
    }
}

impl Drop for CountingMockHost {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::Release);
    }
}

impl HostGpu for CountingMockHost {
    fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
        let mut info = self.inner.device_info();
        if let Some(budget) = self.device_memory_budget_override {
            info.memory_budget = budget;
        }
        info
    }
    fn features(&self) -> &gantry_host_api::device::Features {
        self.features_override
            .as_ref()
            .unwrap_or_else(|| self.inner.features())
    }
    fn memory_budget_usage(&self) -> Option<gantry_host_api::device::MemoryBudgetUsage> {
        self.memory_budget_usage_override
            .or_else(|| self.inner.memory_budget_usage())
    }
    fn write_descriptor_runs(
        &self,
        heap: gantry_host_api::DescriptorHeapId,
        runs: &[(u32, &[gantry_host_api::descriptor::Descriptor])],
    ) -> gantry_host_api::GpuResult<()> {
        self.write_descriptor_runs_calls.lock().unwrap().push((
            heap,
            runs.iter().map(|&(first, d)| (first, d.len())).collect(),
        ));
        for &(first, descriptors) in runs {
            if !descriptors.is_empty() {
                self.inner.write_descriptors(heap, first, descriptors)?;
            }
        }
        Ok(())
    }
    fn create_buffer(
        &self,
        desc: &gantry_host_api::resource::BufferDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::BufferId> {
        self.inner.create_buffer(desc)
    }
    fn destroy_buffer(&self, buffer: gantry_host_api::BufferId) {
        self.inner.destroy_buffer(buffer);
    }
    fn buffer_desc(
        &self,
        buffer: gantry_host_api::BufferId,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::BufferDesc> {
        self.inner.buffer_desc(buffer)
    }
    fn buffer_address(
        &self,
        buffer: gantry_host_api::BufferId,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::GpuAddress> {
        self.inner.buffer_address(buffer)
    }
    fn map_buffer(
        &self,
        buffer: gantry_host_api::BufferId,
        offset: u64,
        size: u64,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::MappedRange<'_>> {
        self.inner.map_buffer(buffer, offset, size)
    }
    fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
        self.inner.unmap_buffer(range);
    }
    fn create_texture(
        &self,
        desc: &gantry_host_api::resource::TextureDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, texture: gantry_host_api::TextureId) {
        self.inner.destroy_texture(texture);
    }
    fn texture_desc(
        &self,
        texture: gantry_host_api::TextureId,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::TextureDesc> {
        self.inner.texture_desc(texture)
    }
    fn create_texture_view(
        &self,
        desc: &gantry_host_api::resource::TextureViewDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, view: gantry_host_api::TextureViewId) {
        self.inner.destroy_texture_view(view);
    }
    fn create_descriptor_heap(
        &self,
        desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, heap: gantry_host_api::DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap);
    }
    fn write_descriptors(
        &self,
        heap: gantry_host_api::DescriptorHeapId,
        first: u32,
        descriptors: &[gantry_host_api::descriptor::Descriptor],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
    }
    fn copy_descriptors(
        &self,
        copies: &[gantry_host_api::descriptor::DescriptorCopy],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(
        &self,
        desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, signature: gantry_host_api::RootSignatureId) {
        self.inner.destroy_root_signature(signature);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, pipeline: gantry_host_api::GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_compute_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, pipeline: gantry_host_api::ComputePipelineId) {
        self.inner.destroy_compute_pipeline(pipeline);
    }
    fn create_command_list(
        &self,
        kind: gantry_host_api::command::CommandListKind,
    ) -> gantry_host_api::GpuResult<gantry_host_api::CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, list: gantry_host_api::CommandListId) {
        self.inner.destroy_command_list(list);
    }
    fn begin_command_list(
        &self,
        list: gantry_host_api::CommandListId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.begin_command_list(list)
    }
    fn end_command_list(
        &self,
        list: gantry_host_api::CommandListId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.end_command_list(list)
    }
    fn reset_command_list(
        &self,
        list: gantry_host_api::CommandListId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.reset_command_list(list)
    }
    fn barriers(
        &self,
        list: gantry_host_api::CommandListId,
        barriers: &[gantry_host_api::command::Barrier],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.barriers(list, barriers)
    }
    fn global_barriers(
        &self,
        _list: gantry_host_api::CommandListId,
        _barriers: &[gantry_host_api::execution::GlobalBarrier],
    ) -> gantry_host_api::GpuResult<()> {
        self.events.lock().unwrap().push("global_barriers");
        Ok(())
    }
    fn copy_buffer(
        &self,
        list: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_buffer(list, copy)
    }
    fn copy_texture(
        &self,
        list: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::TextureCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_texture(list, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        list: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferTextureCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_buffer_to_texture(list, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        list: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferTextureCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_texture_to_buffer(list, copy)
    }
    fn clear_render_target(
        &self,
        list: gantry_host_api::CommandListId,
        view: gantry_host_api::TextureViewId,
        color: [f32; 4],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.clear_render_target(list, view, color)
    }
    fn clear_depth_stencil(
        &self,
        list: gantry_host_api::CommandListId,
        view: gantry_host_api::TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.clear_depth_stencil(list, view, depth, stencil)
    }
    fn begin_render_pass(
        &self,
        list: gantry_host_api::CommandListId,
        desc: &gantry_host_api::command::RenderPassDesc<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(
        &self,
        list: gantry_host_api::CommandListId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.end_render_pass(list)
    }
    fn set_viewports(
        &self,
        list: gantry_host_api::CommandListId,
        viewports: &[gantry_host_api::command::Viewport],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(
        &self,
        list: gantry_host_api::CommandListId,
        scissors: &[gantry_host_api::command::ScissorRect],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_scissors(list, scissors)
    }
    fn bind_graphics_pipeline(
        &self,
        list: gantry_host_api::CommandListId,
        pipeline: gantry_host_api::GraphicsPipelineId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.bind_graphics_pipeline(list, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        list: gantry_host_api::CommandListId,
        pipeline: gantry_host_api::ComputePipelineId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.bind_compute_pipeline(list, pipeline)
    }
    fn set_root_constants(
        &self,
        list: gantry_host_api::CommandListId,
        constants: gantry_host_api::command::RootConstants<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_root_constants(list, constants)
    }
    fn set_root_descriptor(
        &self,
        list: gantry_host_api::CommandListId,
        descriptor: gantry_host_api::command::RootDescriptor,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_root_descriptor(list, descriptor)
    }
    fn set_descriptor_table(
        &self,
        list: gantry_host_api::CommandListId,
        table: gantry_host_api::command::DescriptorTable<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_descriptor_table(list, table)
    }
    fn set_vertex_buffers(
        &self,
        list: gantry_host_api::CommandListId,
        first_slot: u32,
        views: &[gantry_host_api::command::VertexBufferView],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_vertex_buffers(list, first_slot, views)
    }
    fn set_index_buffer(
        &self,
        list: gantry_host_api::CommandListId,
        view: gantry_host_api::command::IndexBufferView,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_index_buffer(list, view)
    }
    fn draw(
        &self,
        list: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DrawArgs,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.draw(list, args)
    }
    fn draw_indexed(
        &self,
        list: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DrawIndexedArgs,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.draw_indexed(list, args)
    }
    fn dispatch(
        &self,
        list: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DispatchArgs,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.dispatch(list, args)
    }
    fn create_fence(
        &self,
        initial_value: u64,
    ) -> gantry_host_api::GpuResult<gantry_host_api::FenceId> {
        self.inner.create_fence(initial_value)
    }
    fn destroy_fence(&self, fence: gantry_host_api::FenceId) {
        self.inner.destroy_fence(fence);
    }
    fn fence_value(&self, fence: gantry_host_api::FenceId) -> gantry_host_api::GpuResult<u64> {
        self.inner.fence_value(fence)
    }
    fn submit(
        &self,
        desc: &gantry_host_api::command::SubmitDesc<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.submit(desc)
    }
    fn wait_fence(
        &self,
        fence: gantry_host_api::FenceId,
        value: u64,
        timeout_ns: Option<u64>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.wait_fence(fence, value, timeout_ns)
    }
    fn wait_idle(&self) -> gantry_host_api::GpuResult<()> {
        self.wait_idle_calls.fetch_add(1, Ordering::Relaxed);
        self.events.lock().unwrap().push("wait_idle");
        self.inner.wait_idle()
    }
    fn create_swapchain(
        &self,
        desc: &gantry_host_api::swapchain::SwapchainDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
        self.events.lock().unwrap().push("destroy_swapchain");
        self.inner.destroy_swapchain(swapchain);
    }
    fn swapchain_info(
        &self,
        swapchain: gantry_host_api::SwapchainId,
    ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.swapchain_info(swapchain)
    }
    fn acquire_next_image(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        timeout_ns: Option<u64>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::AcquiredImage> {
        self.inner.acquire_next_image(swapchain, timeout_ns)
    }
    fn present(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        image: gantry_host_api::swapchain::AcquiredImage,
    ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::PresentResult> {
        self.inner.present(swapchain, image)
    }
    fn resize_swapchain(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        width: u32,
        height: u32,
    ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.resize_swapchain(swapchain, width, height)
    }
}

fn build_test_pe_image(
    image_base: u64,
    is_dll: bool,
    text_code: &[u8],
    exports: &[&str],
    imports: &[(&str, &[&str])],
    delay_imports: &[(&str, &[&str])],
) -> Vec<u8> {
    use nyxia_hle::pe::{IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT, IMAGE_DIRECTORY_ENTRY_EXPORT};

    const TEXT_RVA: u32 = 0x1000;
    const RDATA_RVA: u32 = 0x2000;
    const SEC_SIZE: u32 = 0x1000;
    const TEXT_RAW: usize = 0x200;
    const RDATA_RAW: usize = 0x1200;
    const IMAGE_SIZE: u32 = 0x3000;

    let mut pe = vec![0u8; RDATA_RAW + SEC_SIZE as usize];
    pe[0..2].copy_from_slice(b"MZ");
    let pe_off = 0x80usize;
    pe[0x3C..0x40].copy_from_slice(&(pe_off as u32).to_le_bytes());
    pe[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");

    let coff = pe_off + 4;
    pe[coff..coff + 2].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
    pe[coff + 2..coff + 4].copy_from_slice(&2u16.to_le_bytes());
    pe[coff + 16..coff + 18].copy_from_slice(&240u16.to_le_bytes());
    let chars: u16 = if is_dll { 0x2022 } else { 0x0022 };
    pe[coff + 18..coff + 20].copy_from_slice(&chars.to_le_bytes());

    let opt = coff + 20;
    pe[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
    pe[opt + 16..opt + 20].copy_from_slice(&TEXT_RVA.to_le_bytes());
    pe[opt + 24..opt + 32].copy_from_slice(&image_base.to_le_bytes());
    pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
    pe[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes());
    pe[opt + 56..opt + 60].copy_from_slice(&IMAGE_SIZE.to_le_bytes());
    pe[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes());
    pe[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes());
    pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());

    let sec = opt + 240;
    let write_sec = |buf: &mut [u8], idx: usize, name: &[u8; 8], rva: u32, roff: u32, ch: u32| {
        let off = sec + idx * 40;
        buf[off..off + 8].copy_from_slice(name);
        buf[off + 8..off + 12].copy_from_slice(&SEC_SIZE.to_le_bytes());
        buf[off + 12..off + 16].copy_from_slice(&rva.to_le_bytes());
        buf[off + 16..off + 20].copy_from_slice(&SEC_SIZE.to_le_bytes());
        buf[off + 20..off + 24].copy_from_slice(&roff.to_le_bytes());
        buf[off + 36..off + 40].copy_from_slice(&ch.to_le_bytes());
    };
    write_sec(
        &mut pe,
        0,
        b".text\0\0\0",
        TEXT_RVA,
        TEXT_RAW as u32,
        IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ,
    );
    write_sec(
        &mut pe,
        1,
        b".rdata\0\0",
        RDATA_RVA,
        RDATA_RAW as u32,
        IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
    );

    assert!(text_code.len() <= SEC_SIZE as usize);
    pe[TEXT_RAW..TEXT_RAW + text_code.len()].copy_from_slice(text_code);

    let rdata = &mut pe[RDATA_RAW..RDATA_RAW + SEC_SIZE as usize];
    let mut cur = 0usize;
    let align = |c: &mut usize, a: usize| {
        *c = (*c + a - 1) & !(a - 1);
    };
    let push_bytes = |buf: &mut [u8], c: &mut usize, data: &[u8]| -> u32 {
        let start = *c;
        buf[start..start + data.len()].copy_from_slice(data);
        *c += data.len();
        RDATA_RVA + start as u32
    };

    let dd = opt + 112;
    let mut export_dir_spec = None;
    if !exports.is_empty() {
        let dir_off = cur;
        cur += 40;
        let count = exports.len();
        let eat_off = cur;
        cur += count * 4;
        let ent_off = cur;
        cur += count * 4;
        let eot_off = cur;
        cur += count * 2;
        align(&mut cur, 4);
        let dll_name_rva = push_bytes(rdata, &mut cur, b"synthetic.dll\0");
        for (i, name) in exports.iter().enumerate() {
            let mut bytes = name.as_bytes().to_vec();
            bytes.push(0);
            let name_rva = push_bytes(rdata, &mut cur, &bytes);
            rdata[eat_off + i * 4..eat_off + i * 4 + 4].copy_from_slice(&TEXT_RVA.to_le_bytes());
            rdata[ent_off + i * 4..ent_off + i * 4 + 4].copy_from_slice(&name_rva.to_le_bytes());
            rdata[eot_off + i * 2..eot_off + i * 2 + 2].copy_from_slice(&(i as u16).to_le_bytes());
        }
        rdata[dir_off + 12..dir_off + 16].copy_from_slice(&dll_name_rva.to_le_bytes());
        rdata[dir_off + 16..dir_off + 20].copy_from_slice(&1u32.to_le_bytes());
        rdata[dir_off + 20..dir_off + 24].copy_from_slice(&(count as u32).to_le_bytes());
        rdata[dir_off + 24..dir_off + 28].copy_from_slice(&(count as u32).to_le_bytes());
        rdata[dir_off + 28..dir_off + 32]
            .copy_from_slice(&(RDATA_RVA + eat_off as u32).to_le_bytes());
        rdata[dir_off + 32..dir_off + 36]
            .copy_from_slice(&(RDATA_RVA + ent_off as u32).to_le_bytes());
        rdata[dir_off + 36..dir_off + 40]
            .copy_from_slice(&(RDATA_RVA + eot_off as u32).to_le_bytes());
        export_dir_spec = Some((RDATA_RVA + dir_off as u32, (cur - dir_off) as u32));
    }

    let mut import_dir_spec = None;
    if !imports.is_empty() {
        align(&mut cur, 4);
        let dir_off = cur;
        cur += (imports.len() + 1) * 20;
        for (idx, (dll, syms)) in imports.iter().enumerate() {
            let mut dll_bytes = dll.as_bytes().to_vec();
            dll_bytes.push(0);
            let dll_name_rva = push_bytes(rdata, &mut cur, &dll_bytes);
            align(&mut cur, 8);
            let int_off = cur;
            cur += (syms.len() + 1) * 8;
            let iat_off = cur;
            cur += (syms.len() + 1) * 8;
            for (si, sym) in syms.iter().enumerate() {
                align(&mut cur, 2);
                let hn_rva = RDATA_RVA + cur as u32;
                rdata[cur..cur + 2].copy_from_slice(&0u16.to_le_bytes());
                cur += 2;
                rdata[cur..cur + sym.len()].copy_from_slice(sym.as_bytes());
                cur += sym.len();
                rdata[cur] = 0;
                cur += 1;
                rdata[int_off + si * 8..int_off + si * 8 + 8]
                    .copy_from_slice(&u64::from(hn_rva).to_le_bytes());
                rdata[iat_off + si * 8..iat_off + si * 8 + 8]
                    .copy_from_slice(&u64::from(hn_rva).to_le_bytes());
            }
            let d = dir_off + idx * 20;
            rdata[d..d + 4].copy_from_slice(&(RDATA_RVA + int_off as u32).to_le_bytes());
            rdata[d + 12..d + 16].copy_from_slice(&dll_name_rva.to_le_bytes());
            rdata[d + 16..d + 20].copy_from_slice(&(RDATA_RVA + iat_off as u32).to_le_bytes());
        }
        import_dir_spec = Some((
            RDATA_RVA + dir_off as u32,
            ((imports.len() + 1) * 20) as u32,
        ));
    }

    let mut delay_dir_spec = None;
    if !delay_imports.is_empty() {
        align(&mut cur, 4);
        let dir_off = cur;
        cur += (delay_imports.len() + 1) * 32;
        for (idx, (dll, syms)) in delay_imports.iter().enumerate() {
            let mut dll_bytes = dll.as_bytes().to_vec();
            dll_bytes.push(0);
            let dll_name_rva = push_bytes(rdata, &mut cur, &dll_bytes);
            align(&mut cur, 8);
            let hmod_rva = RDATA_RVA + cur as u32;
            cur += 8;
            let int_off = cur;
            cur += (syms.len() + 1) * 8;
            let iat_off = cur;
            cur += (syms.len() + 1) * 8;
            for (si, sym) in syms.iter().enumerate() {
                align(&mut cur, 2);
                let hn_rva = RDATA_RVA + cur as u32;
                rdata[cur..cur + 2].copy_from_slice(&0u16.to_le_bytes());
                cur += 2;
                rdata[cur..cur + sym.len()].copy_from_slice(sym.as_bytes());
                cur += sym.len();
                rdata[cur] = 0;
                cur += 1;
                rdata[int_off + si * 8..int_off + si * 8 + 8]
                    .copy_from_slice(&u64::from(hn_rva).to_le_bytes());
                rdata[iat_off + si * 8..iat_off + si * 8 + 8]
                    .copy_from_slice(&u64::from(hn_rva).to_le_bytes());
            }
            let d = dir_off + idx * 32;
            rdata[d..d + 4].copy_from_slice(&1u32.to_le_bytes()); // RVA-based
            rdata[d + 4..d + 8].copy_from_slice(&dll_name_rva.to_le_bytes());
            rdata[d + 8..d + 12].copy_from_slice(&hmod_rva.to_le_bytes());
            rdata[d + 12..d + 16].copy_from_slice(&(RDATA_RVA + iat_off as u32).to_le_bytes());
            rdata[d + 16..d + 20].copy_from_slice(&(RDATA_RVA + int_off as u32).to_le_bytes());
        }
        delay_dir_spec = Some((
            RDATA_RVA + dir_off as u32,
            ((delay_imports.len() + 1) * 32) as u32,
        ));
    }

    if let Some((rva, size)) = export_dir_spec {
        let off = dd + IMAGE_DIRECTORY_ENTRY_EXPORT * 8;
        pe[off..off + 4].copy_from_slice(&rva.to_le_bytes());
        pe[off + 4..off + 8].copy_from_slice(&size.to_le_bytes());
    }
    if let Some((rva, size)) = import_dir_spec {
        let off = dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
        pe[off..off + 4].copy_from_slice(&rva.to_le_bytes());
        pe[off + 4..off + 8].copy_from_slice(&size.to_le_bytes());
    }
    if let Some((rva, size)) = delay_dir_spec {
        let off = dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8;
        pe[off..off + 4].copy_from_slice(&rva.to_le_bytes());
        pe[off + 4..off + 8].copy_from_slice(&size.to_le_bytes());
    }
    assert!(cur <= SEC_SIZE as usize);
    pe
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn fault_transitions_to_failed_skips_detach_and_quiesces_host() {
    use std::sync::atomic::AtomicU32;

    static ATTACH_COUNT: AtomicU32 = AtomicU32::new(0);
    static DETACH_COUNT: AtomicU32 = AtomicU32::new(0);
    ATTACH_COUNT.store(0, Ordering::SeqCst);
    DETACH_COUNT.store(0, Ordering::SeqCst);

    let attach_ptr = (&raw const ATTACH_COUNT) as u64;
    let detach_ptr = (&raw const DETACH_COUNT) as u64;
    let mut dll_code = Vec::new();
    dll_code.extend_from_slice(&[0x83, 0xFA, 0x01, 0x75, 0x10, 0x48, 0xB8]); // cmp edx, 1; jne +16; mov rax, attach_ptr
    dll_code.extend_from_slice(&attach_ptr.to_le_bytes());
    dll_code.extend_from_slice(&[0xF0, 0x83, 0x00, 0x01, 0xEB, 0x12]); // lock add [rax], 1; jmp +18
    dll_code.extend_from_slice(&[0x85, 0xD2, 0x75, 0x0E, 0x48, 0xB8]); // test edx, edx; jne +14; mov rax, detach_ptr
    dll_code.extend_from_slice(&detach_ptr.to_le_bytes());
    dll_code.extend_from_slice(&[0xF0, 0x83, 0x00, 0x01]); // lock add [rax], 1
    dll_code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]); // mov eax, 1; ret

    let dll = build_test_pe_image(
        0x0000_0002_3010_0000,
        true,
        &dll_code,
        &["fault_noop"],
        &[],
        &[],
    );
    // Leaf INT 3 so Win64 unwind reaches the fault-catching landing pad cleanly.
    let exe = build_test_pe_image(
        0x0000_0002_3000_0000,
        false,
        &[0xCC, 0xC3],
        &[],
        &[("fault_dep.dll", &["fault_noop"])],
        &[],
    );

    let tmp = TempDir::new("rt-fault").unwrap();
    let src_dir = tmp.path().join("src");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(src_dir.join("fault_dep.dll"), dll).unwrap();
    fs::write(src_dir.join("fault_app.exe"), exe).unwrap();
    let szvd_path = tmp.path().join("fault.szvd");
    SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

    let (mock_host, wait_idle_calls, dropped) = CountingMockHost::create();
    let frame_sink = Arc::new(FrameSink::new());
    let input_target = Arc::new(Mutex::new(None));
    let logs = Arc::new(Mutex::new(Vec::new()));
    let state = Arc::new(Mutex::new(RuntimeState::Starting));
    let val_errs = Arc::new(AtomicUsize::new(0));
    let frame_cap = Arc::new(AtomicU8::new(frame_cap_to_u8(FrameCapMode::Uncapped)));
    let session_host_slot = Arc::new(Mutex::new(None));

    let sink_bg = Arc::clone(&frame_sink);
    let input_bg = Arc::clone(&input_target);
    let logs_bg = Arc::clone(&logs);
    let state_bg = Arc::clone(&state);
    let val_bg = Arc::clone(&val_errs);
    let cap_bg = Arc::clone(&frame_cap);
    let slot_bg = Arc::clone(&session_host_slot);

    std::thread::Builder::new()
        .name("nyxia-rt-fault-test".to_string())
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            ensure_guest_stack_guarantee();
            run_session_with_host(
                Some(szvd_path),
                mock_host,
                sink_bg,
                input_bg,
                logs_bg,
                state_bg,
                val_bg,
                cap_bg,
                slot_bg,
            );
        })
        .unwrap()
        .join()
        .unwrap();

    assert_eq!(ATTACH_COUNT.load(Ordering::SeqCst), 1);
    assert_eq!(DETACH_COUNT.load(Ordering::SeqCst), 0);

    let st = state.lock().unwrap().clone();
    match st {
        RuntimeState::Failed(msg) => {
            assert!(msg.contains("EXCEPTION_BREAKPOINT"), "{msg}");
            assert!(msg.contains("rva="), "{msg}");
            assert!(!msg.contains("0x0000"), "{msg}");
        }
        other => panic!("expected RuntimeState::Failed, got {other:?}"),
    }
    assert!(frame_sink.is_stop_requested());
    assert!(session_host_slot.lock().unwrap().is_none());
    assert_eq!(wait_idle_calls.load(Ordering::Relaxed), 1);
    assert!(dropped.load(Ordering::Acquire));
}

#[test]
fn launch_session_stop_revokes_session_host_without_blocking() {
    let (mock_host, wait_idle_calls, dropped) = CountingMockHost::create();
    let session_host = Arc::new(SessionHostGpu::new(mock_host));
    let frame_sink = Arc::new(FrameSink::new());
    let state = Arc::new(Mutex::new(RuntimeState::Running {
        adapter_name: "Synthetic Mock Adapter".to_string(),
    }));
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let sink_worker = Arc::clone(&frame_sink);
    let join_handle = std::thread::spawn(move || {
        let _ = started_tx.send(());
        while !sink_worker.is_stop_requested() {
            let _ = sink_worker.wait_for_frame(999, Duration::from_millis(50));
        }
    });
    started_rx.recv_timeout(Duration::from_secs(2)).unwrap();

    let slot = Arc::new(Mutex::new(Some(Arc::clone(&session_host))));
    let mut session = LaunchSession {
        title_name: "Synthetic Stop Test".to_string(),
        locked_save_slot_id: None,
        frame_sink: Arc::clone(&frame_sink),
        input_target: Arc::new(Mutex::new(None)),
        logs: Arc::new(Mutex::new(Vec::new())),
        state: Arc::clone(&state),
        validation_errors: Arc::new(AtomicUsize::new(0)),
        frame_cap: Arc::new(AtomicU8::new(frame_cap_to_u8(FrameCapMode::Fps60))),
        demo3d_settings: None,
        bench_settings: None,
        bench_paused: None,
        audio_muted: Arc::new(AtomicBool::new(false)),
        audio_volume: Arc::new(AtomicU32::new(1.0f32.to_bits())),
        session_host: Arc::clone(&slot),
        kernel: Arc::new(Mutex::new(None)),
        shader_cache: Arc::new(Mutex::new(None)),
        rebar_allocator: Arc::new(Mutex::new(None)),
        cache_savers: CacheSaverSlots::new(),
        telemetry: Arc::new(Mutex::new(LaunchSessionTelemetry::default())),
        native_presenter: Arc::new(Mutex::new(None)),
        native_presenter_dropped: Arc::new(AtomicBool::new(true)),
        native_presenter_attached: Arc::new(AtomicBool::new(false)),
        native_present_fallback: Arc::new(Mutex::new(None)),
        native_teardown_done: Arc::new(AtomicBool::new(false)),
        presence_title: Arc::new(Mutex::new(None)),
        capture_first_nonblack: false,
        stop_initiated: AtomicBool::new(false),
        stop_reason: None,
        session_started_at: Instant::now(),
        session_started_at_unix: 0,
        timeline: Arc::new(crate::boot_summary::TimeToFirst3dTracker::new(
            Instant::now(),
            None,
        )),
        startup_barrier_recorded: AtomicBool::new(false),
        baseline_dstorage_phase_timers: nyxia_hle::dstorage::DStoragePhaseTimersSnapshot::default(),
        baseline_d3d12_phase_timers: nyxia_d3d12::trace::D3d12PhaseTimersSnapshot::default(),
        high_res_timer: None,
        audio_stream: None,
        join_handle: Some(join_handle),
    };

    let start = Instant::now();
    session.stop();
    assert!(start.elapsed() < Duration::from_secs(5));
    assert!(session_host.is_revoked());
    assert_eq!(wait_idle_calls.load(Ordering::Relaxed), 0);
    assert!(dropped.load(Ordering::Acquire));
    assert!(slot.lock().unwrap().is_none());
    assert!(frame_sink.is_stop_requested());
    assert_eq!(*state.lock().unwrap(), RuntimeState::Stopped);
}

#[test]
fn launch_session_audio_volume_mute_and_pause_helpers() {
    let frame_sink = Arc::new(FrameSink::new());
    let session_host = Arc::new(Mutex::new(None));
    let session = LaunchSession {
        title_name: "Helper Test".to_string(),
        locked_save_slot_id: None,
        frame_sink,
        input_target: Arc::new(Mutex::new(None)),
        logs: Arc::new(Mutex::new(Vec::new())),
        state: Arc::new(Mutex::new(RuntimeState::Stopped)),
        validation_errors: Arc::new(AtomicUsize::new(0)),
        frame_cap: Arc::new(AtomicU8::new(frame_cap_to_u8(FrameCapMode::Fps60))),
        demo3d_settings: None,
        bench_settings: None,
        bench_paused: None,
        audio_muted: Arc::new(AtomicBool::new(false)),
        audio_volume: Arc::new(AtomicU32::new(1.0f32.to_bits())),
        session_host,
        kernel: Arc::new(Mutex::new(None)),
        shader_cache: Arc::new(Mutex::new(None)),
        rebar_allocator: Arc::new(Mutex::new(None)),
        cache_savers: CacheSaverSlots::new(),
        telemetry: Arc::new(Mutex::new(LaunchSessionTelemetry::default())),
        native_presenter: Arc::new(Mutex::new(None)),
        native_presenter_dropped: Arc::new(AtomicBool::new(true)),
        native_presenter_attached: Arc::new(AtomicBool::new(false)),
        native_present_fallback: Arc::new(Mutex::new(None)),
        native_teardown_done: Arc::new(AtomicBool::new(false)),
        presence_title: Arc::new(Mutex::new(None)),
        capture_first_nonblack: false,
        stop_initiated: AtomicBool::new(false),
        stop_reason: None,
        session_started_at: Instant::now(),
        session_started_at_unix: 0,
        timeline: Arc::new(crate::boot_summary::TimeToFirst3dTracker::new(
            Instant::now(),
            None,
        )),
        startup_barrier_recorded: AtomicBool::new(false),
        baseline_dstorage_phase_timers: nyxia_hle::dstorage::DStoragePhaseTimersSnapshot::default(),
        baseline_d3d12_phase_timers: nyxia_d3d12::trace::D3d12PhaseTimersSnapshot::default(),
        high_res_timer: None,
        audio_stream: None,
        join_handle: None,
    };

    assert!(!session.is_audio_muted());
    session.set_audio_muted(true);
    assert!(session.is_audio_muted());

    assert!((session.audio_volume() - 1.0).abs() < 1e-6);
    session.set_audio_volume(0.35);
    assert!((session.audio_volume() - 0.35).abs() < 1e-6);
    session.set_audio_volume(f32::NAN);
    assert!((session.audio_volume() - 1.0).abs() < 1e-6);
    session.set_audio_volume(-1.0);
    assert_eq!(session.audio_volume(), 0.0);
    session.set_audio_volume(2.0);
    assert_eq!(session.audio_volume(), 1.0);

    // Live guest sessions without `bench_paused` must report pause unsupported.
    assert!(!session.can_pause());
    assert!(!session.is_paused());
    assert!(!session.set_paused(true));
}

#[test]
fn subdir_config_and_sibling_vfs_dll_pass_import_precheck() {
    let tmp = TempDir::new("rt-subdir-precheck").unwrap();
    let bin_dir = tmp.path().join("Content").join("Bin");
    fs::create_dir_all(&bin_dir).unwrap();
    let config_xml = concat!(
        "<Game><ExecutableList>\n",
        "  <!-- <Executable Name=\"Bin\\ignored.exe\"/> -->\n",
        "  <Executable Name=\"Bin\\app.exe\"/>\n",
        "</ExecutableList></Game>\n",
    );
    fs::write(
        tmp.path().join("Content").join("MicrosoftGame.config"),
        config_xml,
    )
    .unwrap();

    let app_bytes = build_test_pe_image(
        0x0000_0002_4000_0000,
        false,
        &[0x31, 0xC0, 0xC3],
        &[],
        &[("sibling.dll", &["sibling_fn"])],
        &[("optional_missing.dll", &["optional_fn"])],
    );
    let sibling_ok = build_test_pe_image(
        0x0000_0002_4010_0000,
        true,
        &[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3],
        &["sibling_fn"],
        &[],
        &[],
    );
    fs::write(bin_dir.join("app.exe"), &app_bytes).unwrap();
    fs::write(bin_dir.join("sibling.dll"), sibling_ok).unwrap();

    let registry = crate::boot_cli::build_full_hle_registry();
    let logs = Mutex::new(Vec::new());
    let vfs = LooseDirVfs::open(tmp.path()).unwrap();
    let resolved = resolve_guest_executable(&vfs, None).unwrap();
    assert_eq!(resolved, "Content/Bin/app.exe");
    let diag = inspect_unresolved_imports(&resolved, &app_bytes, &registry, &vfs, &logs).unwrap();
    assert!(diag.is_none(), "expected ready plan, got {diag:?}");
    assert!(
        logs.lock()
            .unwrap()
            .iter()
            .any(|line| line.contains("delay-load")),
        "expected non-fatal delay-load note in logs"
    );

    // Sub-case: sibling DLL exists in VFS but omits the eagerly imported symbol.
    let sibling_missing_export = build_test_pe_image(
        0x0000_0002_4010_0000,
        true,
        &[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3],
        &["other_fn"],
        &[],
        &[],
    );
    fs::write(bin_dir.join("sibling.dll"), sibling_missing_export).unwrap();
    let vfs_bad = LooseDirVfs::open(tmp.path()).unwrap();
    let diag_bad = inspect_unresolved_imports(&resolved, &app_bytes, &registry, &vfs_bad, &logs)
        .unwrap()
        .expect("missing sibling export must produce diagnostics");
    assert!(
        diag_bad
            .unresolved
            .iter()
            .any(|(dll, sym)| dll == "sibling.dll" && sym == "sibling_fn"),
        "{:?}",
        diag_bad.unresolved
    );

    // Sub-case: sibling DLL exports the symbol but transitively imports a missing DLL.
    let sibling_bad_dep = build_test_pe_image(
        0x0000_0002_4010_0000,
        true,
        &[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3],
        &["sibling_fn"],
        &[("missing_leaf.dll", &["leaf_fn"])],
        &[],
    );
    fs::write(bin_dir.join("sibling.dll"), sibling_bad_dep).unwrap();
    let vfs_trans = LooseDirVfs::open(tmp.path()).unwrap();
    let diag_trans =
        inspect_unresolved_imports(&resolved, &app_bytes, &registry, &vfs_trans, &logs)
            .unwrap()
            .expect("missing transitive eager import must produce diagnostics");
    assert!(
        diag_trans
            .unresolved
            .iter()
            .any(|(dll, sym)| dll == "missing_leaf.dll (via sibling)" && sym == "leaf_fn"),
        "{:?}",
        diag_trans.unresolved
    );
}

#[test]
fn homebrew_runs_via_run_session_with_host_and_quiesces() {
    let (mock_host, wait_idle_calls, dropped) = CountingMockHost::create();
    let frame_sink = Arc::new(FrameSink::new());
    frame_sink.enable_first_frame_capture();
    let input_target = Arc::new(Mutex::new(None));
    let logs = Arc::new(Mutex::new(Vec::new()));
    let state = Arc::new(Mutex::new(RuntimeState::Starting));
    let val_errs = Arc::new(AtomicUsize::new(0));
    let frame_cap = Arc::new(AtomicU8::new(frame_cap_to_u8(FrameCapMode::Uncapped)));
    let session_host_slot = Arc::new(Mutex::new(None));

    let sink_bg = Arc::clone(&frame_sink);
    let input_bg = Arc::clone(&input_target);
    let logs_bg = Arc::clone(&logs);
    let state_bg = Arc::clone(&state);
    let val_bg = Arc::clone(&val_errs);
    let cap_bg = Arc::clone(&frame_cap);
    let slot_bg = Arc::clone(&session_host_slot);

    let handle = std::thread::Builder::new()
        .name("nyxia-rt-hb-test".to_string())
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            ensure_guest_stack_guarantee();
            run_session_with_host(
                None, mock_host, sink_bg, input_bg, logs_bg, state_bg, val_bg, cap_bg, slot_bg,
            );
        })
        .unwrap();

    let frame = frame_sink
        .wait_for_frame(1, Duration::from_secs(5))
        .unwrap_or_else(|| {
            let st = state.lock().unwrap().clone();
            let log_dump = logs.lock().unwrap().join("\n");
            panic!("frame 0 from homebrew missing; state={st:?}\nlogs:\n{log_dump}");
        });
    assert_eq!(frame.width, DEMO_WIDTH);
    assert_eq!(frame.height, DEMO_HEIGHT);
    assert!(matches!(
        *state.lock().unwrap(),
        RuntimeState::Running { .. }
    ));
    frame_sink.request_stop();
    handle.join().unwrap();

    assert!(session_host_slot.lock().unwrap().is_none());
    assert_eq!(wait_idle_calls.load(Ordering::Relaxed), 1);
    assert!(dropped.load(Ordering::Acquire));
}

#[test]
fn try_create_native_presenter_fails_closed_when_single_plane_swapchain_false() {
    let host = CountingMockHost::create_without_swapchain();
    let target = NativeWindowTarget {
        hwnd: 0x1234,
        hinstance: 0x5678,
        initial_width: 1280,
        initial_height: 720,
    };
    let err = try_create_native_presenter(host, target, FrameCapMode::Fps60)
        .err()
        .expect("host without single_plane_swapchain must fail closed");
    assert!(matches!(
        err,
        GpuError::Unsupported("single_plane_swapchain")
    ));
}

#[test]
fn session_host_shutdown_guard_detaches_presenter_before_revoking_host() {
    let (raw_host, events) = CountingMockHost::create_with_swapchain();
    let session_host = Arc::new(SessionHostGpu::new(raw_host));
    let target = NativeWindowTarget {
        hwnd: 0x1000,
        hinstance: 0x2000,
        initial_width: 640,
        initial_height: 360,
    };
    let (presenter, mode) = try_create_native_presenter(
        Arc::clone(&session_host) as Arc<dyn HostGpu>,
        target,
        FrameCapMode::Fps60,
    )
    .expect("presenter created");
    assert_eq!(mode, PresentMode::Fifo);
    let frame_sink = Arc::new(FrameSink::new());
    frame_sink.set_native_presenter(Some(presenter));
    let attached = Arc::new(AtomicBool::new(true));
    let slot = Arc::new(Mutex::new(Some(Arc::clone(&session_host))));

    let mut guard = SessionHostShutdownGuard {
        host: Some(session_host),
        renderdoc_target_guard: None,
        slot: Arc::clone(&slot),
        frame_sink: Some(Arc::clone(&frame_sink)),
        native_attached: Some(Arc::clone(&attached)),
        cache_savers: CacheSaverSlots::new(),
        telemetry: None,
        quiesce: true,
    };
    guard.shutdown_now(true);

    assert!(!attached.load(Ordering::Acquire));
    assert!(frame_sink.native_presenter().is_none());
    assert!(slot.lock().unwrap().is_none());
    let recorded = events.lock().unwrap().clone();
    // `NativeSwapchainPresenter::drop` calls wait_idle + destroy_swapchain BEFORE
    // `SessionHostGpu::shutdown_quiesce(true)` calls its own wait_idle.
    assert_eq!(
        recorded,
        vec!["wait_idle", "destroy_swapchain", "wait_idle"]
    );
}

#[test]
fn launch_session_stop_drops_native_presenter_before_host_revocation_and_signals_done() {
    let (raw_host, events) = CountingMockHost::create_with_swapchain();
    let session_host = Arc::new(SessionHostGpu::new(raw_host));
    let target = NativeWindowTarget {
        hwnd: 0x1000,
        hinstance: 0x2000,
        initial_width: 640,
        initial_height: 360,
    };
    let presenter_dropped = Arc::new(AtomicBool::new(false));
    let tracked_host: Arc<dyn HostGpu> = Arc::new(TrackedPresenterHost {
        inner: Arc::clone(&session_host),
        dropped: Arc::clone(&presenter_dropped),
    });
    let (presenter, _) = try_create_native_presenter(tracked_host, target, FrameCapMode::Fps60)
        .expect("presenter created");
    // Hold a clone simulating an in-flight `Present` when `stop()` + `drop()` run.
    let in_flight_clone = Arc::clone(&presenter);
    let weak = Arc::downgrade(&presenter);
    let frame_sink = Arc::new(FrameSink::new());
    frame_sink.set_native_presenter(Some(presenter));

    let slot = Arc::new(Mutex::new(Some(Arc::clone(&session_host))));
    let teardown_done = Arc::new(AtomicBool::new(false));
    let mut session = LaunchSession {
        title_name: "Native Stop Test".to_string(),
        locked_save_slot_id: None,
        frame_sink: Arc::clone(&frame_sink),
        input_target: Arc::new(Mutex::new(None)),
        logs: Arc::new(Mutex::new(Vec::new())),
        state: Arc::new(Mutex::new(RuntimeState::Running {
            adapter_name: "Mock".to_string(),
        })),
        validation_errors: Arc::new(AtomicUsize::new(0)),
        frame_cap: Arc::new(AtomicU8::new(frame_cap_to_u8(FrameCapMode::Fps60))),
        demo3d_settings: None,
        bench_settings: None,
        bench_paused: None,
        audio_muted: Arc::new(AtomicBool::new(false)),
        audio_volume: Arc::new(AtomicU32::new(1.0f32.to_bits())),
        session_host: Arc::clone(&slot),
        kernel: Arc::new(Mutex::new(None)),
        shader_cache: Arc::new(Mutex::new(None)),
        rebar_allocator: Arc::new(Mutex::new(None)),
        cache_savers: CacheSaverSlots::new(),
        telemetry: Arc::new(Mutex::new(LaunchSessionTelemetry::default())),
        native_presenter: Arc::new(Mutex::new(Some(weak))),
        native_presenter_dropped: Arc::clone(&presenter_dropped),
        native_presenter_attached: Arc::new(AtomicBool::new(true)),
        native_present_fallback: Arc::new(Mutex::new(None)),
        native_teardown_done: Arc::clone(&teardown_done),
        presence_title: Arc::new(Mutex::new(None)),
        capture_first_nonblack: false,
        stop_initiated: AtomicBool::new(false),
        stop_reason: None,
        session_started_at: Instant::now(),
        session_started_at_unix: 0,
        timeline: Arc::new(crate::boot_summary::TimeToFirst3dTracker::new(
            Instant::now(),
            None,
        )),
        startup_barrier_recorded: AtomicBool::new(false),
        baseline_dstorage_phase_timers: nyxia_hle::dstorage::DStoragePhaseTimersSnapshot::default(),
        baseline_d3d12_phase_timers: nyxia_d3d12::trace::D3d12PhaseTimersSnapshot::default(),
        high_res_timer: None,
        audio_stream: None,
        join_handle: None,
    };

    // Call stop() then immediately drop(session), mirroring `title_windows.remove(idx)`.
    session.stop();
    drop(session);

    // Second stop() from Drop must NOT flip teardown_done while the reaper is still waiting
    // for the in-flight Present clone to drop.
    std::thread::sleep(Duration::from_millis(20));
    assert!(!teardown_done.load(Ordering::Acquire));
    assert!(!session_host.is_revoked());
    assert!(frame_sink.native_presenter().is_none());

    drop(in_flight_clone);
    let deadline = Instant::now() + Duration::from_secs(2);
    while !teardown_done.load(Ordering::Acquire) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }

    assert!(teardown_done.load(Ordering::Acquire));
    assert!(session_host.is_revoked());
    assert!(frame_sink.native_presenter().is_none());
    assert!(slot.lock().unwrap().is_none());
    assert_eq!(
        events.lock().unwrap().clone(),
        vec!["wait_idle", "destroy_swapchain"]
    );
}

#[test]
fn launch_session_stop_flushes_caches_once_when_worker_stays_blocked() {
    let tmp = TempDir::new("rt-stop-cache-flush").unwrap();
    let pipeline_path = tmp.path().join("vk_pipeline_cache.bin");
    let shader_path = tmp.path().join("vk_pipeline_cache.spvcache");

    let (mock_host, wait_idle_calls, _dropped) = CountingMockHost::create();
    let session_host = Arc::new(SessionHostGpu::new(mock_host));
    let slot = Arc::new(Mutex::new(Some(Arc::clone(&session_host))));
    let frame_sink = Arc::new(FrameSink::new());
    let state = Arc::new(Mutex::new(RuntimeState::Running {
        adapter_name: "Synthetic Mock Adapter".to_string(),
    }));
    let telemetry = Arc::new(Mutex::new(LaunchSessionTelemetry::default()));
    let cache_savers = CacheSaverSlots::new();

    // Populate a synthetic pipeline cache saver tracking fetch count and verifying that
    // `nyxia-guest-reaper` revoked and quiesced the session host before fetching cache bytes.
    let pipeline_fetches = Arc::new(AtomicUsize::new(0));
    let pipeline_fetches_bg = Arc::clone(&pipeline_fetches);
    let host_revoked_before_fetch = Arc::new(AtomicBool::new(false));
    let host_revoked_before_fetch_bg = Arc::clone(&host_revoked_before_fetch);
    let wait_idle_before_fetch = Arc::new(AtomicUsize::new(0));
    let wait_idle_before_fetch_bg = Arc::clone(&wait_idle_before_fetch);
    let session_host_check = Arc::clone(&session_host);
    let wait_idle_check = Arc::clone(&wait_idle_calls);
    cache_savers.set_pipeline(PipelineCacheSaver::with_fetcher(
        pipeline_path.clone(),
        move || {
            host_revoked_before_fetch_bg.store(session_host_check.is_revoked(), Ordering::Release);
            wait_idle_before_fetch_bg
                .store(wait_idle_check.load(Ordering::Acquire), Ordering::Release);
            pipeline_fetches_bg.fetch_add(1, Ordering::Relaxed);
            Ok(b"SYNTH_PIPELINE_CACHE".to_vec())
        },
        |_| {},
    ));

    // Populate a dirty synthetic shader cache saver with a long checkpoint interval so only
    // explicit teardown flush can persist it during this test.
    let (loaded, load_outcome) = nyxia_d3d12::ShaderCache::load_from_path(&shader_path);
    let shader_cache = Arc::new(loaded);
    let words: [u32; 5] = [nyxia_d3d12::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
    let mut blob = Vec::with_capacity(words.len() * 4);
    for w in words {
        blob.extend_from_slice(&w.to_le_bytes());
    }
    shader_cache
        .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
        .expect("compile synthetic spirv");
    cache_savers.set_shader(ShaderCacheSaver::with_checkpoint_interval(
        shader_path.clone(),
        Arc::clone(&shader_cache),
        load_outcome,
        Duration::from_secs(3600),
        |_| {},
    ));

    // Share the exact same `cache_savers` and `telemetry` with a shutdown guard representing
    // the live guest worker thread stack.
    let mut guard = SessionHostShutdownGuard {
        host: Some(Arc::clone(&session_host)),
        renderdoc_target_guard: None,
        slot: Arc::clone(&slot),
        frame_sink: Some(Arc::clone(&frame_sink)),
        native_attached: None,
        cache_savers: Arc::clone(&cache_savers),
        telemetry: Some(Arc::clone(&telemetry)),
        quiesce: true,
    };

    // Worker thread ignores stop requests until explicitly released at the end of the test.
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let join_handle = std::thread::spawn(move || {
        let _ = started_tx.send(());
        let _ = release_rx.recv();
    });
    started_rx.recv_timeout(Duration::from_secs(2)).unwrap();

    let teardown_done = Arc::new(AtomicBool::new(false));
    let mut session = LaunchSession {
        title_name: "Blocked Worker Cache Flush Test".to_string(),
        locked_save_slot_id: None,
        frame_sink: Arc::clone(&frame_sink),
        input_target: Arc::new(Mutex::new(None)),
        logs: Arc::new(Mutex::new(Vec::new())),
        state: Arc::clone(&state),
        validation_errors: Arc::new(AtomicUsize::new(0)),
        frame_cap: Arc::new(AtomicU8::new(frame_cap_to_u8(FrameCapMode::Fps60))),
        demo3d_settings: None,
        bench_settings: None,
        bench_paused: None,
        audio_muted: Arc::new(AtomicBool::new(false)),
        audio_volume: Arc::new(AtomicU32::new(1.0f32.to_bits())),
        session_host: Arc::clone(&slot),
        kernel: Arc::new(Mutex::new(None)),
        shader_cache: Arc::new(Mutex::new(Some(Arc::clone(&shader_cache)))),
        rebar_allocator: Arc::new(Mutex::new(None)),
        cache_savers: Arc::clone(&cache_savers),
        telemetry: Arc::clone(&telemetry),
        native_presenter: Arc::new(Mutex::new(None)),
        native_presenter_dropped: Arc::new(AtomicBool::new(true)),
        native_presenter_attached: Arc::new(AtomicBool::new(false)),
        native_present_fallback: Arc::new(Mutex::new(None)),
        native_teardown_done: Arc::clone(&teardown_done),
        presence_title: Arc::new(Mutex::new(None)),
        capture_first_nonblack: false,
        stop_initiated: AtomicBool::new(false),
        stop_reason: None,
        session_started_at: Instant::now(),
        session_started_at_unix: 0,
        timeline: Arc::new(crate::boot_summary::TimeToFirst3dTracker::new(
            Instant::now(),
            None,
        )),
        startup_barrier_recorded: AtomicBool::new(false),
        baseline_dstorage_phase_timers: nyxia_hle::dstorage::DStoragePhaseTimersSnapshot::default(),
        baseline_d3d12_phase_timers: nyxia_d3d12::trace::D3d12PhaseTimersSnapshot::default(),
        high_res_timer: None,
        audio_stream: None,
        join_handle: Some(join_handle),
    };

    let start = Instant::now();
    session.stop();
    assert!(start.elapsed() < Duration::from_secs(5));

    // Wait for the reaper thread itself to release host resources and flush both caches while
    // the worker stays blocked.
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        let ready = pipeline_fetches.load(Ordering::Acquire) == 1
            && pipeline_path.exists()
            && session.telemetry_snapshot().shader_cache_summary.is_some();
        if ready {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(session_host.is_revoked());
    assert!(host_revoked_before_fetch.load(Ordering::Acquire));
    assert_eq!(wait_idle_before_fetch.load(Ordering::Acquire), 1);
    assert_eq!(wait_idle_calls.load(Ordering::Acquire), 1);
    assert!(
        !teardown_done.load(Ordering::Acquire),
        "worker thread is still blocked so teardown_done must remain false"
    );
    assert_eq!(pipeline_fetches.load(Ordering::Acquire), 1);
    assert_eq!(fs::read(&pipeline_path).unwrap(), b"SYNTH_PIPELINE_CACHE");
    assert!(shader_path.exists());
    let summary = session
        .telemetry_snapshot()
        .shader_cache_summary
        .expect("shader_cache_summary must be populated by stop() flush");
    assert!(summary.saved);
    assert_eq!(summary.saved_entries, 1);
    assert!(summary.saved_bytes > 0);
    let shader_bytes_first = fs::read(&shader_path).unwrap();

    // Subsequent guard unwind and explicit flush must be complete no-ops.
    guard.shutdown_now(true);
    assert!(session.flush_caches(Duration::from_secs(1)));
    assert_eq!(pipeline_fetches.load(Ordering::Acquire), 1);
    assert_eq!(fs::read(&shader_path).unwrap(), shader_bytes_first);
    assert_eq!(
        session.telemetry_snapshot().shader_cache_summary,
        Some(summary)
    );

    // Release worker thread and confirm reaper finishes cleanly.
    let _ = release_tx.send(());
    assert!(session.wait_for_teardown(Duration::from_secs(2)));
}

#[test]
fn launch_session_stop_native_with_savers_blocks_flush_caches_until_host_release_completes() {
    let tmp = TempDir::new("rt-stop-native-savers").unwrap();
    let pipeline_path = tmp.path().join("vk_pipeline_cache.bin");

    let (raw_host, events) = CountingMockHost::create_with_swapchain();
    let raw_host_check = Arc::clone(&raw_host);
    let session_host = Arc::new(SessionHostGpu::new(raw_host));
    let tex = session_host
        .create_texture(&gantry_host_api::resource::TextureDesc {
            dimension: gantry_host_api::resource::TextureDimension::D2,
            format: gantry_host_api::resource::Format::R8G8B8A8Unorm,
            width: 4,
            height: 4,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            sample_count: 1,
            usage: gantry_host_api::resource::TextureUsage {
                sampled: true,
                ..gantry_host_api::resource::TextureUsage::default()
            },
            memory: gantry_host_api::resource::MemoryClass::Device,
            initial_state: gantry_host_api::resource::ResourceState::Common,
        })
        .unwrap();

    let target = NativeWindowTarget {
        hwnd: 0x1000,
        hinstance: 0x2000,
        initial_width: 640,
        initial_height: 360,
    };
    let presenter_dropped = Arc::new(AtomicBool::new(false));
    let tracked_host: Arc<dyn HostGpu> = Arc::new(TrackedPresenterHost {
        inner: Arc::clone(&session_host),
        dropped: Arc::clone(&presenter_dropped),
    });
    let (presenter, _) = try_create_native_presenter(tracked_host, target, FrameCapMode::Fps60)
        .expect("presenter created");
    let in_flight_clone = Arc::clone(&presenter);
    let weak = Arc::downgrade(&presenter);
    let frame_sink = Arc::new(FrameSink::new());
    frame_sink.set_native_presenter(Some(presenter));

    let cache_savers = CacheSaverSlots::new();
    let pipeline_fetches = Arc::new(AtomicUsize::new(0));
    let pipeline_fetches_bg = Arc::clone(&pipeline_fetches);
    let texture_released_before_fetch = Arc::new(AtomicBool::new(false));
    let texture_released_bg = Arc::clone(&texture_released_before_fetch);
    cache_savers.set_pipeline(PipelineCacheSaver::with_fetcher(
        pipeline_path.clone(),
        move || {
            texture_released_bg.store(raw_host_check.texture_desc(tex).is_err(), Ordering::Release);
            pipeline_fetches_bg.fetch_add(1, Ordering::AcqRel);
            Ok(b"NATIVE_ORDERED_PIPELINE".to_vec())
        },
        |_| {},
    ));

    let slot = Arc::new(Mutex::new(Some(Arc::clone(&session_host))));
    let teardown_done = Arc::new(AtomicBool::new(false));
    let mut session = LaunchSession {
        title_name: "Native With Savers Test".to_string(),
        locked_save_slot_id: None,
        frame_sink: Arc::clone(&frame_sink),
        input_target: Arc::new(Mutex::new(None)),
        logs: Arc::new(Mutex::new(Vec::new())),
        state: Arc::new(Mutex::new(RuntimeState::Running {
            adapter_name: "Mock".to_string(),
        })),
        validation_errors: Arc::new(AtomicUsize::new(0)),
        frame_cap: Arc::new(AtomicU8::new(frame_cap_to_u8(FrameCapMode::Fps60))),
        demo3d_settings: None,
        bench_settings: None,
        bench_paused: None,
        audio_muted: Arc::new(AtomicBool::new(false)),
        audio_volume: Arc::new(AtomicU32::new(1.0f32.to_bits())),
        session_host: Arc::clone(&slot),
        kernel: Arc::new(Mutex::new(None)),
        shader_cache: Arc::new(Mutex::new(None)),
        rebar_allocator: Arc::new(Mutex::new(None)),
        cache_savers: Arc::clone(&cache_savers),
        telemetry: Arc::new(Mutex::new(LaunchSessionTelemetry::default())),
        native_presenter: Arc::new(Mutex::new(Some(weak))),
        native_presenter_dropped: Arc::clone(&presenter_dropped),
        native_presenter_attached: Arc::new(AtomicBool::new(true)),
        native_present_fallback: Arc::new(Mutex::new(None)),
        native_teardown_done: Arc::clone(&teardown_done),
        presence_title: Arc::new(Mutex::new(None)),
        capture_first_nonblack: false,
        stop_initiated: AtomicBool::new(false),
        stop_reason: None,
        session_started_at: Instant::now(),
        session_started_at_unix: 0,
        timeline: Arc::new(crate::boot_summary::TimeToFirst3dTracker::new(
            Instant::now(),
            None,
        )),
        startup_barrier_recorded: AtomicBool::new(false),
        baseline_dstorage_phase_timers: nyxia_hle::dstorage::DStoragePhaseTimersSnapshot::default(),
        baseline_d3d12_phase_timers: nyxia_d3d12::trace::D3d12PhaseTimersSnapshot::default(),
        high_res_timer: None,
        audio_stream: None,
        join_handle: None,
    };

    session.stop();

    // While the in-flight presenter clone prevents the reaper from finishing host release,
    // `flush_caches` must wait boundedly and NOT steal the pipeline saver early.
    assert!(!session.flush_caches(Duration::from_millis(40)));
    assert_eq!(pipeline_fetches.load(Ordering::Acquire), 0);
    assert!(!pipeline_path.exists());
    assert!(!session_host.is_revoked());

    // Dropping the in-flight presenter clone unblocks the reaper, which runs
    // `shutdown_and_release_resources(true)` strictly before flushing the pipeline cache.
    drop(in_flight_clone);
    assert!(session.flush_caches(Duration::from_secs(2)));
    assert!(session.wait_for_teardown(Duration::from_secs(2)));
    assert!(session_host.is_revoked());
    assert!(texture_released_before_fetch.load(Ordering::Acquire));
    assert_eq!(pipeline_fetches.load(Ordering::Acquire), 1);
    assert_eq!(
        fs::read(&pipeline_path).unwrap(),
        b"NATIVE_ORDERED_PIPELINE"
    );
    assert_eq!(
        events.lock().unwrap().clone(),
        vec!["wait_idle", "destroy_swapchain", "wait_idle"]
    );
}

#[test]
fn cache_saver_slots_flush_and_wait_tracks_in_flight_save() {
    let tmp = TempDir::new("rt-cache-wait").unwrap();
    let pipeline_path = tmp.path().join("in_flight.bin");
    let slots = CacheSaverSlots::new();
    let fetches = Arc::new(AtomicUsize::new(0));
    let fetches_bg = Arc::clone(&fetches);
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();

    slots.set_pipeline(PipelineCacheSaver::with_fetcher(
        pipeline_path.clone(),
        move || {
            fetches_bg.fetch_add(1, Ordering::AcqRel);
            let _ = entered_tx.send(());
            let _ = release_rx.recv();
            Ok(b"IN_FLIGHT".to_vec())
        },
        |_| {},
    ));

    let slots_bg = Arc::clone(&slots);
    let flusher = std::thread::spawn(move || {
        slots_bg.flush(None);
    });
    entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();

    // Concurrent caller sees empty slot yet must wait boundedly for the active flush.
    assert!(!slots.flush_and_wait(None, Duration::from_millis(40)));
    assert!(!pipeline_path.exists());

    let _ = release_tx.send(());
    flusher.join().unwrap();
    assert!(slots.flush_and_wait(None, Duration::from_secs(2)));
    assert_eq!(fetches.load(Ordering::Acquire), 1);
    assert_eq!(fs::read(&pipeline_path).unwrap(), b"IN_FLIGHT");
}

#[test]
fn xbox_queue_slot31_aliases_cpu_gpu_backing_partial_unmap_and_deferred_texture_map() {
    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
        DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
        ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
    };
    use gantry_host_api::descriptor::{DescriptorCopy, DescriptorHeapDesc, DescriptorRange};
    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
    use gantry_host_api::error::GpuResult;
    use gantry_host_api::handle::{
        BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
        RootSignatureId, SwapchainId, TextureId, TextureViewId,
    };
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
    use gantry_host_api::resource::{
        BufferDesc, GpuAddress, MappedRange, TextureDesc, TextureViewDesc,
    };
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
    use nyxia_d3d12::com::{E_FAIL, GUID, S_OK};
    use nyxia_d3d12::device::ID3D12Device;
    use nyxia_d3d12::queue::{
        D3D12XboxPageMappingRange, D3D12XboxPageMappingRegion, ID3D12CommandQueue,
        XBOX_PAGE_MAPPING_OP_MAP, XBOX_PAGE_MAPPING_OP_SKIP, XBOX_PAGE_MAPPING_OP_UNMAP,
        XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX,
    };
    use nyxia_d3d12::resource::ID3D12Resource;
    use nyxia_d3d12::types::{
        D3D12_COMMAND_QUEUE_DESC, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR, DXGI_FORMAT_R8G8B8A8_UNORM,
    };
    use nyxia_d3d12::win64_d3d12_xbox_create_device;
    use nyxia_d3d12::xbox_device::XBOX_DEVICE_EXT_BASE_SLOT;
    use nyxia_hle::kernel::{MEM_PHYSICAL, PAGE_NOACCESS, PAGE_READWRITE};
    use nyxia_hle::pe::ImportSymbol;
    use nyxia_hle::{ExportRegistry, register_gamecore_exports};
    use nyxia_os::ALLOCATION_GRANULARITY;

    struct UploadCaptureHost {
        inner: MockHost,
        captured_uploads: Mutex<Vec<Vec<u8>>>,
    }

    impl HostGpu for UploadCaptureHost {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &Features {
            self.inner.features()
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.inner.destroy_buffer(buffer);
        }
        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
            self.inner.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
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
            descriptors: &[gantry_host_api::descriptor::Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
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
            let mut prefix = vec![0u8; 4];
            if let Ok(mut mapped) = self.inner.map_buffer(copy.buffer, copy.buffer_offset, 4) {
                let _ = mapped.read(0, &mut prefix);
                self.inner.unmap_buffer(mapped);
                self.captured_uploads.lock().unwrap().push(prefix);
            }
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
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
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
        fn present(
            &self,
            swapchain: SwapchainId,
            image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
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
    }

    const PAGES: usize = 6;
    let total = PAGES * ALLOCATION_GRANULARITY;

    let tmp = TempDir::new("rt-q31-vm-map").unwrap();
    let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(tmp.path()).unwrap());
    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn HostClock> = Arc::from(default_clock());
    let kernel = KernelContext::new(vfs, mem, clock);
    let _kernel_guard = KernelContext::enter(&kernel);

    let mut reg = ExportRegistry::new();
    register_gamecore_exports(&mut reg);
    let resolve_xmem = |name: &str| {
        reg.resolve(
            "xmem.dll",
            &ImportSymbol::Name {
                hint: 0,
                name: name.to_owned(),
            },
        )
        .expect(name)
    };
    let alloc_phys: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(u32, *mut u64, *mut u64) -> i32) =
        unsafe { std::mem::transmute(resolve_xmem("XMemAllocatePhysicalPages")) };
    let map_phys: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, usize, *const u64) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve_xmem("XMemMapPhysicalPages")) };
    let map_scatter: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const *mut c_void, usize, *const u64) -> i32
    ) = unsafe { std::mem::transmute(resolve_xmem("XMemMapPhysicalPagesScatter")) };
    let free_phys: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, *const u64) -> i32) =
        unsafe { std::mem::transmute(resolve_xmem("XMemFreePhysicalPages")) };

    // Allocate 6 physical pages (64 KiB class = 0x4000).
    let mut num_pages = PAGES as u64;
    let mut pfns = [0u64; PAGES];
    assert_eq!(
        unsafe { alloc_phys(0, &mut num_pages, pfns.as_mut_ptr()) },
        1
    );
    assert_eq!(num_pages, PAGES as u64);

    // Reserve backing pool, CPU-view, and GPU-view MEM_PHYSICAL arenas.
    let backing_va = kernel.virtual_alloc_physical(0, total, MEM_PHYSICAL as u64);
    let cpu_va = kernel.virtual_alloc_physical(0, total, MEM_PHYSICAL as u64);
    let gpu_va = kernel.virtual_alloc_physical(0, total, MEM_PHYSICAL as u64);
    assert!(backing_va != 0 && cpu_va != 0 && gpu_va != 0);

    // Map backing pool via XMemMapPhysicalPages and CPU-view via XMemMapPhysicalPagesScatter.
    assert_eq!(
        unsafe { map_phys(backing_va as *mut c_void, PAGES, pfns.as_ptr()) } as usize,
        backing_va
    );
    let cpu_vas: [*mut c_void; PAGES] =
        std::array::from_fn(|i| (cpu_va + i * ALLOCATION_GRANULARITY) as *mut c_void);
    assert_eq!(
        unsafe { map_scatter(cpu_vas.as_ptr(), PAGES, pfns.as_ptr()) },
        1
    );

    // Build production D3D12RuntimeContext (wires KernelXboxVirtualMemoryMapper).
    let capture_host = Arc::new(UploadCaptureHost {
        inner: MockHost::new(),
        captured_uploads: Mutex::new(Vec::new()),
    });
    let host: Arc<dyn HostGpu> = Arc::clone(&capture_host) as Arc<dyn HostGpu>;
    let d3d_ctx = build_d3d12_runtime_context(host, Arc::new(FrameSink::new()), None, &kernel);
    assert!(d3d_ctx.xbox_vm_mapper.is_some());
    let _d3d_guard = d3d_ctx.enter();

    // Create Xbox-origin ID3D12Device and ID3D12CommandQueue.
    let dev_iid_bytes: [u8; 16] = unsafe {
        std::ptr::read(std::ptr::from_ref::<GUID>(&nyxia_d3d12::com::IID_ID3D12DEVICE).cast())
    };
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        win64_d3d12_xbox_create_device(
            std::ptr::null_mut(),
            std::ptr::null(),
            &dev_iid_bytes,
            &mut dev_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    let dev = dev_ptr.cast::<ID3D12Device>();
    let q_desc = D3D12_COMMAND_QUEUE_DESC::default();
    let mut queue_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*(*dev).vtbl).create_command_queue)(
                dev_ptr,
                &q_desc,
                &nyxia_d3d12::com::IID_ID3D12COMMAND_QUEUE,
                &mut queue_ptr,
            )
        },
        S_OK
    );
    let queue = queue_ptr.cast::<ID3D12CommandQueue>();
    let slot31 = unsafe {
        (*(*queue).vtbl).xbox_discovery.slots[XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX]
            .update_page_mappings_x
    };

    // Place a deferred linear Xbox texture in the UNCOMMITTED GPU-view before slot 31 runs.
    let tex_desc = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: nyxia_d3d12::types::DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: 0,
    };
    let mut tex_ptr: *mut c_void = std::ptr::null_mut();
    let create_placed_x = unsafe {
        (*(*dev).vtbl).xbox_discovery.slots[133 - XBOX_DEVICE_EXT_BASE_SLOT as usize].ext
    };
    assert_eq!(
        unsafe {
            create_placed_x(
                dev_ptr,
                gpu_va,
                &tex_desc as *const _ as usize,
                0,
                0,
                &nyxia_d3d12::com::IID_ID3D12RESOURCE as *const _ as usize,
                &mut tex_ptr as *mut _ as usize,
                0,
                0,
                0,
                0,
            )
        },
        S_OK
    );
    let tex = tex_ptr.cast::<ID3D12Resource>();

    // Map MUST fail while GPU-view pages remain uncommitted.
    let mut mapped_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { ((*(*tex).vtbl).map)(tex_ptr, 0, std::ptr::null(), &mut mapped_ptr) },
        E_FAIL
    );

    // Map all 6 pages into GPU-view via Xbox queue slot 31 (op=1).
    let map_all = [D3D12XboxPageMappingRange {
        op: XBOX_PAGE_MAPPING_OP_MAP,
        phys_page_index: 0,
        num_pages: PAGES as u32,
    }];
    let map_region = [D3D12XboxPageMappingRegion {
        va: gpu_va as u64,
        num_ranges: 1,
        _pad: 0,
        p_ranges: map_all.as_ptr(),
    }];
    assert_eq!(
        unsafe {
            slot31(
                queue_ptr,
                1,
                map_region.as_ptr(),
                backing_va as u64,
                PAGES as u32,
                0,
            )
        },
        S_OK
    );

    // Now deferred placed-texture Map succeeds and returns the exact GPU-view VA.
    assert_eq!(
        unsafe { ((*(*tex).vtbl).map)(tex_ptr, 0, std::ptr::null(), &mut mapped_ptr) },
        S_OK
    );
    assert_eq!(mapped_ptr as usize, gpu_va);

    // Live aliasing across CPU-view <-> GPU-view <-> backing VA (and through mapped texture ptr).
    for p in 0..PAGES {
        let off = p * ALLOCATION_GRANULARITY;
        unsafe {
            // Write via CPU-view, observe via GPU-view and backing.
            let v1 = [0x10 + p as u8, 0x20 + p as u8, 0x30 + p as u8, 0xFF];
            std::ptr::copy_nonoverlapping(v1.as_ptr(), (cpu_va + off) as *mut u8, 4);
            let mut seen_gpu = [0u8; 4];
            let mut seen_back = [0u8; 4];
            std::ptr::copy_nonoverlapping((gpu_va + off) as *const u8, seen_gpu.as_mut_ptr(), 4);
            std::ptr::copy_nonoverlapping(
                (backing_va + off) as *const u8,
                seen_back.as_mut_ptr(),
                4,
            );
            assert_eq!(seen_gpu, v1);
            assert_eq!(seen_back, v1);
            if p == 0 {
                let mut seen_tex = [0u8; 4];
                std::ptr::copy_nonoverlapping(mapped_ptr.cast::<u8>(), seen_tex.as_mut_ptr(), 4);
                assert_eq!(seen_tex, v1);
            }

            // Write via GPU-view, observe via CPU-view and backing.
            let v2 = 0xB0 + p as u8;
            *((gpu_va + off + 4) as *mut u8) = v2;
            assert_eq!(*((cpu_va + off + 4) as *const u8), v2);
            assert_eq!(*((backing_va + off + 4) as *const u8), v2);
        }
    }

    // Confirm XboxTextureGuestBacking flushes bytes written via the aliased CPU-view.
    unsafe {
        let tex_obj = &*tex;
        tex_obj
            .state
            .inner
            .flush_upload_if_mapped()
            .expect("XboxTextureGuestBacking flush must succeed");
        let uploads = capture_host.captured_uploads.lock().unwrap();
        assert!(
            uploads
                .iter()
                .any(|prefix| prefix.as_slice() == [0x10, 0x20, 0x30, 0xFF]),
            "expected XboxTextureGuestBacking upload containing CPU-view bytes, got {uploads:?}"
        );
        drop(uploads);
        ((*(*tex).vtbl).unmap)(tex_ptr, 0, std::ptr::null());
    }

    // Partial unmap interior pages 2..4 via op=0 skip + op=2 unmap.
    let unmap_mid = [
        D3D12XboxPageMappingRange {
            op: XBOX_PAGE_MAPPING_OP_SKIP,
            phys_page_index: 0,
            num_pages: 2,
        },
        D3D12XboxPageMappingRange {
            op: XBOX_PAGE_MAPPING_OP_UNMAP,
            phys_page_index: 0,
            num_pages: 2,
        },
    ];
    let unmap_mid_region = [D3D12XboxPageMappingRegion {
        va: gpu_va as u64,
        num_ranges: unmap_mid.len() as u32,
        _pad: 0,
        p_ranges: unmap_mid.as_ptr(),
    }];
    assert_eq!(
        unsafe { slot31(queue_ptr, 1, unmap_mid_region.as_ptr(), 0, 0, 0) },
        S_OK
    );

    let r0 = kernel.query_virtual_allocation(gpu_va).unwrap();
    let r2 = kernel
        .query_virtual_allocation(gpu_va + 2 * ALLOCATION_GRANULARITY)
        .unwrap();
    let r4 = kernel
        .query_virtual_allocation(gpu_va + 4 * ALLOCATION_GRANULARITY)
        .unwrap();
    assert_eq!(
        (r0.region_base, r0.region_size, r0.committed, r0.protection),
        (gpu_va, 2 * ALLOCATION_GRANULARITY, true, PAGE_READWRITE)
    );
    assert_eq!(
        (r2.region_base, r2.region_size, r2.committed, r2.protection),
        (
            gpu_va + 2 * ALLOCATION_GRANULARITY,
            2 * ALLOCATION_GRANULARITY,
            false,
            PAGE_NOACCESS
        )
    );
    assert_eq!(
        (r4.region_base, r4.region_size, r4.committed, r4.protection),
        (
            gpu_va + 4 * ALLOCATION_GRANULARITY,
            2 * ALLOCATION_GRANULARITY,
            true,
            PAGE_READWRITE
        )
    );

    // Surviving pages retain aliased data and remain live-aliased.
    for p in [0usize, 1, 4, 5] {
        let off = p * ALLOCATION_GRANULARITY;
        unsafe {
            assert_eq!(*((gpu_va + off + 4) as *const u8), 0xB0 + p as u8);
            *((cpu_va + off + 8) as *mut u8) = 0xC0 + p as u8;
            assert_eq!(*((gpu_va + off + 8) as *const u8), 0xC0 + p as u8);
        }
    }

    // Remap the hole (pages 2..4) and verify full commit + aliasing restored.
    let remap_hole = [
        D3D12XboxPageMappingRange {
            op: XBOX_PAGE_MAPPING_OP_SKIP,
            phys_page_index: 0,
            num_pages: 2,
        },
        D3D12XboxPageMappingRange {
            op: XBOX_PAGE_MAPPING_OP_MAP,
            phys_page_index: 2,
            num_pages: 2,
        },
    ];
    let remap_region = [D3D12XboxPageMappingRegion {
        va: gpu_va as u64,
        num_ranges: remap_hole.len() as u32,
        _pad: 0,
        p_ranges: remap_hole.as_ptr(),
    }];
    assert_eq!(
        unsafe {
            slot31(
                queue_ptr,
                1,
                remap_region.as_ptr(),
                backing_va as u64,
                PAGES as u32,
                0,
            )
        },
        S_OK
    );
    let full = kernel.query_virtual_allocation(gpu_va).unwrap();
    assert_eq!(full.region_base, gpu_va);
    assert_eq!(full.region_size, total);
    assert!(full.committed);
    for p in [2usize, 3] {
        let off = p * ALLOCATION_GRANULARITY;
        unsafe {
            assert_eq!(*((gpu_va + off + 4) as *const u8), 0xB0 + p as u8);
        }
    }

    // Prefix unmap (0..2) and suffix unmap (4..6).
    let prefix_suffix = [
        D3D12XboxPageMappingRange {
            op: XBOX_PAGE_MAPPING_OP_UNMAP,
            phys_page_index: 0,
            num_pages: 2,
        },
        D3D12XboxPageMappingRange {
            op: XBOX_PAGE_MAPPING_OP_SKIP,
            phys_page_index: 0,
            num_pages: 2,
        },
        D3D12XboxPageMappingRange {
            op: XBOX_PAGE_MAPPING_OP_UNMAP,
            phys_page_index: 0,
            num_pages: 2,
        },
    ];
    let ps_region = [D3D12XboxPageMappingRegion {
        va: gpu_va as u64,
        num_ranges: prefix_suffix.len() as u32,
        _pad: 0,
        p_ranges: prefix_suffix.as_ptr(),
    }];
    assert_eq!(
        unsafe { slot31(queue_ptr, 1, ps_region.as_ptr(), 0, 0, 0) },
        S_OK
    );
    assert!(!kernel.query_virtual_allocation(gpu_va).unwrap().committed);
    let mid = kernel
        .query_virtual_allocation(gpu_va + 2 * ALLOCATION_GRANULARITY)
        .unwrap();
    assert_eq!(
        (mid.region_base, mid.region_size, mid.committed),
        (
            gpu_va + 2 * ALLOCATION_GRANULARITY,
            2 * ALLOCATION_GRANULARITY,
            true
        )
    );
    assert!(
        !kernel
            .query_virtual_allocation(gpu_va + 4 * ALLOCATION_GRANULARITY)
            .unwrap()
            .committed
    );

    // Partial unmap of backing pool: GPU-view pages 2..4 survive; mapping unmapped backing fails.
    assert_eq!(
        unsafe {
            map_phys(
                (backing_va + 2 * ALLOCATION_GRANULARITY) as *mut c_void,
                2,
                std::ptr::null(),
            )
        } as usize,
        backing_va + 2 * ALLOCATION_GRANULARITY
    );
    unsafe {
        assert_eq!(
            *((gpu_va + 2 * ALLOCATION_GRANULARITY + 4) as *const u8),
            0xB2
        );
    }
    let map_unmapped_back = [D3D12XboxPageMappingRange {
        op: XBOX_PAGE_MAPPING_OP_MAP,
        phys_page_index: 2,
        num_pages: 1,
    }];
    let bad_back_region = [D3D12XboxPageMappingRegion {
        va: gpu_va as u64,
        num_ranges: 1,
        _pad: 0,
        p_ranges: map_unmapped_back.as_ptr(),
    }];
    assert_eq!(
        unsafe {
            slot31(
                queue_ptr,
                1,
                bad_back_region.as_ptr(),
                backing_va as u64,
                PAGES as u32,
                0,
            )
        },
        E_FAIL
    );

    // Release COM objects (capturing Release fn ptr before final release) and free memory.
    unsafe {
        let tex_release = (*(*tex).vtbl).unknown.release;
        let q_release = (*(*queue).vtbl).unknown.release;
        let dev_release = (*(*dev).vtbl).unknown.release;
        tex_release(tex_ptr);
        q_release(queue_ptr);
        dev_release(dev_ptr);
    }
    assert!(kernel.virtual_free(gpu_va, 0, nyxia_hle::kernel::MEM_RELEASE));
    assert!(kernel.virtual_free(cpu_va, 0, nyxia_hle::kernel::MEM_RELEASE));
    assert!(kernel.virtual_free(backing_va, 0, nyxia_hle::kernel::MEM_RELEASE));
    assert_eq!(unsafe { free_phys(PAGES, pfns.as_ptr()) }, 1);
}

struct ImportSpyHost {
    inner: gantry_host_api::mock::MockHost,
    imports: Mutex<Vec<(usize, u64)>>,
    destroyed: Mutex<Vec<gantry_host_api::BufferId>>,
    created_buffers: std::sync::atomic::AtomicUsize,
    wait_idle_calls: std::sync::atomic::AtomicUsize,
}

impl ImportSpyHost {
    fn new() -> Self {
        Self {
            inner: gantry_host_api::mock::MockHost::new(),
            imports: Mutex::new(Vec::new()),
            destroyed: Mutex::new(Vec::new()),
            created_buffers: std::sync::atomic::AtomicUsize::new(0),
            wait_idle_calls: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

impl gantry_host_api::HostGpu for ImportSpyHost {
    fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
        self.inner.device_info()
    }
    fn features(&self) -> &gantry_host_api::device::Features {
        self.inner.features()
    }
    fn host_memory_import_alignment(&self) -> Option<u64> {
        Some(4096)
    }
    unsafe fn import_host_buffer(
        &self,
        desc: &gantry_host_api::resource::BufferDesc,
        host_ptr: usize,
    ) -> gantry_host_api::GpuResult<gantry_host_api::BufferId> {
        self.imports.lock().unwrap().push((host_ptr, desc.size));
        self.inner.create_buffer(desc)
    }
    fn create_buffer(
        &self,
        desc: &gantry_host_api::resource::BufferDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::BufferId> {
        self.created_buffers
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.inner.create_buffer(desc)
    }
    fn destroy_buffer(&self, buffer: gantry_host_api::BufferId) {
        self.destroyed.lock().unwrap().push(buffer);
        self.inner.destroy_buffer(buffer);
    }
    fn buffer_desc(
        &self,
        buffer: gantry_host_api::BufferId,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::BufferDesc> {
        self.inner.buffer_desc(buffer)
    }
    fn buffer_address(
        &self,
        buffer: gantry_host_api::BufferId,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::GpuAddress> {
        self.inner.buffer_address(buffer)
    }
    fn map_buffer(
        &self,
        buffer: gantry_host_api::BufferId,
        offset: u64,
        size: u64,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::MappedRange<'_>> {
        self.inner.map_buffer(buffer, offset, size)
    }
    fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
        self.inner.unmap_buffer(range);
    }
    fn create_texture(
        &self,
        desc: &gantry_host_api::resource::TextureDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, texture: gantry_host_api::TextureId) {
        self.inner.destroy_texture(texture);
    }
    fn texture_desc(
        &self,
        texture: gantry_host_api::TextureId,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::TextureDesc> {
        self.inner.texture_desc(texture)
    }
    fn create_texture_view(
        &self,
        desc: &gantry_host_api::resource::TextureViewDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, view: gantry_host_api::TextureViewId) {
        self.inner.destroy_texture_view(view);
    }
    fn create_descriptor_heap(
        &self,
        desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, heap: gantry_host_api::DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap);
    }
    fn write_descriptors(
        &self,
        heap: gantry_host_api::DescriptorHeapId,
        first: u32,
        descriptors: &[gantry_host_api::descriptor::Descriptor],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
    }
    fn copy_descriptors(
        &self,
        copies: &[gantry_host_api::descriptor::DescriptorCopy],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(
        &self,
        desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, signature: gantry_host_api::RootSignatureId) {
        self.inner.destroy_root_signature(signature);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, pipeline: gantry_host_api::GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_compute_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, pipeline: gantry_host_api::ComputePipelineId) {
        self.inner.destroy_compute_pipeline(pipeline);
    }
    fn create_command_list(
        &self,
        kind: gantry_host_api::command::CommandListKind,
    ) -> gantry_host_api::GpuResult<gantry_host_api::CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, list: gantry_host_api::CommandListId) {
        self.inner.destroy_command_list(list);
    }
    fn begin_command_list(
        &self,
        list: gantry_host_api::CommandListId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.begin_command_list(list)
    }
    fn end_command_list(
        &self,
        list: gantry_host_api::CommandListId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.end_command_list(list)
    }
    fn reset_command_list(
        &self,
        list: gantry_host_api::CommandListId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.reset_command_list(list)
    }
    fn barriers(
        &self,
        list: gantry_host_api::CommandListId,
        barriers: &[gantry_host_api::command::Barrier],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.barriers(list, barriers)
    }
    fn copy_buffer(
        &self,
        list: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_buffer(list, copy)
    }
    fn fill_buffer(
        &self,
        list: gantry_host_api::CommandListId,
        fill: &gantry_host_api::command::BufferFill,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.fill_buffer(list, fill)
    }
    fn copy_texture(
        &self,
        list: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::TextureCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_texture(list, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        list: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferTextureCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_buffer_to_texture(list, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        list: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferTextureCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_texture_to_buffer(list, copy)
    }
    fn clear_render_target(
        &self,
        list: gantry_host_api::CommandListId,
        view: gantry_host_api::TextureViewId,
        color: [f32; 4],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.clear_render_target(list, view, color)
    }
    fn clear_depth_stencil(
        &self,
        list: gantry_host_api::CommandListId,
        view: gantry_host_api::TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.clear_depth_stencil(list, view, depth, stencil)
    }
    fn begin_render_pass(
        &self,
        list: gantry_host_api::CommandListId,
        desc: &gantry_host_api::command::RenderPassDesc<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(
        &self,
        list: gantry_host_api::CommandListId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.end_render_pass(list)
    }
    fn set_viewports(
        &self,
        list: gantry_host_api::CommandListId,
        viewports: &[gantry_host_api::command::Viewport],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(
        &self,
        list: gantry_host_api::CommandListId,
        scissors: &[gantry_host_api::command::ScissorRect],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_scissors(list, scissors)
    }
    fn bind_graphics_pipeline(
        &self,
        list: gantry_host_api::CommandListId,
        pipeline: gantry_host_api::GraphicsPipelineId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.bind_graphics_pipeline(list, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        list: gantry_host_api::CommandListId,
        pipeline: gantry_host_api::ComputePipelineId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.bind_compute_pipeline(list, pipeline)
    }
    fn set_root_constants(
        &self,
        list: gantry_host_api::CommandListId,
        constants: gantry_host_api::command::RootConstants<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_root_constants(list, constants)
    }
    fn set_root_descriptor(
        &self,
        list: gantry_host_api::CommandListId,
        descriptor: gantry_host_api::command::RootDescriptor,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_root_descriptor(list, descriptor)
    }
    fn set_descriptor_table(
        &self,
        list: gantry_host_api::CommandListId,
        table: gantry_host_api::command::DescriptorTable<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_descriptor_table(list, table)
    }
    fn set_vertex_buffers(
        &self,
        list: gantry_host_api::CommandListId,
        first_slot: u32,
        views: &[gantry_host_api::command::VertexBufferView],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_vertex_buffers(list, first_slot, views)
    }
    fn set_index_buffer(
        &self,
        list: gantry_host_api::CommandListId,
        view: gantry_host_api::command::IndexBufferView,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_index_buffer(list, view)
    }
    fn draw(
        &self,
        list: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DrawArgs,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.draw(list, args)
    }
    fn draw_indexed(
        &self,
        list: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DrawIndexedArgs,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.draw_indexed(list, args)
    }
    fn dispatch(
        &self,
        list: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DispatchArgs,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.dispatch(list, args)
    }
    fn create_fence(
        &self,
        initial_value: u64,
    ) -> gantry_host_api::GpuResult<gantry_host_api::FenceId> {
        self.inner.create_fence(initial_value)
    }
    fn destroy_fence(&self, fence: gantry_host_api::FenceId) {
        self.inner.destroy_fence(fence);
    }
    fn fence_value(&self, fence: gantry_host_api::FenceId) -> gantry_host_api::GpuResult<u64> {
        self.inner.fence_value(fence)
    }
    fn submit(
        &self,
        desc: &gantry_host_api::command::SubmitDesc<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.submit(desc)
    }
    fn wait_fence(
        &self,
        fence: gantry_host_api::FenceId,
        value: u64,
        timeout_ns: Option<u64>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.wait_fence(fence, value, timeout_ns)
    }
    fn wait_idle(&self) -> gantry_host_api::GpuResult<()> {
        self.wait_idle_calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.inner.wait_idle()
    }
    fn create_swapchain(
        &self,
        desc: &gantry_host_api::swapchain::SwapchainDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
        self.inner.destroy_swapchain(swapchain);
    }
    fn swapchain_info(
        &self,
        swapchain: gantry_host_api::SwapchainId,
    ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.swapchain_info(swapchain)
    }
    fn acquire_next_image(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        timeout_ns: Option<u64>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::AcquiredImage> {
        self.inner.acquire_next_image(swapchain, timeout_ns)
    }
    fn present(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        image: gantry_host_api::swapchain::AcquiredImage,
    ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::PresentResult> {
        self.inner.present(swapchain, image)
    }
    fn resize_swapchain(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        width: u32,
        height: u32,
    ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.resize_swapchain(swapchain, width, height)
    }
}

#[test]
fn xbox_mem_physical_placed_buffer_and_uma_auto_import_allow_update_page_mappings_x() {
    use nyxia_d3d12::cmdlist::ID3D12XboxGraphicsCommandListVtbl;
    use nyxia_d3d12::com::{
        E_FAIL, GUID, IID_ID3D12COMMAND_QUEUE, IID_ID3D12GRAPHICS_COMMAND_LIST, S_OK,
    };
    use nyxia_d3d12::device::ID3D12Device;
    use nyxia_d3d12::queue::{
        D3D12XboxPageMappingRange, D3D12XboxPageMappingRegion, ID3D12CommandQueue,
        XBOX_PAGE_MAPPING_OP_MAP, XBOX_PAGE_MAPPING_OP_UNMAP,
        XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX,
    };
    use nyxia_d3d12::resource::{ID3D12Resource, ResourceHandle};
    use nyxia_d3d12::types::{
        D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
        D3D12_RESOURCE_DESC, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
        D3D12_VERTEX_BUFFER_VIEW,
    };
    use nyxia_d3d12::win64_d3d12_xbox_create_device;
    use nyxia_d3d12::xbox_device::XBOX_DEVICE_EXT_BASE_SLOT;
    use nyxia_hle::kernel::{MEM_COMMIT, MEM_PHYSICAL, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    use nyxia_hle::pe::ImportSymbol;
    use nyxia_hle::{ExportRegistry, register_gamecore_exports};
    use nyxia_os::ALLOCATION_GRANULARITY;

    const PAGES: usize = 5; // 2 initial + 2 replacement backing pages + 1 static MEM_PHYSICAL page
    let total = PAGES * ALLOCATION_GRANULARITY;
    let dir = TempDir::new("phys-no-perm-pin").unwrap();
    let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(dir.path()).unwrap());
    let kernel = KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()));
    let _kg = KernelContext::enter(&kernel);

    let mut reg = ExportRegistry::new();
    register_gamecore_exports(&mut reg);
    let resolve_xmem = |name: &str| -> usize {
        reg.resolve(
            "xmem.dll",
            &ImportSymbol::Name {
                hint: 0,
                name: name.to_owned(),
            },
        )
        .unwrap_or_else(|| panic!("missing xmem export {name}"))
    };
    let alloc_phys: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(u32, *mut u64, *mut u64) -> i32) =
        unsafe { std::mem::transmute(resolve_xmem("XMemAllocatePhysicalPages")) };
    let map_phys: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, usize, *const u64) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve_xmem("XMemMapPhysicalPages")) };
    let free_phys: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, *const u64) -> i32) =
        unsafe { std::mem::transmute(resolve_xmem("XMemFreePhysicalPages")) };

    let mut num_pages = PAGES as u64;
    let mut pfns = [0u64; PAGES];
    assert_eq!(
        unsafe { alloc_phys(0, &mut num_pages, pfns.as_mut_ptr()) },
        1
    );
    assert_eq!(num_pages, PAGES as u64);

    let backing_va = kernel.virtual_alloc_physical(0, total, MEM_PHYSICAL as u64);
    let static_phys_va =
        kernel.virtual_alloc_physical(0, ALLOCATION_GRANULARITY, MEM_PHYSICAL as u64);
    let gpu_va = kernel.virtual_alloc_physical(0, 2 * ALLOCATION_GRANULARITY, MEM_PHYSICAL as u64);
    let regular_va = kernel.virtual_alloc(
        0,
        ALLOCATION_GRANULARITY,
        MEM_RESERVE | MEM_COMMIT,
        PAGE_READWRITE,
    );
    assert!(backing_va != 0 && static_phys_va != 0 && gpu_va != 0 && regular_va != 0);
    assert!(
        kernel
            .query_virtual_allocation(static_phys_va)
            .unwrap()
            .is_physical
    );
    assert!(kernel.query_virtual_allocation(gpu_va).unwrap().is_physical);
    assert!(
        !kernel
            .query_virtual_allocation(regular_va)
            .unwrap()
            .is_physical
    );

    assert_eq!(
        unsafe { map_phys(backing_va as *mut c_void, PAGES, pfns.as_ptr()) } as usize,
        backing_va
    );
    // Map static MEM_PHYSICAL reservation with page 4 (never targeted by UpdatePageMappingsX).
    assert_eq!(
        unsafe { map_phys(static_phys_va as *mut c_void, 1, pfns[4..5].as_ptr()) } as usize,
        static_phys_va
    );
    // Seed initial pages (0, 1), replacement pages (2, 3), and static page (4).
    unsafe {
        std::slice::from_raw_parts_mut(backing_va as *mut u8, 64).fill(0xA1);
        std::slice::from_raw_parts_mut((backing_va + ALLOCATION_GRANULARITY) as *mut u8, 64)
            .fill(0xB2);
        std::slice::from_raw_parts_mut((backing_va + 2 * ALLOCATION_GRANULARITY) as *mut u8, 64)
            .fill(0xC3);
        std::slice::from_raw_parts_mut((backing_va + 3 * ALLOCATION_GRANULARITY) as *mut u8, 64)
            .fill(0xD4);
        std::slice::from_raw_parts_mut(static_phys_va as *mut u8, 64).fill(0xE5);
    }

    // Initially map pages 0..2 directly into `gpu_va` via `XMemMapPhysicalPages` (NOT yet
    // aliased through `UpdatePageMappingsX`, simulating a rare previously static `MEM_PHYSICAL`
    // reservation later targeted by `UpdatePageMappingsX` for the first time).
    assert_eq!(
        unsafe { map_phys(gpu_va as *mut c_void, 2, pfns[0..2].as_ptr()) } as usize,
        gpu_va
    );

    let spy_host = Arc::new(ImportSpyHost::new());
    let d3d_ctx = build_d3d12_runtime_context(
        Arc::clone(&spy_host) as Arc<dyn HostGpu>,
        Arc::new(FrameSink::new()),
        None,
        &kernel,
    );
    let _d3d_guard = d3d_ctx.enter();

    let dev_iid_bytes: [u8; 16] = unsafe {
        std::ptr::read(std::ptr::from_ref::<GUID>(&nyxia_d3d12::com::IID_ID3D12DEVICE).cast())
    };
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &dev_iid_bytes,
                &mut dev_ptr,
            )
        },
        S_OK
    );
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let create_placed_x = unsafe {
        (*(*dev_ptr.cast::<ID3D12Device>()).vtbl)
            .xbox_discovery
            .slots[133 - XBOX_DEVICE_EXT_BASE_SLOT as usize]
            .ext
    };

    // Create an Xbox command queue so we exercise real slot-31 `UpdatePageMappingsX`.
    let q_desc = D3D12_COMMAND_QUEUE_DESC {
        ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
        priority: 0,
        flags: 0,
        node_mask: 0,
    };
    let mut queue_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_command_queue)(
                dev_ptr,
                &q_desc,
                &IID_ID3D12COMMAND_QUEUE,
                &mut queue_ptr,
            )
        },
        S_OK
    );
    let queue = unsafe { &*(queue_ptr as *const ID3D12CommandQueue) };
    let slot31 = unsafe {
        (*queue.vtbl).xbox_discovery.slots[XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX]
            .update_page_mappings_x
    };

    // 1. Static MEM_PHYSICAL placed UAV buffer (never targeted by UpdatePageMappingsX) gets
    //    zero-copy `buffer-imported` (`import_host_buffer`) for its exact 4 KiB footprint!
    let uav_desc = D3D12_RESOURCE_DESC::buffer(4096, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let mut static_res_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            create_placed_x(
                dev_ptr,
                static_phys_va,
                &uav_desc as *const _ as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                &nyxia_d3d12::com::IID_ID3D12RESOURCE as *const _ as usize,
                &mut static_res_ptr as *mut _ as usize,
                0,
                0,
                0,
                0,
            )
        },
        S_OK
    );
    assert_eq!(
        spy_host.imports.lock().unwrap().as_slice(),
        &[(static_phys_va, 4096)]
    );

    // 2. Pre-remap static-physical placed buffer on page 0 of `gpu_va` (kept LIVE across
    //    `UpdatePageMappingsX`) AND pre-remap UmaAutoImporter hit on page 1 of `gpu_va`:
    //    the UMA slab coalesces the remaining non-overlapping part of `gpu_va` (clamped past the
    //    placed buffer's 4 KiB reservation) before `gpu_va` is targeted by `UpdatePageMappingsX`.
    let mut pre_remap_placed_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            create_placed_x(
                dev_ptr,
                gpu_va,
                &uav_desc as *const _ as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                &nyxia_d3d12::com::IID_ID3D12RESOURCE as *const _ as usize,
                &mut pre_remap_placed_ptr as *mut _ as usize,
                0,
                0,
                0,
                0,
            )
        },
        S_OK
    );
    let pre_remap_placed = unsafe { &*(pre_remap_placed_ptr as *const ID3D12Resource) };
    let ResourceHandle::Buffer(pre_remap_placed_buf) = pre_remap_placed.state.inner.handle else {
        panic!("expected buffer");
    };
    assert_eq!(
        dev.state.buffer_addrs.resolve(gpu_va as u64).map(|x| x.0),
        Some(pre_remap_placed_buf)
    );
    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*(*dev_ptr.cast::<ID3D12Device>()).vtbl).create_command_list)(
                dev_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    let vb_view = D3D12_VERTEX_BUFFER_VIEW {
        buffer_location: (gpu_va + ALLOCATION_GRANULARITY) as u64,
        size_in_bytes: 256,
        stride_in_bytes: 16,
    };
    unsafe {
        let xvt = &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl);
        (xvt.ia_set_vertex_buffers)(cl_ptr, 0, 1, &vb_view);
    }
    let (pre_remap_uma_buf, _, _) = dev
        .state
        .buffer_addrs
        .resolve((gpu_va + ALLOCATION_GRANULARITY) as u64)
        .expect("pre-remap UMA auto-import registered tight MEM_PHYSICAL slab");
    let expected_pre_remap_uma = (gpu_va + 4096, (2 * ALLOCATION_GRANULARITY - 4096) as u64);
    assert_eq!(
        spy_host.imports.lock().unwrap().as_slice(),
        &[
            (static_phys_va, 4096),
            (gpu_va, 4096),
            expected_pre_remap_uma,
        ]
    );
    // Finish and release `cl_ptr` before calling `UpdatePageMappingsX`: `cl_ptr` recorded an
    // `IASetVertexBuffers` binding referencing `pre_remap_uma_buf`, pinning an active
    // `DeviceTimeline` recording epoch (`#1046`). Releasing the command list ends that recording
    // epoch so `evict_overlapping_slabs` can destroy both host imports and drop their pins
    // synchronously without risking a UAF on an open command list.
    unsafe {
        let xvt = &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl);
        assert_eq!((xvt.close)(cl_ptr), S_OK);
        assert_eq!((xvt.unknown.release)(cl_ptr), 0);
    }

    // 3. `UpdatePageMappingsX` unmapping `gpu_va` (pages 0..2) WHILE `pre_remap_placed_ptr` IS
    //    STILL LIVE MUST evict BOTH the live placed `buffer-imported` backing and the overlapping
    //    UmaAutoImporter slab with a single coalesced `wait_idle()`, remove both stale BufferIds
    //    from `BufferAddressRegistry`, mark `gpu_va` sparse, and succeed with `S_OK` (zero
    //    `overlapping_pin` in real `KernelContext`)!
    let unmap_range = [D3D12XboxPageMappingRange {
        op: XBOX_PAGE_MAPPING_OP_UNMAP,
        phys_page_index: 0,
        num_pages: 2,
    }];
    let unmap_region = [D3D12XboxPageMappingRegion {
        va: gpu_va as u64,
        num_ranges: 1,
        _pad: 0,
        p_ranges: unmap_range.as_ptr(),
    }];
    let wait_before = spy_host
        .wait_idle_calls
        .load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(
        unsafe { slot31(queue_ptr, 1, unmap_region.as_ptr(), 0, 0, 0) },
        S_OK,
        "UpdatePageMappingsX unmap over live placed MEM_PHYSICAL buffer + UMA slab must evict both and succeed"
    );
    assert_eq!(
        spy_host
            .wait_idle_calls
            .load(std::sync::atomic::Ordering::Relaxed),
        wait_before,
        "eviction of overlapping placed import + UMA slab must use timeline/bounded fence with zero wait_idle()"
    );
    assert_eq!(dev.state.buffer_addrs.resolve(gpu_va as u64), None);
    assert_eq!(
        dev.state
            .buffer_addrs
            .resolve((gpu_va + ALLOCATION_GRANULARITY) as u64),
        None,
        "evicted UMA slab BufferId must be removed from BufferAddressRegistry"
    );
    {
        let destroyed = spy_host.destroyed.lock().unwrap();
        assert!(destroyed.contains(&pre_remap_placed_buf));
        assert!(destroyed.contains(&pre_remap_uma_buf));
    }
    // Evicted live placed resource fails closed on `Map()`, and later `Release()` does not
    // double-destroy or call `wait_idle()` again.
    let mut evicted_map_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*pre_remap_placed.vtbl).map)(
                pre_remap_placed_ptr,
                0,
                std::ptr::null(),
                &mut evicted_map_ptr,
            )
        },
        E_FAIL
    );
    let destroys_before_release = spy_host.destroyed.lock().unwrap().len();
    let waits_before_release = spy_host
        .wait_idle_calls
        .load(std::sync::atomic::Ordering::Relaxed);
    unsafe {
        let pre_rel = (*(*pre_remap_placed_ptr.cast::<ID3D12Resource>()).vtbl)
            .unknown
            .release;
        assert_eq!(pre_rel(pre_remap_placed_ptr), 0);
    }
    assert_eq!(
        spy_host.destroyed.lock().unwrap().len(),
        destroys_before_release,
        "releasing an already-evicted placed MEM_PHYSICAL resource must not double-destroy"
    );
    assert_eq!(
        spy_host
            .wait_idle_calls
            .load(std::sync::atomic::Ordering::Relaxed),
        waits_before_release
    );

    // 4. Remap `gpu_va` to initial backing pages 0..2 via `UpdatePageMappingsX`.
    let map_init_range = [D3D12XboxPageMappingRange {
        op: XBOX_PAGE_MAPPING_OP_MAP,
        phys_page_index: 0,
        num_pages: 2,
    }];
    let map_init_region = [D3D12XboxPageMappingRegion {
        va: gpu_va as u64,
        num_ranges: 1,
        _pad: 0,
        p_ranges: map_init_range.as_ptr(),
    }];
    assert_eq!(
        unsafe {
            slot31(
                queue_ptr,
                1,
                map_init_region.as_ptr(),
                backing_va as u64,
                PAGES as u32,
                0,
            )
        },
        S_OK
    );

    // 5. Subsequent `CreatePlacedResourceX` (page 0) AND `UmaAutoImporter` (page 1) inside
    //    `gpu_va` (now contiguously aliased to `backing_va[0..2)`) MUST resolve ZERO-COPY
    //    through `backing_va` in the stable backing pool (0 `GuestVaSync` buffers, 0 pins on
    //    `gpu_va`!).
    let buf_desc = D3D12_RESOURCE_DESC::buffer(4096, D3D12_RESOURCE_FLAG_NONE);
    let mut phys_res_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            create_placed_x(
                dev_ptr,
                gpu_va,
                &buf_desc as *const _ as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                &nyxia_d3d12::com::IID_ID3D12RESOURCE as *const _ as usize,
                &mut phys_res_ptr as *mut _ as usize,
                0,
                0,
                0,
                0,
            )
        },
        S_OK
    );
    let phys_res = unsafe { &*(phys_res_ptr as *const ID3D12Resource) };
    assert_eq!(phys_res.state.inner.gpu_address, gpu_va as u64);
    let ResourceHandle::Buffer(placed_buf_id) = phys_res.state.inner.handle else {
        panic!("expected buffer");
    };
    assert_eq!(
        unsafe {
            ((*(*dev_ptr.cast::<ID3D12Device>()).vtbl).create_command_list)(
                dev_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    unsafe {
        let xvt = &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl);
        (xvt.ia_set_vertex_buffers)(cl_ptr, 0, 1, &vb_view);
    }
    let (uma_buf_id, uma_off, uma_rem) = dev
        .state
        .buffer_addrs
        .resolve((gpu_va + ALLOCATION_GRANULARITY) as u64)
        .expect("aliased UMA lookup resolves zero-copy through backing_va");
    assert_eq!(
        uma_buf_id, placed_buf_id,
        "placed buffer and UMA lookup share the single backing-pool slab"
    );
    assert_eq!(uma_off, ALLOCATION_GRANULARITY as u64);
    assert!(uma_rem >= 256);
    // Exactly ONE new zero-copy import on `backing_va` (NEVER `gpu_va`!), and ZERO
    // `GuestVaSync` Upload buffers created!
    assert_eq!(
        spy_host.imports.lock().unwrap().as_slice(),
        &[
            (static_phys_va, 4096),
            (gpu_va, 4096),
            expected_pre_remap_uma,
            (backing_va, total as u64),
        ]
    );
    assert_eq!(
        spy_host
            .created_buffers
            .load(std::sync::atomic::Ordering::Relaxed),
        0,
        "contiguous UpdatePageMappingsX sparse ranges must use 0 GuestVaSync fallbacks"
    );

    // 6. Repeated `UpdatePageMappingsX` unmap -> remap(backing_B) -> unmap cycles succeed with
    //    ZERO `overlapping_pin`, ZERO `wait_idle()`, and ZERO evictions while `backing_va`
    //    remains pinned! Remapping `gpu_va` from pages 0..2 to pages 2..4 immediately resolves
    //    `gpu_va` to offsets 2..4 of the backing-pool slab with zero stale cache entries!
    let waits_before_cycles = spy_host
        .wait_idle_calls
        .load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(
        unsafe { slot31(queue_ptr, 1, unmap_region.as_ptr(), 0, 0, 0) },
        S_OK,
        "Unmap over backing-aliased sparse range must succeed with zero overlapping_pin"
    );
    assert_eq!(
        spy_host
            .wait_idle_calls
            .load(std::sync::atomic::Ordering::Relaxed),
        waits_before_cycles,
        "Unmap of aliased dest_va must skip eviction and wait_idle()"
    );
    assert_eq!(
        dev.state.buffer_addrs.resolve(gpu_va as u64),
        None,
        "Unmapped dest_va must not retain stale BufferAddressRegistry entries"
    );

    let map_repl_range = [D3D12XboxPageMappingRange {
        op: XBOX_PAGE_MAPPING_OP_MAP,
        phys_page_index: 2,
        num_pages: 2,
    }];
    let map_repl_region = [D3D12XboxPageMappingRegion {
        va: gpu_va as u64,
        num_ranges: 1,
        _pad: 0,
        p_ranges: map_repl_range.as_ptr(),
    }];
    assert_eq!(
        unsafe {
            slot31(
                queue_ptr,
                1,
                map_repl_region.as_ptr(),
                backing_va as u64,
                PAGES as u32,
                0,
            )
        },
        S_OK,
        "Remap to backing pages 2..4 must succeed with zero overlapping_pin"
    );
    assert_eq!(
        spy_host
            .wait_idle_calls
            .load(std::sync::atomic::Ordering::Relaxed),
        waits_before_cycles
    );
    let (remapped_buf, remapped_off, _) = dev
        .state
        .buffer_addrs
        .resolve(gpu_va as u64)
        .expect("remapped dest_va immediately resolves to backing pages 2..4");
    assert_eq!(remapped_buf, placed_buf_id);
    assert_eq!(remapped_off, (2 * ALLOCATION_GRANULARITY) as u64);
    let (remapped_p1_buf, remapped_p1_off, _) = dev
        .state
        .buffer_addrs
        .resolve((gpu_va + ALLOCATION_GRANULARITY) as u64)
        .expect("remapped dest_va page 1 immediately resolves to backing page 3");
    assert_eq!(remapped_p1_buf, placed_buf_id);
    assert_eq!(remapped_p1_off, (3 * ALLOCATION_GRANULARITY) as u64);
    // Live backing bytes at the resolved offset reflect replacement pages 2 and 3 (0xC3 / 0xD4).
    assert_eq!(
        unsafe { std::slice::from_raw_parts((backing_va + remapped_off as usize) as *const u8, 8) },
        [0xC3u8; 8]
    );
    assert_eq!(
        unsafe {
            std::slice::from_raw_parts((backing_va + remapped_p1_off as usize) as *const u8, 8)
        },
        [0xD4u8; 8]
    );

    assert_eq!(
        unsafe { slot31(queue_ptr, 1, unmap_region.as_ptr(), 0, 0, 0) },
        S_OK,
        "Subsequent unmap succeeds cleanly with zero wait_idle"
    );
    assert_eq!(
        spy_host
            .wait_idle_calls
            .load(std::sync::atomic::Ordering::Relaxed),
        waits_before_cycles
    );

    // 7. Ordinary non-physical VirtualAlloc STILL uses zero-copy `import_host_buffer` + permanent pin.
    let mut reg_res_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            create_placed_x(
                dev_ptr,
                regular_va,
                &buf_desc as *const _ as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                &nyxia_d3d12::com::IID_ID3D12RESOURCE as *const _ as usize,
                &mut reg_res_ptr as *mut _ as usize,
                0,
                0,
                0,
                0,
            )
        },
        S_OK
    );
    assert_eq!(
        spy_host.imports.lock().unwrap().as_slice(),
        &[
            (static_phys_va, 4096),
            (gpu_va, 4096),
            expected_pre_remap_uma,
            (backing_va, total as u64),
            (regular_va, ALLOCATION_GRANULARITY as u64),
        ]
    );

    unsafe {
        let cl_rel = (*(*(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl)))
            .unknown
            .release;
        let q_rel = (*(*queue_ptr.cast::<ID3D12CommandQueue>()).vtbl)
            .unknown
            .release;
        let static_rel = (*(*static_res_ptr.cast::<ID3D12Resource>()).vtbl)
            .unknown
            .release;
        let res_rel = (*(*phys_res_ptr.cast::<ID3D12Resource>()).vtbl)
            .unknown
            .release;
        let reg_rel = (*(*reg_res_ptr.cast::<ID3D12Resource>()).vtbl)
            .unknown
            .release;
        let dev_rel = (*(*dev_ptr.cast::<ID3D12Device>()).vtbl).unknown.release;
        cl_rel(cl_ptr);
        q_rel(queue_ptr);
        static_rel(static_res_ptr);
        res_rel(phys_res_ptr);
        reg_rel(reg_res_ptr);
        dev_rel(dev_ptr);
    }
    assert!(kernel.virtual_free(regular_va, 0, MEM_RELEASE));
    assert!(kernel.virtual_free(gpu_va, 0, MEM_RELEASE));
    assert!(kernel.virtual_free(static_phys_va, 0, MEM_RELEASE));
    assert!(kernel.virtual_free(backing_va, 0, MEM_RELEASE));
    assert_eq!(unsafe { free_phys(PAGES, pfns.as_ptr()) }, 1);
}

#[test]
fn xbox_mem_physical_exact_sparse_intervals_preserve_zero_copy_neighbors() {
    use nyxia_d3d12::cmdlist::ID3D12XboxGraphicsCommandListVtbl;
    use nyxia_d3d12::com::{GUID, IID_ID3D12COMMAND_QUEUE, IID_ID3D12GRAPHICS_COMMAND_LIST, S_OK};
    use nyxia_d3d12::device::ID3D12Device;
    use nyxia_d3d12::queue::{
        D3D12XboxPageMappingRange, D3D12XboxPageMappingRegion, ID3D12CommandQueue,
        XBOX_PAGE_MAPPING_OP_MAP, XBOX_PAGE_MAPPING_OP_UNMAP,
        XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX,
    };
    use nyxia_d3d12::types::{
        D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_VERTEX_BUFFER_VIEW,
    };
    use nyxia_d3d12::win64_d3d12_xbox_create_device;
    use nyxia_hle::kernel::{MEM_PHYSICAL, MEM_RELEASE, PhysicalPageMappingOp};
    use nyxia_hle::pe::ImportSymbol;
    use nyxia_hle::{ExportRegistry, register_gamecore_exports};
    use nyxia_os::ALLOCATION_GRANULARITY;

    // Single 4-page (256 KiB) MEM_PHYSICAL reservation simulating a large shared arena holding
    // BOTH a sparse-remapped tile on page 0 AND static CBVs/VBs on pages 1..4.
    const PAGES: usize = 5; // 4 arena pages + 1 replacement page for page 0
    let dir = TempDir::new("phys-exact-intervals").unwrap();
    let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(dir.path()).unwrap());
    let kernel = KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()));
    let _kg = KernelContext::enter(&kernel);

    let mut reg = ExportRegistry::new();
    register_gamecore_exports(&mut reg);
    let resolve_xmem = |name: &str| -> usize {
        reg.resolve(
            "xmem.dll",
            &ImportSymbol::Name {
                hint: 0,
                name: name.to_owned(),
            },
        )
        .unwrap_or_else(|| panic!("missing xmem export {name}"))
    };
    let alloc_phys: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(u32, *mut u64, *mut u64) -> i32) =
        unsafe { std::mem::transmute(resolve_xmem("XMemAllocatePhysicalPages")) };
    let map_phys: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, usize, *const u64) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve_xmem("XMemMapPhysicalPages")) };
    let free_phys: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, *const u64) -> i32) =
        unsafe { std::mem::transmute(resolve_xmem("XMemFreePhysicalPages")) };

    let mut num_pages = PAGES as u64;
    let mut pfns = [0u64; PAGES];
    assert_eq!(
        unsafe { alloc_phys(0, &mut num_pages, pfns.as_mut_ptr()) },
        1
    );

    let backing_va =
        kernel.virtual_alloc_physical(0, PAGES * ALLOCATION_GRANULARITY, MEM_PHYSICAL as u64);
    let arena_va =
        kernel.virtual_alloc_physical(0, 4 * ALLOCATION_GRANULARITY, MEM_PHYSICAL as u64);
    assert!(backing_va != 0 && arena_va != 0);
    assert_eq!(
        unsafe { map_phys(backing_va as *mut c_void, PAGES, pfns.as_ptr()) } as usize,
        backing_va
    );
    assert!(
        kernel.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
            dest_va: arena_va as u64,
            backing_va: backing_va as u64,
            byte_len: (4 * ALLOCATION_GRANULARITY) as u64,
        }])
    );

    let spy_host = Arc::new(ImportSpyHost::new());
    let d3d_ctx = build_d3d12_runtime_context(
        Arc::clone(&spy_host) as Arc<dyn HostGpu>,
        Arc::new(FrameSink::new()),
        None,
        &kernel,
    );
    let _d3d_guard = d3d_ctx.enter();

    let dev_iid_bytes: [u8; 16] = unsafe {
        std::ptr::read(std::ptr::from_ref::<GUID>(&nyxia_d3d12::com::IID_ID3D12DEVICE).cast())
    };
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &dev_iid_bytes,
                &mut dev_ptr,
            )
        },
        S_OK
    );
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };

    let q_desc = D3D12_COMMAND_QUEUE_DESC {
        ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
        priority: 0,
        flags: 0,
        node_mask: 0,
    };
    let mut queue_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_command_queue)(
                dev_ptr,
                &q_desc,
                &IID_ID3D12COMMAND_QUEUE,
                &mut queue_ptr,
            )
        },
        S_OK
    );
    let queue = unsafe { &*(queue_ptr as *const ID3D12CommandQueue) };
    let slot31 = unsafe {
        (*queue.vtbl).xbox_discovery.slots[XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX]
            .update_page_mappings_x
    };

    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_command_list)(
                dev_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );

    // 1. Remap ONLY page 0 `[arena_va .. arena_va + 64 KiB)` via real `UpdatePageMappingsX`.
    let remap_p0 = [D3D12XboxPageMappingRange {
        op: XBOX_PAGE_MAPPING_OP_MAP,
        phys_page_index: 4,
        num_pages: 1,
    }];
    let region_p0 = [D3D12XboxPageMappingRegion {
        va: arena_va as u64,
        num_ranges: 1,
        _pad: 0,
        p_ranges: remap_p0.as_ptr(),
    }];
    assert_eq!(
        unsafe {
            slot31(
                queue_ptr,
                1,
                region_p0.as_ptr(),
                backing_va as u64,
                PAGES as u32,
                0,
            )
        },
        S_OK
    );

    // 2. Bind multiple small views on pages 0..3 of `arena_va` (ALL mapped through
    //    `UpdatePageMappingsX` to `backing_va`): ALL of them coalesce into ONE zero-copy slab
    //    on `backing_va` (NEVER importing or pinning `arena_va`), with ZERO GuestVaSync fallbacks!
    let views = [
        D3D12_VERTEX_BUFFER_VIEW {
            buffer_location: (arena_va + 0x40) as u64,
            size_in_bytes: 112,
            stride_in_bytes: 16,
        },
        D3D12_VERTEX_BUFFER_VIEW {
            buffer_location: (arena_va + ALLOCATION_GRANULARITY + 0x00) as u64,
            size_in_bytes: 112,
            stride_in_bytes: 16,
        },
        D3D12_VERTEX_BUFFER_VIEW {
            buffer_location: (arena_va + ALLOCATION_GRANULARITY + 0x100) as u64,
            size_in_bytes: 256,
            stride_in_bytes: 16,
        },
        D3D12_VERTEX_BUFFER_VIEW {
            buffer_location: (arena_va + 2 * ALLOCATION_GRANULARITY + 0x400) as u64,
            size_in_bytes: 4096,
            stride_in_bytes: 16,
        },
    ];
    unsafe {
        let xvt = &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl);
        for v in &views {
            (xvt.ia_set_vertex_buffers)(cl_ptr, 0, 1, v);
        }
    }
    assert_eq!(
        spy_host.imports.lock().unwrap().as_slice(),
        &[(backing_va, (PAGES * ALLOCATION_GRANULARITY) as u64)]
    );
    assert_eq!(
        spy_host
            .created_buffers
            .load(std::sync::atomic::Ordering::Relaxed),
        0,
        "contiguous sparse arena views must coalesce on backing_va with 0 GuestVaSync fallbacks"
    );
    // Page 0 (`backing[4]`) and page 1 (`backing[1]`) resolve directly to their backing offsets.
    let (p0_buf, p0_off, _) = dev
        .state
        .buffer_addrs
        .resolve((arena_va + 0x40) as u64)
        .unwrap();
    let (p1_buf, p1_off, _) = dev
        .state
        .buffer_addrs
        .resolve((arena_va + ALLOCATION_GRANULARITY + 0x100) as u64)
        .unwrap();
    assert_eq!(p0_buf, p1_buf);
    assert_eq!(p0_off, (4 * ALLOCATION_GRANULARITY + 0x40) as u64);
    assert_eq!(p1_off, (ALLOCATION_GRANULARITY + 0x100) as u64);

    // 3. A span straddling the non-contiguous boundary between page 0 (`backing[4]`) and page 1
    //    (`backing[1]`) falls back cleanly to transient-pinned `GuestVaSync` without pinning
    //    `arena_va`, so subsequent `UpdatePageMappingsX` unmaps succeed with ZERO `overlapping_pin`
    //    and ZERO `wait_idle()`!
    let straddle_view = D3D12_VERTEX_BUFFER_VIEW {
        buffer_location: (arena_va + ALLOCATION_GRANULARITY - 0x40) as u64,
        size_in_bytes: 0x80,
        stride_in_bytes: 16,
    };
    unsafe {
        let xvt = &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl);
        (xvt.ia_set_vertex_buffers)(cl_ptr, 0, 1, &straddle_view);
    }
    assert_eq!(
        spy_host
            .created_buffers
            .load(std::sync::atomic::Ordering::Relaxed),
        1,
        "non-contiguous multi-page span must fall back cleanly to transient-pinned GuestVaSync"
    );
    assert_eq!(spy_host.imports.lock().unwrap().len(), 1);

    // 4. Unmapping page 0 and page 2 succeeds with S_OK (0 overlapping_pin) AND ZERO `wait_idle()`
    //    because `backing_va` owns the sole slab!
    let unmap_p0 = [D3D12XboxPageMappingRange {
        op: XBOX_PAGE_MAPPING_OP_UNMAP,
        phys_page_index: 0,
        num_pages: 1,
    }];
    let region_unmap_p0 = [D3D12XboxPageMappingRegion {
        va: arena_va as u64,
        num_ranges: 1,
        _pad: 0,
        p_ranges: unmap_p0.as_ptr(),
    }];
    let waits_before = spy_host
        .wait_idle_calls
        .load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(
        unsafe { slot31(queue_ptr, 1, region_unmap_p0.as_ptr(), 0, 0, 0) },
        S_OK
    );
    assert_eq!(
        spy_host
            .wait_idle_calls
            .load(std::sync::atomic::Ordering::Relaxed),
        waits_before
    );
    assert!(
        dev.state
            .buffer_addrs
            .resolve((arena_va + ALLOCATION_GRANULARITY + 0x100) as u64)
            .is_some()
    );

    let unmap_p2 = [D3D12XboxPageMappingRange {
        op: XBOX_PAGE_MAPPING_OP_UNMAP,
        phys_page_index: 0,
        num_pages: 1,
    }];
    let region_unmap_p2 = [D3D12XboxPageMappingRegion {
        va: (arena_va + 2 * ALLOCATION_GRANULARITY) as u64,
        num_ranges: 1,
        _pad: 0,
        p_ranges: unmap_p2.as_ptr(),
    }];
    assert_eq!(
        unsafe { slot31(queue_ptr, 1, region_unmap_p2.as_ptr(), 0, 0, 0) },
        S_OK
    );
    assert_eq!(
        spy_host
            .wait_idle_calls
            .load(std::sync::atomic::Ordering::Relaxed),
        waits_before,
        "unmapping aliased sparse pages must never trigger wait_idle() eviction"
    );
    // Page 2 is unmapped (`None`), while page 1 STILL resolves zero-copy to `backing[1]`!
    assert_eq!(
        dev.state
            .buffer_addrs
            .resolve((arena_va + 2 * ALLOCATION_GRANULARITY + 0x400) as u64),
        None
    );
    assert_eq!(
        dev.state
            .buffer_addrs
            .resolve((arena_va + ALLOCATION_GRANULARITY + 0x100) as u64),
        Some((
            p1_buf,
            (ALLOCATION_GRANULARITY + 0x100) as u64,
            ((PAGES - 1) * ALLOCATION_GRANULARITY - 0x100) as u64
        ))
    );

    // 5. Concurrent `UpdatePageMappingsX` remap loop vs `UmaAutoImporter` lookup loop:
    //    never deadlocks and never triggers `overlapping_pin`!
    let cl = unsafe { &*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList) };
    let uma_for_thread = Arc::clone(
        cl.state
            .uma_importer
            .as_ref()
            .expect("Xbox command list must hold shared UmaAutoImporter"),
    );
    let stop_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_r = Arc::clone(&stop_flag);
    let target_va = (arena_va + 0x80) as u64;
    let worker = std::thread::spawn(move || {
        let mut ok_hits = 0usize;
        while !stop_r.load(std::sync::atomic::Ordering::Acquire) {
            if uma_for_thread
                .resolve_or_auto_import_buffer(target_va, 256)
                .is_ok()
            {
                ok_hits += 1;
            }
        }
        ok_hits
    });
    for iter in 0..40u32 {
        let pfn_idx = if iter % 2 == 0 { 0 } else { 4 };
        let map_range = [D3D12XboxPageMappingRange {
            op: XBOX_PAGE_MAPPING_OP_MAP,
            phys_page_index: pfn_idx,
            num_pages: 1,
        }];
        let map_region = [D3D12XboxPageMappingRegion {
            va: arena_va as u64,
            num_ranges: 1,
            _pad: 0,
            p_ranges: map_range.as_ptr(),
        }];
        assert_eq!(
            unsafe {
                slot31(
                    queue_ptr,
                    1,
                    map_region.as_ptr(),
                    backing_va as u64,
                    PAGES as u32,
                    0,
                )
            },
            S_OK,
            "concurrent UpdatePageMappingsX Map must never hit overlapping_pin (iter {iter})"
        );
        if iter % 5 == 0 {
            assert_eq!(
                unsafe { slot31(queue_ptr, 1, region_unmap_p0.as_ptr(), 0, 0, 0) },
                S_OK,
                "concurrent UpdatePageMappingsX Unmap must never hit overlapping_pin (iter {iter})"
            );
        }
    }
    stop_flag.store(true, std::sync::atomic::Ordering::Release);
    let _hits = worker.join().unwrap();

    // Post-join remap and unmap must succeed with S_OK so a permanently leaked pin still fails
    // this test even after concurrent contention ends.
    let post_join_map_range = [D3D12XboxPageMappingRange {
        op: XBOX_PAGE_MAPPING_OP_MAP,
        phys_page_index: 2,
        num_pages: 1,
    }];
    let post_join_map_region = [D3D12XboxPageMappingRegion {
        va: arena_va as u64,
        num_ranges: 1,
        _pad: 0,
        p_ranges: post_join_map_range.as_ptr(),
    }];
    assert_eq!(
        unsafe {
            slot31(
                queue_ptr,
                1,
                post_join_map_region.as_ptr(),
                backing_va as u64,
                PAGES as u32,
                0,
            )
        },
        S_OK,
        "post-join UpdatePageMappingsX Map must succeed with no leaked pin"
    );
    assert_eq!(
        unsafe { slot31(queue_ptr, 1, region_unmap_p0.as_ptr(), 0, 0, 0) },
        S_OK,
        "post-join UpdatePageMappingsX Unmap must succeed with no leaked pin"
    );

    unsafe {
        let cl_rel = (*(*(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl)))
            .unknown
            .release;
        let q_rel = (*(*queue_ptr.cast::<ID3D12CommandQueue>()).vtbl)
            .unknown
            .release;
        let dev_rel = (*(*dev_ptr.cast::<ID3D12Device>()).vtbl).unknown.release;
        cl_rel(cl_ptr);
        q_rel(queue_ptr);
        dev_rel(dev_ptr);
    }
    assert!(kernel.virtual_free(arena_va, 0, MEM_RELEASE));
    assert!(kernel.virtual_free(backing_va, 0, MEM_RELEASE));
    assert_eq!(unsafe { free_phys(PAGES, pfns.as_ptr()) }, 1);
}

#[test]
fn xbox_update_page_mappings_permanent_pin_exhausts_retry_and_fails_closed() {
    use gantry_host_api::mock::MockHost;
    use nyxia_d3d12::com::{E_FAIL, GUID, IID_ID3D12COMMAND_QUEUE, S_OK};
    use nyxia_d3d12::device::ID3D12Device;
    use nyxia_d3d12::queue::{
        D3D12XboxPageMappingRange, D3D12XboxPageMappingRegion, ID3D12CommandQueue,
        XBOX_PAGE_MAPPING_OP_MAP, XBOX_PAGE_MAPPING_OP_UNMAP,
        XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX,
    };
    use nyxia_d3d12::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC};
    use nyxia_d3d12::{FrameSink, win64_d3d12_xbox_create_device};
    use nyxia_hle::exports::ExportRegistry;
    use nyxia_hle::kernel::MEM_RELEASE;
    use nyxia_hle::{ImportSymbol, KernelContext, kernel::MEM_PHYSICAL, register_gamecore_exports};
    use nyxia_os::{ALLOCATION_GRANULARITY, default_clock, default_memory};
    use nyxia_vfs::{LooseDirVfs, TitleVfs};

    const PAGES: usize = 2;
    let dir = TempDir::new("phys-permanent-pin-fail-closed").unwrap();
    let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(dir.path()).unwrap());
    let kernel = KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()));
    let _kg = KernelContext::enter(&kernel);

    let mut reg = ExportRegistry::new();
    register_gamecore_exports(&mut reg);
    let resolve_xmem = |name: &str| -> usize {
        reg.resolve(
            "xmem.dll",
            &ImportSymbol::Name {
                hint: 0,
                name: name.to_owned(),
            },
        )
        .unwrap_or_else(|| panic!("missing xmem export {name}"))
    };
    let alloc_phys: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(u32, *mut u64, *mut u64) -> i32) =
        unsafe { std::mem::transmute(resolve_xmem("XMemAllocatePhysicalPages")) };
    let map_phys: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, usize, *const u64) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve_xmem("XMemMapPhysicalPages")) };
    let free_phys: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, *const u64) -> i32) =
        unsafe { std::mem::transmute(resolve_xmem("XMemFreePhysicalPages")) };

    let mut num_pages = PAGES as u64;
    let mut pfns = [0u64; PAGES];
    assert_eq!(
        unsafe { alloc_phys(0, &mut num_pages, pfns.as_mut_ptr()) },
        1
    );

    let backing_va =
        kernel.virtual_alloc_physical(0, PAGES * ALLOCATION_GRANULARITY, MEM_PHYSICAL as u64);
    let arena_va = kernel.virtual_alloc_physical(0, ALLOCATION_GRANULARITY, MEM_PHYSICAL as u64);
    assert!(backing_va != 0 && arena_va != 0);
    assert_eq!(
        unsafe { map_phys(backing_va as *mut c_void, PAGES, pfns.as_ptr()) } as usize,
        backing_va
    );

    let d3d_ctx = build_d3d12_runtime_context(
        Arc::new(MockHost::new()) as Arc<dyn HostGpu>,
        Arc::new(FrameSink::new()),
        None,
        &kernel,
    );
    let _d3d_guard = d3d_ctx.enter();

    let dev_iid_bytes: [u8; 16] = unsafe {
        std::ptr::read(std::ptr::from_ref::<GUID>(&nyxia_d3d12::com::IID_ID3D12DEVICE).cast())
    };
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &dev_iid_bytes,
                &mut dev_ptr,
            )
        },
        S_OK
    );
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };

    let q_desc = D3D12_COMMAND_QUEUE_DESC {
        ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
        priority: 0,
        flags: 0,
        node_mask: 0,
    };
    let mut queue_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_command_queue)(
                dev_ptr,
                &q_desc,
                &IID_ID3D12COMMAND_QUEUE,
                &mut queue_ptr,
            )
        },
        S_OK
    );
    let queue = unsafe { &*(queue_ptr as *const ID3D12CommandQueue) };
    let slot31 = unsafe {
        (*queue.vtbl).xbox_discovery.slots[XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX]
            .update_page_mappings_x
    };

    let map_p0_range = [D3D12XboxPageMappingRange {
        op: XBOX_PAGE_MAPPING_OP_MAP,
        phys_page_index: 0,
        num_pages: 1,
    }];
    let map_p0_region = [D3D12XboxPageMappingRegion {
        va: arena_va as u64,
        num_ranges: 1,
        _pad: 0,
        p_ranges: map_p0_range.as_ptr(),
    }];
    assert_eq!(
        unsafe {
            slot31(
                queue_ptr,
                1,
                map_p0_region.as_ptr(),
                backing_va as u64,
                PAGES as u32,
                0,
            )
        },
        S_OK
    );

    // Hold a genuine retained non-evictable pin over `arena_va`: slot 31 must exhaust its
    // bounded retry loop and fail closed with E_FAIL on both Map and Unmap.
    let permanent_pin = kernel
        .pin_virtual_range(arena_va, ALLOCATION_GRANULARITY)
        .expect("mapped MEM_PHYSICAL page must be pinnable");

    let map_p1_range = [D3D12XboxPageMappingRange {
        op: XBOX_PAGE_MAPPING_OP_MAP,
        phys_page_index: 1,
        num_pages: 1,
    }];
    let map_p1_region = [D3D12XboxPageMappingRegion {
        va: arena_va as u64,
        num_ranges: 1,
        _pad: 0,
        p_ranges: map_p1_range.as_ptr(),
    }];
    let unmap_range = [D3D12XboxPageMappingRange {
        op: XBOX_PAGE_MAPPING_OP_UNMAP,
        phys_page_index: 0,
        num_pages: 1,
    }];
    let unmap_region = [D3D12XboxPageMappingRegion {
        va: arena_va as u64,
        num_ranges: 1,
        _pad: 0,
        p_ranges: unmap_range.as_ptr(),
    }];
    assert_eq!(
        unsafe {
            slot31(
                queue_ptr,
                1,
                map_p1_region.as_ptr(),
                backing_va as u64,
                PAGES as u32,
                0,
            )
        },
        E_FAIL,
        "retained permanent pin must fail closed on Map after exhausting retry bound"
    );
    assert_eq!(
        unsafe { slot31(queue_ptr, 1, unmap_region.as_ptr(), 0, 0, 0) },
        E_FAIL,
        "retained permanent pin must fail closed on Unmap after exhausting retry bound"
    );

    // Once the permanent pin is released, remapping and unmapping succeed normally.
    drop(permanent_pin);
    assert_eq!(
        unsafe {
            slot31(
                queue_ptr,
                1,
                map_p1_region.as_ptr(),
                backing_va as u64,
                PAGES as u32,
                0,
            )
        },
        S_OK
    );
    assert_eq!(
        unsafe { slot31(queue_ptr, 1, unmap_region.as_ptr(), 0, 0, 0) },
        S_OK
    );

    unsafe {
        let q_rel = (*(*queue_ptr.cast::<ID3D12CommandQueue>()).vtbl)
            .unknown
            .release;
        let dev_rel = (*(*dev_ptr.cast::<ID3D12Device>()).vtbl).unknown.release;
        q_rel(queue_ptr);
        dev_rel(dev_ptr);
    }
    assert!(kernel.virtual_free(arena_va, 0, MEM_RELEASE));
    assert!(kernel.virtual_free(backing_va, 0, MEM_RELEASE));
    assert_eq!(unsafe { free_phys(PAGES, pfns.as_ptr()) }, 1);
}

#[test]
fn tracked_presenter_host_forwards_timestamp_query_methods() {
    use gantry_host_api::command::CommandListKind;
    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::query::{QueryHeapDesc, QueryKind, QueryRange};
    use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
    use gantry_host_api::{GpuResult, QueryHeapId};

    struct TimestampSpyHost {
        mock: MockHost,
        features: Features,
        created: AtomicU32,
        destroyed: AtomicU32,
        reset: AtomicU32,
        wrote: AtomicU32,
        resolved: AtomicU32,
    }

    impl TimestampSpyHost {
        fn new() -> Arc<Self> {
            let mut features = Features::default();
            features.timestamps = true;
            features.timestamp_frequency = 1_000_000_000;
            Arc::new(Self {
                mock: MockHost::new(),
                features,
                created: AtomicU32::new(0),
                destroyed: AtomicU32::new(0),
                reset: AtomicU32::new(0),
                wrote: AtomicU32::new(0),
                resolved: AtomicU32::new(0),
            })
        }
    }

    impl HostGpu for TimestampSpyHost {
        fn adapter_info(&self) -> &AdapterInfo {
            self.mock.adapter_info()
        }
        fn device_info(&self) -> DeviceInfo {
            self.mock.device_info()
        }
        fn features(&self) -> &Features {
            &self.features
        }
        fn memory_budget_usage(&self) -> Option<gantry_host_api::device::MemoryBudgetUsage> {
            Some(gantry_host_api::device::MemoryBudgetUsage {
                device_local_usage: 64 * 1024 * 1024,
                device_local_budget: 4 * 1024 * 1024 * 1024,
            })
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<gantry_host_api::BufferId> {
            self.mock.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: gantry_host_api::BufferId) {
            self.mock.destroy_buffer(buffer);
        }
        fn buffer_desc(&self, buffer: gantry_host_api::BufferId) -> GpuResult<BufferDesc> {
            self.mock.buffer_desc(buffer)
        }
        fn buffer_address(&self, buffer: gantry_host_api::BufferId) -> GpuResult<u64> {
            self.mock.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: gantry_host_api::BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
            self.mock.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
            self.mock.unmap_buffer(range);
        }
        fn create_texture(
            &self,
            desc: &gantry_host_api::resource::TextureDesc,
        ) -> GpuResult<gantry_host_api::TextureId> {
            self.mock.create_texture(desc)
        }
        fn destroy_texture(&self, texture: gantry_host_api::TextureId) {
            self.mock.destroy_texture(texture);
        }
        fn texture_desc(
            &self,
            texture: gantry_host_api::TextureId,
        ) -> GpuResult<gantry_host_api::resource::TextureDesc> {
            self.mock.texture_desc(texture)
        }
        fn create_texture_view(
            &self,
            desc: &gantry_host_api::resource::TextureViewDesc,
        ) -> GpuResult<gantry_host_api::TextureViewId> {
            self.mock.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: gantry_host_api::TextureViewId) {
            self.mock.destroy_texture_view(view);
        }
        fn create_descriptor_heap(
            &self,
            desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
        ) -> GpuResult<gantry_host_api::DescriptorHeapId> {
            self.mock.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, heap: gantry_host_api::DescriptorHeapId) {
            self.mock.destroy_descriptor_heap(heap);
        }
        fn write_descriptors(
            &self,
            heap: gantry_host_api::DescriptorHeapId,
            first: u32,
            descriptors: &[gantry_host_api::descriptor::Descriptor],
        ) -> GpuResult<()> {
            self.mock.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(
            &self,
            copies: &[gantry_host_api::descriptor::DescriptorCopy],
        ) -> GpuResult<()> {
            self.mock.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
            self.mock.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
        ) -> GpuResult<gantry_host_api::RootSignatureId> {
            self.mock.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, signature: gantry_host_api::RootSignatureId) {
            self.mock.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
        ) -> GpuResult<gantry_host_api::GraphicsPipelineId> {
            self.mock.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: gantry_host_api::GraphicsPipelineId) {
            self.mock.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
        ) -> GpuResult<gantry_host_api::ComputePipelineId> {
            self.mock.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: gantry_host_api::ComputePipelineId) {
            self.mock.destroy_compute_pipeline(pipeline);
        }
        fn create_command_list(
            &self,
            kind: CommandListKind,
        ) -> GpuResult<gantry_host_api::CommandListId> {
            self.mock.create_command_list(kind)
        }
        fn destroy_command_list(&self, list: gantry_host_api::CommandListId) {
            self.mock.destroy_command_list(list);
        }
        fn begin_command_list(&self, list: gantry_host_api::CommandListId) -> GpuResult<()> {
            self.mock.begin_command_list(list)
        }
        fn end_command_list(&self, list: gantry_host_api::CommandListId) -> GpuResult<()> {
            self.mock.end_command_list(list)
        }
        fn reset_command_list(&self, list: gantry_host_api::CommandListId) -> GpuResult<()> {
            self.mock.reset_command_list(list)
        }
        fn barriers(
            &self,
            list: gantry_host_api::CommandListId,
            barriers: &[gantry_host_api::command::Barrier],
        ) -> GpuResult<()> {
            self.mock.barriers(list, barriers)
        }
        fn copy_buffer(
            &self,
            list: gantry_host_api::CommandListId,
            copy: &gantry_host_api::command::BufferCopy,
        ) -> GpuResult<()> {
            self.mock.copy_buffer(list, copy)
        }
        fn copy_texture(
            &self,
            list: gantry_host_api::CommandListId,
            copy: &gantry_host_api::command::TextureCopy,
        ) -> GpuResult<()> {
            self.mock.copy_texture(list, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            list: gantry_host_api::CommandListId,
            copy: &gantry_host_api::command::BufferTextureCopy,
        ) -> GpuResult<()> {
            self.mock.copy_buffer_to_texture(list, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            list: gantry_host_api::CommandListId,
            copy: &gantry_host_api::command::BufferTextureCopy,
        ) -> GpuResult<()> {
            self.mock.copy_texture_to_buffer(list, copy)
        }
        fn clear_render_target(
            &self,
            list: gantry_host_api::CommandListId,
            view: gantry_host_api::TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.mock.clear_render_target(list, view, color)
        }
        fn clear_depth_stencil(
            &self,
            list: gantry_host_api::CommandListId,
            view: gantry_host_api::TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.mock.clear_depth_stencil(list, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            list: gantry_host_api::CommandListId,
            desc: &gantry_host_api::command::RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.mock.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: gantry_host_api::CommandListId) -> GpuResult<()> {
            self.mock.end_render_pass(list)
        }
        fn set_viewports(
            &self,
            list: gantry_host_api::CommandListId,
            viewports: &[gantry_host_api::command::Viewport],
        ) -> GpuResult<()> {
            self.mock.set_viewports(list, viewports)
        }
        fn set_scissors(
            &self,
            list: gantry_host_api::CommandListId,
            scissors: &[gantry_host_api::command::ScissorRect],
        ) -> GpuResult<()> {
            self.mock.set_scissors(list, scissors)
        }
        fn bind_graphics_pipeline(
            &self,
            list: gantry_host_api::CommandListId,
            pipeline: gantry_host_api::GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.mock.bind_graphics_pipeline(list, pipeline)
        }
        fn bind_compute_pipeline(
            &self,
            list: gantry_host_api::CommandListId,
            pipeline: gantry_host_api::ComputePipelineId,
        ) -> GpuResult<()> {
            self.mock.bind_compute_pipeline(list, pipeline)
        }
        fn set_root_constants(
            &self,
            list: gantry_host_api::CommandListId,
            constants: gantry_host_api::command::RootConstants<'_>,
        ) -> GpuResult<()> {
            self.mock.set_root_constants(list, constants)
        }
        fn set_root_descriptor(
            &self,
            list: gantry_host_api::CommandListId,
            descriptor: gantry_host_api::command::RootDescriptor,
        ) -> GpuResult<()> {
            self.mock.set_root_descriptor(list, descriptor)
        }
        fn set_descriptor_table(
            &self,
            list: gantry_host_api::CommandListId,
            table: gantry_host_api::command::DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.mock.set_descriptor_table(list, table)
        }
        fn set_vertex_buffers(
            &self,
            list: gantry_host_api::CommandListId,
            first_slot: u32,
            views: &[gantry_host_api::command::VertexBufferView],
        ) -> GpuResult<()> {
            self.mock.set_vertex_buffers(list, first_slot, views)
        }
        fn set_index_buffer(
            &self,
            list: gantry_host_api::CommandListId,
            view: gantry_host_api::command::IndexBufferView,
        ) -> GpuResult<()> {
            self.mock.set_index_buffer(list, view)
        }
        fn draw(
            &self,
            list: gantry_host_api::CommandListId,
            args: gantry_host_api::command::DrawArgs,
        ) -> GpuResult<()> {
            self.mock.draw(list, args)
        }
        fn draw_indexed(
            &self,
            list: gantry_host_api::CommandListId,
            args: gantry_host_api::command::DrawIndexedArgs,
        ) -> GpuResult<()> {
            self.mock.draw_indexed(list, args)
        }
        fn dispatch(
            &self,
            list: gantry_host_api::CommandListId,
            args: gantry_host_api::command::DispatchArgs,
        ) -> GpuResult<()> {
            self.mock.dispatch(list, args)
        }
        fn create_fence(&self, initial_value: u64) -> GpuResult<gantry_host_api::FenceId> {
            self.mock.create_fence(initial_value)
        }
        fn destroy_fence(&self, fence: gantry_host_api::FenceId) {
            self.mock.destroy_fence(fence);
        }
        fn fence_value(&self, fence: gantry_host_api::FenceId) -> GpuResult<u64> {
            self.mock.fence_value(fence)
        }
        fn submit(&self, desc: &gantry_host_api::command::SubmitDesc<'_>) -> GpuResult<()> {
            self.mock.submit(desc)
        }
        fn wait_fence(
            &self,
            fence: gantry_host_api::FenceId,
            value: u64,
            timeout_ns: Option<u64>,
        ) -> GpuResult<()> {
            self.mock.wait_fence(fence, value, timeout_ns)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.mock.wait_idle()
        }
        fn create_swapchain(
            &self,
            desc: &gantry_host_api::swapchain::SwapchainDesc,
        ) -> GpuResult<gantry_host_api::SwapchainId> {
            self.mock.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
            self.mock.destroy_swapchain(swapchain);
        }
        fn swapchain_info(
            &self,
            swapchain: gantry_host_api::SwapchainId,
        ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.mock.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
            self.mock.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            image: gantry_host_api::swapchain::AcquiredImage,
        ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
            self.mock.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.mock.resize_swapchain(swapchain, width, height)
        }
        fn create_query_heap(&self, _desc: &QueryHeapDesc) -> GpuResult<QueryHeapId> {
            self.created.fetch_add(1, Ordering::AcqRel);
            Ok(QueryHeapId::new(1, 0))
        }
        fn destroy_query_heap(&self, _heap: QueryHeapId) {
            self.destroyed.fetch_add(1, Ordering::AcqRel);
        }
        fn reset_queries(
            &self,
            _list: gantry_host_api::CommandListId,
            _range: QueryRange,
        ) -> GpuResult<()> {
            self.reset.fetch_add(1, Ordering::AcqRel);
            Ok(())
        }
        fn write_timestamp(
            &self,
            _list: gantry_host_api::CommandListId,
            _heap: QueryHeapId,
            _index: u32,
        ) -> GpuResult<()> {
            self.wrote.fetch_add(1, Ordering::AcqRel);
            Ok(())
        }
        fn resolve_queries(
            &self,
            _list: gantry_host_api::CommandListId,
            _range: QueryRange,
            _destination: u64,
        ) -> GpuResult<()> {
            self.resolved.fetch_add(1, Ordering::AcqRel);
            Ok(())
        }
    }

    let spy = TimestampSpyHost::new();
    let session_host = Arc::new(SessionHostGpu::new(Arc::clone(&spy) as Arc<dyn HostGpu>));
    let dropped = Arc::new(AtomicBool::new(false));
    let tracked = TrackedPresenterHost {
        inner: session_host,
        dropped: Arc::clone(&dropped),
    };
    assert_eq!(
        tracked.memory_budget_usage(),
        Some(gantry_host_api::device::MemoryBudgetUsage {
            device_local_usage: 64 * 1024 * 1024,
            device_local_budget: 4 * 1024 * 1024 * 1024,
        })
    );

    let heap = tracked
        .create_query_heap(&QueryHeapDesc::new(QueryKind::Timestamp, 2))
        .expect("create_query_heap forwarded");
    let cmd = tracked
        .create_command_list(CommandListKind::Graphics)
        .expect("cmd list");
    let buf = tracked
        .create_buffer(
            &BufferDesc::new(
                16,
                BufferUsage {
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Readback),
        )
        .expect("readback buf");
    let addr = tracked.buffer_address(buf).expect("addr");
    tracked
        .reset_queries(cmd, QueryRange::new(heap, 0, 2))
        .expect("reset");
    tracked.write_timestamp(cmd, heap, 0).expect("ts 0");
    tracked.write_timestamp(cmd, heap, 1).expect("ts 1");
    tracked
        .resolve_queries(cmd, QueryRange::new(heap, 0, 2), addr)
        .expect("resolve");
    tracked.destroy_query_heap(heap);
    tracked.destroy_buffer(buf);
    tracked.destroy_command_list(cmd);
    assert!(tracked.inner.shutdown());
    assert_eq!(tracked.memory_budget_usage(), None);
    drop(tracked);

    assert!(dropped.load(Ordering::Acquire));
    assert_eq!(spy.created.load(Ordering::Acquire), 1);
    assert_eq!(spy.reset.load(Ordering::Acquire), 1);
    assert_eq!(spy.wrote.load(Ordering::Acquire), 2);
    assert_eq!(spy.resolved.load(Ordering::Acquire), 1);
    assert_eq!(spy.destroyed.load(Ordering::Acquire), 1);
}

#[test]
fn tracked_presenter_host_forwards_global_barriers() {
    use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};

    let mock = gantry_host_api::mock::MockHost::new();
    let mut features = *mock.features();
    features.global_barriers = true;
    let events = Arc::new(Mutex::new(Vec::new()));
    let host: Arc<dyn HostGpu> = Arc::new(CountingMockHost {
        inner: mock,
        features_override: Some(features),
        device_memory_budget_override: None,
        memory_budget_usage_override: None,
        wait_idle_calls: Arc::new(AtomicUsize::new(0)),
        events: Arc::clone(&events),
        write_descriptor_runs_calls: Arc::new(Mutex::new(Vec::new())),
        dropped: Arc::new(AtomicBool::new(false)),
    });
    let tracked = TrackedPresenterHost {
        inner: Arc::new(SessionHostGpu::new(host)),
        dropped: Arc::new(AtomicBool::new(false)),
    };
    assert!(tracked.features().global_barriers);

    let cmd = tracked
        .create_command_list(gantry_host_api::command::CommandListKind::Graphics)
        .expect("cmd list");
    let barrier = GlobalBarrier::new(
        SyncStages::COPY,
        MemoryAccess::COPY_WRITE,
        SyncStages::COPY,
        MemoryAccess::COPY_WRITE,
    );
    assert_eq!(tracked.global_barriers(cmd, &[barrier]), Ok(()));
    assert!(events.lock().unwrap().contains(&"global_barriers"));
    assert!(tracked.inner.shutdown());
}

/// The presenter only ever sees `TrackedPresenterHost`, which reports the inner host's features.
/// A `HostGpu` method it does not forward gets the trait's refusing default, so it must forward
/// every method `SessionHostGpu` implements, used by the presenter today or not.
#[test]
fn tracked_presenter_host_forwards_every_method_of_the_session_host() {
    fn methods(source: &str, implementation: &str) -> std::collections::BTreeSet<String> {
        let body = source
            .split_once(implementation)
            .expect("implementation")
            .1
            .replace('\r', "");
        // The impl block ends at the first closing brace in column one.
        let body = body.split("\n}\n").next().expect("end of the impl");
        body.lines()
            .filter_map(|line| {
                let line = line.strip_prefix("    ")?;
                let line = line.strip_prefix("unsafe ").unwrap_or(line);
                let name = line.strip_prefix("fn ")?;
                name.split(['(', '<']).next().map(str::to_string)
            })
            .collect()
    }
    let session = methods(
        include_str!("../../../../nyxia-d3d12/src/session_host/host_gpu_impl.rs"),
        "impl HostGpu for SessionHostGpu",
    );
    let wrapper = methods(
        include_str!("../context.rs"),
        "impl HostGpu for TrackedPresenterHost",
    );
    for known in [
        "features",
        "global_barriers",
        "import_host_buffer",
        "submit",
    ] {
        assert!(session.contains(known), "parser lost `{known}`");
    }
    let missing: Vec<_> = session.difference(&wrapper).collect();
    assert!(
        missing.is_empty(),
        "TrackedPresenterHost does not forward {missing:?}"
    );
}

#[test]
fn tracked_presenter_host_forwards_signal_fence_and_fails_closed_after_shutdown() {
    let mock = Arc::new(gantry_host_api::mock::MockHost::new());
    let session_host = Arc::new(SessionHostGpu::new(Arc::clone(&mock) as Arc<dyn HostGpu>));
    let dropped = Arc::new(AtomicBool::new(false));
    let tracked = TrackedPresenterHost {
        inner: session_host,
        dropped: Arc::clone(&dropped),
    };

    let fence = tracked.create_fence(0).expect("create fence");
    assert_eq!(tracked.signal_fence(fence, 17), Ok(()));
    assert_eq!(mock.fence_value(fence), Ok(17));

    assert!(tracked.inner.shutdown());
    assert_eq!(
        tracked.signal_fence(fence, 25),
        Err(gantry_host_api::GpuError::DeviceLost)
    );
    assert_eq!(mock.fence_value(fence), Ok(17));
    drop(tracked);
    assert!(dropped.load(Ordering::Acquire));
}

#[test]
fn tracked_presenter_host_forwards_write_descriptor_runs_and_fails_closed_after_shutdown() {
    use gantry_host_api::descriptor::{BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind};
    use gantry_host_api::resource::{BufferDesc, BufferUsage};

    let mock = Arc::new(CountingMockHost {
        inner: gantry_host_api::mock::MockHost::new(),
        features_override: None,
        device_memory_budget_override: None,
        memory_budget_usage_override: None,
        wait_idle_calls: Arc::new(AtomicUsize::new(0)),
        events: Arc::new(Mutex::new(Vec::new())),
        write_descriptor_runs_calls: Arc::new(Mutex::new(Vec::new())),
        dropped: Arc::new(AtomicBool::new(false)),
    });
    let calls = Arc::clone(&mock.write_descriptor_runs_calls);
    let session_host = Arc::new(SessionHostGpu::new(Arc::clone(&mock) as Arc<dyn HostGpu>));
    let dropped = Arc::new(AtomicBool::new(false));
    let tracked = TrackedPresenterHost {
        inner: session_host,
        dropped: Arc::clone(&dropped),
    };

    let heap = tracked
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            16,
        ))
        .expect("heap");
    let buffer = tracked
        .create_buffer(&BufferDesc::new(256, BufferUsage::CONSTANT))
        .expect("buffer");
    let address = tracked.buffer_address(buffer).expect("address");
    let d = Descriptor::Buffer(BufferView::raw(address, 16));
    let runs: [(u32, &[Descriptor]); 2] = [(0, &[d, d]), (7, &[d])];
    assert_eq!(tracked.write_descriptor_runs(heap, &runs), Ok(()));
    assert_eq!(*calls.lock().unwrap(), vec![(heap, vec![(0, 2), (7, 1)])]);

    assert!(tracked.inner.shutdown());
    assert_eq!(
        tracked.write_descriptor_runs(heap, &runs),
        Err(gantry_host_api::GpuError::DeviceLost)
    );
    assert_eq!(calls.lock().unwrap().len(), 1);
    drop(tracked);
    assert!(dropped.load(Ordering::Acquire));
}

pub(crate) fn empty_test_launch_session() -> LaunchSession {
    LaunchSession {
        title_name: "HUD Telemetry Test".to_string(),
        locked_save_slot_id: None,
        frame_sink: Arc::new(FrameSink::new()),
        input_target: Arc::new(Mutex::new(None)),
        logs: Arc::new(Mutex::new(Vec::new())),
        state: Arc::new(Mutex::new(RuntimeState::Stopped)),
        validation_errors: Arc::new(AtomicUsize::new(0)),
        frame_cap: Arc::new(AtomicU8::new(frame_cap_to_u8(FrameCapMode::Fps60))),
        demo3d_settings: None,
        bench_settings: None,
        bench_paused: None,
        audio_muted: Arc::new(AtomicBool::new(false)),
        audio_volume: Arc::new(AtomicU32::new(1.0f32.to_bits())),
        session_host: Arc::new(Mutex::new(None)),
        kernel: Arc::new(Mutex::new(None)),
        shader_cache: Arc::new(Mutex::new(None)),
        rebar_allocator: Arc::new(Mutex::new(None)),
        cache_savers: CacheSaverSlots::new(),
        telemetry: Arc::new(Mutex::new(LaunchSessionTelemetry::default())),
        native_presenter: Arc::new(Mutex::new(None)),
        native_presenter_dropped: Arc::new(AtomicBool::new(true)),
        native_presenter_attached: Arc::new(AtomicBool::new(false)),
        native_present_fallback: Arc::new(Mutex::new(None)),
        native_teardown_done: Arc::new(AtomicBool::new(false)),
        presence_title: Arc::new(Mutex::new(None)),
        capture_first_nonblack: false,
        stop_initiated: AtomicBool::new(false),
        stop_reason: None,
        session_started_at: Instant::now(),
        session_started_at_unix: 0,
        timeline: Arc::new(crate::boot_summary::TimeToFirst3dTracker::new(
            Instant::now(),
            None,
        )),
        startup_barrier_recorded: AtomicBool::new(false),
        baseline_dstorage_phase_timers: nyxia_hle::dstorage::DStoragePhaseTimersSnapshot::default(),
        baseline_d3d12_phase_timers: nyxia_d3d12::trace::D3d12PhaseTimersSnapshot::default(),
        high_res_timer: None,
        audio_stream: None,
        join_handle: None,
    }
}

#[test]
fn launch_session_vram_accessors_forward_live_fallback_and_revocation() {
    use gantry_host_api::device::MemoryBudgetUsage;

    let session = empty_test_launch_session();
    assert_eq!(session.memory_budget_usage(), None);
    assert_eq!(session.device_memory_budget(), None);

    // Live VK_EXT_memory_budget + non-zero DeviceInfo fallback
    let expected_live = MemoryBudgetUsage {
        device_local_usage: 512 * 1024 * 1024,
        device_local_budget: 8 * 1024 * 1024 * 1024,
    };
    let live_host = Arc::new(SessionHostGpu::new(
        CountingMockHost::create_with_memory_telemetry(4 * 1024 * 1024 * 1024, Some(expected_live)),
    ));
    *session.session_host.lock().unwrap() = Some(Arc::clone(&live_host));
    assert_eq!(session.memory_budget_usage(), Some(expected_live));
    assert_eq!(session.device_memory_budget(), Some(4 * 1024 * 1024 * 1024));

    // Revoking SessionHostGpu makes live memory_budget_usage return None while cached
    // DeviceInfo::memory_budget stays safe and non-panicking.
    assert!(live_host.shutdown());
    assert_eq!(session.memory_budget_usage(), None);
    assert_eq!(session.device_memory_budget(), Some(4 * 1024 * 1024 * 1024));

    // Host without live budget and with zero static DeviceInfo budget -> both None.
    let zero_host = Arc::new(SessionHostGpu::new(
        CountingMockHost::create_with_memory_telemetry(0, None),
    ));
    *session.session_host.lock().unwrap() = Some(zero_host);
    assert_eq!(session.memory_budget_usage(), None);
    assert_eq!(session.device_memory_budget(), None);
}

#[test]
fn launch_session_guest_faults_reads_live_kernel_and_preserves_teardown_count() {
    let tmp = TempDir::new("guest-faults-accessor").unwrap();
    let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(tmp.path()).unwrap());
    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn HostClock> = Arc::from(default_clock());
    let kernel = KernelContext::new(vfs, mem, clock);

    let session = empty_test_launch_session();
    assert_eq!(session.guest_faults(), None);

    *session.kernel.lock().unwrap() = Some(Arc::downgrade(&kernel));
    assert_eq!(session.guest_faults(), Some(0));

    // Weak reference on LaunchSession must not keep KernelContext alive.
    let weak_check = Arc::downgrade(&kernel);
    drop(kernel);
    assert!(weak_check.upgrade().is_none());
    assert_eq!(session.guest_faults(), None);

    // Recorded teardown count in telemetry is preserved after KernelContext drops.
    session.telemetry.lock().unwrap().worker_fault_count = Some(3);
    assert_eq!(session.guest_faults(), Some(3));
}

#[test]
fn launch_session_gpu_frame_ms_returns_none_when_detached_or_unsupported() {
    let session = empty_test_launch_session();
    assert_eq!(session.gpu_frame_ms(), None);

    // Attached presenter on a host with single_plane_swapchain=true and timestamps=false -> None.
    let (mock_host, _events) = CountingMockHost::create_with_swapchain();
    let session_host = Arc::new(SessionHostGpu::new(mock_host));
    let presenter_dropped = Arc::new(AtomicBool::new(false));
    let tracked_host: Arc<dyn HostGpu> = Arc::new(TrackedPresenterHost {
        inner: session_host,
        dropped: Arc::clone(&presenter_dropped),
    });
    let target = NativeWindowTarget {
        hwnd: 0x5540,
        hinstance: 0x1000,
        initial_width: 640,
        initial_height: 360,
    };
    let (presenter, _) = try_create_native_presenter(tracked_host, target, FrameCapMode::Fps60)
        .expect("presenter created");
    *session.native_presenter.lock().unwrap() = Some(Arc::downgrade(&presenter));
    assert_eq!(session.gpu_frame_ms(), None);

    drop(presenter);
    assert!(presenter_dropped.load(Ordering::Acquire));
    assert_eq!(session.gpu_frame_ms(), None);
}
