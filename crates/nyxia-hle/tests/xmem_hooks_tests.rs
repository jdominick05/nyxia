//! Synthetic tests for XMem title allocation hooks, default allocator backing, tracing,
//! reentrancy, and HLE export-table resolution.
//!
//! All PE images, tables, callbacks, pointers, and payloads are synthetic; no game data
//! or external binaries are used.

use nyxia_hle::{nyxia_guest_fn, nyxia_guest_fn_ptr};
use std::cell::RefCell;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use nyxia_hle::gamecore::XMemTitleHookAllocOutcome;
use nyxia_hle::kernel::{KernelContext, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE};
use nyxia_hle::pe::{
    IMAGE_DIRECTORY_ENTRY_EXPORT, IMAGE_FILE_DLL, IMAGE_FILE_MACHINE_AMD64,
    IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE, ImportSymbol, PeImage,
};
use nyxia_hle::trace::{
    HLE_XMEM_TRACE_LIMIT, clear_hle_trace, hle_trace_stderr_enabled, recent_hle_calls,
    set_hle_trace_stderr,
};
use nyxia_hle::{
    ExportRegistry, LoadOptions, LoadedImage, register_gamecore_exports, register_kernel_exports,
    xmem_alloc_guest, xmem_alloc_through_title_hooks, xmem_free_guest,
};
use nyxia_os::{
    ALLOCATION_GRANULARITY, HostMemory, MemoryProtection, OsError, OsResult, VirtualRegion,
    default_clock, default_memory,
};
use nyxia_vfs::LooseDirVfs;

static TEST_LOCK: Mutex<()> = Mutex::new(());

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        use std::sync::atomic::AtomicU64;
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-hle-xmem-{prefix}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// Minimal synthetic PE32+ builder with a controllable data export
// ---------------------------------------------------------------------------

const SECTION_RVA: u32 = 0x1000;
const SECTION_SIZE: u32 = 0x4000;
const IMAGE_SIZE: u32 = SECTION_RVA + SECTION_SIZE; // 0x5000
const EXPORT_DIR_RVA: u32 = 0x1100;
const EXPORT_DIR_SIZE: u32 = 0x100;
const TABLE_RVA: u32 = 0x1200;
const FORWARDER_RVA: u32 = 0x1180;
const DLL_NAME_RVA: u32 = 0x11C0;
const EXPORT_FUNCS_RVA: u32 = 0x1128;
const EXPORT_NAMES_RVA: u32 = 0x112C;
const EXPORT_ORDS_RVA: u32 = 0x1130;
const EXPORT_NAME_STRING_RVA: u32 = 0x1140;
const SECTION_FILE_OFFSET: usize = 0x200;
const SECTION_FILE_SIZE: usize = SECTION_SIZE as usize;
const TOTAL_FILE_SIZE: usize = SECTION_FILE_OFFSET + SECTION_FILE_SIZE;

#[derive(Clone, Copy)]
enum ExportSpec {
    None,
    Data,
    Forwarded,
    OutOfBounds,
    ZeroRva,
}

fn put_u16(buf: &mut [u8], off: usize, value: u16) {
    buf[off..off + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(buf: &mut [u8], off: usize, value: u32) {
    buf[off..off + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(buf: &mut [u8], off: usize, value: u64) {
    buf[off..off + 8].copy_from_slice(&value.to_le_bytes());
}

fn rva_to_file(rva: u32) -> usize {
    SECTION_FILE_OFFSET + (rva - SECTION_RVA) as usize
}

fn build_synthetic_module(is_dll: bool, export: ExportSpec, table: (u64, u64)) -> Vec<u8> {
    static NEXT_IMAGE_BASE: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0x0001_4000_0000);
    let image_base = NEXT_IMAGE_BASE.fetch_add(0x0010_0000, Ordering::Relaxed);
    let mut img = vec![0u8; TOTAL_FILE_SIZE];
    img[0..2].copy_from_slice(b"MZ");
    put_u32(&mut img, 0x3C, 0x80);
    let pe = 0x80usize;
    img[pe..pe + 4].copy_from_slice(b"PE\0\0");
    let coff = pe + 4;
    put_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    put_u16(&mut img, coff + 2, 1);
    put_u16(&mut img, coff + 16, 0xF0);
    let chars = 0x0022 | if is_dll { IMAGE_FILE_DLL } else { 0 };
    put_u16(&mut img, coff + 18, chars);

    let opt = coff + 20;
    put_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    put_u32(&mut img, opt + 16, 0);
    put_u64(&mut img, opt + 24, image_base);
    put_u32(&mut img, opt + 32, 0x1000);
    put_u32(&mut img, opt + 36, 0x200);
    put_u32(&mut img, opt + 56, IMAGE_SIZE);
    put_u32(&mut img, opt + 60, 0x200);
    put_u16(&mut img, opt + 68, 3);
    put_u32(&mut img, opt + 108, 16);

    let sec = opt + 0xF0;
    img[sec..sec + 8].copy_from_slice(b".rdata\0\0");
    put_u32(&mut img, sec + 8, SECTION_SIZE);
    put_u32(&mut img, sec + 12, SECTION_RVA);
    put_u32(&mut img, sec + 16, SECTION_SIZE);
    put_u32(&mut img, sec + 20, SECTION_FILE_OFFSET as u32);
    put_u32(&mut img, sec + 36, IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE);

    put_u64(&mut img, rva_to_file(TABLE_RVA), table.0);
    put_u64(&mut img, rva_to_file(TABLE_RVA) + 8, table.1);

    if !matches!(export, ExportSpec::None) {
        let dir = opt + 112 + IMAGE_DIRECTORY_ENTRY_EXPORT * 8;
        put_u32(&mut img, dir, EXPORT_DIR_RVA);
        put_u32(&mut img, dir + 4, EXPORT_DIR_SIZE);

        let e = rva_to_file(EXPORT_DIR_RVA);
        put_u32(&mut img, e + 12, DLL_NAME_RVA);
        put_u32(&mut img, e + 16, 1);
        put_u32(&mut img, e + 20, 1);
        put_u32(&mut img, e + 24, 1);
        put_u32(&mut img, e + 28, EXPORT_FUNCS_RVA);
        put_u32(&mut img, e + 32, EXPORT_NAMES_RVA);
        put_u32(&mut img, e + 36, EXPORT_ORDS_RVA);

        let name_off = rva_to_file(EXPORT_NAME_STRING_RVA);
        let name = b"__XMemAllocationHooks__";
        img[name_off..name_off + name.len()].copy_from_slice(name);
        img[name_off + name.len()] = 0;
        let funcs_off = rva_to_file(EXPORT_FUNCS_RVA);
        match export {
            ExportSpec::Data => put_u32(&mut img, funcs_off, TABLE_RVA),
            ExportSpec::Forwarded => {
                put_u32(&mut img, funcs_off, FORWARDER_RVA);
                let fwd = rva_to_file(FORWARDER_RVA);
                let text = b"xmem.dll.Export\0";
                img[fwd..fwd + text.len()].copy_from_slice(text);
            }
            ExportSpec::OutOfBounds => put_u32(&mut img, funcs_off, IMAGE_SIZE - 8),
            ExportSpec::ZeroRva => put_u32(&mut img, funcs_off, 0),
            ExportSpec::None => unreachable!(),
        }
        put_u32(
            &mut img,
            rva_to_file(EXPORT_NAMES_RVA),
            EXPORT_NAME_STRING_RVA,
        );
        put_u16(&mut img, rva_to_file(EXPORT_ORDS_RVA), 0);
        let dll_off = rva_to_file(DLL_NAME_RVA);
        let dll = b"synthetic-module.dll\0";
        img[dll_off..dll_off + dll.len()].copy_from_slice(dll);
    }
    img
}

fn kernel_for_dir(dir: &Path) -> Arc<KernelContext> {
    let vfs = Arc::new(LooseDirVfs::open(dir).unwrap());
    KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()))
}

fn kernel_with_memory(vfs_dir: &Path, memory: Arc<dyn HostMemory>) -> Arc<KernelContext> {
    let vfs = Arc::new(LooseDirVfs::open(vfs_dir).unwrap());
    KernelContext::new(vfs, memory, Arc::from(default_clock()))
}

fn write_module(dir: &Path, file_name: &str, bytes: &[u8]) {
    fs::write(dir.join(file_name), bytes).unwrap();
}

fn load_image(kernel: &KernelContext, name: &str) -> Arc<LoadedImage> {
    // SAFETY: synthetic fixture has no entry point, imports, or guest callbacks.
    unsafe {
        kernel
            .load_module(name, Some(LoadOptions::default()))
            .unwrap()
    }
}

fn symbol_rva(image: &LoadedImage, symbol: &str) -> Option<u32> {
    image
        .pe()
        .exports
        .as_ref()?
        .symbols
        .iter()
        .find(|s| s.name.as_deref() == Some(symbol))
        .map(|s| s.rva)
}

fn table_ptr(image: &LoadedImage) -> *mut u64 {
    let rva = symbol_rva(image, "__XMemAllocationHooks__").expect("data export");
    (image.base() + rva as usize) as *mut u64
}

fn write_table(image: &LoadedImage, alloc: usize, free: usize) {
    let table = table_ptr(image);
    // SAFETY: exported data table lies in the mapped writable synthetic .rdata section.
    unsafe {
        std::ptr::write_unaligned(table, alloc as u64);
        std::ptr::write_unaligned(table.add(1), free as u64);
    }
}

// ---------------------------------------------------------------------------
// Synthetic hook callbacks and per-thread observation state
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct ExportFns {
    alloc_default: usize,
    alloc: usize,
    free_default: usize,
    free: usize,
}

type AllocFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, u64) -> *mut c_void);
type FreeFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u64));

struct HookConfig {
    alloc_calls: Vec<(usize, u64)>,
    free_calls: Vec<(usize, u64)>,
    alloc_result: usize,
    alloc_nested: bool,
    free_nested: bool,
    exports: Option<ExportFns>,
    barrier: Option<Arc<nyxia_os::test_wait::BoundedBarrier>>,
    nested_records: Vec<String>,
    nested_failures: Vec<String>,
}

impl Default for HookConfig {
    fn default() -> Self {
        Self {
            alloc_calls: Vec::new(),
            free_calls: Vec::new(),
            alloc_result: 0,
            alloc_nested: false,
            free_nested: false,
            exports: None,
            barrier: None,
            nested_records: Vec::new(),
            nested_failures: Vec::new(),
        }
    }
}

thread_local! {
    static HOOK_CONFIG: RefCell<HookConfig> = RefCell::new(HookConfig::default());
}

fn reset_hook_config() {
    HOOK_CONFIG.with(|cell| *cell.borrow_mut() = HookConfig::default());
}

fn set_hook_config(update: impl FnOnce(&mut HookConfig)) {
    HOOK_CONFIG.with(|cell| update(&mut cell.borrow_mut()));
}

fn take_hook_config() -> HookConfig {
    HOOK_CONFIG.with(|cell| std::mem::take(&mut *cell.borrow_mut()))
}

nyxia_guest_fn! {
unsafe extern "win64" fn synthetic_alloc_hook(size: usize, attributes: u64) -> *mut c_void {
    let (result, barrier, nested, fns) = HOOK_CONFIG.with(|cell| {
        let mut cfg = cell.borrow_mut();
        cfg.alloc_calls.push((size, attributes));
        (
            cfg.alloc_result,
            cfg.barrier.clone(),
            cfg.alloc_nested,
            cfg.exports,
        )
    });
    if let Some(barrier) = barrier
        && let Err(err) = barrier.wait_timeout(nyxia_os::test_wait::DEFAULT_TIMEOUT)
    {
        HOOK_CONFIG.with(|cell| {
            cell.borrow_mut()
                .nested_failures
                .push(format!("concurrent alloc hook barrier failed: {err}"))
        });
    }
    if nested && let Some(fns) = fns {
        // SAFETY: `ExportFns` stores resolved HLE xmem export addresses.
        unsafe {
            let alloc_default: AllocFn = std::mem::transmute(fns.alloc_default);
            let alloc: AllocFn = std::mem::transmute(fns.alloc);
            let free_default: FreeFn = std::mem::transmute(fns.free_default);
            let free: FreeFn = std::mem::transmute(fns.free);
            let p_default = alloc_default(64, 0x4000);
            let p_alloc = alloc(128, 0);
            if p_default.is_null() || p_alloc.is_null() || p_default == p_alloc {
                HOOK_CONFIG.with(|cell| {
                    cell.borrow_mut()
                        .nested_failures
                        .push("nested pointer allocation failed or aliased".into())
                });
            } else {
                let first = *p_default.cast::<u8>();
                let last = *p_default.cast::<u8>().add(63);
                if first != 0 || last != 0 {
                    HOOK_CONFIG.with(|cell| {
                        cell.borrow_mut()
                            .nested_failures
                            .push("nested default allocation not zeroed".into())
                    });
                }
                free_default(p_default, 0x4000);
                free(p_alloc, 0);
                HOOK_CONFIG.with(|cell| {
                    cell.borrow_mut()
                        .nested_records
                        .push("nested-exports-balanced".into())
                });
            }
            if let Some(kernel) = KernelContext::current() {
                match xmem_alloc_through_title_hooks(&kernel, 256, 0x8000) {
                    XMemTitleHookAllocOutcome::Allocated(addr) => {
                        let ptr = addr as *mut c_void;
                        let slice = std::slice::from_raw_parts(ptr as *const u8, 256);
                        if slice.iter().any(|&b| b != 0) {
                            HOOK_CONFIG.with(|cell| {
                                cell.borrow_mut().nested_failures.push(
                                    "nested through-hooks default allocation not zeroed".into(),
                                )
                            });
                        }
                        xmem_free_guest(&kernel, ptr, 0x8000);
                        HOOK_CONFIG.with(|cell| {
                            cell.borrow_mut()
                                .nested_records
                                .push("nested-through-hooks-default".into())
                        });
                    }
                    other => HOOK_CONFIG.with(|cell| {
                        cell.borrow_mut().nested_failures.push(format!(
                            "nested through-hooks outcome unexpected: {other:?}"
                        ))
                    }),
                }
            }
        }
    }
    result as *mut c_void
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn synthetic_free_hook(address: *mut c_void, attributes: u64) {
    let (nested, fns) = HOOK_CONFIG.with(|cell| {
        let mut cfg = cell.borrow_mut();
        cfg.free_calls.push((address as usize, attributes));
        (cfg.free_nested, cfg.exports)
    });
    if nested && let Some(fns) = fns {
        // SAFETY: `ExportFns` stores resolved HLE xmem export addresses.
        unsafe {
            let alloc_default: AllocFn = std::mem::transmute(fns.alloc_default);
            let alloc: AllocFn = std::mem::transmute(fns.alloc);
            let free_default: FreeFn = std::mem::transmute(fns.free_default);
            let free: FreeFn = std::mem::transmute(fns.free);
            let p_default = alloc_default(48, 0);
            let p_alloc = alloc(96, 0x4000);
            if p_default.is_null() || p_alloc.is_null() || p_default == p_alloc {
                HOOK_CONFIG.with(|cell| {
                    cell.borrow_mut()
                        .nested_failures
                        .push("nested free-hook allocation failed".into())
                });
            } else {
                free_default(p_default, 0);
                free(p_alloc, 0x4000);
                HOOK_CONFIG.with(|cell| {
                    cell.borrow_mut()
                        .nested_records
                        .push("nested-free-balanced".into())
                });
            }
        }
    }
}
}

fn hle_registry() -> ExportRegistry {
    let mut reg = ExportRegistry::new();
    register_kernel_exports(&mut reg);
    register_gamecore_exports(&mut reg);
    reg
}

fn resolve_export(reg: &ExportRegistry, name: &str) -> usize {
    reg.resolve(
        "xmem",
        &ImportSymbol::Name {
            hint: 0,
            name: name.to_string(),
        },
    )
    .unwrap_or_else(|| panic!("missing xmem!{name}"))
}

fn export_fns(reg: &ExportRegistry) -> ExportFns {
    ExportFns {
        alloc_default: resolve_export(reg, "XMemAllocDefault"),
        alloc: resolve_export(reg, "XMemAlloc"),
        free_default: resolve_export(reg, "XMemFreeDefault"),
        free: resolve_export(reg, "XMemFree"),
    }
}

// ---------------------------------------------------------------------------
// HostMemory recording wrapper
// ---------------------------------------------------------------------------

struct RecordingMemory {
    inner: Arc<dyn HostMemory>,
    reserves: Mutex<Vec<(usize, usize)>>,
    commits: Mutex<Vec<(usize, usize, usize)>>,
    frees: Mutex<Vec<(usize, usize)>>,
    fail_reserve: AtomicBool,
    fail_commit: AtomicBool,
    free_calls: AtomicUsize,
}

impl RecordingMemory {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::from(default_memory()),
            reserves: Mutex::new(Vec::new()),
            commits: Mutex::new(Vec::new()),
            frees: Mutex::new(Vec::new()),
            fail_reserve: AtomicBool::new(false),
            fail_commit: AtomicBool::new(false),
            free_calls: AtomicUsize::new(0),
        })
    }

    fn clear(&self) {
        self.reserves.lock().unwrap().clear();
        self.commits.lock().unwrap().clear();
        self.frees.lock().unwrap().clear();
        self.free_calls.store(0, Ordering::Relaxed);
    }
}

impl HostMemory for RecordingMemory {
    fn page_size(&self) -> usize {
        self.inner.page_size()
    }

    fn allocation_granularity(&self) -> usize {
        self.inner.allocation_granularity()
    }

    fn reserve(&self, size: usize, alignment: usize) -> OsResult<VirtualRegion> {
        self.reserves.lock().unwrap().push((size, alignment));
        if self.fail_reserve.load(Ordering::Acquire) {
            return Err(OsError::OutOfMemory);
        }
        self.inner.reserve(size, alignment)
    }

    fn reserve_at(
        &self,
        preferred_base: Option<usize>,
        size: usize,
        alignment: usize,
    ) -> OsResult<VirtualRegion> {
        self.inner.reserve_at(preferred_base, size, alignment)
    }

    fn reserve_watched(&self, size: usize, alignment: usize) -> OsResult<VirtualRegion> {
        self.inner.reserve_watched(size, alignment)
    }

    fn commit(
        &self,
        region: &VirtualRegion,
        offset: usize,
        size: usize,
        prot: MemoryProtection,
    ) -> OsResult<()> {
        self.commits
            .lock()
            .unwrap()
            .push((region.base(), offset, size));
        if self.fail_commit.load(Ordering::Acquire) {
            return Err(OsError::OutOfMemory);
        }
        self.inner.commit(region, offset, size, prot)
    }

    fn decommit(&self, region: &VirtualRegion, offset: usize, size: usize) -> OsResult<()> {
        self.inner.decommit(region, offset, size)
    }

    fn protect(
        &self,
        region: &VirtualRegion,
        offset: usize,
        size: usize,
        prot: MemoryProtection,
    ) -> OsResult<()> {
        self.inner.protect(region, offset, size, prot)
    }

    fn free(&self, region: VirtualRegion) -> OsResult<()> {
        self.free_calls.fetch_add(1, Ordering::AcqRel);
        self.frees
            .lock()
            .unwrap()
            .push((region.base(), region.size()));
        self.inner.free(region)
    }
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct TestWorkingSetStatistics {
    total_physical_bytes: u64,
    allocated_physical_bytes: u64,
    allocated_virtual_bytes: u64,
    peak_allocated_bytes: u64,
    active_physical_pages: u64,
    active_mappings: u64,
    reserved_30: [u64; 3],
    reserved_48: u32,
    reserved_4c: u32,
    reserved_50: [u64; 5],
}

fn stats_virtual_bytes(_ctx: &KernelContext) -> u64 {
    let reg = hle_registry();
    let stats_fn: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u32, *mut TestWorkingSetStatistics) -> i32
    ) = unsafe { std::mem::transmute(resolve_export(&reg, "XMemGetWorkingSetStatistics")) };
    let mut stats = TestWorkingSetStatistics::default();
    // SAFETY: synthetic stack output buffer matches the public statistics layout.
    assert_eq!(unsafe { stats_fn(0, &mut stats) }, 1);
    stats.allocated_virtual_bytes
}

#[repr(C)]
#[derive(Default)]
struct TestMemoryBasicInformation {
    base_address: usize,
    allocation_base: usize,
    allocation_protect: u32,
    partition_id: u16,
    _pad: u16,
    region_size: usize,
    state: u32,
    protect: u32,
    memory_type: u32,
}

// ---------------------------------------------------------------------------
// Export resolution tests
// ---------------------------------------------------------------------------

#[test]
fn export_resolution_missing_forwarded_out_of_bounds_priority_and_unload() {
    let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let dir = TempDir::new("missing");
    write_module(
        dir.path(),
        "missing.exe",
        &build_synthetic_module(false, ExportSpec::None, (0, 0)),
    );
    let kernel = kernel_for_dir(dir.path());
    let image = load_image(&kernel, "missing.exe");
    assert_eq!(symbol_rva(&image, "__XMemAllocationHooks__"), None);
    assert!(
        kernel
            .modules()
            .guest_export_table_pair("__XMemAllocationHooks__")
            .is_none()
    );

    let dir = TempDir::new("forwarded");
    write_module(
        dir.path(),
        "fwd.exe",
        &build_synthetic_module(false, ExportSpec::Forwarded, (0, 0)),
    );
    let kernel = kernel_for_dir(dir.path());
    let image = load_image(&kernel, "fwd.exe");
    let symbol = image
        .pe()
        .exports
        .as_ref()
        .unwrap()
        .symbols
        .iter()
        .find(|s| s.name.as_deref() == Some("__XMemAllocationHooks__"))
        .unwrap();
    assert!(symbol.forwarder.is_some());
    assert!(
        kernel
            .modules()
            .guest_export_table_pair("__XMemAllocationHooks__")
            .is_none()
    );

    let dir = TempDir::new("oob");
    write_module(
        dir.path(),
        "oob.exe",
        &build_synthetic_module(false, ExportSpec::OutOfBounds, (11, 22)),
    );
    let kernel = kernel_for_dir(dir.path());
    let image = load_image(&kernel, "oob.exe");
    assert_eq!(
        symbol_rva(&image, "__XMemAllocationHooks__"),
        Some(IMAGE_SIZE - 8)
    );
    assert!(
        kernel
            .modules()
            .guest_export_table_pair("__XMemAllocationHooks__")
            .is_none()
    );

    let dir = TempDir::new("zerorva");
    write_module(
        dir.path(),
        "zero.exe",
        &build_synthetic_module(false, ExportSpec::ZeroRva, (11, 22)),
    );
    let kernel = kernel_for_dir(dir.path());
    let _image = load_image(&kernel, "zero.exe");
    assert!(
        kernel
            .modules()
            .guest_export_table_pair("__XMemAllocationHooks__")
            .is_none()
    );

    let dir = TempDir::new("priority");
    write_module(
        dir.path(),
        "primary.exe",
        &build_synthetic_module(false, ExportSpec::Data, (0x1111, 0x2222)),
    );
    write_module(
        dir.path(),
        "later.dll",
        &build_synthetic_module(false, ExportSpec::Data, (0x3333, 0x4444)),
    );
    let kernel = kernel_for_dir(dir.path());
    let _primary = load_image(&kernel, "primary.exe");
    let _later = load_image(&kernel, "later.dll");
    assert_eq!(
        kernel
            .modules()
            .guest_export_table_pair("__XMemAllocationHooks__"),
        Some((0x1111, 0x2222))
    );

    let dir = TempDir::new("order");
    write_module(
        dir.path(),
        "primary.exe",
        &build_synthetic_module(false, ExportSpec::None, (0, 0)),
    );
    write_module(
        dir.path(),
        "first.dll",
        &build_synthetic_module(false, ExportSpec::Data, (0xAAAA, 0xBBBB)),
    );
    write_module(
        dir.path(),
        "second.dll",
        &build_synthetic_module(false, ExportSpec::Data, (0xCCCC, 0xDDDD)),
    );
    let kernel = kernel_for_dir(dir.path());
    let _primary = load_image(&kernel, "primary.exe");
    let _first = load_image(&kernel, "first.dll");
    let _second = load_image(&kernel, "second.dll");
    assert_eq!(
        kernel
            .modules()
            .guest_export_table_pair("__XMemAllocationHooks__"),
        Some((0xAAAA, 0xBBBB))
    );

    // SAFETY: synthetic images contain no TLS callbacks or DllMain code.
    unsafe { kernel.unload_modules() };
    assert!(
        kernel
            .modules()
            .guest_export_table_pair("__XMemAllocationHooks__")
            .is_none()
    );

    let fixture = build_synthetic_module(false, ExportSpec::Data, (1, 2));
    assert!(PeImage::parse(&fixture).is_ok());
}

// ---------------------------------------------------------------------------
// Export routing / alias split / per-call reload
// ---------------------------------------------------------------------------

#[test]
fn export_routing_aliases_partial_tables_null_and_reload() {
    let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_hook_config();
    let dir = TempDir::new("routing");
    write_module(
        dir.path(),
        "hooked.exe",
        &build_synthetic_module(
            false,
            ExportSpec::Data,
            (
                synthetic_alloc_hook as *const () as usize as u64,
                synthetic_free_hook as *const () as usize as u64,
            ),
        ),
    );
    let kernel = kernel_for_dir(dir.path());
    let image = load_image(&kernel, "hooked.exe");
    let _guard = KernelContext::enter(&kernel);
    let reg = hle_registry();
    let fns = export_fns(&reg);
    let alloc: AllocFn = unsafe { std::mem::transmute(fns.alloc) };
    let alloc_default: AllocFn = unsafe { std::mem::transmute(fns.alloc_default) };
    let free: FreeFn = unsafe { std::mem::transmute(fns.free) };
    let free_default: FreeFn = unsafe { std::mem::transmute(fns.free_default) };

    let hook_ptr = 0x0000_0000_1357_0000usize;
    let attrs = 0x0080_4000u64;
    set_hook_config(|cfg| cfg.alloc_result = hook_ptr);

    let p = unsafe { alloc(4096, attrs) };
    assert_eq!(p as usize, hook_ptr);
    unsafe { free(p, attrs) };
    {
        let cfg = take_hook_config();
        assert_eq!(cfg.alloc_calls, vec![(4096, attrs)]);
        assert_eq!(cfg.free_calls, vec![(hook_ptr, attrs)]);
    }

    let before = stats_virtual_bytes(&kernel);
    set_hook_config(|cfg| cfg.alloc_result = 0);
    let null_ptr = unsafe { alloc(8192, attrs) };
    assert!(null_ptr.is_null());
    assert_eq!(stats_virtual_bytes(&kernel), before);
    let cfg = take_hook_config();
    assert_eq!(cfg.alloc_calls, vec![(8192, attrs)]);
    assert!(cfg.free_calls.is_empty());

    set_hook_config(|cfg| cfg.alloc_result = hook_ptr);
    let before = stats_virtual_bytes(&kernel);
    let default_ptr = unsafe { alloc_default(1024, 0x4000) };
    assert!(!default_ptr.is_null());
    assert_ne!(default_ptr as usize, hook_ptr);
    assert_eq!(stats_virtual_bytes(&kernel), before + 1024);
    // SAFETY: pointer came from XMemAllocDefault as 1024 zeroed bytes.
    assert!(
        unsafe { std::slice::from_raw_parts(default_ptr as *const u8, 1024) }
            .iter()
            .all(|&b| b == 0)
    );
    unsafe { free_default(default_ptr, 0x4000) };
    assert_eq!(stats_virtual_bytes(&kernel), before);
    let cfg = take_hook_config();
    assert!(cfg.alloc_calls.is_empty());
    assert!(cfg.free_calls.is_empty());

    // Partial table (alloc present, free zero) routes both operations to default.
    write_table(&image, synthetic_alloc_hook as *const () as usize, 0);
    let before = stats_virtual_bytes(&kernel);
    set_hook_config(|cfg| cfg.alloc_result = hook_ptr);
    let default_ptr = unsafe { alloc(777, 0x4000) };
    assert!(!default_ptr.is_null());
    assert_eq!(stats_virtual_bytes(&kernel), before + 777);
    unsafe { free(default_ptr, 0x4000) };
    assert_eq!(stats_virtual_bytes(&kernel), before);
    let cfg = take_hook_config();
    assert!(cfg.alloc_calls.is_empty());
    assert!(cfg.free_calls.is_empty());

    // Partial table (alloc zero, free present) also routes both to default.
    write_table(&image, 0, synthetic_free_hook as *const () as usize);
    let before = stats_virtual_bytes(&kernel);
    let default_ptr = unsafe { alloc(888, 0) };
    assert!(!default_ptr.is_null());
    assert_eq!(stats_virtual_bytes(&kernel), before + 888);
    unsafe { free(default_ptr, 0) };
    assert_eq!(stats_virtual_bytes(&kernel), before);
    let cfg = take_hook_config();
    assert!(cfg.alloc_calls.is_empty());
    assert!(cfg.free_calls.is_empty());

    // Complete rewrite is observed on the next call.
    write_table(
        &image,
        synthetic_alloc_hook as *const () as usize,
        synthetic_free_hook as *const () as usize,
    );
    set_hook_config(|cfg| cfg.alloc_result = hook_ptr);
    let p = unsafe { alloc(123, attrs) };
    assert_eq!(p as usize, hook_ptr);
    unsafe { free(p, attrs) };
    unsafe { free(std::ptr::null_mut(), attrs) };
    let cfg = take_hook_config();
    assert_eq!(cfg.alloc_calls, vec![(123, attrs)]);
    assert_eq!(cfg.free_calls, vec![(hook_ptr, attrs)]);

    // Unloaded title: no stale guest callback; exports fall back to default safely.
    // SAFETY: synthetic images contain no callbacks.
    unsafe { kernel.unload_modules() };
    set_hook_config(|cfg| cfg.alloc_result = hook_ptr);
    let before = stats_virtual_bytes(&kernel);
    let default_ptr = unsafe { alloc(333, 0x4000) };
    assert!(!default_ptr.is_null());
    assert_eq!(stats_virtual_bytes(&kernel), before + 333);
    unsafe { free(default_ptr, 0x4000) };
    unsafe { free(hook_ptr as *mut c_void, attrs) };
    assert_eq!(stats_virtual_bytes(&kernel), before);
    let cfg = take_hook_config();
    assert!(cfg.alloc_calls.is_empty());
    assert!(cfg.free_calls.is_empty());
    reset_hook_config();
}

// ---------------------------------------------------------------------------
// Reentrancy depth guard and independent per-thread depth
// ---------------------------------------------------------------------------

#[test]
fn depth_guard_routes_nested_exports_default_and_restores_state() {
    let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_hook_config();
    let dir = TempDir::new("depth");
    write_module(
        dir.path(),
        "hookdepth.exe",
        &build_synthetic_module(
            false,
            ExportSpec::Data,
            (
                synthetic_alloc_hook as *const () as usize as u64,
                synthetic_free_hook as *const () as usize as u64,
            ),
        ),
    );
    let kernel = kernel_for_dir(dir.path());
    let _image = load_image(&kernel, "hookdepth.exe");
    let _guard = KernelContext::enter(&kernel);
    let reg = hle_registry();
    let fns = export_fns(&reg);

    // Public helpers: Allocated/Failed mapping, null free no-op, guest alloc dispatch.
    set_hook_config(|cfg| cfg.alloc_result = 0x0000_0000_7777_0000);
    assert_eq!(
        xmem_alloc_through_title_hooks(&kernel, 128, 0x4000),
        XMemTitleHookAllocOutcome::Allocated(0x0000_0000_7777_0000)
    );
    set_hook_config(|cfg| cfg.alloc_result = 0);
    assert_eq!(
        xmem_alloc_through_title_hooks(&kernel, 128, 0x4000),
        XMemTitleHookAllocOutcome::Failed
    );
    xmem_free_guest(&kernel, std::ptr::null_mut(), 0x4000);
    set_hook_config(|cfg| cfg.alloc_result = 0x0000_0000_7777_1000);
    let p = xmem_alloc_guest(&kernel, 32, 0x4000);
    assert_eq!(p as usize, 0x0000_0000_7777_1000);
    let _ = take_hook_config();

    let alloc: AllocFn = unsafe { std::mem::transmute(fns.alloc) };
    let free: FreeFn = unsafe { std::mem::transmute(fns.free) };
    let hook_ptr = 0x0000_0000_2468_0000usize;
    let before = stats_virtual_bytes(&kernel);
    set_hook_config(|cfg| {
        cfg.alloc_result = hook_ptr;
        cfg.alloc_nested = true;
        cfg.free_nested = true;
        cfg.exports = Some(fns);
    });
    let p = unsafe { alloc(512, 0x4000) };
    assert_eq!(p as usize, hook_ptr);
    unsafe { free(p, 0x4000) };
    let cfg = take_hook_config();
    assert_eq!(cfg.alloc_calls.len(), 1);
    assert_eq!(cfg.free_calls.len(), 1);
    assert!(
        cfg.nested_failures.is_empty(),
        "nested failures: {:?}",
        cfg.nested_failures
    );
    assert_eq!(
        cfg.nested_records.len(),
        3,
        "records: {:?}",
        cfg.nested_records
    );
    assert_eq!(stats_virtual_bytes(&kernel), before);

    // Null hook return restores depth before the next call.
    set_hook_config(|cfg| cfg.alloc_result = 0);
    assert!(unsafe { alloc(64, 0) }.is_null());
    let cfg = take_hook_config();
    assert_eq!(cfg.alloc_calls.len(), 1);

    set_hook_config(|cfg| cfg.alloc_result = hook_ptr);
    assert_eq!(unsafe { alloc(65, 0) } as usize, hook_ptr);
    let cfg = take_hook_config();
    assert_eq!(cfg.alloc_calls.len(), 1);

    // No hooks loaded after unload -> helper reports Absent without allocating.
    // SAFETY: synthetic images contain no callbacks.
    unsafe { kernel.unload_modules() };
    let before_plain = stats_virtual_bytes(&kernel);
    assert_eq!(
        xmem_alloc_through_title_hooks(&kernel, 4096, 0x4000),
        XMemTitleHookAllocOutcome::Absent
    );
    assert_eq!(stats_virtual_bytes(&kernel), before_plain);
    reset_hook_config();
}

#[test]
fn depth_guard_is_per_thread_and_no_lock_held_across_hooks() {
    let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_hook_config();
    let dir = TempDir::new("threads");
    write_module(
        dir.path(),
        "threadhooks.exe",
        &build_synthetic_module(
            false,
            ExportSpec::Data,
            (
                synthetic_alloc_hook as *const () as usize as u64,
                synthetic_free_hook as *const () as usize as u64,
            ),
        ),
    );
    let kernel = kernel_for_dir(dir.path());
    let _image = load_image(&kernel, "threadhooks.exe");
    let reg = hle_registry();
    let fns = export_fns(&reg);
    let barrier = nyxia_os::test_wait::BoundedBarrier::new(2);
    let _abort = barrier.abort_guard();

    let mut handles = Vec::new();
    for index in 0..2usize {
        let kernel = Arc::clone(&kernel);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let _guard = KernelContext::enter(&kernel);
            reset_hook_config();
            let ptr = 0x0000_0000_3333_0000usize + index * 0x1000;
            set_hook_config(|cfg| {
                cfg.alloc_result = ptr;
                cfg.barrier = Some(barrier);
                cfg.exports = Some(fns);
            });
            let alloc: AllocFn = unsafe { std::mem::transmute(fns.alloc) };
            let free: FreeFn = unsafe { std::mem::transmute(fns.free) };
            let p = unsafe { alloc(128, 0x4000) };
            assert_eq!(p as usize, ptr);
            unsafe { free(p, 0x4000) };
            let cfg = take_hook_config();
            assert!(
                cfg.nested_failures.is_empty(),
                "hook barrier/nested failures: {:?}",
                cfg.nested_failures
            );
            assert_eq!(cfg.alloc_calls.len(), 1);
            assert_eq!(cfg.free_calls.len(), 1);
            reset_hook_config();
        }));
    }
    for handle in handles {
        handle.join().unwrap();
    }

    // Shared HLE state remains usable after concurrent hook calls.
    set_hook_config(|cfg| cfg.alloc_result = 0x0000_0000_3333_0000);
    assert_eq!(
        xmem_alloc_through_title_hooks(&kernel, 1024, 0x4000),
        XMemTitleHookAllocOutcome::Allocated(0x0000_0000_3333_0000)
    );
    reset_hook_config();
}

// ---------------------------------------------------------------------------
// Default allocator symmetry, alignment, tracking, lazy HostMemory backing
// ---------------------------------------------------------------------------

#[test]
fn default_allocator_symmetry_alignment_lazy_backing_and_query() {
    let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_hook_config();
    let dir = TempDir::new("default-alloc");
    let memory = RecordingMemory::new();
    let kernel = kernel_with_memory(dir.path(), memory.clone());
    let _guard = KernelContext::enter(&kernel);
    let reg = hle_registry();
    let fns = export_fns(&reg);
    let alloc_default: AllocFn = unsafe { std::mem::transmute(fns.alloc_default) };
    let free_default: FreeFn = unsafe { std::mem::transmute(fns.free_default) };
    let query: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const c_void, *mut TestMemoryBasicInformation, usize) -> usize
    ) = unsafe { std::mem::transmute(resolve_export(&reg, "XMemVirtualQuery")) };

    memory.clear();
    let before = stats_virtual_bytes(&kernel);
    let small = unsafe { alloc_default(1024, 0) };
    assert!(!small.is_null());
    assert_eq!(small as usize % 64, 0);
    assert_eq!(memory.reserves.lock().unwrap().len(), 0);
    assert_eq!(memory.commits.lock().unwrap().len(), 0);
    assert_eq!(stats_virtual_bytes(&kernel), before + 1024);
    // SAFETY: small default allocation is readable/writable for 1024 bytes.
    unsafe {
        let bytes = std::slice::from_raw_parts(small as *const u8, 1024);
        assert!(bytes.iter().all(|&b| b == 0));
        std::ptr::write_volatile(small.cast::<u8>(), 0x5A);
        assert_eq!(std::ptr::read_volatile(small.cast::<u8>()), 0x5A);
    }
    unsafe { free_default(small, 0) };
    assert_eq!(stats_virtual_bytes(&kernel), before);
    // Double/unknown/null default free are safe no-ops.
    unsafe { free_default(small, 0) };
    unsafe { free_default(std::ptr::null_mut(), 0) };
    unsafe { free_default(0x1000usize as *mut c_void, 0) };
    assert_eq!(stats_virtual_bytes(&kernel), before);

    memory.clear();
    let before = stats_virtual_bytes(&kernel);
    let large = unsafe { alloc_default(100_000, 0x4000) };
    assert!(!large.is_null());
    assert_eq!(large as usize % ALLOCATION_GRANULARITY, 0);
    assert_eq!(
        *memory.reserves.lock().unwrap(),
        vec![(131_072, ALLOCATION_GRANULARITY)]
    );
    assert_eq!(
        *memory.commits.lock().unwrap(),
        vec![(large as usize, 0, 131_072)]
    );
    assert_eq!(stats_virtual_bytes(&kernel), before + 100_000);
    let mut mbi = TestMemoryBasicInformation::default();
    let needed = std::mem::size_of::<TestMemoryBasicInformation>();
    let queried = unsafe { query(large, &mut mbi, needed) };
    assert_eq!(queried, needed);
    assert_eq!(mbi.base_address, large as usize);
    assert_eq!(mbi.allocation_base, large as usize);
    assert_eq!(mbi.region_size, 100_000);
    assert_eq!(mbi.state, MEM_COMMIT);
    assert_eq!(mbi.protect, PAGE_READWRITE);
    // SAFETY: large committed region is usable and OS-zeroed at both ends.
    unsafe {
        let bytes = std::slice::from_raw_parts(large as *const u8, 100_000);
        assert!(bytes.iter().all(|&b| b == 0));
        let last = large.cast::<u8>().add(99_999);
        std::ptr::write_volatile(last, 0xC3);
        assert_eq!(std::ptr::read_volatile(last), 0xC3);
    }
    unsafe { free_default(large, 0x4000) };
    assert_eq!(stats_virtual_bytes(&kernel), before);
    assert_eq!(
        *memory.frees.lock().unwrap(),
        vec![(large as usize, 131_072)]
    );
    assert_eq!(memory.free_calls.load(Ordering::Relaxed), 1);
    unsafe { free_default(large, 0x4000) };
    assert_eq!(memory.free_calls.load(Ordering::Relaxed), 1);

    memory.clear();
    let two_mib = 2 * 1024 * 1024usize;
    let before = stats_virtual_bytes(&kernel);
    let aligned = unsafe { alloc_default(two_mib, 0x8000) };
    assert!(!aligned.is_null());
    assert_eq!(aligned as usize % two_mib, 0);
    assert_eq!(*memory.reserves.lock().unwrap(), vec![(two_mib, two_mib)]);
    assert_eq!(stats_virtual_bytes(&kernel), before + two_mib as u64);
    unsafe { free_default(aligned, 0x8000) };
    assert_eq!(stats_virtual_bytes(&kernel), before);
    assert_eq!(memory.free_calls.load(Ordering::Relaxed), 1);

    memory.clear();
    let mid = unsafe { alloc_default(65_536, 0) };
    assert!(!mid.is_null());
    assert_eq!(mid as usize % ALLOCATION_GRANULARITY, 0);
    assert_eq!(
        *memory.reserves.lock().unwrap(),
        vec![(65_536, ALLOCATION_GRANULARITY)]
    );
    unsafe { free_default(mid, 0) };

    memory.clear();
    memory.fail_reserve.store(true, Ordering::Release);
    let before = stats_virtual_bytes(&kernel);
    assert!(unsafe { alloc_default(65_536, 0) }.is_null());
    assert_eq!(stats_virtual_bytes(&kernel), before);
    assert_eq!(memory.free_calls.load(Ordering::Relaxed), 0);
    memory.fail_reserve.store(false, Ordering::Release);

    memory.clear();
    memory.fail_commit.store(true, Ordering::Release);
    let before = stats_virtual_bytes(&kernel);
    assert!(unsafe { alloc_default(65_536, 0) }.is_null());
    assert_eq!(stats_virtual_bytes(&kernel), before);
    assert_eq!(memory.free_calls.load(Ordering::Relaxed), 1);
    assert_eq!(memory.frees.lock().unwrap().len(), 1);
    memory.fail_commit.store(false, Ordering::Release);

    drop(_guard);
    memory.clear();
    let before = stats_virtual_bytes(&kernel);
    let no_ctx = unsafe { alloc_default(131_072, 0x4000) };
    assert!(!no_ctx.is_null());
    assert_eq!(memory.reserves.lock().unwrap().len(), 0);
    assert_eq!(stats_virtual_bytes(&kernel), before + 131_072);
    unsafe { free_default(no_ctx, 0x4000) };
    assert_eq!(stats_virtual_bytes(&kernel), before);

    let xmem_valloc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, usize, u32, u64, u32) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve_export(&reg, "XMemVirtualAlloc")) };
    let fallback = unsafe {
        xmem_valloc(
            std::ptr::null_mut(),
            65_536,
            MEM_RESERVE | MEM_COMMIT,
            0,
            PAGE_READWRITE,
        )
    };
    assert!(!fallback.is_null());
    assert_eq!(memory.reserves.lock().unwrap().len(), 0);
    unsafe { free_default(fallback, 0) };
    assert_eq!(stats_virtual_bytes(&kernel), before);
    reset_hook_config();
}

// ---------------------------------------------------------------------------
// Privacy-safe capped traces
// ---------------------------------------------------------------------------

struct TraceGuard {
    prev: bool,
}

impl TraceGuard {
    fn new(enabled: bool) -> Self {
        let prev = hle_trace_stderr_enabled();
        clear_hle_trace();
        set_hle_trace_stderr(enabled);
        Self { prev }
    }
}

impl Drop for TraceGuard {
    fn drop(&mut self) {
        clear_hle_trace();
        set_hle_trace_stderr(self.prev);
    }
}

#[test]
fn xmem_hook_traces_are_capped_gated_and_privacy_safe() {
    let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_hook_config();
    let dir = TempDir::new("trace");
    write_module(
        dir.path(),
        "trace.exe",
        &build_synthetic_module(
            false,
            ExportSpec::Data,
            (
                synthetic_alloc_hook as *const () as usize as u64,
                synthetic_free_hook as *const () as usize as u64,
            ),
        ),
    );
    let kernel = kernel_for_dir(dir.path());
    let image = load_image(&kernel, "trace.exe");
    let reg = hle_registry();
    let fns = export_fns(&reg);
    let alloc: AllocFn = unsafe { std::mem::transmute(fns.alloc) };
    let alloc_default: AllocFn = unsafe { std::mem::transmute(fns.alloc_default) };
    let free: FreeFn = unsafe { std::mem::transmute(fns.free) };
    let free_default: FreeFn = unsafe { std::mem::transmute(fns.free_default) };
    let hook_ptr = 0x0000_0000_5151_0000usize;

    {
        let _trace = TraceGuard::new(false);
        let _guard = KernelContext::enter(&kernel);
        set_hook_config(|cfg| cfg.alloc_result = hook_ptr);
        let p = unsafe { alloc(100, 0x4000) };
        unsafe { free(p, 0x4000) };
        assert!(recent_hle_calls(256).is_empty());
    }

    let hook_alloc_addr = synthetic_alloc_hook as *const () as usize;
    let hook_free_addr = synthetic_free_hook as *const () as usize;
    let mut routes = Vec::new();
    let mut lines_for_check: Vec<String>;

    {
        let guard = KernelContext::enter(&kernel);
        let trace = TraceGuard::new(true);
        set_hook_config(|cfg| {
            cfg.alloc_result = hook_ptr;
            cfg.alloc_nested = true;
            cfg.free_nested = true;
            cfg.exports = Some(fns);
        });
        let p = unsafe { alloc(100, 0x4000) };
        unsafe { free(p, 0x4000) };
        let cfg = take_hook_config();
        assert!(cfg.nested_failures.is_empty());

        set_hook_config(|cfg| cfg.alloc_result = hook_ptr);
        let default_ptr = unsafe { alloc_default(128, 0x4000) };
        assert!(!default_ptr.is_null());
        unsafe { free_default(default_ptr, 0x4000) };
        unsafe { free(std::ptr::null_mut(), 0x4000) };

        // Partial table -> absent-route fallback to default for direct exports; the
        // committed-resource helper reports Absent/skipped rather than a false null.
        write_table(&image, hook_alloc_addr, 0);
        let partial_ptr = unsafe { alloc(64, 0x4000) };
        assert!(!partial_ptr.is_null());
        unsafe { free(partial_ptr, 0x4000) };
        assert_eq!(
            xmem_alloc_through_title_hooks(&kernel, 4096, 0x4000),
            XMemTitleHookAllocOutcome::Absent
        );
        let cfg = take_hook_config();
        assert!(cfg.nested_failures.is_empty());
        assert!(cfg.alloc_calls.is_empty());
        assert!(cfg.free_calls.is_empty());

        let captured = recent_hle_calls(256);
        assert!(!captured.is_empty());
        assert!(
            captured.len() <= HLE_XMEM_TRACE_LIMIT,
            "trace exceeded xmem cap: {}",
            captured.len()
        );
        assert!(
            captured.iter().any(|line| {
                line.contains("XMemAlloc(size=64, attrs=0x4000, route=absent) -> ok")
            })
        );
        assert!(
            captured
                .iter()
                .any(|line| { line.contains("XMemFree(attrs=0x4000, route=absent) -> ok") })
        );
        assert!(captured.iter().any(|line| {
            line.contains("XMemAlloc(size=4096, attrs=0x4000, route=absent) -> skipped")
        }));
        assert!(
            !captured
                .iter()
                .any(|line| line.contains("route=incomplete"))
        );
        assert!(!captured.iter().any(|line| {
            line.contains("XMemAlloc(size=4096, attrs=0x4000, route=absent) -> null")
        }));
        lines_for_check = captured;

        // Drop the active context and trace the no-context route.
        drop(trace);
        drop(guard);
        let trace = TraceGuard::new(true);
        set_hook_config(|cfg| cfg.alloc_result = hook_ptr);
        let no_ctx_ptr = unsafe { alloc(48, 0) };
        assert!(!no_ctx_ptr.is_null());
        unsafe { free(no_ctx_ptr, 0) };
        let no_ctx_lines = recent_hle_calls(256);
        assert!(
            no_ctx_lines
                .iter()
                .any(|line| line.contains("route=no_context"))
        );
        drop(trace);
        lines_for_check.extend(no_ctx_lines);
    }

    for line in &lines_for_check {
        assert!(
            !line.contains(&format!("{:#x}", hook_ptr)),
            "guest/hook pointer leaked: {line}"
        );
        assert!(
            !line.contains(&format!("{:#x}", hook_alloc_addr)),
            "hook address leaked: {line}"
        );
        assert!(
            !line.contains(&format!("{:#x}", hook_free_addr)),
            "hook address leaked: {line}"
        );
        assert!(!line.contains("trace.exe"), "module name leaked: {line}");
        assert!(!line.contains('\n'), "trace line must be single-line");
        if let Some(pos) = line.find("route=") {
            let rest = &line[pos + "route=".len()..];
            let end = rest
                .find(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
                .unwrap_or(rest.len());
            routes.push(rest[..end].to_string());
        }
    }
    for expected in ["hook", "default", "nested", "absent"] {
        assert!(
            routes.iter().any(|r| r == expected),
            "missing route {expected}: {routes:?}"
        );
    }

    // Cap check with many default calls.
    {
        let _guard = KernelContext::enter(&kernel);
        let trace = TraceGuard::new(true);
        for _ in 0..40 {
            let p = unsafe { alloc_default(64, 0) };
            assert!(!p.is_null());
            unsafe { free_default(p, 0) };
        }
        let lines = recent_hle_calls(256);
        assert_eq!(lines.len(), HLE_XMEM_TRACE_LIMIT);
        assert!(
            lines
                .iter()
                .all(|line| line.contains("XMemAlloc(") || line.contains("XMemFree("))
        );
        drop(trace);
    }
    reset_hook_config();
}
