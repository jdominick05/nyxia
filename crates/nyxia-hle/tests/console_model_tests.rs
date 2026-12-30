use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use nyxia_hle::console_model::{ConsoleModel, resolve_console_model};
use nyxia_hle::gamecore::XMemWorkingSetStatistics;
use nyxia_hle::gdk::{
    XSYSTEM_DEVICE_TYPE_XBOX_SERIES_S, XSYSTEM_DEVICE_TYPE_XBOX_SERIES_X,
    win64_xsystem_get_analytics_info, win64_xsystem_get_device_type,
};
use nyxia_hle::kernel::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS};
use nyxia_hle::pe::ImportSymbol;
use nyxia_hle::win32_extra::{MEMORYSTATUSEX, SYSTEM_INFO};
use nyxia_hle::{ExportRegistry, KernelContext, nyxia_guest_fn_ptr, register_kernel_exports};
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::LooseDirVfs;

const GIB: u64 = 1024 * 1024 * 1024;
const TIB: u64 = 1024 * GIB;
const HKLM: usize = 0xFFFF_FFFF_8000_0002;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-hle-console-model-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn new_kernel(prefix: &str) -> (TempDir, Arc<KernelContext>) {
    let dir = TempDir::new(prefix);
    let vfs = Arc::new(LooseDirVfs::open(&dir.0).expect("open loose vfs"));
    let ctx = KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()));
    (dir, ctx)
}

fn resolve_export(reg: &ExportRegistry, dll: &str, name: &str) -> usize {
    reg.resolve(
        dll,
        &ImportSymbol::Name {
            hint: 0,
            name: name.to_string(),
        },
    )
    .unwrap_or_else(|| panic!("missing export {dll}!{name}"))
}

fn cstr_bytes(field: &[u8]) -> &str {
    std::ffi::CStr::from_bytes_until_nul(field)
        .expect("NUL-terminated fixed C string")
        .to_str()
        .expect("UTF-8 string")
}

/// Type and number of the registry value that tells the console model.
fn console_registry_value(reg: &ExportRegistry) -> Result<(u32, u32), u32> {
    let open: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(usize, *const u16, u32, u32, *mut usize) -> i32
    ) = unsafe { std::mem::transmute(resolve_export(reg, "advapi32", "RegOpenKeyExW")) };
    let query: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(usize, *const u16, *mut u32, *mut u32, *mut u8, *mut u32) -> i32
    ) = unsafe { std::mem::transmute(resolve_export(reg, "advapi32", "RegQueryValueExW")) };
    let wide = |text: &str| -> Vec<u16> { text.encode_utf16().chain([0]).collect() };
    let path = wide("Software\\Microsoft\\Windows NT\\CurrentVersion\\OEM");
    let name = wide("ConsoleMode");
    let mut key = 0usize;
    let status = unsafe { open(HKLM, path.as_ptr(), 0, 0, &mut key) } as u32;
    if status != ERROR_SUCCESS {
        return Err(status);
    }
    let (mut kind, mut data, mut size) = (0u32, [0u8; 4], 4u32);
    let status = unsafe {
        query(
            key,
            name.as_ptr(),
            std::ptr::null_mut(),
            &mut kind,
            data.as_mut_ptr(),
            &mut size,
        )
    } as u32;
    if status != ERROR_SUCCESS {
        return Err(status);
    }
    Ok((kind, u32::from_le_bytes(data)))
}

#[test]
fn default_console_model_matches_prior_fixed_answers_byte_for_byte() {
    assert_eq!(ConsoleModel::default(), ConsoleModel::SeriesX);

    let (_dir, ctx) = new_kernel("default-x");
    ctx.set_console_model(ConsoleModel::default());
    let _guard = KernelContext::enter(&ctx);

    let mut reg = ExportRegistry::new();
    register_kernel_exports(&mut reg);

    assert_eq!(
        win64_xsystem_get_device_type(),
        XSYSTEM_DEVICE_TYPE_XBOX_SERIES_X
    );
    assert_eq!(win64_xsystem_get_device_type(), 7);

    let analytics = win64_xsystem_get_analytics_info();
    assert_eq!(cstr_bytes(&analytics.family), "Xbox");
    assert_eq!(cstr_bytes(&analytics.form), "Xbox Series X");
    let mut expected_form = [0u8; 64];
    expected_form[..b"Xbox Series X".len()].copy_from_slice(b"Xbox Series X");
    assert_eq!(analytics.form, expected_form);

    let global_mem_status: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut MEMORYSTATUSEX) -> i32
    ) = unsafe { std::mem::transmute(resolve_export(&reg, "kernelbase", "GlobalMemoryStatusEx")) };
    let mut mem = MEMORYSTATUSEX::default();
    assert_eq!(unsafe { global_mem_status(&mut mem) }, 1);
    assert_eq!(mem.dw_length, std::mem::size_of::<MEMORYSTATUSEX>() as u32);
    assert_eq!(mem.dw_memory_load, 25);
    assert_eq!(mem.ull_total_phys, 16 * GIB);
    assert_eq!(mem.ull_avail_phys, 12 * GIB);
    assert_eq!(mem.ull_total_page_file, 16 * GIB);
    assert_eq!(mem.ull_avail_page_file, 12 * GIB);
    assert_eq!(mem.ull_total_virtual, 128 * TIB);
    assert_eq!(mem.ull_avail_virtual, 127 * TIB);
    assert_eq!(mem.ull_avail_extended_virtual, 0);

    let xmem_stats_fn: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u32, *mut XMemWorkingSetStatistics) -> i32
    ) = unsafe { std::mem::transmute(resolve_export(&reg, "xmem", "XMemGetWorkingSetStatistics")) };
    let mut ws = XMemWorkingSetStatistics::default();
    assert_eq!(unsafe { xmem_stats_fn(0, &mut ws) }, 1);
    assert_eq!(ws.total_physical_bytes, 16 * GIB);

    let get_sys_info: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut SYSTEM_INFO)) =
        unsafe { std::mem::transmute(resolve_export(&reg, "kernelbase", "GetSystemInfo")) };
    let mut sys_info = SYSTEM_INFO::default();
    unsafe { get_sys_info(&mut sys_info) };
    assert_eq!(sys_info.dw_number_of_processors, 16);
    assert_eq!(sys_info.dw_active_processor_mask, 0xFFFF);

    assert_eq!(console_registry_value(&reg), Err(ERROR_FILE_NOT_FOUND));
}

#[test]
fn series_s_changes_all_covered_calls_together_and_keeps_sessions_isolated() {
    let (_dir_x, ctx_x) = new_kernel("isolated-x");
    ctx_x.set_console_model(ConsoleModel::SeriesX);

    let (_dir_s, ctx_s) = new_kernel("isolated-s");
    ctx_s.set_console_model(ConsoleModel::SeriesS);

    let mut reg = ExportRegistry::new();
    register_kernel_exports(&mut reg);
    let global_mem_status: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut MEMORYSTATUSEX) -> i32
    ) = unsafe { std::mem::transmute(resolve_export(&reg, "kernelbase", "GlobalMemoryStatusEx")) };
    let xmem_stats_fn: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u32, *mut XMemWorkingSetStatistics) -> i32
    ) = unsafe { std::mem::transmute(resolve_export(&reg, "xmem", "XMemGetWorkingSetStatistics")) };
    let get_sys_info: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut SYSTEM_INFO)) =
        unsafe { std::mem::transmute(resolve_export(&reg, "kernelbase", "GetSystemInfo")) };
    let get_active_procs: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(u16) -> u32) = unsafe {
        std::mem::transmute(resolve_export(
            &reg,
            "kernelbase",
            "GetActiveProcessorCount",
        ))
    };
    let get_affinity: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(usize, *mut usize, *mut usize) -> i32
    ) = unsafe {
        std::mem::transmute(resolve_export(&reg, "kernelbase", "GetProcessAffinityMask"))
    };

    {
        let _guard_s = KernelContext::enter(&ctx_s);

        // Covered device type and analytics info calls all report Series S.
        assert_eq!(
            win64_xsystem_get_device_type(),
            XSYSTEM_DEVICE_TYPE_XBOX_SERIES_S
        );
        assert_eq!(win64_xsystem_get_device_type(), 6);

        let analytics = win64_xsystem_get_analytics_info();
        assert_eq!(cstr_bytes(&analytics.family), "Xbox");
        assert_eq!(cstr_bytes(&analytics.form), "Xbox Series S");
        let mut expected_form = [0u8; 64];
        expected_form[..b"Xbox Series S".len()].copy_from_slice(b"Xbox Series S");
        assert_eq!(analytics.form, expected_form);

        // Covered memory calls report Series S 10 GiB total and 7.5 GiB available (12/16 share).
        let mut mem = MEMORYSTATUSEX::default();
        assert_eq!(unsafe { global_mem_status(&mut mem) }, 1);
        assert_eq!(mem.dw_memory_load, 25);
        assert_eq!(mem.ull_total_phys, 10 * GIB);
        assert_eq!(mem.ull_avail_phys, 7_680 * 1024 * 1024);
        assert_eq!(mem.ull_total_page_file, 10 * GIB);
        assert_eq!(mem.ull_avail_page_file, 7_680 * 1024 * 1024);
        assert_eq!(mem.ull_total_virtual, 128 * TIB);
        assert_eq!(mem.ull_avail_virtual, 127 * TIB);

        let mut ws = XMemWorkingSetStatistics::default();
        assert_eq!(unsafe { xmem_stats_fn(0, &mut ws) }, 1);
        assert_eq!(ws.total_physical_bytes, 10 * GIB);

        // Processor layout and masks stay identical (8 cores / 16 logical processors on both).
        let mut sys_info = SYSTEM_INFO::default();
        unsafe { get_sys_info(&mut sys_info) };
        assert_eq!(sys_info.dw_number_of_processors, 16);
        assert_eq!(sys_info.dw_active_processor_mask, 0xFFFF);
        assert_eq!(unsafe { get_active_procs(0) }, 16);
        let (mut proc_mask, mut sys_mask) = (0usize, 0usize);
        assert_eq!(unsafe { get_affinity(0, &mut proc_mask, &mut sys_mask) }, 1);
        assert_eq!((proc_mask, sys_mask), (0xFFFF, 0xFFFF));

        // The registry value that only a Series S has.
        assert_eq!(console_registry_value(&reg), Ok((4, 0x60)));
    }

    // Sibling Series X session stays unaffected by the Series S session.
    {
        let _guard_x = KernelContext::enter(&ctx_x);
        assert_eq!(console_registry_value(&reg), Err(ERROR_FILE_NOT_FOUND));
        assert_eq!(win64_xsystem_get_device_type(), 7);
        assert_eq!(
            cstr_bytes(&win64_xsystem_get_analytics_info().form),
            "Xbox Series X"
        );
        let mut mem = MEMORYSTATUSEX::default();
        assert_eq!(unsafe { global_mem_status(&mut mem) }, 1);
        assert_eq!(mem.ull_total_phys, 16 * GIB);
        assert_eq!(mem.ull_avail_phys, 12 * GIB);
        let mut ws = XMemWorkingSetStatistics::default();
        assert_eq!(unsafe { xmem_stats_fn(0, &mut ws) }, 1);
        assert_eq!(ws.total_physical_bytes, 16 * GIB);
    }
}

#[test]
fn env_override_takes_precedence_over_configured_model() {
    assert_eq!(
        resolve_console_model(ConsoleModel::SeriesX, Some(ConsoleModel::SeriesS)),
        ConsoleModel::SeriesS
    );
    assert_eq!(
        resolve_console_model(ConsoleModel::SeriesS, Some(ConsoleModel::SeriesX)),
        ConsoleModel::SeriesX
    );
    assert_eq!(
        resolve_console_model(ConsoleModel::SeriesS, None),
        ConsoleModel::SeriesS
    );
    assert_eq!(
        resolve_console_model(ConsoleModel::SeriesX, None),
        ConsoleModel::SeriesX
    );
}
