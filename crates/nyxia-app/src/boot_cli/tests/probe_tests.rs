#[cfg(target_arch = "x86_64")]
use super::TRACE_TEST_LOCK;
use super::build_synthetic_pe;
#[cfg(all(windows, target_arch = "x86_64"))]
use crate::boot_cli::probe::run_boot_probe_cli_inner;
use crate::boot_cli::probe::{LAST_TIMEOUT_PHASE_MS, build_boot_d3d12_context};
#[cfg(all(windows, target_arch = "x86_64"))]
use crate::boot_cli::summary::SessionHostShutdownGuard;
use crate::boot_cli::*;
use crate::boot_summary::BootVerbosity;
#[cfg(all(windows, target_arch = "x86_64"))]
use crate::pipeline_cache::PipelineCacheSaver;
use gantry_host_api::HostGpu;
use nyxia_d3d12::FrameSink;
#[cfg(all(windows, target_arch = "x86_64"))]
use nyxia_d3d12::{PresentedFrame, SessionHostGpu};
use nyxia_hle::KernelContext;
use nyxia_hle::pe::{
    IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DIRECTORY_ENTRY_TLS,
    IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_SCN_MEM_EXECUTE,
    IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE,
};
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::{SzvdOptions, SzvdWriter, TitleVfs};
use std::sync::Arc;
#[cfg(all(windows, target_arch = "x86_64"))]
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

#[test]
fn boot_probe_map_init_and_entry_stages_work_on_synthetic_szvd() {
    #[cfg(target_arch = "x86_64")]
    let _trace_lock = TRACE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = std::env::temp_dir().join(format!("nyxia-boot-probe-test-{}", std::process::id()));
    let src_dir = tmp.join("src");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&src_dir).unwrap();

    // Build sib.dll:
    // - DllMain at RVA 0x1000 (file 0x200): `mov eax, 1; ret` (returns TRUE)
    // - Export 1 (`SibGetCode`) at RVA 0x1010 (file 0x210): `mov eax, 42; ret`
    let mut sib_dll = build_synthetic_pe(
        true,
        &["SibStub", "SibGetCode"],
        &[("kernel32.dll", &["GetCurrentThreadId"])],
        &[],
        1,
    );
    sib_dll[0x200..0x206].copy_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);
    sib_dll[0x210..0x216].copy_from_slice(&[0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3]);
    std::fs::write(src_dir.join("sib.dll"), &sib_dll).unwrap();

    // Build app.exe importing `sib.dll!SibGetCode`, with entry at RVA 0x1000 (file 0x200)
    // executing `jmp qword ptr [rip + disp32]` -> IAT slot for `SibGetCode`.
    let mut app_exe = build_synthetic_pe(false, &[], &[("sib.dll", &["SibGetCode"])], &[], 2);
    let imp_dd_off = 0x98 + 112 + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
    let desc_rva = u32::from_le_bytes(app_exe[imp_dd_off..imp_dd_off + 4].try_into().unwrap());
    let desc_off = 0x400 + (desc_rva - 0x2000) as usize;
    let iat_rva = u32::from_le_bytes(app_exe[desc_off + 16..desc_off + 20].try_into().unwrap());
    let disp32 = (iat_rva as i32) - 0x1006;
    app_exe[0x200..0x202].copy_from_slice(&[0xFF, 0x25]);
    app_exe[0x202..0x206].copy_from_slice(&disp32.to_le_bytes());
    std::fs::write(src_dir.join("app.exe"), &app_exe).unwrap();

    let szvd_path = tmp.join("probe.szvd");
    SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

    // Stage Map: maps modules, registers .pdata, passes RtlPcToFileHeader self-check.
    let map_report =
        run_boot_probe(&szvd_path, None, BootStage::Map, 5000, None, false, false).unwrap();
    assert!(
        map_report.contains("Boot Probe (Stage: map):"),
        "{map_report}"
    );
    assert!(
        map_report.contains("Entry Executable: app.exe"),
        "{map_report}"
    );
    assert!(
        map_report.contains("RtlPcToFileHeader=PASS"),
        "{map_report}"
    );
    assert!(map_report.contains("pdata=2"), "{map_report}");
    assert!(
        map_report.contains("Total Mapped Footprint:"),
        "{map_report}"
    );

    // Stage Init: executes real Win64 DllMain(DLL_PROCESS_ATTACH) & clean detach.
    #[cfg(target_arch = "x86_64")]
    {
        let init_report =
            run_boot_probe(&szvd_path, None, BootStage::Init, 5000, None, false, false).unwrap();
        assert!(
            init_report.contains("Boot Probe (Stage: init):"),
            "{init_report}"
        );
        assert!(init_report.contains("attached=true"), "{init_report}");
        assert!(
            init_report.contains("Status: INIT_OK (clean detach)"),
            "{init_report}"
        );

        // Stage Entry: invokes app.exe entry -> sib.dll!SibGetCode -> exit code 42.
        let entry_report =
            run_boot_probe(&szvd_path, None, BootStage::Entry, 5000, None, false, false).unwrap();
        assert!(
            entry_report.contains("Boot Probe (Stage: entry):"),
            "{entry_report}"
        );
        assert!(
            entry_report.contains("Entry Exit Code: 42"),
            "{entry_report}"
        );
        assert!(entry_report.contains("Status: EXITED"), "{entry_report}");

        // Stage Entry with ExitProcess landing pad: `mov ecx, 77; jmp qword ptr [rip + disp32]` -> ExitProcess(77).
        let mut exit_exe =
            build_synthetic_pe(false, &[], &[("kernel32.dll", &["ExitProcess"])], &[], 1);
        let imp_dd_off = 0x98 + 112 + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
        let desc_rva = u32::from_le_bytes(exit_exe[imp_dd_off..imp_dd_off + 4].try_into().unwrap());
        let desc_off = 0x400 + (desc_rva - 0x2000) as usize;
        let iat_rva =
            u32::from_le_bytes(exit_exe[desc_off + 16..desc_off + 20].try_into().unwrap());
        // mov ecx, 77 (5 bytes: B9 4D 00 00 00) + jmp [rip + disp32] (6 bytes: FF 25 disp32)
        let disp32 = (iat_rva as i32) - 0x100B;
        exit_exe[0x200..0x207].copy_from_slice(&[0xB9, 0x4D, 0x00, 0x00, 0x00, 0xFF, 0x25]);
        exit_exe[0x207..0x20B].copy_from_slice(&disp32.to_le_bytes());

        let exit_dir = tmp.join("exit_proc");
        std::fs::create_dir_all(&exit_dir).unwrap();
        std::fs::write(exit_dir.join("exit_app.exe"), &exit_exe).unwrap();
        let exit_szvd = tmp.join("exit_proc.szvd");
        SzvdWriter::pack_dir(&exit_dir, &exit_szvd, SzvdOptions::default()).unwrap();

        let exit_report =
            run_boot_probe(&exit_szvd, None, BootStage::Entry, 5000, None, false, false).unwrap();
        assert!(exit_report.contains("Entry Exit Code: 77"), "{exit_report}");
        assert!(exit_report.contains("Status: EXITED"), "{exit_report}");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn boot_probe_entry_get_module_handle_null_returns_pe_lfanew() {
    let _trace_lock = TRACE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp =
        std::env::temp_dir().join(format!("nyxia-boot-probe-gmh-test-{}", std::process::id()));
    let src_dir = tmp.join("src");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&src_dir).unwrap();

    let mut exe = build_synthetic_pe(
        false,
        &[],
        &[("KERNEL32.dll", &["GetModuleHandleW"])],
        &[],
        1,
    );
    let imp_dd_off = 0x98 + 112 + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
    let desc_rva = u32::from_le_bytes(exe[imp_dd_off..imp_dd_off + 4].try_into().unwrap());
    let desc_off = 0x400 + (desc_rva - 0x2000) as usize;
    let iat_rva = u32::from_le_bytes(exe[desc_off + 16..desc_off + 20].try_into().unwrap());

    // Entry at RVA 0x1000 (file 0x200):
    //   48 83 EC 28        sub rsp, 0x28
    //   31 C9              xor ecx, ecx
    //   FF 15 <disp32>     call qword ptr [rip + disp32]  ; GetModuleHandleW(NULL)
    //   8B 40 3C           mov eax, dword ptr [rax + 0x3C] ; IMAGE_DOS_HEADER.e_lfanew (0x80)
    //   48 83 C4 28        add rsp, 0x28
    //   C3                 ret
    let disp32 = (iat_rva as i32) - 0x100C;
    exe[0x200..0x208].copy_from_slice(&[0x48, 0x83, 0xEC, 0x28, 0x31, 0xC9, 0xFF, 0x15]);
    exe[0x208..0x20C].copy_from_slice(&disp32.to_le_bytes());
    exe[0x20C..0x214].copy_from_slice(&[0x8B, 0x40, 0x3C, 0x48, 0x83, 0xC4, 0x28, 0xC3]);

    std::fs::write(src_dir.join("gmh_app.exe"), &exe).unwrap();
    let szvd_path = tmp.join("gmh_probe.szvd");
    SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

    let report =
        run_boot_probe(&szvd_path, None, BootStage::Entry, 5000, None, false, false).unwrap();
    assert!(
        report.contains("Entry Exit Code: 128"),
        "expected e_lfanew=0x80 (128), got:\n{report}"
    );
    assert!(report.contains("Status: EXITED"), "{report}");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn boot_probe_entry_trace_hle_captures_recent_calls() {
    let _trace_lock = TRACE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-boot-probe-trace-hle-test-{}",
        std::process::id()
    ));
    let src_dir = tmp.join("src");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&src_dir).unwrap();

    let mut exe = build_synthetic_pe(
        false,
        &[],
        &[("KERNEL32.dll", &["GetModuleHandleW"])],
        &[],
        1,
    );
    let imp_dd_off = 0x98 + 112 + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
    let desc_rva = u32::from_le_bytes(exe[imp_dd_off..imp_dd_off + 4].try_into().unwrap());
    let desc_off = 0x400 + (desc_rva - 0x2000) as usize;
    let iat_rva = u32::from_le_bytes(exe[desc_off + 16..desc_off + 20].try_into().unwrap());

    let disp32 = (iat_rva as i32) - 0x100C;
    exe[0x200..0x208].copy_from_slice(&[0x48, 0x83, 0xEC, 0x28, 0x31, 0xC9, 0xFF, 0x15]);
    exe[0x208..0x20C].copy_from_slice(&disp32.to_le_bytes());
    exe[0x20C..0x214].copy_from_slice(&[0x8B, 0x40, 0x3C, 0x48, 0x83, 0xC4, 0x28, 0xC3]);

    std::fs::write(src_dir.join("gmh_trace_app.exe"), &exe).unwrap();
    let szvd_path = tmp.join("gmh_trace_probe.szvd");
    SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

    let report =
        run_boot_probe(&szvd_path, None, BootStage::Entry, 5000, None, false, true).unwrap();
    assert!(
        report.contains("Entry Exit Code: 128"),
        "expected e_lfanew=0x80 (128), got:\n{report}"
    );
    assert!(report.contains("Status: EXITED"), "{report}");
    assert!(report.contains("Recent HLE Calls:"), "{report}");
    assert!(report.contains("GetModuleHandleW"), "{report}");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[cfg(not(target_arch = "x86_64"))]
#[test]
fn boot_probe_init_and_entry_require_x86_64_host() {
    let missing = Path::new("missing-arm-guest-refuse.szvd");
    for stage in [BootStage::Init, BootStage::Entry] {
        let err = run_boot_probe(missing, None, stage, 5000, None, false, false).unwrap_err();
        let text = format!("{err:#}");
        assert!(
            text.contains("requires an x86-64 host"),
            "stage {stage:?} refused with unexpected error: {text}"
        );
        assert!(
            !text.contains("open .szvd"),
            "architecture refusal must happen before archive open: {text}"
        );
    }
}

fn build_synthetic_tls_pe(size_of_zero_fill: u32) -> Vec<u8> {
    // Build a synthetic PE32+ .exe with:
    // - .text @ RVA 0x1000 (file 0x200..0x400)
    // - .rdata @ RVA 0x2000 (file 0x400..0x600) holding .reloc
    // - .tls @ RVA 0x3000 (file 0x600..0x800) holding AddressOfIndex, template, callbacks, IMAGE_TLS_DIRECTORY64
    let image_base: u64 = 0x0000_0001_4000_0000;
    let mut pe = vec![0u8; 0x800];
    pe[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes()); // MZ
    pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    pe[0x80..0x84].copy_from_slice(b"PE\0\0");

    let coff = 0x84;
    pe[coff..coff + 2].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
    pe[coff + 2..coff + 4].copy_from_slice(&3u16.to_le_bytes()); // 3 sections
    pe[coff + 16..coff + 18].copy_from_slice(&240u16.to_le_bytes());
    pe[coff + 18..coff + 20].copy_from_slice(&0x0022u16.to_le_bytes());

    let opt = 0x98;
    pe[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
    pe[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // AddressOfEntryPoint
    pe[opt + 24..opt + 32].copy_from_slice(&image_base.to_le_bytes());
    pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
    pe[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes()); // FileAlignment
    pe[opt + 56..opt + 60].copy_from_slice(&0x4000u32.to_le_bytes()); // SizeOfImage
    pe[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes()); // SizeOfHeaders
    pe[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes()); // Subsystem
    pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes

    let dd_base = opt + 112;
    let set_dd = |buf: &mut [u8], idx: usize, rva: u32, size: u32| {
        let off = dd_base + idx * 8;
        buf[off..off + 4].copy_from_slice(&rva.to_le_bytes());
        buf[off + 4..off + 8].copy_from_slice(&size.to_le_bytes());
    };

    // Section 0: .text
    let sec0 = opt + 240;
    pe[sec0..sec0 + 5].copy_from_slice(b".text");
    pe[sec0 + 8..sec0 + 12].copy_from_slice(&0x200u32.to_le_bytes());
    pe[sec0 + 12..sec0 + 16].copy_from_slice(&0x1000u32.to_le_bytes());
    pe[sec0 + 16..sec0 + 20].copy_from_slice(&0x200u32.to_le_bytes());
    pe[sec0 + 20..sec0 + 24].copy_from_slice(&0x200u32.to_le_bytes());
    pe[sec0 + 36..sec0 + 40].copy_from_slice(
        &(0x0000_0020u32 | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ).to_le_bytes(),
    );

    // Section 1: .rdata
    let sec1 = sec0 + 40;
    pe[sec1..sec1 + 6].copy_from_slice(b".rdata");
    pe[sec1 + 8..sec1 + 12].copy_from_slice(&0x200u32.to_le_bytes());
    pe[sec1 + 12..sec1 + 16].copy_from_slice(&0x2000u32.to_le_bytes());
    pe[sec1 + 16..sec1 + 20].copy_from_slice(&0x200u32.to_le_bytes());
    pe[sec1 + 20..sec1 + 24].copy_from_slice(&0x400u32.to_le_bytes());
    pe[sec1 + 36..sec1 + 40].copy_from_slice(&IMAGE_SCN_MEM_READ.to_le_bytes());

    // Section 2: .tls
    let sec2 = sec1 + 40;
    pe[sec2..sec2 + 4].copy_from_slice(b".tls");
    pe[sec2 + 8..sec2 + 12].copy_from_slice(&0x200u32.to_le_bytes());
    pe[sec2 + 12..sec2 + 16].copy_from_slice(&0x3000u32.to_le_bytes());
    pe[sec2 + 16..sec2 + 20].copy_from_slice(&0x200u32.to_le_bytes());
    pe[sec2 + 20..sec2 + 24].copy_from_slice(&0x600u32.to_le_bytes());
    pe[sec2 + 36..sec2 + 40]
        .copy_from_slice(&(IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE).to_le_bytes());

    // .tls layout (RVA 0x3000, file offset 0x600):
    // +0x00 (RVA 0x3000): AddressOfIndex target (u32)
    // +0x08 (RVA 0x3008): 4-byte raw TLS template (zeros)
    // +0x10 (RVA 0x3010): Callbacks array [image_base + 0x1020, 0]
    // +0x20 (RVA 0x3020): IMAGE_TLS_DIRECTORY64 (40 bytes)
    let tls_index_rva: i32 = 0x3000;
    pe[0x610..0x618].copy_from_slice(&(image_base + 0x1020).to_le_bytes());
    pe[0x620..0x628].copy_from_slice(&(image_base + 0x3008).to_le_bytes()); // StartAddressOfRawData
    pe[0x628..0x630].copy_from_slice(&(image_base + 0x300C).to_le_bytes()); // EndAddressOfRawData
    pe[0x630..0x638].copy_from_slice(&(image_base + 0x3000).to_le_bytes()); // AddressOfIndex
    pe[0x638..0x640].copy_from_slice(&(image_base + 0x3010).to_le_bytes()); // AddressOfCallBacks
    pe[0x640..0x644].copy_from_slice(&size_of_zero_fill.to_le_bytes()); // SizeOfZeroFill
    set_dd(&mut pe, IMAGE_DIRECTORY_ENTRY_TLS, 0x3020, 40);

    // .reloc in .rdata (RVA 0x2000, file offset 0x400): DIR64 relocs for page 0x3000
    pe[0x400..0x404].copy_from_slice(&0x3000u32.to_le_bytes()); // VirtualAddress
    pe[0x404..0x408].copy_from_slice(&20u32.to_le_bytes()); // SizeOfBlock (8 + 6*2)
    let reloc_entries: [u16; 6] = [
        0xA010, // callbacks[0]
        0xA020, // StartAddressOfRawData
        0xA028, // EndAddressOfRawData
        0xA030, // AddressOfIndex
        0xA038, // AddressOfCallBacks
        0x0000, // padding
    ];
    for (i, entry) in reloc_entries.iter().enumerate() {
        pe[0x408 + i * 2..0x40A + i * 2].copy_from_slice(&entry.to_le_bytes());
    }
    set_dd(&mut pe, IMAGE_DIRECTORY_ENTRY_BASERELOC, 0x2000, 20);

    // Entry point @ RVA 0x1000 (file 0x200):
    //   8B 05 <disp32>              mov eax, dword ptr [rip + disp32]  ; *AddressOfIndex
    //   65 48 8B 0C 25 58 00 00 00  mov rcx, qword ptr gs:[0x58]
    //   48 8B 0C C1                 mov rcx, qword ptr [rcx + rax*8]
    //   8B 01                       mov eax, dword ptr [rcx]
    //   C3                          ret
    let entry_disp = tls_index_rva - 0x1006;
    pe[0x200..0x202].copy_from_slice(&[0x8B, 0x05]);
    pe[0x202..0x206].copy_from_slice(&entry_disp.to_le_bytes());
    pe[0x206..0x216].copy_from_slice(&[
        0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rcx, gs:[0x58]
        0x48, 0x8B, 0x0C, 0xC1, // mov rcx, [rcx + rax*8]
        0x8B, 0x01, // mov eax, [rcx]
        0xC3, // ret
    ]);

    // TLS callback @ RVA 0x1020 (file 0x220):
    //   83 FA 01                    cmp edx, 1                         ; DLL_PROCESS_ATTACH
    //   75 19                       jne +0x19
    //   8B 05 <disp32>              mov eax, dword ptr [rip + disp32]  ; *AddressOfIndex
    //   65 48 8B 0C 25 58 00 00 00  mov rcx, qword ptr gs:[0x58]
    //   48 8B 0C C1                 mov rcx, qword ptr [rcx + rax*8]
    //   C7 01 BE BA FE CA           mov dword ptr [rcx], 0xCAFEBABE
    //   C3                          ret
    let cb_disp = tls_index_rva - 0x102B;
    pe[0x220..0x227].copy_from_slice(&[0x83, 0xFA, 0x01, 0x75, 0x19, 0x8B, 0x05]);
    pe[0x227..0x22B].copy_from_slice(&cb_disp.to_le_bytes());
    pe[0x22B..0x23F].copy_from_slice(&[
        0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rcx, gs:[0x58]
        0x48, 0x8B, 0x0C, 0xC1, // mov rcx, [rcx + rax*8]
        0xC7, 0x01, 0xBE, 0xBA, 0xFE, 0xCA, // mov dword ptr [rcx], 0xCAFEBABE
        0xC3, // ret
    ]);

    pe
}

#[test]
fn boot_probe_map_reports_static_tls_metadata() {
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-boot-probe-map-tls-test-{}",
        std::process::id()
    ));
    let src_dir = tmp.join("src");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&src_dir).unwrap();

    let pe = build_synthetic_tls_pe(16);
    std::fs::write(src_dir.join("tls_map_app.exe"), &pe).unwrap();
    let szvd_path = tmp.join("tls_map_probe.szvd");
    SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

    let report =
        run_boot_probe(&szvd_path, None, BootStage::Map, 5000, None, false, false).unwrap();
    assert!(
        report.contains("tls_raw=4B tls_zero=16B"),
        "expected static TLS metadata in Map report, got:\n{report}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn boot_probe_entry_preserves_static_tls_callback_slot_on_same_thread() {
    let _trace_lock = TRACE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-boot-probe-static-tls-test-{}",
        std::process::id()
    ));
    let src_dir = tmp.join("src");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&src_dir).unwrap();

    let pe = build_synthetic_tls_pe(0);
    std::fs::write(src_dir.join("tls_app.exe"), &pe).unwrap();
    let szvd_path = tmp.join("tls_probe.szvd");
    SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

    let report =
        run_boot_probe(&szvd_path, None, BootStage::Entry, 5000, None, false, false).unwrap();
    let expected_exit = format!("Entry Exit Code: {}", 0xCAFE_BABEu32 as i32);
    assert!(
        report.contains(&expected_exit),
        "expected static TLS callback value ({expected_exit}), got:\n{report}"
    );
    assert!(report.contains("Status: EXITED"), "{report}");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn boot_probe_d3d12_context_wiring_installs_allocator_and_query() {
    use gantry_host_api::mock::MockHost;
    use nyxia_vfs::LooseDirVfs;

    let tmp = std::env::temp_dir().join(format!(
        "nyxia-app-boot-wiring-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(&tmp).unwrap());
    let kernel = KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()));
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let ctx = build_boot_d3d12_context(
        host,
        Arc::new(FrameSink::new()),
        Some(Arc::new(|_| {})),
        &kernel,
    );
    assert!(ctx.virtual_allocation_query.is_some());
    assert!(ctx.event_signaler.is_some());
    let allocator = ctx
        .resource_allocator
        .as_ref()
        .expect("boot-probe D3D12 context must install the guest resource allocator");
    // No guest hooks in this synthetic context -> Adapter maps Absent to Skipped.
    assert_eq!(
        allocator.allocate(4096, 0x4000),
        nyxia_d3d12::GuestAllocationOutcome::Skipped
    );
    allocator.free(0x1234, 0x4000);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn boot_probe_entry_timeout_reports_bounded_status_thread_summary_and_recent_calls() {
    let _trace_lock = TRACE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-boot-probe-timeout-test-{}",
        std::process::id()
    ));
    let src_dir = tmp.join("src");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&src_dir).unwrap();

    let mut exe = build_synthetic_pe(
        false,
        &[],
        &[("KERNEL32.dll", &["GetModuleHandleW", "Sleep"])],
        &[],
        1,
    );
    // The timeout path intentionally leaks this guest image mapped while the
    // detached worker blocks forever. Give the blocking PE a unique 64 KiB-aligned
    // high ImageBase (OptionalHeader offset 24) instead of the default
    // 0x0000_0001_4000_0000 so the leaked mapping never occupies the default base
    // used by unrelated tests in this binary (for example the mock-host homebrew
    // PE test, which would then have to relocate away from its ImageBase).
    exe[0x98 + 24..0x98 + 32].copy_from_slice(&0x0000_0002_0000_0000u64.to_le_bytes());
    let imp_dd_off = 0x98 + 112 + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
    let desc_rva = u32::from_le_bytes(exe[imp_dd_off..imp_dd_off + 4].try_into().unwrap());
    let desc_off = 0x400 + (desc_rva - 0x2000) as usize;
    let iat_rva = u32::from_le_bytes(exe[desc_off + 16..desc_off + 20].try_into().unwrap());

    // Entry at RVA 0x1000 (file 0x200):
    //   48 83 EC 28          sub rsp, 0x28
    //   31 C9                xor ecx, ecx
    //   FF 15 <disp1>        call qword ptr [rip + disp1] ; GetModuleHandleW(NULL)
    //   B9 FF FF FF FF       mov ecx, 0xFFFFFFFF          ; INFINITE
    //   FF 15 <disp2>        call qword ptr [rip + disp2] ; Sleep(INFINITE) blocks host thread
    let disp1 = (iat_rva as i32) - 0x100C;
    let disp2 = ((iat_rva + 8) as i32) - 0x1017;
    exe[0x200..0x208].copy_from_slice(&[0x48, 0x83, 0xEC, 0x28, 0x31, 0xC9, 0xFF, 0x15]);
    exe[0x208..0x20C].copy_from_slice(&disp1.to_le_bytes());
    exe[0x20C..0x211].copy_from_slice(&[0xB9, 0xFF, 0xFF, 0xFF, 0xFF]);
    exe[0x211..0x213].copy_from_slice(&[0xFF, 0x15]);
    exe[0x213..0x217].copy_from_slice(&disp2.to_le_bytes());

    std::fs::write(src_dir.join("block_app.exe"), &exe).unwrap();
    let szvd_path = tmp.join("block_probe.szvd");
    SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

    let summary_path = tmp.join("timeout_summary.json");
    let opts = BootProbeCliOptions {
        path: &szvd_path,
        entry: None,
        stage: BootStage::Entry,
        timeout_ms: 300,
        device: None,
        validation: false,
        trace_hle: true,
        verbosity: BootVerbosity::Normal,
        summary_json: Some(&summary_path),
        d3d12_trace_enabled: false,
        dump_first_frame: None,
        dump_first_nonblack_frame: None,
        dump_last_frame: None,
        dump_frame_at: &[],
        pipeline_cache: None,
        shader_cache: None,
        save_dir: None,
        debug_channel: None,
    };
    LAST_TIMEOUT_PHASE_MS.store(u64::MAX, std::sync::atomic::Ordering::Relaxed);
    let started = std::time::Instant::now();
    let mut captured = Vec::<u8>::new();
    run_boot_probe_cli(&opts, &mut captured).unwrap();
    let elapsed = started.elapsed();
    let report = String::from_utf8(captured).unwrap();
    let timeout_phase_ms = LAST_TIMEOUT_PHASE_MS.load(std::sync::atomic::Ordering::Relaxed);
    // The outer bound is dominated by software Vulkan (lavapipe) initialization inside
    // run_boot_probe, which can take several seconds on CI. The separate timeout-phase
    // measurement below tightly guards the 300 ms timeout plus report append and
    // non-blocking teardown.
    assert!(
        elapsed < Duration::from_secs(20),
        "boot probe timeout must return promptly, took {elapsed:?}"
    );
    assert!(
        timeout_phase_ms >= 200 && timeout_phase_ms < 2000,
        "boot probe timeout phase (300 ms timeout + report append + teardown) must be tightly bounded, took {timeout_phase_ms} ms"
    );
    assert!(report.contains("Boot Probe (Stage: entry):"), "{report}");
    assert!(
        report.contains("Entry Point VA: 0x0000000200001000"),
        "blocking test PE must map at its unique ImageBase:\n{report}"
    );
    assert!(
        report.contains("Status: TIMEOUT after 300 ms"),
        "missing TIMEOUT status:\n{report}"
    );
    assert!(
        report.contains(
            "Thread Summary: created=0 running=0 suspended=0 exited=0 open_thread_handles=0 unknown=0 table_contended=false"
        ),
        "missing deterministic thread summary:\n{report}"
    );
    assert!(
        report.contains("Pending Thread Handles: (none)"),
        "missing pending handles line:\n{report}"
    );
    let recent_pos = report
        .find("Recent HLE Calls:")
        .unwrap_or_else(|| panic!("missing Recent HLE Calls section:\n{report}"));
    let recent_section = &report[recent_pos..];
    assert!(
        recent_section.contains("GetModuleHandleW("),
        "recent calls missing GetModuleHandleW:\n{report}"
    );
    assert_eq!(
        report.matches("Recent HLE Calls:").count(),
        1,
        "duplicate Recent HLE Calls section:\n{report}"
    );

    let raw_json = std::fs::read_to_string(&summary_path).unwrap();
    assert!(raw_json.ends_with('\n'));
    let summary: serde_json::Value = serde_json::from_str(&raw_json).unwrap();
    assert_eq!(summary["schema_version"], 1);
    assert_eq!(summary["stage"], "entry");
    assert_eq!(summary["status"], "TIMEOUT");
    assert!(summary["exit_code"].is_null());
    assert_eq!(summary["timeout_ms"], 300);
    assert_eq!(summary["entry"], "block_app.exe");
    assert_eq!(summary["hle"]["trace_requested"], true);
    assert!(summary["hle"]["recent_calls_retained"].as_u64().unwrap() >= 1);
    let gpu = summary["gpu_runtime"].as_str().unwrap();
    assert!(gpu == "vulkan_1_3" || gpu == "cpu_only_hle", "{gpu}");
    assert_eq!(summary["d3d12"]["trace_enabled"], false);
    assert_eq!(summary["frames_presented"], 0);
    assert_eq!(summary["first_frame_dumped"], false);
    assert!(summary["first_frame_dimensions"].is_null());
    for key in [
        "successful_compute_psos",
        "successful_graphics_psos",
        "compute_dispatches",
        "draw_calls",
        "command_list_submissions",
        "completed_gpu_submissions",
        "presented_frames",
        "draw_calls_attempted",
        "draw_calls_rejected",
        "compute_dispatches_attempted",
        "compute_dispatches_rejected",
        "execute_indirect_calls",
        "render_target_clears",
        "cmdlist_close_errors",
        "cmdlist_reset_errors",
    ] {
        assert!(summary["gpu_milestones"][key].is_u64(), "missing {key}");
    }
    assert!(summary.get("host_resources").is_some());
    if gpu == "vulkan_1_3" {
        assert!(summary["host_resources"].is_object());
        for key in [
            "command_lists",
            "buffers",
            "textures",
            "texture_views",
            "graphics_pipelines",
            "compute_pipelines",
            "heaps",
            "descriptor_heaps",
            "fences",
            "root_signatures",
        ] {
            for field in ["live", "peak", "created", "destroyed"] {
                assert!(
                    summary["host_resources"][key][field].is_u64(),
                    "missing host_resources.{key}.{field}"
                );
            }
        }
        for byte_key in [
            "live_buffer_bytes",
            "peak_buffer_bytes",
            "live_texture_estimated_bytes",
            "peak_texture_estimated_bytes",
            "live_heap_bytes",
            "peak_heap_bytes",
        ] {
            assert!(
                summary["host_resources"][byte_key].is_u64(),
                "missing host_resources.{byte_key}"
            );
        }
    } else {
        assert!(summary["host_resources"].is_null());
    }
    for key in [
        "strict_ok",
        "approx_fallback_ok",
        "bvh_software_ok",
        "approx_and_bvh_software_ok",
        "bvh_stub_fallback_ok",
        "approx_and_bvh_stub_ok",
    ] {
        assert!(
            summary["fssm_shader_compilation"][key].is_u64(),
            "missing fssm_shader_compilation.{key}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn boot_probe_entry_guest_int3_recovers_tears_down_host_writes_summary_and_dumps_first_frame() {
    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
        DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
        ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
    };
    use gantry_host_api::descriptor::{
        Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
    };
    use gantry_host_api::device::{AdapterInfo, Api, DeviceInfo, Features};
    use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
    use gantry_host_api::resource::{
        BufferDesc, GpuAddress, MappedRange, TextureDesc, TextureViewDesc,
    };
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
    use gantry_host_api::{
        BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
        GraphicsPipelineId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
    };

    struct MockBootHost {
        adapter: AdapterInfo,
        features: Features,
        device_info: DeviceInfo,
        wait_idle_calls: Arc<std::sync::atomic::AtomicUsize>,
        dropped: Arc<AtomicBool>,
    }

    impl Drop for MockBootHost {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::Release);
        }
    }

    impl HostGpu for MockBootHost {
        fn adapter_info(&self) -> &AdapterInfo {
            &self.adapter
        }
        fn device_info(&self) -> DeviceInfo {
            self.device_info
        }
        fn features(&self) -> &Features {
            &self.features
        }
        fn create_buffer(&self, _desc: &BufferDesc) -> GpuResult<BufferId> {
            Ok(BufferId::new(1, 0))
        }
        fn destroy_buffer(&self, _buffer: BufferId) {}
        fn buffer_desc(&self, _buffer: BufferId) -> GpuResult<BufferDesc> {
            Err(GpuError::InvalidHandle)
        }
        fn buffer_address(&self, _buffer: BufferId) -> GpuResult<GpuAddress> {
            Ok(0x1000)
        }
        fn map_buffer(
            &self,
            _buffer: BufferId,
            _offset: u64,
            _size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            Err(GpuError::Unsupported("mock"))
        }
        fn unmap_buffer(&self, _range: MappedRange<'_>) {}
        fn create_texture(&self, _desc: &TextureDesc) -> GpuResult<TextureId> {
            Ok(TextureId::new(1, 0))
        }
        fn destroy_texture(&self, _texture: TextureId) {}
        fn texture_desc(&self, _texture: TextureId) -> GpuResult<TextureDesc> {
            Err(GpuError::InvalidHandle)
        }
        fn create_texture_view(&self, _desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            Ok(TextureViewId::new(1, 0))
        }
        fn destroy_texture_view(&self, _view: TextureViewId) {}
        fn create_descriptor_heap(
            &self,
            _desc: &DescriptorHeapDesc,
        ) -> GpuResult<DescriptorHeapId> {
            Ok(DescriptorHeapId::new(1, 0))
        }
        fn destroy_descriptor_heap(&self, _heap: DescriptorHeapId) {}
        fn write_descriptors(
            &self,
            _heap: DescriptorHeapId,
            _first: u32,
            _descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            Ok(())
        }
        fn copy_descriptors(&self, _copies: &[DescriptorCopy]) -> GpuResult<()> {
            Ok(())
        }
        fn descriptors_written(&self, _range: DescriptorRange) {}
        fn create_root_signature(
            &self,
            _desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            Ok(RootSignatureId::new(1, 0))
        }
        fn destroy_root_signature(&self, _signature: RootSignatureId) {}
        fn create_graphics_pipeline(
            &self,
            _desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            Ok(GraphicsPipelineId::new(1, 0))
        }
        fn destroy_graphics_pipeline(&self, _pipeline: GraphicsPipelineId) {}
        fn create_compute_pipeline(
            &self,
            _desc: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            Ok(ComputePipelineId::new(1, 0))
        }
        fn destroy_compute_pipeline(&self, _pipeline: ComputePipelineId) {}
        fn create_command_list(&self, _kind: CommandListKind) -> GpuResult<CommandListId> {
            Ok(CommandListId::new(1, 0))
        }
        fn destroy_command_list(&self, _list: CommandListId) {}
        fn begin_command_list(&self, _list: CommandListId) -> GpuResult<()> {
            Ok(())
        }
        fn end_command_list(&self, _list: CommandListId) -> GpuResult<()> {
            Ok(())
        }
        fn reset_command_list(&self, _list: CommandListId) -> GpuResult<()> {
            Ok(())
        }
        fn barriers(&self, _list: CommandListId, _barriers: &[Barrier]) -> GpuResult<()> {
            Ok(())
        }
        fn copy_buffer(&self, _list: CommandListId, _copy: &BufferCopy) -> GpuResult<()> {
            Ok(())
        }
        fn copy_texture(&self, _list: CommandListId, _copy: &TextureCopy) -> GpuResult<()> {
            Ok(())
        }
        fn copy_buffer_to_texture(
            &self,
            _list: CommandListId,
            _copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            Ok(())
        }
        fn copy_texture_to_buffer(
            &self,
            _list: CommandListId,
            _copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            Ok(())
        }
        fn clear_render_target(
            &self,
            _list: CommandListId,
            _view: TextureViewId,
            _color: [f32; 4],
        ) -> GpuResult<()> {
            Ok(())
        }
        fn clear_depth_stencil(
            &self,
            _list: CommandListId,
            _view: TextureViewId,
            _depth: f32,
            _stencil: u8,
        ) -> GpuResult<()> {
            Ok(())
        }
        fn begin_render_pass(
            &self,
            _list: CommandListId,
            _desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            Ok(())
        }
        fn end_render_pass(&self, _list: CommandListId) -> GpuResult<()> {
            Ok(())
        }
        fn set_viewports(&self, _list: CommandListId, _viewports: &[Viewport]) -> GpuResult<()> {
            Ok(())
        }
        fn set_scissors(&self, _list: CommandListId, _scissors: &[ScissorRect]) -> GpuResult<()> {
            Ok(())
        }
        fn bind_graphics_pipeline(
            &self,
            _list: CommandListId,
            _pipeline: GraphicsPipelineId,
        ) -> GpuResult<()> {
            Ok(())
        }
        fn bind_compute_pipeline(
            &self,
            _list: CommandListId,
            _pipeline: ComputePipelineId,
        ) -> GpuResult<()> {
            Ok(())
        }
        fn set_root_constants(
            &self,
            _list: CommandListId,
            _constants: RootConstants<'_>,
        ) -> GpuResult<()> {
            Ok(())
        }
        fn set_root_descriptor(
            &self,
            _list: CommandListId,
            _descriptor: RootDescriptor,
        ) -> GpuResult<()> {
            Ok(())
        }
        fn set_descriptor_table(
            &self,
            _list: CommandListId,
            _table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            Ok(())
        }
        fn set_vertex_buffers(
            &self,
            _list: CommandListId,
            _first_slot: u32,
            _views: &[VertexBufferView],
        ) -> GpuResult<()> {
            Ok(())
        }
        fn set_index_buffer(&self, _list: CommandListId, _view: IndexBufferView) -> GpuResult<()> {
            Ok(())
        }
        fn draw(&self, _list: CommandListId, _args: DrawArgs) -> GpuResult<()> {
            Ok(())
        }
        fn draw_indexed(&self, _list: CommandListId, _args: DrawIndexedArgs) -> GpuResult<()> {
            Ok(())
        }
        fn dispatch(&self, _list: CommandListId, _args: DispatchArgs) -> GpuResult<()> {
            Ok(())
        }
        fn create_fence(&self, _initial_value: u64) -> GpuResult<FenceId> {
            Ok(FenceId::new(1, 0))
        }
        fn destroy_fence(&self, _fence: FenceId) {}
        fn fence_value(&self, _fence: FenceId) -> GpuResult<u64> {
            Ok(0)
        }
        fn submit(&self, _desc: &SubmitDesc<'_>) -> GpuResult<()> {
            Ok(())
        }
        fn wait_fence(
            &self,
            _fence: FenceId,
            _value: u64,
            _timeout_ns: Option<u64>,
        ) -> GpuResult<()> {
            Ok(())
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.wait_idle_calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        fn create_swapchain(&self, _desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
            Ok(SwapchainId::new(1, 0))
        }
        fn destroy_swapchain(&self, _swapchain: SwapchainId) {}
        fn swapchain_info(&self, _swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
            Err(GpuError::InvalidHandle)
        }
        fn acquire_next_image(
            &self,
            _swapchain: SwapchainId,
            _timeout_ns: Option<u64>,
        ) -> GpuResult<AcquiredImage> {
            Err(GpuError::InvalidHandle)
        }
        fn present(
            &self,
            _swapchain: SwapchainId,
            _image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
            Ok(PresentResult {
                out_of_date: false,
                suboptimal: false,
            })
        }
        fn resize_swapchain(
            &self,
            _swapchain: SwapchainId,
            _width: u32,
            _height: u32,
        ) -> GpuResult<SwapchainInfo> {
            Err(GpuError::InvalidHandle)
        }
    }

    let _trace_lock = TRACE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    static DETACH_CALLED: AtomicBool = AtomicBool::new(false);
    DETACH_CALLED.store(false, Ordering::SeqCst);

    let tmp = std::env::temp_dir().join(format!(
        "nyxia-boot-probe-fault-test-{}",
        std::process::id()
    ));
    let src_dir = tmp.join("src");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&src_dir).unwrap();

    // Companion DLL whose DllMain(DLL_PROCESS_DETACH) sets DETACH_CALLED.
    let mut dll = build_synthetic_pe(true, &["probe_noop"], &[], &[], 0);
    dll[0x98 + 24..0x98 + 32].copy_from_slice(&0x0000_0002_2010_0000u64.to_le_bytes());
    let detach_ptr = (&raw const DETACH_CALLED) as u64;
    let mut dll_code = Vec::new();
    dll_code.extend_from_slice(&[0x85, 0xD2, 0x75, 0x0D, 0x48, 0xB8]);
    dll_code.extend_from_slice(&detach_ptr.to_le_bytes());
    dll_code.extend_from_slice(&[0xC6, 0x00, 0x01, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);
    dll[0x200..0x200 + dll_code.len()].copy_from_slice(&dll_code);

    // EXE that imports probe_dep.dll!probe_noop and KERNEL32.dll!GetModuleHandleW,
    // calls GetModuleHandleW(NULL), and then executes INT 3 (0xCC).
    let mut exe = build_synthetic_pe(
        false,
        &[],
        &[
            ("probe_dep.dll", &["probe_noop"]),
            ("KERNEL32.dll", &["GetModuleHandleW"]),
        ],
        &[],
        1,
    );
    exe[0x98 + 24..0x98 + 32].copy_from_slice(&0x0000_0002_2000_0000u64.to_le_bytes());
    let imp_dd_off = 0x98 + 112 + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
    let desc_rva = u32::from_le_bytes(exe[imp_dd_off..imp_dd_off + 4].try_into().unwrap());
    // Descriptor 1 (KERNEL32.dll) sits 20 bytes after descriptor 0 (probe_dep.dll).
    let k32_desc_off = 0x400 + (desc_rva - 0x2000) as usize + 20;
    let k32_iat_rva = u32::from_le_bytes(
        exe[k32_desc_off + 16..k32_desc_off + 20]
            .try_into()
            .unwrap(),
    );
    let disp = (k32_iat_rva as i32) - 0x100C;
    exe[0x200..0x208].copy_from_slice(&[0x48, 0x83, 0xEC, 0x28, 0x31, 0xC9, 0xFF, 0x15]);
    exe[0x208..0x20C].copy_from_slice(&disp.to_le_bytes());
    // Restore rsp before INT 3 so Win64 leaf-unwind reaches the Rust landing pad cleanly.
    exe[0x20C..0x210].copy_from_slice(&[0x48, 0x83, 0xC4, 0x28]);
    exe[0x210] = 0xCC; // int 3

    std::fs::write(src_dir.join("probe_dep.dll"), &dll).unwrap();
    std::fs::write(src_dir.join("fault_app.exe"), &exe).unwrap();
    let szvd_path = tmp.join("fault_probe.szvd");
    SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

    let summary_path = tmp.join("fault_summary.json");
    let dump_path = tmp.join("frame0.png");

    let wait_idle_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let dropped = Arc::new(AtomicBool::new(false));
    let mock_host: Arc<dyn HostGpu> = Arc::new(MockBootHost {
        adapter: AdapterInfo::new("Synthetic Fault Test Adapter", 0x1002, 0x73DF, Api::Vulkan),
        features: Features::default(),
        device_info: DeviceInfo {
            api_version: (1, 3),
            driver_version: (1, 0),
            unified_memory: false,
            memory_budget: 1024 * 1024,
        },
        wait_idle_calls: Arc::clone(&wait_idle_calls),
        dropped: Arc::clone(&dropped),
    });

    let frame_sink = Arc::new(FrameSink::new());
    frame_sink.enable_first_frame_capture();
    frame_sink.publish(PresentedFrame {
        width: 2,
        height: 2,
        rgba8: vec![
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255,
        ],
        frame_index: 0,
        elapsed_ms: 1.0,
    });

    let opts = BootProbeCliOptions {
        path: &szvd_path,
        entry: Some("fault_app.exe"),
        stage: BootStage::Entry,
        timeout_ms: 2000,
        device: None,
        validation: false,
        trace_hle: true,
        verbosity: BootVerbosity::Normal,
        summary_json: Some(&summary_path),
        d3d12_trace_enabled: false,
        dump_first_frame: Some(&dump_path),
        dump_first_nonblack_frame: None,
        dump_last_frame: None,
        dump_frame_at: &[],
        pipeline_cache: None,
        shader_cache: None,
        save_dir: None,
        debug_channel: None,
    };
    let mut captured = Vec::<u8>::new();
    let err = run_boot_probe_cli_inner(
        &opts,
        &mut captured,
        Some(Arc::clone(&mock_host)),
        Some(frame_sink),
    )
    .expect_err("FAULTED boot probe must return non-zero CLI error");
    assert!(err.to_string().contains("0x80000003"), "{err:#}");

    let report = String::from_utf8(captured).unwrap();
    assert!(report.contains("Status: FAULTED"), "{report}");
    assert!(report.contains("EXCEPTION_BREAKPOINT"), "{report}");
    assert!(report.contains("0x80000003"), "{report}");
    assert!(report.contains("Recent HLE Calls:"), "{report}");
    assert!(report.contains("GetModuleHandleW("), "{report}");
    assert!(report.contains("Thread Summary:"), "{report}");
    assert!(report.contains("First Frame Dump: SAVED"), "{report}");

    let raw_json = std::fs::read_to_string(&summary_path).unwrap();
    let summary: serde_json::Value = serde_json::from_str(&raw_json).unwrap();
    assert_eq!(summary["schema_version"], 1);
    assert_eq!(summary["stage"], "entry");
    assert_eq!(summary["status"], "FAULTED");
    assert!(summary["exit_code"].is_null());
    assert_eq!(summary["entry"], "fault_app.exe");
    assert!(summary["faults"]["guest_faults"].as_u64().unwrap() >= 1);
    assert!(summary["faults"]["guest_breakpoints"].as_u64().unwrap() >= 1);
    assert!(summary["frames_presented"].as_u64().unwrap() >= 1);
    assert_eq!(summary["first_frame_dumped"], true);
    assert_eq!(summary["first_frame_dimensions"], serde_json::json!([2, 2]));
    assert_eq!(summary["first_nonblack_frame_dumped"], false);
    assert!(summary["first_nonblack_frame_dimensions"].is_null());
    assert!(summary["first_nonblack_frame_index"].is_null());
    for key in [
        "successful_compute_psos",
        "successful_graphics_psos",
        "compute_dispatches",
        "draw_calls",
        "command_list_submissions",
        "completed_gpu_submissions",
        "presented_frames",
        "draw_calls_attempted",
        "draw_calls_rejected",
        "compute_dispatches_attempted",
        "compute_dispatches_rejected",
        "execute_indirect_calls",
        "render_target_clears",
        "cmdlist_close_errors",
        "cmdlist_reset_errors",
    ] {
        assert!(summary["gpu_milestones"][key].is_u64(), "missing {key}");
    }
    assert!(summary["host_resources"].is_object());
    for key in [
        "command_lists",
        "buffers",
        "textures",
        "texture_views",
        "graphics_pipelines",
        "compute_pipelines",
        "heaps",
        "descriptor_heaps",
        "fences",
        "root_signatures",
    ] {
        for field in ["live", "peak", "created", "destroyed"] {
            assert!(
                summary["host_resources"][key][field].is_u64(),
                "missing host_resources.{key}.{field}"
            );
        }
    }
    for byte_key in [
        "live_buffer_bytes",
        "peak_buffer_bytes",
        "live_texture_estimated_bytes",
        "peak_texture_estimated_bytes",
        "live_heap_bytes",
        "peak_heap_bytes",
    ] {
        assert!(
            summary["host_resources"][byte_key].is_u64(),
            "missing host_resources.{byte_key}"
        );
    }
    for key in [
        "strict_ok",
        "approx_fallback_ok",
        "bvh_software_ok",
        "approx_and_bvh_software_ok",
        "bvh_stub_fallback_ok",
        "approx_and_bvh_stub_ok",
    ] {
        assert!(
            summary["fssm_shader_compilation"][key].is_u64(),
            "missing fssm_shader_compilation.{key}"
        );
    }
    assert!(!raw_json.contains(&tmp.to_string_lossy().to_string()));
    assert!(!raw_json.contains("0x0000"));

    let png_bytes = std::fs::read(&dump_path).unwrap();
    let decoded = image::load_from_memory_with_format(&png_bytes, image::ImageFormat::Png)
        .expect("valid PNG")
        .to_rgba8();
    assert_eq!(decoded.dimensions(), (2, 2));

    assert!(!DETACH_CALLED.load(Ordering::SeqCst));
    assert_eq!(wait_idle_calls.load(Ordering::Relaxed), 1);

    // Combined test: pass both --dump-first-frame and --dump-first-nonblack-frame with
    // frame 0 (transparent black), frame 1 (opaque black), and frame 2 (non-black).
    let dump_f0_both = tmp.join("both_frame0.png");
    let dump_nb_both = tmp.join("both_nonblack.png");
    let summary_both_path = tmp.join("both_summary.json");
    let frame_sink_both = Arc::new(FrameSink::new());
    frame_sink_both.enable_first_frame_capture();
    frame_sink_both.enable_first_nonblack_frame_capture();
    let black_rgba = vec![0u8; 16];
    let opaque_black_rgba = [0, 0, 0, 255].repeat(4);
    let color_rgba = vec![0, 0, 0, 255, 0, 0, 0, 255, 12, 34, 56, 255, 0, 0, 0, 255];
    frame_sink_both.publish(PresentedFrame {
        width: 2,
        height: 2,
        rgba8: black_rgba.clone(),
        frame_index: 0,
        elapsed_ms: 1.0,
    });
    frame_sink_both.publish(PresentedFrame {
        width: 2,
        height: 2,
        rgba8: opaque_black_rgba,
        frame_index: 1,
        elapsed_ms: 16.0,
    });
    frame_sink_both.publish(PresentedFrame {
        width: 2,
        height: 2,
        rgba8: color_rgba.clone(),
        frame_index: 2,
        elapsed_ms: 32.0,
    });
    let opts_both = BootProbeCliOptions {
        path: &szvd_path,
        entry: Some("fault_app.exe"),
        stage: BootStage::Entry,
        timeout_ms: 2000,
        device: None,
        validation: false,
        trace_hle: true,
        verbosity: BootVerbosity::Verbose,
        summary_json: Some(&summary_both_path),
        d3d12_trace_enabled: false,
        dump_first_frame: Some(&dump_f0_both),
        dump_first_nonblack_frame: Some(&dump_nb_both),
        dump_last_frame: None,
        dump_frame_at: &[],
        pipeline_cache: Some(&tmp.join("probe_cache_path_must_not_leak.bin")),
        shader_cache: Some(&tmp.join("probe_shader_cache_path_must_not_leak.spvcache")),
        save_dir: Some(&tmp.join("probe_save_dir_path_must_not_leak")),
        debug_channel: None,
    };
    let mut captured_both = Vec::<u8>::new();
    let err_both = run_boot_probe_cli_inner(
        &opts_both,
        &mut captured_both,
        Some(mock_host),
        Some(frame_sink_both),
    )
    .expect_err("FAULTED boot probe must return non-zero CLI error");
    assert!(err_both.to_string().contains("0x80000003"), "{err_both:#}");
    let report_both = String::from_utf8(captured_both).unwrap();
    assert!(
        report_both.contains("First Frame Dump: SAVED"),
        "{report_both}"
    );
    assert!(
        report_both.contains("First Non-Black Frame Dump: SAVED (2x2, frame_index=2,"),
        "{report_both}"
    );
    let summary_both: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&summary_both_path).unwrap()).unwrap();
    assert_eq!(summary_both["first_frame_dumped"], true);
    assert_eq!(
        summary_both["first_frame_dimensions"],
        serde_json::json!([2, 2])
    );
    assert_eq!(summary_both["first_nonblack_frame_dumped"], true);
    assert_eq!(
        summary_both["first_nonblack_frame_dimensions"],
        serde_json::json!([2, 2])
    );
    assert_eq!(summary_both["first_nonblack_frame_index"], 2);
    let f0_img = image::load_from_memory_with_format(
        &std::fs::read(&dump_f0_both).unwrap(),
        image::ImageFormat::Png,
    )
    .unwrap()
    .to_rgba8();
    assert_eq!(f0_img.as_raw(), &black_rgba);
    let nb_img = image::load_from_memory_with_format(
        &std::fs::read(&dump_nb_both).unwrap(),
        image::ImageFormat::Png,
    )
    .unwrap()
    .to_rgba8();
    assert_eq!(nb_img.as_raw(), &color_rgba);
    assert!(!DETACH_CALLED.load(Ordering::SeqCst));
    assert_eq!(wait_idle_calls.load(Ordering::Relaxed), 2);
    assert!(dropped.load(Ordering::Acquire));
    assert!(!report_both.contains("probe_cache_path_must_not_leak"));
    assert!(
        !std::fs::read_to_string(&summary_both_path)
            .unwrap()
            .contains("probe_cache_path_must_not_leak")
    );

    // Verify SessionHostShutdownGuard revokes/quiesces SessionHostGpu BEFORE saving the
    // pipeline cache, is idempotent, and also saves on Drop.
    {
        use std::sync::atomic::AtomicUsize;

        let guard_wait_idle = Arc::new(AtomicUsize::new(0));
        let guard_dropped = Arc::new(AtomicBool::new(false));
        let guard_host: Arc<dyn HostGpu> = Arc::new(MockBootHost {
            adapter: AdapterInfo::new("Guard Cache Adapter", 0x1002, 0x73DF, Api::Vulkan),
            features: Features::default(),
            device_info: DeviceInfo {
                api_version: (1, 3),
                driver_version: (1, 0),
                unified_memory: false,
                memory_budget: 1024 * 1024,
            },
            wait_idle_calls: Arc::clone(&guard_wait_idle),
            dropped: Arc::clone(&guard_dropped),
        });
        let save_calls = Arc::new(AtomicUsize::new(0));
        let cache_path = tmp.join("guard_shutdown_cache.bin");
        let wait_in_saver = Arc::clone(&guard_wait_idle);
        let save_calls_bg = Arc::clone(&save_calls);
        let saver = PipelineCacheSaver::with_fetcher(
            cache_path.clone(),
            move || {
                assert_eq!(wait_in_saver.load(Ordering::SeqCst), 1);
                save_calls_bg.fetch_add(1, Ordering::SeqCst);
                Ok(b"guard-shutdown-bytes".to_vec())
            },
            |_| {},
        );
        let mut guard = SessionHostShutdownGuard {
            host: Some(Arc::new(SessionHostGpu::new(guard_host))),
            renderdoc_target_guard: None,
            pipeline_cache_saver: Some(saver),
            shader_cache_saver: None,
            usage_saver: None,
            shader_cache_out: None,
            debug_state: None,
            quiesce: true,
        };
        guard.shutdown_now(true);
        guard.shutdown_now(true);
        drop(guard);
        assert_eq!(guard_wait_idle.load(Ordering::SeqCst), 1);
        assert_eq!(save_calls.load(Ordering::SeqCst), 1);
        assert!(guard_dropped.load(Ordering::Acquire));
        assert_eq!(
            crate::pipeline_cache::load_pipeline_cache_bytes(&cache_path),
            Ok(b"guard-shutdown-bytes".to_vec())
        );

        let drop_wait_idle = Arc::new(AtomicUsize::new(0));
        let drop_dropped = Arc::new(AtomicBool::new(false));
        let drop_host: Arc<dyn HostGpu> = Arc::new(MockBootHost {
            adapter: AdapterInfo::new("Guard Drop Adapter", 0x1002, 0x73DF, Api::Vulkan),
            features: Features::default(),
            device_info: DeviceInfo {
                api_version: (1, 3),
                driver_version: (1, 0),
                unified_memory: false,
                memory_budget: 1024 * 1024,
            },
            wait_idle_calls: Arc::clone(&drop_wait_idle),
            dropped: Arc::clone(&drop_dropped),
        });
        let drop_save_calls = Arc::new(AtomicUsize::new(0));
        let drop_cache_path = tmp.join("guard_drop_cache.bin");
        let drop_wait_in_saver = Arc::clone(&drop_wait_idle);
        let drop_save_bg = Arc::clone(&drop_save_calls);
        let drop_saver = PipelineCacheSaver::with_fetcher(
            drop_cache_path.clone(),
            move || {
                assert_eq!(drop_wait_in_saver.load(Ordering::SeqCst), 0);
                drop_save_bg.fetch_add(1, Ordering::SeqCst);
                Ok(b"guard-drop-bytes".to_vec())
            },
            |_| {},
        );
        {
            let _guard = SessionHostShutdownGuard {
                host: Some(Arc::new(SessionHostGpu::new(drop_host))),
                renderdoc_target_guard: None,
                pipeline_cache_saver: Some(drop_saver),
                shader_cache_saver: None,
                usage_saver: None,
                shader_cache_out: None,
                debug_state: None,
                quiesce: false,
            };
        }
        assert_eq!(drop_save_calls.load(Ordering::SeqCst), 1);
        assert!(drop_dropped.load(Ordering::Acquire));
        assert_eq!(
            crate::pipeline_cache::load_pipeline_cache_bytes(&drop_cache_path),
            Ok(b"guard-drop-bytes".to_vec())
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
