//! Live Win64 `unload_without_detach` integration test.

#![cfg(all(windows, target_arch = "x86_64"))]

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use nyxia_hle::{KernelContext, LoadOptions, lookup_module_base_for_pc};
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::LooseDirVfs;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-hle-fault-rec-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Build a minimal valid PE32+ image with a single `.text` section at RVA `0x1000`.
fn build_minimal_pe64(is_dll: bool, image_base: u64, code: &[u8]) -> Vec<u8> {
    assert!(code.len() <= 0x200);
    let mut pe = vec![0u8; 0x400];
    pe[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes()); // MZ
    pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes()); // e_lfanew
    pe[0x80..0x84].copy_from_slice(b"PE\0\0");

    // COFF FileHeader @ 0x84 (20 bytes)
    pe[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes()); // Machine = AMD64
    pe[0x86..0x88].copy_from_slice(&1u16.to_le_bytes()); // NumberOfSections = 1
    pe[0x94..0x96].copy_from_slice(&0xF0u16.to_le_bytes()); // SizeOfOptionalHeader
    let chars: u16 = if is_dll { 0x2022 } else { 0x0022 };
    pe[0x96..0x98].copy_from_slice(&chars.to_le_bytes());

    // OptionalHeader64 @ 0x98 (240 bytes)
    let opt = 0x98;
    pe[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes()); // PE32+
    pe[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // AddressOfEntryPoint
    pe[opt + 20..opt + 24].copy_from_slice(&0x1000u32.to_le_bytes()); // BaseOfCode
    pe[opt + 24..opt + 32].copy_from_slice(&image_base.to_le_bytes()); // ImageBase
    pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
    pe[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes()); // FileAlignment
    pe[opt + 56..opt + 60].copy_from_slice(&0x2000u32.to_le_bytes()); // SizeOfImage
    pe[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes()); // SizeOfHeaders
    pe[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes()); // Subsystem = CUI
    pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes

    // SectionHeader[0] @ 0x188 (.text)
    let sec = 0x188;
    pe[sec..sec + 8].copy_from_slice(b".text\0\0\0");
    pe[sec + 8..sec + 12].copy_from_slice(&0x0200u32.to_le_bytes()); // VirtualSize
    pe[sec + 12..sec + 16].copy_from_slice(&0x1000u32.to_le_bytes()); // VirtualAddress
    pe[sec + 16..sec + 20].copy_from_slice(&0x0200u32.to_le_bytes()); // SizeOfRawData
    pe[sec + 20..sec + 24].copy_from_slice(&0x0200u32.to_le_bytes()); // PointerToRawData
    pe[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes()); // CNT_CODE | MEM_EXECUTE | MEM_READ

    // Code @ file offset 0x200
    pe[0x200..0x200 + code.len()].copy_from_slice(code);
    pe
}

#[test]
fn unload_without_detach_skips_dll_main_process_detach() {
    static ATTACH_CALLED: AtomicBool = AtomicBool::new(false);
    static DETACH_CALLED: AtomicBool = AtomicBool::new(false);
    ATTACH_CALLED.store(false, Ordering::SeqCst);
    DETACH_CALLED.store(false, Ordering::SeqCst);

    let attach_addr = (&raw const ATTACH_CALLED) as u64;
    let detach_addr = (&raw const DETACH_CALLED) as u64;

    // DllMain(hinst=rcx, reason=edx, reserved=r8):
    //   85 D2                    test edx, edx
    //   74 0F                    je .detach
    //   48 B8 <attach_addr>      mov rax, attach_addr
    //   C6 00 01                 mov byte ptr [rax], 1
    //   EB 0D                    jmp .done
    // .detach:
    //   48 B8 <detach_addr>      mov rax, detach_addr
    //   C6 00 01                 mov byte ptr [rax], 1
    // .done:
    //   B8 01 00 00 00           mov eax, 1
    //   C3                       ret
    let mut code = Vec::new();
    code.extend_from_slice(&[0x85, 0xD2, 0x74, 0x0F, 0x48, 0xB8]);
    code.extend_from_slice(&attach_addr.to_le_bytes());
    code.extend_from_slice(&[0xC6, 0x00, 0x01, 0xEB, 0x0D, 0x48, 0xB8]);
    code.extend_from_slice(&detach_addr.to_le_bytes());
    code.extend_from_slice(&[0xC6, 0x00, 0x01, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);

    let tmp = TempDir::new("no-detach");
    let dll_pe = build_minimal_pe64(true, 0x0000_0002_1020_0000, &code);
    fs::write(tmp.0.join("sentinel.dll"), &dll_pe).unwrap();

    let vfs = Arc::new(LooseDirVfs::open(&tmp.0).unwrap());
    let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());
    let _kg = KernelContext::enter(&ctx);

    let img = unsafe { ctx.load_module("sentinel.dll", Some(LoadOptions::default())) }.unwrap();
    let base = img.base();
    assert!(ATTACH_CALLED.load(Ordering::SeqCst));
    assert!(!DETACH_CALLED.load(Ordering::SeqCst));
    assert_eq!(ctx.modules().loaded_count(), 1);
    assert_eq!(lookup_module_base_for_pc(base + 0x1000), Some(base));

    ctx.unload_without_detach();
    assert!(!DETACH_CALLED.load(Ordering::SeqCst));
    assert_eq!(ctx.modules().loaded_count(), 0);
    assert_eq!(lookup_module_base_for_pc(base + 0x1000), None);
}
