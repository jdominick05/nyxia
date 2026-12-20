use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use nyxia_hle::kernel::KernelContext;
use nyxia_hle::pe::{
    IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_IAT, IMAGE_DIRECTORY_ENTRY_IMPORT,
    IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_REL_BASED_DIR64,
    IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE,
};
use nyxia_hle::{LoadOptions, PeLoader};
use nyxia_os::{MemoryProtection, default_clock, default_memory};
use nyxia_vfs::{LayeredVfs, SzvdOptions, SzvdReader, SzvdWriter, TitleVfs};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-hle-e2e-{prefix}-{}-{id}",
            std::process::id()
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

/// Minimal clean-room x86-64 machine code emitter with RIP-relative fixups.
struct CodeEmitter {
    base_rva: u32,
    bytes: Vec<u8>,
    rip32_fixups: Vec<(usize, u32)>,
    rel32_patches: Vec<(usize, usize)>,
}

impl CodeEmitter {
    fn new(base_rva: u32) -> Self {
        Self {
            base_rva,
            bytes: Vec::new(),
            rip32_fixups: Vec::new(),
            rel32_patches: Vec::new(),
        }
    }

    fn pos(&self) -> usize {
        self.bytes.len()
    }

    fn emit(&mut self, slice: &[u8]) {
        self.bytes.extend_from_slice(slice);
    }

    /// Emit a 4-byte RIP-relative displacement referencing `target_rva`.
    fn emit_rip_disp32(&mut self, target_rva: u32) {
        let patch_pos = self.bytes.len();
        self.bytes.extend_from_slice(&0i32.to_le_bytes());
        self.rip32_fixups.push((patch_pos, target_rva));
    }

    /// Emit a 4-byte relative jump target (returns patch index for `patch_rel32_here`).
    fn emit_rel32_placeholder(&mut self) -> usize {
        let patch_pos = self.bytes.len();
        self.bytes.extend_from_slice(&0i32.to_le_bytes());
        patch_pos
    }

    fn patch_rel32_here(&mut self, patch_pos: usize) {
        self.rel32_patches.push((patch_pos, self.bytes.len()));
    }

    fn finish(mut self) -> Vec<u8> {
        for (patch_pos, target_rva) in self.rip32_fixups {
            let next_ip_rva = self.base_rva + (patch_pos as u32) + 4;
            let disp = (target_rva as i64) - (next_ip_rva as i64);
            let disp32 = i32::try_from(disp).expect("RIP disp32 overflow");
            self.bytes[patch_pos..patch_pos + 4].copy_from_slice(&disp32.to_le_bytes());
        }
        for (patch_pos, target_pos) in self.rel32_patches {
            let next_ip = (patch_pos as i64) + 4;
            let disp = (target_pos as i64) - next_ip;
            let disp32 = i32::try_from(disp).expect("rel32 jump overflow");
            self.bytes[patch_pos..patch_pos + 4].copy_from_slice(&disp32.to_le_bytes());
        }
        self.bytes
    }
}

/// Deterministic checksum matching the guest x86-64 loop over `payload[0..16]`.
#[cfg(target_arch = "x86_64")]
fn expected_checksum(payload: &[u8; 16]) -> u64 {
    let mut acc: u64 = 0;
    for &b in payload {
        acc = acc.wrapping_mul(131).wrapping_add(u64::from(b));
    }
    acc
}

/// Assemble a valid clean-room PE32+ (AMD64) executable in memory.
///
/// Layout:
/// - `0x0000..0x0200`: Headers
/// - `0x1000` (`.text`, RX): Win64 ABI guest calling `CreateFileA`, `ReadFile`,
///   `QueryPerformanceCounter`, `CloseHandle`, computing checksum of 16 bytes.
/// - `0x2000` (`.rdata`, R): Import Directory, INT, IAT, Hint/Name entries, strings.
/// - `0x3000` (`.data`, RW): 8-byte `DIR64`-relocated pointer to `"D:\\assets\\payload.bin"`.
/// - `0x4000` (`.reloc`, R): `IMAGE_BASE_RELOCATION` block patching RVA `0x3000`.
fn build_synthetic_guest_pe() -> Vec<u8> {
    const IMAGE_BASE: u64 = 0x0000_0001_4000_0000;
    const TEXT_RVA: u32 = 0x1000;
    const RDATA_RVA: u32 = 0x2000;
    const DATA_RVA: u32 = 0x3000;
    const RELOC_RVA: u32 = 0x4000;
    const IMAGE_SIZE: u32 = 0x5000;

    // 1. Build `.rdata`
    let mut rdata = vec![0u8; 0x200];
    // Offsets inside `.rdata`:
    // 0x00..0x28: Import descriptors (1 entry + null terminator)
    // 0x28..0x50: INT (4 entries + null)
    // 0x50..0x78: IAT (4 entries + null)
    let int_off = 0x28usize;
    let iat_off = 0x50usize;
    let mut cursor = 0x78usize;

    let push_bytes = |buf: &mut Vec<u8>, cur: &mut usize, data: &[u8]| -> u32 {
        let start = *cur;
        buf[start..start + data.len()].copy_from_slice(data);
        *cur += data.len();
        RDATA_RVA + (start as u32)
    };

    let dll_name_rva = push_bytes(&mut rdata, &mut cursor, b"kernelbase.dll\0");
    let guest_path_rva = push_bytes(&mut rdata, &mut cursor, b"D:\\assets\\payload.bin\0");

    let imports = [
        "CreateFileA",
        "ReadFile",
        "QueryPerformanceCounter",
        "CloseHandle",
    ];
    let mut iat_rvas = [0u32; 4];
    for (idx, name) in imports.iter().enumerate() {
        if !cursor.is_multiple_of(2) {
            cursor += 1;
        }
        let hint_name_rva = RDATA_RVA + (cursor as u32);
        rdata[cursor..cursor + 2].copy_from_slice(&0u16.to_le_bytes());
        cursor += 2;
        rdata[cursor..cursor + name.len()].copy_from_slice(name.as_bytes());
        cursor += name.len();
        rdata[cursor] = 0;
        cursor += 1;

        let int_slot = int_off + idx * 8;
        let iat_slot = iat_off + idx * 8;
        rdata[int_slot..int_slot + 8].copy_from_slice(&u64::from(hint_name_rva).to_le_bytes());
        rdata[iat_slot..iat_slot + 8].copy_from_slice(&u64::from(hint_name_rva).to_le_bytes());
        iat_rvas[idx] = RDATA_RVA + (iat_slot as u32);
    }

    // Populate IMAGE_IMPORT_DESCRIPTOR[0]
    rdata[0..4].copy_from_slice(&(RDATA_RVA + int_off as u32).to_le_bytes());
    rdata[12..16].copy_from_slice(&dll_name_rva.to_le_bytes());
    rdata[16..20].copy_from_slice(&(RDATA_RVA + iat_off as u32).to_le_bytes());

    let iat_create_file = iat_rvas[0];
    let iat_read_file = iat_rvas[1];
    let iat_qpc = iat_rvas[2];
    let iat_close_handle = iat_rvas[3];

    // 2. Build `.data`: 8-byte absolute VA pointing to `guest_path_rva` (relocated at runtime).
    let mut data_sec = vec![0u8; 0x200];
    let initial_va = IMAGE_BASE + u64::from(guest_path_rva);
    data_sec[0..8].copy_from_slice(&initial_va.to_le_bytes());

    // 3. Build `.reloc`: 1 block patching RVA `DATA_RVA` (`0x3000`) with `IMAGE_REL_BASED_DIR64`.
    let mut reloc_sec = vec![0u8; 0x200];
    reloc_sec[0..4].copy_from_slice(&DATA_RVA.to_le_bytes());
    reloc_sec[4..8].copy_from_slice(&12u32.to_le_bytes());
    let entry_word = (u16::from(IMAGE_REL_BASED_DIR64) << 12) | 0x000;
    reloc_sec[8..10].copy_from_slice(&entry_word.to_le_bytes());
    reloc_sec[10..12].copy_from_slice(&0u16.to_le_bytes()); // ABSOLUTE pad

    // 4. Build `.text` (Win64 ABI machine code)
    let mut code = CodeEmitter::new(TEXT_RVA);
    // Prologue: save rbx & rbp (16B total), reserve 0x58B so RSP is 16-byte aligned.
    code.emit(&[0x53]); // push rbx
    code.emit(&[0x55]); // push rbp
    code.emit(&[0x48, 0x83, 0xEC, 0x58]); // sub rsp, 0x58

    // Call 1: CreateFileA(*(u64*)(base + DATA_RVA), GENERIC_READ, 1, 0, OPEN_EXISTING=3, 0, 0)
    code.emit(&[0x48, 0x8B, 0x0D]); // mov rcx, [rip + disp32]
    code.emit_rip_disp32(DATA_RVA);
    code.emit(&[0xBA, 0x00, 0x00, 0x00, 0x80]); // mov edx, 0x80000000 (GENERIC_READ)
    code.emit(&[0x41, 0xB8, 0x01, 0x00, 0x00, 0x00]); // mov r8d, 1 (FILE_SHARE_READ)
    code.emit(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
    code.emit(&[0xC7, 0x44, 0x24, 0x20, 0x03, 0x00, 0x00, 0x00]); // mov dword ptr [rsp+0x20], 3
    code.emit(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0x00, 0x00, 0x00, 0x00]); // mov qword ptr [rsp+0x28], 0
    code.emit(&[0x48, 0xC7, 0x44, 0x24, 0x30, 0x00, 0x00, 0x00, 0x00]); // mov qword ptr [rsp+0x30], 0
    code.emit(&[0xFF, 0x15]); // call [rip + disp32]
    code.emit_rip_disp32(iat_create_file);

    code.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax
    code.emit(&[0x48, 0x83, 0xFB, 0xFF]); // cmp rbx, -1
    code.emit(&[0x0F, 0x84]); // je fail
    let fail1 = code.emit_rel32_placeholder();

    // Call 2: ReadFile(rbx, &buf[rsp+0x48], 16, &bytes_read[rsp+0x38], 0)
    code.emit(&[0x48, 0x89, 0xD9]); // mov rcx, rbx
    code.emit(&[0x48, 0x8D, 0x54, 0x24, 0x48]); // lea rdx, [rsp+0x48]
    code.emit(&[0x41, 0xB8, 0x10, 0x00, 0x00, 0x00]); // mov r8d, 16
    code.emit(&[0x4C, 0x8D, 0x4C, 0x24, 0x38]); // lea r9, [rsp+0x38]
    code.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00]); // mov qword ptr [rsp+0x20], 0
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_read_file);
    code.emit(&[0x85, 0xC0]); // test eax, eax
    code.emit(&[0x0F, 0x84]); // jz fail
    let fail2 = code.emit_rel32_placeholder();
    code.emit(&[0x83, 0x7C, 0x24, 0x38, 0x10]); // cmp dword ptr [rsp+0x38], 16
    code.emit(&[0x0F, 0x85]); // jne fail
    let fail3 = code.emit_rel32_placeholder();

    // Call 3: QueryPerformanceCounter(&counter[rsp+0x40])
    code.emit(&[0x48, 0x8D, 0x4C, 0x24, 0x40]); // lea rcx, [rsp+0x40]
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_qpc);
    code.emit(&[0x85, 0xC0]); // test eax, eax
    code.emit(&[0x0F, 0x84]); // jz fail
    let fail4 = code.emit_rel32_placeholder();
    code.emit(&[0x48, 0x83, 0x7C, 0x24, 0x40, 0x00]); // cmp qword ptr [rsp+0x40], 0
    code.emit(&[0x0F, 0x84]); // je fail
    let fail5 = code.emit_rel32_placeholder();

    // Call 4: CloseHandle(rbx)
    code.emit(&[0x48, 0x89, 0xD9]); // mov rcx, rbx
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_close_handle);
    code.emit(&[0x85, 0xC0]); // test eax, eax
    code.emit(&[0x0F, 0x84]); // jz fail
    let fail6 = code.emit_rel32_placeholder();

    // Checksum loop over [rsp+0x48 .. rsp+0x58]: acc = acc * 131 + byte
    code.emit(&[0x31, 0xC0]); // xor eax, eax
    code.emit(&[0x31, 0xC9]); // xor ecx, ecx
    let loop_top = code.pos();
    code.emit(&[0x0F, 0xB6, 0x54, 0x0C, 0x48]); // movzx edx, byte ptr [rsp+rcx+0x48]
    code.emit(&[0x48, 0x69, 0xC0, 0x83, 0x00, 0x00, 0x00]); // imul rax, rax, 131
    code.emit(&[0x48, 0x01, 0xD0]); // add rax, rdx
    code.emit(&[0xFF, 0xC1]); // inc ecx
    code.emit(&[0x83, 0xF9, 0x10]); // cmp ecx, 16
    let jcc_next = code.pos() + 2;
    let back_disp = (loop_top as i32) - (jcc_next as i32);
    code.emit(&[0x7C, back_disp as i8 as u8]); // jl loop_top

    code.emit(&[0xE9]); // jmp done
    let jmp_done = code.emit_rel32_placeholder();

    // Fail target: return u64::MAX
    for p in [fail1, fail2, fail3, fail4, fail5, fail6] {
        code.patch_rel32_here(p);
    }
    code.emit(&[0x48, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF]); // mov rax, -1

    code.patch_rel32_here(jmp_done);
    code.emit(&[0x48, 0x83, 0xC4, 0x58]); // add rsp, 0x58
    code.emit(&[0x5D]); // pop rbp
    code.emit(&[0x5B]); // pop rbx
    code.emit(&[0xC3]); // ret

    let text_bytes = code.finish();
    assert!(text_bytes.len() <= 0x200);
    let mut text_sec = vec![0u8; 0x200];
    text_sec[..text_bytes.len()].copy_from_slice(&text_bytes);

    // 5. Assemble final PE32+ file (0x200 header + 4 * 0x200 sections = 0xA00 bytes)
    let mut file = vec![0u8; 0xA00];
    file[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes()); // MZ
    file[0x3C..0x40].copy_from_slice(&0x40u32.to_le_bytes()); // e_lfanew
    file[0x40..0x44].copy_from_slice(b"PE\0\0");

    let coff = 0x44;
    file[coff..coff + 2].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
    file[coff + 2..coff + 4].copy_from_slice(&4u16.to_le_bytes());
    file[coff + 16..coff + 18].copy_from_slice(&240u16.to_le_bytes());
    file[coff + 18..coff + 20].copy_from_slice(&0x0022u16.to_le_bytes());

    let opt = 0x58;
    file[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
    file[opt + 16..opt + 20].copy_from_slice(&TEXT_RVA.to_le_bytes());
    file[opt + 24..opt + 32].copy_from_slice(&IMAGE_BASE.to_le_bytes());
    file[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
    file[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes());
    file[opt + 56..opt + 60].copy_from_slice(&IMAGE_SIZE.to_le_bytes());
    file[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes());
    file[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes());
    file[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());

    let write_dd = |buf: &mut [u8], idx: usize, rva: u32, size: u32| {
        let off = opt + 112 + idx * 8;
        buf[off..off + 4].copy_from_slice(&rva.to_le_bytes());
        buf[off + 4..off + 8].copy_from_slice(&size.to_le_bytes());
    };
    write_dd(&mut file, IMAGE_DIRECTORY_ENTRY_IMPORT, RDATA_RVA, 40);
    write_dd(&mut file, IMAGE_DIRECTORY_ENTRY_BASERELOC, RELOC_RVA, 12);
    write_dd(
        &mut file,
        IMAGE_DIRECTORY_ENTRY_IAT,
        RDATA_RVA + iat_off as u32,
        40,
    );

    let sections = [
        (
            b".text\0\0\0",
            text_bytes.len() as u32,
            TEXT_RVA,
            0x200u32,
            0x200u32,
            0x0000_0020 | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ,
        ),
        (
            b".rdata\0\0",
            0x180u32,
            RDATA_RVA,
            0x200u32,
            0x400u32,
            0x0000_0040 | IMAGE_SCN_MEM_READ,
        ),
        (
            b".data\0\0\0",
            0x100u32,
            DATA_RVA,
            0x200u32,
            0x600u32,
            0x0000_0040 | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
        ),
        (
            b".reloc\0\0",
            12u32,
            RELOC_RVA,
            0x200u32,
            0x800u32,
            0x0200_0040 | IMAGE_SCN_MEM_READ,
        ),
    ];

    for (idx, (name, vsize, va, raw_size, raw_ptr, chars)) in sections.iter().enumerate() {
        let s = opt + 240 + idx * 40;
        file[s..s + 8].copy_from_slice(*name);
        file[s + 8..s + 12].copy_from_slice(&vsize.to_le_bytes());
        file[s + 12..s + 16].copy_from_slice(&va.to_le_bytes());
        file[s + 16..s + 20].copy_from_slice(&raw_size.to_le_bytes());
        file[s + 20..s + 24].copy_from_slice(&raw_ptr.to_le_bytes());
        file[s + 36..s + 40].copy_from_slice(&chars.to_le_bytes());
    }

    file[0x200..0x400].copy_from_slice(&text_sec);
    file[0x400..0x600].copy_from_slice(&rdata);
    file[0x600..0x800].copy_from_slice(&data_sec);
    file[0x800..0xA00].copy_from_slice(&reloc_sec);
    file
}

#[test]
fn szvd_layered_vfs_pe32_plus_rebased_wx_and_native_x86_64_e2e() {
    let tmp = TempDir::new("e2e");
    let src_dir = tmp.path().join("title_root");
    let archive_path = tmp.path().join("title.szvd");
    fs::create_dir_all(src_dir.join("assets")).unwrap();

    let payload: [u8; 16] = *b"NYXIA_CLEAN_PE64";
    let guest_pe = build_synthetic_guest_pe();

    fs::write(src_dir.join("guest.exe"), &guest_pe).unwrap();
    fs::write(src_dir.join("assets/payload.bin"), payload).unwrap();

    SzvdWriter::pack_dir(&src_dir, &archive_path, SzvdOptions::default()).unwrap();

    let szvd = Arc::new(SzvdReader::open(&archive_path).unwrap());
    let vfs: Arc<dyn TitleVfs> = Arc::new(LayeredVfs::new(vec![szvd]).unwrap());
    let mem: Arc<dyn nyxia_os::HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(default_clock());

    let exports = KernelContext::default_exports();
    let loaded = PeLoader::load_from_vfs(
        &*vfs,
        "guest.exe",
        Arc::clone(&mem),
        &exports,
        LoadOptions {
            force_rebase: true,
            allow_stub_missing: false,
            ..LoadOptions::default()
        },
    )
    .unwrap();

    // Verify deterministic rebase, relocations applied, IAT resolved, and W^X page protections.
    assert_ne!(loaded.reloc_delta(), 0);
    assert_eq!(loaded.relocations_applied(), 1);
    assert_eq!(loaded.resolved_imports(), 4);
    assert_eq!(loaded.stubbed_imports(), 0);
    assert_eq!(
        loaded.section_protection(".text"),
        Some(MemoryProtection::ExecuteRead)
    );
    assert_eq!(
        loaded.section_protection(".rdata"),
        Some(MemoryProtection::ReadOnly)
    );
    assert_eq!(
        loaded.section_protection(".data"),
        Some(MemoryProtection::ReadWrite)
    );
    assert_eq!(
        loaded.section_protection(".reloc"),
        Some(MemoryProtection::ReadOnly)
    );

    #[cfg(target_arch = "x86_64")]
    {
        let ctx = KernelContext::new(vfs, mem, clock);
        let _guard = KernelContext::enter(&ctx);
        // SAFETY: `loaded` is a verified clean-room Win64 executable mapped with RX `.text`
        // and bound to the active `KernelContext` on this thread.
        let result = unsafe { loaded.call_entry_u64(0) }.unwrap();
        assert_eq!(result, expected_checksum(&payload));
        assert!(ctx.handles().is_empty(), "guest leaked an open HleHandle");
    }

    #[cfg(not(target_arch = "x86_64"))]
    let _ = clock;
}

/// Assemble a clean-room PE32+ helper DLL (`helper.dll`) with `DllMain`, 3 exports
/// (`HelperMulAdd`, `HelperStatusPtr`, `HelperXor`), and a `DIR64` relocation.
fn build_synthetic_helper_dll() -> Vec<u8> {
    const IMAGE_BASE: u64 = 0x0000_0001_8000_0000;
    const TEXT_RVA: u32 = 0x1000;
    const RDATA_RVA: u32 = 0x2000;
    const DATA_RVA: u32 = 0x3000;
    const RELOC_RVA: u32 = 0x4000;
    const IMAGE_SIZE: u32 = 0x5000;

    // .data layout:
    // +0x00: u64 attach_count
    // +0x08: u64 detach_count
    // +0x10: u64 ptr_to_attach_count (DIR64 relocated)
    let mut data_sec = vec![0u8; 0x200];
    data_sec[0x10..0x18].copy_from_slice(&(IMAGE_BASE + u64::from(DATA_RVA)).to_le_bytes());

    let mut reloc_sec = vec![0u8; 0x200];
    reloc_sec[0..4].copy_from_slice(&DATA_RVA.to_le_bytes());
    reloc_sec[4..8].copy_from_slice(&12u32.to_le_bytes());
    let reloc_entry = (u16::from(IMAGE_REL_BASED_DIR64) << 12) | 0x010;
    reloc_sec[8..10].copy_from_slice(&reloc_entry.to_le_bytes());
    reloc_sec[10..12].copy_from_slice(&0u16.to_le_bytes());

    // .text:
    let mut code = CodeEmitter::new(TEXT_RVA);

    // 0) DllMain(rcx=hinst, edx=reason, r8=reserved) -> eax
    let dll_main_rva = TEXT_RVA + (code.pos() as u32);
    code.emit(&[0x83, 0xFA, 0x01]); // cmp edx, 1 (DLL_PROCESS_ATTACH)
    code.emit(&[0x75, 0x0D]); // jne +13
    code.emit(&[0x48, 0xFF, 0x05]); // inc qword ptr [rip + attach_count]
    code.emit_rip_disp32(DATA_RVA);
    code.emit(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1
    code.emit(&[0xC3]); // ret
    code.emit(&[0x85, 0xD2]); // test edx, edx (DLL_PROCESS_DETACH)
    code.emit(&[0x75, 0x07]); // jne +7
    code.emit(&[0x48, 0xFF, 0x05]); // inc qword ptr [rip + detach_count]
    code.emit_rip_disp32(DATA_RVA + 8);
    code.emit(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1
    code.emit(&[0xC3]); // ret

    // 1) HelperMulAdd(rcx=a, rdx=b, r8=c) -> rax = a*b + c
    let mul_add_rva = TEXT_RVA + (code.pos() as u32);
    code.emit(&[0x48, 0x89, 0xC8]); // mov rax, rcx
    code.emit(&[0x48, 0x0F, 0xAF, 0xC2]); // imul rax, rdx
    code.emit(&[0x4C, 0x01, 0xC0]); // add rax, r8
    code.emit(&[0xC3]); // ret

    // 2) HelperStatusPtr() -> rax = &attach_count
    let status_ptr_rva = TEXT_RVA + (code.pos() as u32);
    code.emit(&[0x48, 0x8D, 0x05]); // lea rax, [rip + attach_count]
    code.emit_rip_disp32(DATA_RVA);
    code.emit(&[0xC3]); // ret

    // 3) HelperXor(rcx=x, rdx=y) -> rax = x ^ y
    let xor_rva = TEXT_RVA + (code.pos() as u32);
    code.emit(&[0x48, 0x89, 0xC8]); // mov rax, rcx
    code.emit(&[0x48, 0x31, 0xD0]); // xor rax, rdx
    code.emit(&[0xC3]); // ret

    let text_sec = code.finish();

    // .rdata: Export Directory (40B) + AddressOfFunctions (3*4) + AddressOfNames (3*4) + AddressOfNameOrdinals (3*2) + strings
    let mut rdata = vec![0u8; 0x200];
    let funcs_off = 0x28usize;
    let names_off = 0x34usize;
    let ords_off = 0x40usize;
    let mut cur = 0x48usize;
    let push_str = |buf: &mut Vec<u8>, c: &mut usize, s: &[u8]| -> u32 {
        let start = *c;
        buf[start..start + s.len()].copy_from_slice(s);
        *c += s.len();
        RDATA_RVA + (start as u32)
    };

    let dll_name_rva = push_str(&mut rdata, &mut cur, b"helper.dll\0");
    let export_names = [
        ("HelperMulAdd\0", mul_add_rva),
        ("HelperStatusPtr\0", status_ptr_rva),
        ("HelperXor\0", xor_rva),
    ];
    for (idx, (name, fn_rva)) in export_names.iter().enumerate() {
        let name_rva = push_str(&mut rdata, &mut cur, name.as_bytes());
        rdata[funcs_off + idx * 4..funcs_off + idx * 4 + 4].copy_from_slice(&fn_rva.to_le_bytes());
        rdata[names_off + idx * 4..names_off + idx * 4 + 4]
            .copy_from_slice(&name_rva.to_le_bytes());
        rdata[ords_off + idx * 2..ords_off + idx * 2 + 2]
            .copy_from_slice(&(idx as u16).to_le_bytes());
    }

    let export_dir_size = (cur as u32).max(40);
    rdata[12..16].copy_from_slice(&dll_name_rva.to_le_bytes());
    rdata[16..20].copy_from_slice(&1u32.to_le_bytes()); // OrdinalBase = 1
    rdata[20..24].copy_from_slice(&3u32.to_le_bytes()); // NumberOfFunctions = 3
    rdata[24..28].copy_from_slice(&3u32.to_le_bytes()); // NumberOfNames = 3
    rdata[28..32].copy_from_slice(&(RDATA_RVA + funcs_off as u32).to_le_bytes());
    rdata[32..36].copy_from_slice(&(RDATA_RVA + names_off as u32).to_le_bytes());
    rdata[36..40].copy_from_slice(&(RDATA_RVA + ords_off as u32).to_le_bytes());

    assemble_pe32_plus(
        IMAGE_BASE,
        dll_main_rva,
        IMAGE_SIZE,
        true,
        &[
            (0, RDATA_RVA, export_dir_size), // EXPORT
            (IMAGE_DIRECTORY_ENTRY_BASERELOC, RELOC_RVA, 12),
        ],
        &text_sec,
        &rdata,
        &data_sec,
        &reloc_sec,
    )
}

/// Assemble a clean-room PE32+ executable (`app.exe`) that:
/// - Imports `helper.dll` (`HelperMulAdd`, `HelperStatusPtr`), `kernelbase.dll`, and `xinput1_4.dll`
/// - Has a static TLS directory (`IMAGE_TLS_DIRECTORY64`) with a callback incremented on
///   `DLL_PROCESS_ATTACH` and `DLL_THREAD_ATTACH`
/// - Spawns a guest worker thread (`CreateThread`) reading `.szvd` payload under `CriticalSection`
/// - Waits via `WaitForMultipleObjects`, verifies `GetExitCodeThread` and `XInputGetState`
fn build_synthetic_multi_module_app_pe() -> Vec<u8> {
    use nyxia_hle::pe::IMAGE_DIRECTORY_ENTRY_TLS;

    const IMAGE_BASE: u64 = 0x0000_0001_4000_0000;
    const TEXT_RVA: u32 = 0x1000;
    const RDATA_RVA: u32 = 0x2000;
    const DATA_RVA: u32 = 0x3000;
    const RELOC_RVA: u32 = 0x4000;
    const IMAGE_SIZE: u32 = 0x5000;

    // .data layout:
    // +0x00: u64 payload_path_va (DIR64 relocated)
    // +0x08: u64 tls_attach_count
    // +0x10: u64 worker_checksum
    // +0x18: u64 event_handle
    // +0x20..+0x48: CRITICAL_SECTION (40 bytes)
    // +0x48..+0x50: u32 tls_index_slot
    let data_sec = vec![0u8; 0x200];

    // .rdata layout:
    // 0x000..0x050: 4 Import Descriptors (helper.dll, kernelbase.dll, xinput1_4.dll, null)
    // 0x050..0x078: IMAGE_TLS_DIRECTORY64 (40 bytes)
    // 0x078..0x088: TLS callbacks array [tls_cb_va, 0]
    // 0x088..0x160: INT slots
    // 0x160..0x238: IAT slots
    // 0x238..     : Strings & Hint/Names
    let mut rdata = vec![0u8; 0x600];
    let tls_dir_off = 0x50usize;
    let tls_cbs_off = 0x78usize;
    let mut int_cur = 0x88usize;
    let mut iat_cur = 0x160usize;
    let mut str_cur = 0x238usize;

    let push_bytes = |buf: &mut Vec<u8>, cur: &mut usize, data: &[u8]| -> u32 {
        let start = *cur;
        buf[start..start + data.len()].copy_from_slice(data);
        *cur += data.len();
        RDATA_RVA + (start as u32)
    };

    let helper_dll_str = push_bytes(&mut rdata, &mut str_cur, b"helper.dll\0");
    let kernelbase_str = push_bytes(&mut rdata, &mut str_cur, b"kernelbase.dll\0");
    let xinput_str = push_bytes(&mut rdata, &mut str_cur, b"xinput1_4.dll\0");
    let payload_path_rva = push_bytes(&mut rdata, &mut str_cur, b"D:\\assets\\payload.bin\0");
    let helper_name_rva = push_bytes(&mut rdata, &mut str_cur, b"helper.dll\0");
    let helper_xor_name_rva = push_bytes(&mut rdata, &mut str_cur, b"HelperXor\0");

    let mut add_import_module = |desc_idx: usize, dll_name_rva: u32, syms: &[&str]| -> Vec<u32> {
        let first_int_rva = RDATA_RVA + (int_cur as u32);
        let first_iat_rva = RDATA_RVA + (iat_cur as u32);
        let mut iat_rvas = Vec::with_capacity(syms.len());
        for sym in syms {
            if !str_cur.is_multiple_of(2) {
                str_cur += 1;
            }
            let hn_rva = RDATA_RVA + (str_cur as u32);
            rdata[str_cur..str_cur + 2].copy_from_slice(&0u16.to_le_bytes());
            str_cur += 2;
            rdata[str_cur..str_cur + sym.len()].copy_from_slice(sym.as_bytes());
            str_cur += sym.len();
            rdata[str_cur] = 0;
            str_cur += 1;

            rdata[int_cur..int_cur + 8].copy_from_slice(&u64::from(hn_rva).to_le_bytes());
            rdata[iat_cur..iat_cur + 8].copy_from_slice(&u64::from(hn_rva).to_le_bytes());
            iat_rvas.push(RDATA_RVA + (iat_cur as u32));
            int_cur += 8;
            iat_cur += 8;
        }
        // Null terminator thunk
        int_cur += 8;
        iat_cur += 8;

        let d = desc_idx * 20;
        rdata[d..d + 4].copy_from_slice(&first_int_rva.to_le_bytes());
        rdata[d + 12..d + 16].copy_from_slice(&dll_name_rva.to_le_bytes());
        rdata[d + 16..d + 20].copy_from_slice(&first_iat_rva.to_le_bytes());
        iat_rvas
    };

    let iat_helper = add_import_module(0, helper_dll_str, &["HelperMulAdd", "HelperStatusPtr"]);
    let iat_kb = add_import_module(
        1,
        kernelbase_str,
        &[
            "GetModuleHandleA",          // 0
            "GetProcAddress",            // 1
            "TlsAlloc",                  // 2
            "TlsSetValue",               // 3
            "TlsGetValue",               // 4
            "TlsFree",                   // 5
            "GetProcessHeap",            // 6
            "HeapAlloc",                 // 7
            "HeapFree",                  // 8
            "InitializeCriticalSection", // 9
            "EnterCriticalSection",      // 10
            "LeaveCriticalSection",      // 11
            "DeleteCriticalSection",     // 12
            "CreateEventA",              // 13
            "SetEvent",                  // 14
            "CreateThread",              // 15
            "WaitForMultipleObjects",    // 16
            "GetExitCodeThread",         // 17
            "CreateFileA",               // 18
            "ReadFile",                  // 19
            "CloseHandle",               // 20
        ],
    );
    let iat_xi = add_import_module(2, xinput_str, &["XInputGetState"]);
    let iat_size = (iat_cur as u32) - 0x160;

    // Build .text
    let mut code = CodeEmitter::new(TEXT_RVA);

    // 1) Static TLS callback: (rcx=dll, edx=reason, r8=reserved)
    let tls_cb_rva = TEXT_RVA + (code.pos() as u32);
    code.emit(&[0x83, 0xFA, 0x01]); // cmp edx, 1 (DLL_PROCESS_ATTACH)
    code.emit(&[0x74, 0x05]); // je +5
    code.emit(&[0x83, 0xFA, 0x02]); // cmp edx, 2 (DLL_THREAD_ATTACH)
    code.emit(&[0x75, 0x07]); // jne +7
    code.emit(&[0x48, 0xFF, 0x05]); // inc qword ptr [rip + tls_attach_count]
    code.emit_rip_disp32(DATA_RVA + 8);
    code.emit(&[0xC3]); // ret

    // 2) Worker thread entry: (rcx=param) -> eax = 0x42
    let worker_rva = TEXT_RVA + (code.pos() as u32);
    code.emit(&[0x53]); // push rbx
    code.emit(&[0x56]); // push rsi
    code.emit(&[0x48, 0x83, 0xEC, 0x68]); // sub rsp, 0x68 (16-byte aligned!)

    // CreateFileA(*(u64*)DATA_RVA, GENERIC_READ, 1, 0, OPEN_EXISTING=3, 0, 0)
    code.emit(&[0x48, 0x8B, 0x0D]);
    code.emit_rip_disp32(DATA_RVA);
    code.emit(&[0xBA, 0x00, 0x00, 0x00, 0x80]); // mov edx, 0x80000000
    code.emit(&[0x41, 0xB8, 0x01, 0x00, 0x00, 0x00]); // mov r8d, 1
    code.emit(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
    code.emit(&[0xC7, 0x44, 0x24, 0x20, 0x03, 0x00, 0x00, 0x00]);
    code.emit(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0x00, 0x00, 0x00, 0x00]);
    code.emit(&[0x48, 0xC7, 0x44, 0x24, 0x30, 0x00, 0x00, 0x00, 0x00]);
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[18]); // CreateFileA
    code.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax

    // ReadFile(rbx, [rsp+0x40], 16, [rsp+0x38], 0)
    code.emit(&[0x48, 0x89, 0xD9]); // mov rcx, rbx
    code.emit(&[0x48, 0x8D, 0x54, 0x24, 0x40]); // lea rdx, [rsp+0x40]
    code.emit(&[0x41, 0xB8, 0x10, 0x00, 0x00, 0x00]); // mov r8d, 16
    code.emit(&[0x4C, 0x8D, 0x4C, 0x24, 0x38]); // lea r9, [rsp+0x38]
    code.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00]);
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[19]); // ReadFile

    // CloseHandle(rbx)
    code.emit(&[0x48, 0x89, 0xD9]);
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[20]); // CloseHandle

    // Checksum 16 bytes at [rsp+0x40] into rsi
    code.emit(&[0x48, 0x31, 0xF6]); // xor rsi, rsi
    code.emit(&[0x31, 0xC9]); // xor ecx, ecx
    let w_loop = code.pos();
    code.emit(&[0x48, 0x69, 0xF6, 0x83, 0x00, 0x00, 0x00]); // imul rsi, rsi, 131
    code.emit(&[0x0F, 0xB6, 0x44, 0x0C, 0x40]); // movzx eax, byte ptr [rsp+rcx+0x40]
    code.emit(&[0x48, 0x01, 0xC6]); // add rsi, rax
    code.emit(&[0x48, 0xFF, 0xC1]); // inc rcx
    code.emit(&[0x48, 0x83, 0xF9, 0x10]); // cmp rcx, 16
    let jcc_w = code.pos();
    code.emit(&[0x72, 0x00]); // jb w_loop
    let rel_w = (w_loop as isize) - ((code.pos()) as isize);
    // Patch short jb later via bytes directly:
    let _ = jcc_w;
    let _ = rel_w;

    // EnterCriticalSection(&cs)
    code.emit(&[0x48, 0x8D, 0x0D]);
    code.emit_rip_disp32(DATA_RVA + 0x20);
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[10]);

    // Store rsi into worker_checksum
    code.emit(&[0x48, 0x89, 0x35]);
    code.emit_rip_disp32(DATA_RVA + 0x10);

    // LeaveCriticalSection(&cs)
    code.emit(&[0x48, 0x8D, 0x0D]);
    code.emit_rip_disp32(DATA_RVA + 0x20);
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[11]);

    // SetEvent(event_handle)
    code.emit(&[0x48, 0x8B, 0x0D]);
    code.emit_rip_disp32(DATA_RVA + 0x18);
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[14]);

    code.emit(&[0xB8, 0x42, 0x00, 0x00, 0x00]); // mov eax, 0x42
    code.emit(&[0x48, 0x83, 0xC4, 0x68]); // add rsp, 0x68
    code.emit(&[0x5E]); // pop rsi
    code.emit(&[0x5B]); // pop rbx
    code.emit(&[0xC3]); // ret

    // 3) Main entry point (rcx=arg) -> rax
    let entry_rva = TEXT_RVA + (code.pos() as u32);
    code.emit(&[0x53]); // push rbx
    code.emit(&[0x55]); // push rbp
    code.emit(&[0x41, 0x54]); // push r12
    code.emit(&[0x41, 0x55]); // push r13
    code.emit(&[0x48, 0x83, 0xEC, 0x68]); // sub rsp, 0x68 (4*8+0x68+8 = 0x90, 16-byte aligned!)

    // r12 = accumulator = 0
    code.emit(&[0x4D, 0x31, 0xE4]); // xor r12, r12

    // A) HelperMulAdd(3, 7, 5) = 26
    code.emit(&[0xB9, 0x03, 0x00, 0x00, 0x00]); // mov ecx, 3
    code.emit(&[0xBA, 0x07, 0x00, 0x00, 0x00]); // mov edx, 7
    code.emit(&[0x41, 0xB8, 0x05, 0x00, 0x00, 0x00]); // mov r8d, 5
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_helper[0]);
    code.emit(&[0x49, 0x01, 0xC4]); // add r12, rax

    // B) GetModuleHandleA("helper.dll") -> GetProcAddress(rax, "HelperXor") -> call(0x55, 0x0F) = 0x5A
    code.emit(&[0x48, 0x8D, 0x0D]);
    code.emit_rip_disp32(helper_name_rva);
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[0]); // GetModuleHandleA
    code.emit(&[0x48, 0x89, 0xC1]); // mov rcx, rax
    code.emit(&[0x48, 0x8D, 0x15]);
    code.emit_rip_disp32(helper_xor_name_rva);
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[1]); // GetProcAddress
    code.emit(&[0xB9, 0x55, 0x00, 0x00, 0x00]); // mov ecx, 0x55
    code.emit(&[0xBA, 0x0F, 0x00, 0x00, 0x00]); // mov edx, 0x0F
    code.emit(&[0xFF, 0xD0]); // call rax
    code.emit(&[0x49, 0x01, 0xC4]); // add r12, rax

    // C) TlsAlloc -> TlsSetValue(idx, 0x100) -> TlsGetValue(idx) -> TlsFree(idx)
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[2]); // TlsAlloc
    code.emit(&[0x41, 0x89, 0xC5]); // mov r13d, eax
    code.emit(&[0x44, 0x89, 0xE9]); // mov ecx, r13d
    code.emit(&[0xBA, 0x00, 0x01, 0x00, 0x00]); // mov edx, 0x100
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[3]); // TlsSetValue
    code.emit(&[0x44, 0x89, 0xE9]); // mov ecx, r13d
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[4]); // TlsGetValue
    code.emit(&[0x49, 0x01, 0xC4]); // add r12, rax
    code.emit(&[0x44, 0x89, 0xE9]); // mov ecx, r13d
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[5]); // TlsFree

    // D) GetProcessHeap -> HeapAlloc(heap, 8, 32) -> write 0x11 -> add -> HeapFree
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[6]); // GetProcessHeap
    code.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax
    code.emit(&[0x48, 0x89, 0xD9]); // mov rcx, rbx
    code.emit(&[0xBA, 0x08, 0x00, 0x00, 0x00]); // mov edx, 8 (HEAP_ZERO_MEMORY)
    code.emit(&[0x41, 0xB8, 0x20, 0x00, 0x00, 0x00]); // mov r8d, 32
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[7]); // HeapAlloc
    code.emit(&[0x48, 0x89, 0xC5]); // mov rbp, rax
    code.emit(&[0x48, 0xC7, 0x45, 0x00, 0x11, 0x00, 0x00, 0x00]); // mov qword ptr [rbp], 0x11
    code.emit(&[0x4C, 0x03, 0x65, 0x00]); // add r12, [rbp]
    code.emit(&[0x48, 0x89, 0xD9]); // mov rcx, rbx
    code.emit(&[0x31, 0xD2]); // xor edx, edx
    code.emit(&[0x4C, 0x89, 0xE8]); // mov rax, r13 (unused)
    let _ = 0;
    code.emit(&[0x49, 0x89, 0xE8]); // mov r8, rbp
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[8]); // HeapFree

    // E) InitializeCriticalSection(&cs)
    code.emit(&[0x48, 0x8D, 0x0D]);
    code.emit_rip_disp32(DATA_RVA + 0x20);
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[9]);

    // F) CreateEventA(0, 1, 0, 0) -> [DATA_RVA + 0x18] and [rsp+0x38]
    code.emit(&[0x31, 0xC9]); // xor ecx, ecx
    code.emit(&[0xBA, 0x01, 0x00, 0x00, 0x00]); // mov edx, 1
    code.emit(&[0x45, 0x31, 0xC0]); // xor r8d, r8d
    code.emit(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[13]); // CreateEventA
    code.emit(&[0x48, 0x89, 0x05]);
    code.emit_rip_disp32(DATA_RVA + 0x18);
    code.emit(&[0x48, 0x89, 0x44, 0x24, 0x38]); // mov [rsp+0x38], rax

    // G) CreateThread(0, 0, &worker, 0, 0, 0) -> [rsp+0x40]
    code.emit(&[0x31, 0xC9]); // xor ecx, ecx
    code.emit(&[0x31, 0xD2]); // xor edx, edx
    code.emit(&[0x4C, 0x8D, 0x05]); // lea r8, [rip + worker_rva]
    code.emit_rip_disp32(worker_rva);
    code.emit(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
    code.emit(&[0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00]);
    code.emit(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0x00, 0x00, 0x00, 0x00]);
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[15]); // CreateThread
    code.emit(&[0x48, 0x89, 0x44, 0x24, 0x40]); // mov [rsp+0x40], rax

    // H) WaitForMultipleObjects(2, [rsp+0x38], 1, 0xFFFFFFFF)
    code.emit(&[0xB9, 0x02, 0x00, 0x00, 0x00]); // mov ecx, 2
    code.emit(&[0x48, 0x8D, 0x54, 0x24, 0x38]); // lea rdx, [rsp+0x38]
    code.emit(&[0x41, 0xB8, 0x01, 0x00, 0x00, 0x00]); // mov r8d, 1
    code.emit(&[0x41, 0xB9, 0xFF, 0xFF, 0xFF, 0xFF]); // mov r9d, 0xFFFFFFFF
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[16]); // WaitForMultipleObjects

    // I) GetExitCodeThread([rsp+0x40], &[rsp+0x48])
    code.emit(&[0x48, 0x8B, 0x4C, 0x24, 0x40]); // mov rcx, [rsp+0x40]
    code.emit(&[0x48, 0x8D, 0x54, 0x24, 0x48]); // lea rdx, [rsp+0x48]
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[17]); // GetExitCodeThread
    code.emit(&[0x8B, 0x44, 0x24, 0x48]); // mov eax, [rsp+0x48]
    code.emit(&[0x49, 0x01, 0xC4]); // add r12, rax

    // J) CloseHandle(thread), CloseHandle(event), DeleteCriticalSection(&cs)
    code.emit(&[0x48, 0x8B, 0x4C, 0x24, 0x40]);
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[20]);
    code.emit(&[0x48, 0x8B, 0x4C, 0x24, 0x38]);
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[20]);
    code.emit(&[0x48, 0x8D, 0x0D]);
    code.emit_rip_disp32(DATA_RVA + 0x20);
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_kb[12]);

    // K) XInputGetState(0, &[rsp+0x50]) -> add wButtons ([rsp+0x54])
    code.emit(&[0x31, 0xC9]); // xor ecx, ecx
    code.emit(&[0x48, 0x8D, 0x54, 0x24, 0x50]); // lea rdx, [rsp+0x50]
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_xi[0]); // XInputGetState
    code.emit(&[0x0F, 0xB7, 0x44, 0x24, 0x54]); // movzx eax, word ptr [rsp+0x54]
    code.emit(&[0x49, 0x01, 0xC4]); // add r12, rax

    // L) HelperStatusPtr() -> add *rax (dll_attach_count), add tls_attach_count, add worker_checksum
    code.emit(&[0xFF, 0x15]);
    code.emit_rip_disp32(iat_helper[1]); // HelperStatusPtr
    code.emit(&[0x4C, 0x03, 0x20]); // add r12, [rax]
    code.emit(&[0x4C, 0x03, 0x25]); // add r12, [rip + tls_attach_count]
    code.emit_rip_disp32(DATA_RVA + 0x08);
    code.emit(&[0x4C, 0x03, 0x25]); // add r12, [rip + worker_checksum]
    code.emit_rip_disp32(DATA_RVA + 0x10);

    code.emit(&[0x4C, 0x89, 0xE0]); // mov rax, r12
    code.emit(&[0x48, 0x83, 0xC4, 0x68]); // add rsp, 0x68
    code.emit(&[0x41, 0x5D]); // pop r13
    code.emit(&[0x41, 0x5C]); // pop r12
    code.emit(&[0x5D]); // pop rbp
    code.emit(&[0x5B]); // pop rbx
    code.emit(&[0xC3]); // ret

    let mut text_sec = code.finish();
    // Patch the short `jb w_loop` at `jcc_w + 1`.
    text_sec[jcc_w + 1] = (rel_w as i8) as u8;

    // Populate IMAGE_TLS_DIRECTORY64 and callbacks array in .rdata
    let tls_cbs_va = IMAGE_BASE + u64::from(RDATA_RVA + tls_cbs_off as u32);
    let tls_cb_va = IMAGE_BASE + u64::from(tls_cb_rva);
    rdata[tls_dir_off + 16..tls_dir_off + 24]
        .copy_from_slice(&(IMAGE_BASE + u64::from(DATA_RVA + 0x48)).to_le_bytes());
    rdata[tls_dir_off + 24..tls_dir_off + 32].copy_from_slice(&tls_cbs_va.to_le_bytes());
    rdata[tls_cbs_off..tls_cbs_off + 8].copy_from_slice(&tls_cb_va.to_le_bytes());

    // Populate .data[0..8] with payload_path_va
    let mut data_mut = data_sec;
    data_mut[0..8].copy_from_slice(&(IMAGE_BASE + u64::from(payload_path_rva)).to_le_bytes());

    // Populate .reloc:
    // Block 1: DATA_RVA + 0x00 (payload_path_va)
    // Block 2: RDATA_RVA + tls_dir_off + 16, RDATA_RVA + tls_dir_off + 24, RDATA_RVA + tls_cbs_off
    let mut reloc_sec = vec![0u8; 0x200];
    // Block 1 (12 bytes)
    reloc_sec[0..4].copy_from_slice(&DATA_RVA.to_le_bytes());
    reloc_sec[4..8].copy_from_slice(&12u32.to_le_bytes());
    reloc_sec[8..10]
        .copy_from_slice(&((u16::from(IMAGE_REL_BASED_DIR64) << 12) | 0x000).to_le_bytes());
    reloc_sec[10..12].copy_from_slice(&0u16.to_le_bytes());
    // Block 2 (16 bytes: 8B header + 3 entries + 1 pad)
    let b2 = 12usize;
    reloc_sec[b2..b2 + 4].copy_from_slice(&RDATA_RVA.to_le_bytes());
    reloc_sec[b2 + 4..b2 + 8].copy_from_slice(&16u32.to_le_bytes());
    reloc_sec[b2 + 8..b2 + 10].copy_from_slice(
        &((u16::from(IMAGE_REL_BASED_DIR64) << 12) | ((tls_dir_off as u16) + 16)).to_le_bytes(),
    );
    reloc_sec[b2 + 10..b2 + 12].copy_from_slice(
        &((u16::from(IMAGE_REL_BASED_DIR64) << 12) | ((tls_dir_off as u16) + 24)).to_le_bytes(),
    );
    reloc_sec[b2 + 12..b2 + 14].copy_from_slice(
        &((u16::from(IMAGE_REL_BASED_DIR64) << 12) | (tls_cbs_off as u16)).to_le_bytes(),
    );
    reloc_sec[b2 + 14..b2 + 16].copy_from_slice(&0u16.to_le_bytes());

    assemble_pe32_plus(
        IMAGE_BASE,
        entry_rva,
        IMAGE_SIZE,
        false,
        &[
            (IMAGE_DIRECTORY_ENTRY_IMPORT, RDATA_RVA, 80),
            (IMAGE_DIRECTORY_ENTRY_BASERELOC, RELOC_RVA, 28),
            (
                IMAGE_DIRECTORY_ENTRY_TLS,
                RDATA_RVA + (tls_dir_off as u32),
                40,
            ),
            (IMAGE_DIRECTORY_ENTRY_IAT, RDATA_RVA + 0x160, iat_size),
        ],
        &text_sec,
        &rdata,
        &data_mut,
        &reloc_sec,
    )
}

#[allow(clippy::too_many_arguments)]
fn assemble_pe32_plus(
    image_base: u64,
    entry_rva: u32,
    image_size: u32,
    is_dll: bool,
    dirs: &[(usize, u32, u32)],
    text_sec: &[u8],
    rdata_sec: &[u8],
    data_sec: &[u8],
    reloc_sec: &[u8],
) -> Vec<u8> {
    let text_raw_len = text_sec.len().next_multiple_of(0x200).max(0x200);
    let rdata_raw_len = rdata_sec.len().next_multiple_of(0x200).max(0x200);
    let data_raw_len = data_sec.len().next_multiple_of(0x200).max(0x200);
    let reloc_raw_len = reloc_sec.len().next_multiple_of(0x200).max(0x200);

    let text_file_off = 0x400usize;
    let rdata_file_off = text_file_off + text_raw_len;
    let data_file_off = rdata_file_off + rdata_raw_len;
    let reloc_file_off = data_file_off + data_raw_len;
    let total_size = reloc_file_off + reloc_raw_len;

    let mut pe = vec![0u8; total_size];
    pe[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes());
    pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    pe[0x80..0x84].copy_from_slice(b"PE\0\0");

    let coff = 0x84usize;
    pe[coff..coff + 2].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
    pe[coff + 2..coff + 4].copy_from_slice(&4u16.to_le_bytes());
    pe[coff + 16..coff + 18].copy_from_slice(&0x00F0u16.to_le_bytes());
    let chars: u16 = if is_dll { 0x2022 } else { 0x0022 };
    pe[coff + 18..coff + 20].copy_from_slice(&chars.to_le_bytes());

    let opt = coff + 20;
    pe[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
    pe[opt + 16..opt + 20].copy_from_slice(&entry_rva.to_le_bytes());
    pe[opt + 24..opt + 32].copy_from_slice(&image_base.to_le_bytes());
    pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
    pe[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes());
    pe[opt + 56..opt + 60].copy_from_slice(&image_size.to_le_bytes());
    pe[opt + 60..opt + 64].copy_from_slice(&0x0400u32.to_le_bytes());
    pe[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes());
    pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());

    let dd_base = opt + 112;
    for &(idx, rva, size) in dirs {
        let off = dd_base + idx * 8;
        pe[off..off + 4].copy_from_slice(&rva.to_le_bytes());
        pe[off + 4..off + 8].copy_from_slice(&size.to_le_bytes());
    }

    let sec_base = opt + 0x00F0;
    let write_sec = |buf: &mut [u8],
                     idx: usize,
                     name: &[u8; 8],
                     vsize: u32,
                     rva: u32,
                     rsize: u32,
                     roff: u32,
                     sec_chars: u32| {
        let off = sec_base + idx * 40;
        buf[off..off + 8].copy_from_slice(name);
        buf[off + 8..off + 12].copy_from_slice(&vsize.to_le_bytes());
        buf[off + 12..off + 16].copy_from_slice(&rva.to_le_bytes());
        buf[off + 16..off + 20].copy_from_slice(&rsize.to_le_bytes());
        buf[off + 20..off + 24].copy_from_slice(&roff.to_le_bytes());
        buf[off + 36..off + 40].copy_from_slice(&sec_chars.to_le_bytes());
    };

    write_sec(
        &mut pe,
        0,
        b".text\0\0\0",
        text_sec.len() as u32,
        0x1000,
        text_raw_len as u32,
        text_file_off as u32,
        IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_EXECUTE,
    );
    write_sec(
        &mut pe,
        1,
        b".rdata\0\0",
        rdata_sec.len() as u32,
        0x2000,
        rdata_raw_len as u32,
        rdata_file_off as u32,
        IMAGE_SCN_MEM_READ,
    );
    write_sec(
        &mut pe,
        2,
        b".data\0\0\0",
        data_sec.len() as u32,
        0x3000,
        data_raw_len as u32,
        data_file_off as u32,
        IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
    );
    write_sec(
        &mut pe,
        3,
        b".reloc\0\0",
        reloc_sec.len() as u32,
        0x4000,
        reloc_raw_len as u32,
        reloc_file_off as u32,
        IMAGE_SCN_MEM_READ,
    );

    pe[text_file_off..text_file_off + text_sec.len()].copy_from_slice(text_sec);
    pe[rdata_file_off..rdata_file_off + rdata_sec.len()].copy_from_slice(rdata_sec);
    pe[data_file_off..data_file_off + data_sec.len()].copy_from_slice(data_sec);
    pe[reloc_file_off..reloc_file_off + reloc_sec.len()].copy_from_slice(reloc_sec);
    pe
}

#[test]
fn multi_module_szvd_dll_tls_threads_sync_heap_xinput_e2e() {
    use nyxia_os::GamepadState;

    let tmp = TempDir::new("m3b_e2e");
    let staging = tmp.path().join("staging");
    fs::create_dir_all(staging.join("assets")).unwrap();

    let payload: [u8; 16] = *b"NYXIA_M3B_THREAD";
    fs::write(staging.join("assets/payload.bin"), payload).unwrap();
    fs::write(staging.join("helper.dll"), build_synthetic_helper_dll()).unwrap();
    fs::write(
        staging.join("app.exe"),
        build_synthetic_multi_module_app_pe(),
    )
    .unwrap();

    let szvd_path = tmp.path().join("title_m3b.szvd");
    SzvdWriter::pack_dir(&staging, &szvd_path, SzvdOptions::default()).unwrap();

    let reader = SzvdReader::open(&szvd_path).unwrap();
    let vfs: Arc<dyn TitleVfs> = Arc::new(LayeredVfs::new(vec![Arc::new(reader)]).unwrap());
    let mem = Arc::from(default_memory());
    let clock = Arc::from(default_clock());

    let ctx = KernelContext::new(vfs, mem, clock);
    ctx.input()
        .set_gamepad_state(
            0,
            GamepadState {
                connected: true,
                packet_number: 0,
                buttons: 0x1005,
                ..Default::default()
            },
        )
        .unwrap();

    let _guard = KernelContext::enter(&ctx);

    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `app.exe` and `helper.dll` are valid clean-room Win64 PE32+ images.
        let app_img = unsafe {
            ctx.load_module(
                "app.exe",
                Some(LoadOptions {
                    force_rebase: true,
                    allow_stub_missing: false,
                    ..LoadOptions::default()
                }),
            )
        }
        .unwrap();

        assert_eq!(ctx.modules().load_order(), vec!["helper", "app.exe"]);
        assert_ne!(app_img.reloc_delta(), 0);

        // SAFETY: `app_img` is mapped with valid RX `.text` and active `KernelContext`.
        let actual = unsafe { app_img.call_entry_u64(0) }.unwrap();
        let expected = 26u64 // HelperMulAdd(3, 7, 5)
            + 0x5Au64 // HelperXor(0x55, 0x0F) via GetModuleHandleA + GetProcAddress
            + 0x100u64 // TlsGetValue
            + 0x11u64 // HeapAlloc
            + 0x42u64 // GetExitCodeThread
            + 0x1005u64 // XInputGetState wButtons
            + 1u64 // helper.dll DllMain attach_count
            + 2u64 // static TLS callback count (process attach + worker thread attach)
            + expected_checksum(&payload); // worker thread CreateFileA + ReadFile under CriticalSection
        assert_eq!(actual, expected);
        assert!(ctx.handles().is_empty(), "guest leaked an open HleHandle");

        // Verify unload_modules triggers DllMain(DLL_PROCESS_DETACH).
        let helper_img = ctx.modules().get_image("helper.dll").unwrap();
        let detach_ptr = (helper_img.base() + 0x3008) as *const u64;
        // SAFETY: `helper_img` is still mapped and `.data + 0x08` is `detach_count`.
        assert_eq!(unsafe { *detach_ptr }, 0);
        // SAFETY: `helper.dll` DllMain is valid Win64 code.
        unsafe { ctx.unload_modules() };
        assert_eq!(ctx.modules().loaded_count(), 0);
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (&ctx, &payload);
    }
}

/// Build a tiny DLL that exports a single symbol and optionally imports another DLL.
#[cfg(target_arch = "x86_64")]
fn build_minimal_dll(
    dll_name: &str,
    export_name: &str,
    import_dll: Option<(&str, &str)>,
    forwarder: Option<&str>,
) -> Vec<u8> {
    const IMAGE_BASE: u64 = 0x0000_0001_8100_0000;
    const TEXT_RVA: u32 = 0x1000;
    const RDATA_RVA: u32 = 0x2000;
    const IMAGE_SIZE: u32 = 0x5000;

    let text_sec = [0xC3u8; 16]; // ret
    let mut rdata = vec![0u8; 0x300];
    // 0x000..0x080: Export Directory + tables
    // 0x080..0x0D0: Import descriptors
    // 0x0D0..0x0F0: INT
    // 0x0F0..0x110: IAT
    // 0x110..     : strings
    let funcs_off = 0x28usize;
    let names_off = 0x30usize;
    let ords_off = 0x38usize;
    let mut cur = 0x110usize;
    let push_s = |buf: &mut Vec<u8>, c: &mut usize, s: &str| -> u32 {
        let start = *c;
        buf[start..start + s.len()].copy_from_slice(s.as_bytes());
        buf[start + s.len()] = 0;
        *c += s.len() + 1;
        RDATA_RVA + (start as u32)
    };

    let dll_str_rva = push_s(&mut rdata, &mut cur, dll_name);
    let sym_str_rva = push_s(&mut rdata, &mut cur, export_name);
    let export_rva = if let Some(fwd) = forwarder {
        push_s(&mut rdata, &mut cur, fwd)
    } else {
        TEXT_RVA
    };
    let export_dir_size = (cur as u32).max(40);

    rdata[funcs_off..funcs_off + 4].copy_from_slice(&export_rva.to_le_bytes());
    rdata[names_off..names_off + 4].copy_from_slice(&sym_str_rva.to_le_bytes());
    rdata[ords_off..ords_off + 2].copy_from_slice(&0u16.to_le_bytes());
    rdata[12..16].copy_from_slice(&dll_str_rva.to_le_bytes());
    rdata[16..20].copy_from_slice(&1u32.to_le_bytes());
    rdata[20..24].copy_from_slice(&1u32.to_le_bytes());
    rdata[24..28].copy_from_slice(&1u32.to_le_bytes());
    rdata[28..32].copy_from_slice(&(RDATA_RVA + funcs_off as u32).to_le_bytes());
    rdata[32..36].copy_from_slice(&(RDATA_RVA + names_off as u32).to_le_bytes());
    rdata[36..40].copy_from_slice(&(RDATA_RVA + ords_off as u32).to_le_bytes());

    let mut dirs = vec![
        (0usize, RDATA_RVA, export_dir_size),
        (IMAGE_DIRECTORY_ENTRY_BASERELOC, 0x4000, 12),
    ];
    let mut reloc_sec = vec![0u8; 0x200];
    reloc_sec[0..4].copy_from_slice(&0x1000u32.to_le_bytes());
    reloc_sec[4..8].copy_from_slice(&12u32.to_le_bytes());
    if let Some((imp_dll, imp_sym)) = import_dll {
        let imp_dll_rva = push_s(&mut rdata, &mut cur, imp_dll);
        if !cur.is_multiple_of(2) {
            cur += 1;
        }
        let hn_rva = RDATA_RVA + (cur as u32);
        cur += 2; // hint = 0
        let _ = push_s(&mut rdata, &mut cur, imp_sym);
        rdata[0xD0..0xD8].copy_from_slice(&u64::from(hn_rva).to_le_bytes());
        rdata[0xF0..0xF8].copy_from_slice(&u64::from(hn_rva).to_le_bytes());
        rdata[0x80..0x84].copy_from_slice(&(RDATA_RVA + 0xD0).to_le_bytes());
        rdata[0x80 + 12..0x80 + 16].copy_from_slice(&imp_dll_rva.to_le_bytes());
        rdata[0x80 + 16..0x80 + 20].copy_from_slice(&(RDATA_RVA + 0xF0).to_le_bytes());
        dirs.push((IMAGE_DIRECTORY_ENTRY_IMPORT, RDATA_RVA + 0x80, 40));
    }

    assemble_pe32_plus(
        IMAGE_BASE,
        0,
        IMAGE_SIZE,
        true,
        &dirs,
        &text_sec,
        &rdata,
        &[0u8; 0x200],
        &reloc_sec,
    )
}

#[cfg(target_arch = "x86_64")]
#[test]
fn multi_module_cycle_detection_dedup_and_forwarders() {
    use nyxia_hle::kernel::abi;
    use nyxia_hle::pe::ImportSymbol;
    use nyxia_vfs::LooseDirVfs;

    let tmp = TempDir::new("m3b_mod");
    fs::write(tmp.path().join("helper.dll"), build_synthetic_helper_dll()).unwrap();
    fs::write(
        tmp.path().join("fwd.dll"),
        build_minimal_dll(
            "fwd.dll",
            "FwdMulAdd",
            Some(("helper.dll", "HelperMulAdd")),
            Some("helper.HelperMulAdd"),
        ),
    )
    .unwrap();
    fs::write(
        tmp.path().join("cyc_a.dll"),
        build_minimal_dll("cyc_a.dll", "SymA", Some(("cyc_b.dll", "SymB")), None),
    )
    .unwrap();
    fs::write(
        tmp.path().join("cyc_b.dll"),
        build_minimal_dll("cyc_b.dll", "SymB", Some(("cyc_a.dll", "SymA")), None),
    )
    .unwrap();
    let fail_dll_bytes = {
        let mut pe = build_minimal_dll("fail_init.dll", "FailSym", None, None);
        pe[0xA8..0xAC].copy_from_slice(&0x1000u32.to_le_bytes());
        pe[0x400..0x403].copy_from_slice(&[0x31, 0xC0, 0xC3]);
        pe
    };
    fs::write(tmp.path().join("fail_init.dll"), fail_dll_bytes).unwrap();
    let fail_dep_bytes = {
        let mut pe = build_minimal_dll(
            "fail_parent.dll",
            "ParentSym",
            Some(("helper.dll", "HelperMulAdd")),
            None,
        );
        pe[0xA8..0xAC].copy_from_slice(&0x1000u32.to_le_bytes());
        pe[0x400..0x403].copy_from_slice(&[0x31, 0xC0, 0xC3]);
        pe
    };
    fs::write(tmp.path().join("fail_parent.dll"), fail_dep_bytes).unwrap();
    fs::write(
        tmp.path().join("root_x.dll"),
        build_minimal_dll(
            "root_x.dll",
            "SymX",
            Some(("helper.dll", "HelperMulAdd")),
            None,
        ),
    )
    .unwrap();
    fs::write(
        tmp.path().join("root_y.dll"),
        build_minimal_dll(
            "root_y.dll",
            "SymY",
            Some(("helper.dll", "HelperMulAdd")),
            None,
        ),
    )
    .unwrap();

    let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(tmp.path()).unwrap());
    let mem: Arc<dyn nyxia_os::HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(default_clock());
    let ctx = KernelContext::new(vfs, mem, clock);
    let _guard = KernelContext::enter(&ctx);

    // 1. Cycle detection rejects cyc_a -> cyc_b -> cyc_a cleanly.
    let cyc_res = unsafe { ctx.load_module("cyc_a.dll", None) };
    assert!(cyc_res.is_err());

    // 2. Forwarder resolution: fwd.dll!FwdMulAdd -> helper.dll!HelperMulAdd.
    let fwd_img = unsafe { ctx.load_module("fwd.dll", None) }.unwrap();
    let helper_img = ctx.modules().get_image("HELPER.DLL").unwrap();
    let direct_addr = ctx
        .modules()
        .get_proc_address(
            helper_img.base(),
            &ImportSymbol::Name {
                hint: 0,
                name: "HelperMulAdd".into(),
            },
        )
        .unwrap();
    let fwd_addr = ctx
        .modules()
        .get_proc_address(
            fwd_img.base(),
            &ImportSymbol::Name {
                hint: 0,
                name: "FwdMulAdd".into(),
            },
        )
        .unwrap();
    assert_eq!(fwd_addr, direct_addr);

    // 3. Deduplication + ref-counted FreeLibrary + dependency cascade.
    let helper_again = unsafe { ctx.load_module("helper.dll", None) }.unwrap();
    assert_eq!(helper_again.base(), helper_img.base());
    assert_eq!(unsafe { abi::win64_free_library(helper_img.base()) }, 1);
    assert!(ctx.modules().get_image("helper.dll").is_some());

    // Freeing fwd.dll cascades to decrement helper.dll's remaining ref_count to 0.
    assert_eq!(unsafe { abi::win64_free_library(fwd_img.base()) }, 1);
    assert!(ctx.modules().get_image("fwd.dll").is_none());
    assert!(ctx.modules().get_image("helper.dll").is_none());

    // 4. Host system modules resolve via LoadLibraryA / GetModuleHandleA / GetProcAddress.
    let k32 = unsafe { abi::win64_get_module_handle_a(c"kernel32.dll".as_ptr().cast()) };
    let kb = unsafe { abi::win64_load_library_a(c"kernelbase.dll".as_ptr().cast()) };
    let xi = unsafe { abi::win64_load_library_a(c"xinput1_4.dll".as_ptr().cast()) };
    assert_ne!(k32, 0);
    assert_eq!(k32, kb);
    assert_ne!(xi, 0);
    assert_ne!(k32, xi);
    let create_thread_addr =
        unsafe { abi::win64_get_proc_address(k32, c"CreateThread".as_ptr().cast()) };
    assert_eq!(
        create_thread_addr,
        nyxia_hle::tls_bridge::wrap_host_thunk(abi::win64_create_thread as *const () as usize)
    );
    let xinput_addr = unsafe { abi::win64_get_proc_address(xi, c"XInputGetState".as_ptr().cast()) };
    assert_eq!(
        xinput_addr,
        nyxia_hle::tls_bridge::wrap_host_thunk(abi::win64_xinput_get_state as *const () as usize)
    );

    // 5. DllMain returning FALSE rolls back registration so it is not handed out unattached.
    assert!(unsafe { ctx.load_module("fail_init.dll", None) }.is_err());
    assert!(ctx.modules().get_image("fail_init.dll").is_none());
    assert_eq!(
        unsafe { abi::win64_get_module_handle_a(c"fail_init.dll".as_ptr().cast()) },
        0
    );

    // 6. Multi-module attach failure rolls back newly loaded dependencies too.
    assert!(unsafe { ctx.load_module("fail_parent.dll", None) }.is_err());
    assert!(ctx.modules().get_image("fail_parent.dll").is_none());
    assert!(ctx.modules().get_image("helper.dll").is_none());

    // 7. Shared dependency refcounting: two roots importing helper.dll keep it alive until both free.
    let rx = unsafe { ctx.load_module("root_x.dll", None) }.unwrap();
    let ry = unsafe { ctx.load_module("root_y.dll", None) }.unwrap();
    assert_eq!(unsafe { abi::win64_free_library(rx.base()) }, 1);
    assert!(ctx.modules().get_image("helper.dll").is_some());
    assert_eq!(unsafe { abi::win64_free_library(ry.base()) }, 1);
    assert!(ctx.modules().get_image("helper.dll").is_none());
}
