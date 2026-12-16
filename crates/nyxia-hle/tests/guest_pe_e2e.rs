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
