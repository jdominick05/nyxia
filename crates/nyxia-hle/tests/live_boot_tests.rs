//! Clean-room Milestone 7A tests:
//! - Live multi-module Win64 boot session (`BootOptions`, `LiveBootSession`, `ModuleManager::boot_from_vfs`)
//! - Cross-platform `.pdata` & mapped-module span registry (`seh.rs`) and `RtlPcToFileHeader`
//! - Delay-load import resolution (`DataDirectory[13]`) with W^X page protection transitions
//! - Topological `DllMain` / static TLS `DLL_PROCESS_ATTACH` & reverse `DLL_PROCESS_DETACH`
//! - Rollback on `DllMain` returning `FALSE` with zero leaked `.pdata` registrations

use nyxia_hle::{nyxia_guest_fn, nyxia_guest_fn_ptr};
use std::cell::RefCell;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use nyxia_hle::pe::{
    IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT,
    IMAGE_DIRECTORY_ENTRY_EXCEPTION, IMAGE_DIRECTORY_ENTRY_EXPORT, IMAGE_DIRECTORY_ENTRY_IMPORT,
    IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_FILE_DLL, IMAGE_FILE_MACHINE_AMD64,
    IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_READ, RuntimeFunction,
};
use nyxia_hle::{
    BootOptions, ExportRegistry, HleError, LoadOptions, ModuleManager, lookup_module_base_for_pc,
    register_kernel_exports, register_win32_extra_exports,
};
use nyxia_os::{HostMemory, MemoryProtection, default_memory};
use nyxia_vfs::{LooseDirVfs, SzvdOptions, SzvdReader, SzvdWriter};

thread_local! {
    static EVENT_LOG: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

nyxia_guest_fn! {
unsafe extern "win64" fn host_record_event(code: u32) -> u64 {
    EVENT_LOG.with(|log| log.borrow_mut().push(code));
    1
}
}

fn clear_events() {
    EVENT_LOG.with(|log| log.borrow_mut().clear());
}

fn take_events() -> Vec<u32> {
    EVENT_LOG.with(|log| std::mem::take(&mut *log.borrow_mut()))
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "nyxia-m7a-{prefix}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct PeBuilder {
    buf: Vec<u8>,
    cursor: usize,
    image_base: u64,
    is_dll: bool,
    entry_rva: u32,
    reloc_rvas: Vec<u32>,
}

impl PeBuilder {
    fn new(image_base: u64, is_dll: bool) -> Self {
        // Layout:
        // - Headers: 0x000..0x200
        // - .text (RX): RVA 0x1000..0x2000, file 0x200..0x1200
        // - .rdata (R): RVA 0x2000..0x4000, file 0x1200..0x3200
        // - .reloc (R): RVA 0x4000..0x5000, file 0x3200..0x4200
        let total_file_size = 0x4200usize;
        let size_of_image = 0x5000u32;
        let mut buf = vec![0u8; total_file_size];

        buf[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes());
        buf[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());

        buf[0x80..0x84].copy_from_slice(&0x0000_4550u32.to_le_bytes());
        let coff = 0x84;
        buf[coff..coff + 2].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
        buf[coff + 2..coff + 4].copy_from_slice(&3u16.to_le_bytes()); // 3 sections
        buf[coff + 16..coff + 18].copy_from_slice(&0x00F0u16.to_le_bytes());
        let chars: u16 = if is_dll {
            0x0022 | IMAGE_FILE_DLL
        } else {
            0x0022
        };
        buf[coff + 18..coff + 20].copy_from_slice(&chars.to_le_bytes());

        let opt = 0x98;
        buf[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
        buf[opt + 24..opt + 32].copy_from_slice(&image_base.to_le_bytes());
        buf[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes());
        buf[opt + 56..opt + 60].copy_from_slice(&size_of_image.to_le_bytes());
        buf[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes());
        buf[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes());
        buf[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());

        // Section 0: .text (RVA 0x1000, size 0x1000, file 0x200, RX)
        let sec0 = opt + 0xF0;
        buf[sec0..sec0 + 5].copy_from_slice(b".text");
        buf[sec0 + 8..sec0 + 12].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[sec0 + 12..sec0 + 16].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[sec0 + 16..sec0 + 20].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[sec0 + 20..sec0 + 24].copy_from_slice(&0x200u32.to_le_bytes());
        buf[sec0 + 36..sec0 + 40]
            .copy_from_slice(&(IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_EXECUTE).to_le_bytes());

        // Section 1: .rdata (RVA 0x2000, size 0x2000, file 0x1200, R)
        let sec1 = sec0 + 40;
        buf[sec1..sec1 + 6].copy_from_slice(b".rdata");
        buf[sec1 + 8..sec1 + 12].copy_from_slice(&0x2000u32.to_le_bytes());
        buf[sec1 + 12..sec1 + 16].copy_from_slice(&0x2000u32.to_le_bytes());
        buf[sec1 + 16..sec1 + 20].copy_from_slice(&0x2000u32.to_le_bytes());
        buf[sec1 + 20..sec1 + 24].copy_from_slice(&0x1200u32.to_le_bytes());
        buf[sec1 + 36..sec1 + 40].copy_from_slice(&IMAGE_SCN_MEM_READ.to_le_bytes());

        // Section 2: .reloc (RVA 0x4000, size 0x1000, file 0x3200, R)
        let sec2 = sec1 + 40;
        buf[sec2..sec2 + 6].copy_from_slice(b".reloc");
        buf[sec2 + 8..sec2 + 12].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[sec2 + 12..sec2 + 16].copy_from_slice(&0x4000u32.to_le_bytes());
        buf[sec2 + 16..sec2 + 20].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[sec2 + 20..sec2 + 24].copy_from_slice(&0x3200u32.to_le_bytes());
        buf[sec2 + 36..sec2 + 40].copy_from_slice(&IMAGE_SCN_MEM_READ.to_le_bytes());

        Self {
            buf,
            cursor: 0x1200,
            image_base,
            is_dll,
            entry_rva: 0,
            reloc_rvas: Vec::new(),
        }
    }

    fn set_data_dir(&mut self, index: usize, rva: u32, size: u32) {
        let off = 0x98 + 112 + index * 8;
        self.buf[off..off + 4].copy_from_slice(&rva.to_le_bytes());
        self.buf[off + 4..off + 8].copy_from_slice(&size.to_le_bytes());
    }

    fn alloc_rdata(&mut self, size: usize, align: usize) -> (usize, u32) {
        let aligned = (self.cursor + align - 1) & !(align - 1);
        assert!(aligned + size <= 0x3200, ".rdata overflow");
        self.cursor = aligned + size;
        let rva = (aligned - 0x1200 + 0x2000) as u32;
        (aligned, rva)
    }

    fn write_text_at(&mut self, text_offset: usize, bytes: &[u8]) -> u32 {
        assert!(text_offset + bytes.len() <= 0x1000, ".text overflow");
        let file_off = 0x200 + text_offset;
        self.buf[file_off..file_off + bytes.len()].copy_from_slice(bytes);
        0x1000 + text_offset as u32
    }

    fn set_entry_point(&mut self, rva: u32) {
        self.entry_rva = rva;
        let off = 0x98 + 16;
        self.buf[off..off + 4].copy_from_slice(&rva.to_le_bytes());
    }

    fn write_cstr_rdata(&mut self, s: &str) -> u32 {
        let (off, rva) = self.alloc_rdata(s.len() + 1, 1);
        self.buf[off..off + s.len()].copy_from_slice(s.as_bytes());
        self.buf[off + s.len()] = 0;
        rva
    }

    fn add_imports(&mut self, modules: &[(&str, &[&str])]) -> Vec<Vec<u32>> {
        if modules.is_empty() {
            return Vec::new();
        }
        let desc_count = modules.len() + 1;
        let (desc_off, desc_rva) = self.alloc_rdata(desc_count * 20, 4);
        let mut iat_rvas_per_mod = Vec::with_capacity(modules.len());

        for (idx, (mod_name, syms)) in modules.iter().enumerate() {
            let name_rva = self.write_cstr_rdata(mod_name);
            let thunk_slots = syms.len() + 1;
            let (int_off, int_rva) = self.alloc_rdata(thunk_slots * 8, 8);
            let (iat_off, iat_rva) = self.alloc_rdata(thunk_slots * 8, 8);
            let mut sym_iat_rvas = Vec::with_capacity(syms.len());

            for (s_idx, sym) in syms.iter().enumerate() {
                let (hn_off, hn_rva) = self.alloc_rdata(2 + sym.len() + 1, 2);
                self.buf[hn_off..hn_off + 2].copy_from_slice(&0u16.to_le_bytes());
                self.buf[hn_off + 2..hn_off + 2 + sym.len()].copy_from_slice(sym.as_bytes());
                self.buf[hn_off + 2 + sym.len()] = 0;
                let thunk = u64::from(hn_rva);
                self.buf[int_off + s_idx * 8..int_off + (s_idx + 1) * 8]
                    .copy_from_slice(&thunk.to_le_bytes());
                self.buf[iat_off + s_idx * 8..iat_off + (s_idx + 1) * 8]
                    .copy_from_slice(&thunk.to_le_bytes());
                sym_iat_rvas.push(iat_rva + (s_idx * 8) as u32);
            }

            let d = desc_off + idx * 20;
            self.buf[d..d + 4].copy_from_slice(&int_rva.to_le_bytes());
            self.buf[d + 12..d + 16].copy_from_slice(&name_rva.to_le_bytes());
            self.buf[d + 16..d + 20].copy_from_slice(&iat_rva.to_le_bytes());
            iat_rvas_per_mod.push(sym_iat_rvas);
        }

        self.set_data_dir(
            IMAGE_DIRECTORY_ENTRY_IMPORT,
            desc_rva,
            (desc_count * 20) as u32,
        );
        iat_rvas_per_mod
    }

    fn add_delay_imports(&mut self, modules: &[(&str, &[&str])]) -> Vec<Vec<u32>> {
        if modules.is_empty() {
            return Vec::new();
        }
        let desc_count = modules.len() + 1;
        let (desc_off, desc_rva) = self.alloc_rdata(desc_count * 32, 4);
        let mut iat_rvas_per_mod = Vec::with_capacity(modules.len());

        for (idx, (mod_name, syms)) in modules.iter().enumerate() {
            let name_rva = self.write_cstr_rdata(mod_name);
            let thunk_slots = syms.len() + 1;
            let (int_off, int_rva) = self.alloc_rdata(thunk_slots * 8, 8);
            let (iat_off, iat_rva) = self.alloc_rdata(thunk_slots * 8, 8);
            let (_hmod_off, hmod_rva) = self.alloc_rdata(8, 8);
            let mut sym_iat_rvas = Vec::with_capacity(syms.len());

            for (s_idx, sym) in syms.iter().enumerate() {
                let (hn_off, hn_rva) = self.alloc_rdata(2 + sym.len() + 1, 2);
                self.buf[hn_off..hn_off + 2].copy_from_slice(&0u16.to_le_bytes());
                self.buf[hn_off + 2..hn_off + 2 + sym.len()].copy_from_slice(sym.as_bytes());
                self.buf[hn_off + 2 + sym.len()] = 0;
                let thunk = u64::from(hn_rva);
                self.buf[int_off + s_idx * 8..int_off + (s_idx + 1) * 8]
                    .copy_from_slice(&thunk.to_le_bytes());
                self.buf[iat_off + s_idx * 8..iat_off + (s_idx + 1) * 8]
                    .copy_from_slice(&thunk.to_le_bytes());
                sym_iat_rvas.push(iat_rva + (s_idx * 8) as u32);
            }

            let d = desc_off + idx * 32;
            self.buf[d..d + 4].copy_from_slice(&1u32.to_le_bytes()); // grAttrs = 1 (RVA-based)
            self.buf[d + 4..d + 8].copy_from_slice(&name_rva.to_le_bytes());
            self.buf[d + 8..d + 12].copy_from_slice(&hmod_rva.to_le_bytes());
            self.buf[d + 12..d + 16].copy_from_slice(&iat_rva.to_le_bytes());
            self.buf[d + 16..d + 20].copy_from_slice(&int_rva.to_le_bytes());
            iat_rvas_per_mod.push(sym_iat_rvas);
        }

        self.set_data_dir(
            IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT,
            desc_rva,
            (desc_count * 32) as u32,
        );
        iat_rvas_per_mod
    }

    fn add_exports(&mut self, dll_name: &str, exports: &[(&str, u32)]) {
        if exports.is_empty() {
            return;
        }
        let n = exports.len();
        let dll_name_rva = self.write_cstr_rdata(dll_name);
        let (exp_off, exp_rva) = self.alloc_rdata(40, 4);
        let (funcs_off, funcs_rva) = self.alloc_rdata(n * 4, 4);
        let (names_off, names_rva) = self.alloc_rdata(n * 4, 4);
        let (ords_off, ords_rva) = self.alloc_rdata(n * 2, 2);

        for (i, (sym, fn_rva)) in exports.iter().enumerate() {
            let s_rva = self.write_cstr_rdata(sym);
            self.buf[funcs_off + i * 4..funcs_off + (i + 1) * 4]
                .copy_from_slice(&fn_rva.to_le_bytes());
            self.buf[names_off + i * 4..names_off + (i + 1) * 4]
                .copy_from_slice(&s_rva.to_le_bytes());
            self.buf[ords_off + i * 2..ords_off + (i + 1) * 2]
                .copy_from_slice(&(i as u16).to_le_bytes());
        }

        self.buf[exp_off + 12..exp_off + 16].copy_from_slice(&dll_name_rva.to_le_bytes());
        self.buf[exp_off + 16..exp_off + 20].copy_from_slice(&1u32.to_le_bytes()); // Base = 1
        self.buf[exp_off + 20..exp_off + 24].copy_from_slice(&(n as u32).to_le_bytes());
        self.buf[exp_off + 24..exp_off + 28].copy_from_slice(&(n as u32).to_le_bytes());
        self.buf[exp_off + 28..exp_off + 32].copy_from_slice(&funcs_rva.to_le_bytes());
        self.buf[exp_off + 32..exp_off + 36].copy_from_slice(&names_rva.to_le_bytes());
        self.buf[exp_off + 36..exp_off + 40].copy_from_slice(&ords_rva.to_le_bytes());

        self.set_data_dir(IMAGE_DIRECTORY_ENTRY_EXPORT, exp_rva, 40);
    }

    fn add_pdata(&mut self, funcs: &[RuntimeFunction]) {
        if funcs.is_empty() {
            return;
        }
        let byte_len = funcs.len() * 12;
        let (off, rva) = self.alloc_rdata(byte_len, 4);
        for (i, f) in funcs.iter().enumerate() {
            let p = off + i * 12;
            self.buf[p..p + 4].copy_from_slice(&f.begin_address.to_le_bytes());
            self.buf[p + 4..p + 8].copy_from_slice(&f.end_address.to_le_bytes());
            self.buf[p + 8..p + 12].copy_from_slice(&f.unwind_info_address.to_le_bytes());
        }
        self.set_data_dir(IMAGE_DIRECTORY_ENTRY_EXCEPTION, rva, byte_len as u32);
    }

    fn add_tls_callbacks(&mut self, callback_rvas: &[u32]) {
        if callback_rvas.is_empty() {
            return;
        }
        let (cb_off, cb_rva) = self.alloc_rdata((callback_rvas.len() + 1) * 8, 8);
        for (i, &rva) in callback_rvas.iter().enumerate() {
            let va = self.image_base + u64::from(rva);
            self.buf[cb_off + i * 8..cb_off + (i + 1) * 8].copy_from_slice(&va.to_le_bytes());
            self.reloc_rvas.push(cb_rva + (i * 8) as u32);
        }

        let (idx_off, idx_rva) = self.alloc_rdata(4, 4);
        let _ = idx_off;
        let (tls_off, tls_rva) = self.alloc_rdata(40, 8);
        let idx_va = self.image_base + u64::from(idx_rva);
        let cb_va = self.image_base + u64::from(cb_rva);
        self.buf[tls_off + 16..tls_off + 24].copy_from_slice(&idx_va.to_le_bytes());
        self.buf[tls_off + 24..tls_off + 32].copy_from_slice(&cb_va.to_le_bytes());
        self.reloc_rvas.push(tls_rva + 16);
        self.reloc_rvas.push(tls_rva + 24);
        self.set_data_dir(IMAGE_DIRECTORY_ENTRY_TLS, tls_rva, 40);
    }

    fn add_static_tls(
        &mut self,
        raw_data: &[u8],
        size_of_zero_fill: u32,
        characteristics: u32,
    ) -> (u32, u32) {
        let (raw_off, raw_rva) = self.alloc_rdata(raw_data.len().max(1), 16);
        self.buf[raw_off..raw_off + raw_data.len()].copy_from_slice(raw_data);
        let (idx_off, idx_rva) = self.alloc_rdata(4, 4);
        let _ = idx_off;
        let (tls_off, tls_rva) = self.alloc_rdata(40, 8);
        let start_va = self.image_base + u64::from(raw_rva);
        let end_va = start_va + raw_data.len() as u64;
        let idx_va = self.image_base + u64::from(idx_rva);
        self.buf[tls_off..tls_off + 8].copy_from_slice(&start_va.to_le_bytes());
        self.buf[tls_off + 8..tls_off + 16].copy_from_slice(&end_va.to_le_bytes());
        self.buf[tls_off + 16..tls_off + 24].copy_from_slice(&idx_va.to_le_bytes());
        self.buf[tls_off + 32..tls_off + 36].copy_from_slice(&size_of_zero_fill.to_le_bytes());
        self.buf[tls_off + 36..tls_off + 40].copy_from_slice(&characteristics.to_le_bytes());
        self.reloc_rvas.push(tls_rva);
        self.reloc_rvas.push(tls_rva + 8);
        self.reloc_rvas.push(tls_rva + 16);
        self.set_data_dir(IMAGE_DIRECTORY_ENTRY_TLS, tls_rva, 40);
        (idx_rva, tls_rva)
    }

    fn finish(mut self) -> Vec<u8> {
        let _ = self.is_dll;
        if !self.reloc_rvas.is_empty() {
            let mut by_page: std::collections::BTreeMap<u32, Vec<u16>> =
                std::collections::BTreeMap::new();
            for &rva in &self.reloc_rvas {
                let page = rva & !0xFFF;
                let off = (rva & 0xFFF) as u16;
                by_page.entry(page).or_default().push((10u16 << 12) | off);
            }
            let mut reloc_off = 0x3200usize;
            let mut total_size = 0usize;
            for (page, mut entries) in by_page {
                if !entries.len().is_multiple_of(2) {
                    entries.push(0);
                }
                let block_size = (8 + entries.len() * 2) as u32;
                self.buf[reloc_off..reloc_off + 4].copy_from_slice(&page.to_le_bytes());
                self.buf[reloc_off + 4..reloc_off + 8].copy_from_slice(&block_size.to_le_bytes());
                for (i, entry) in entries.iter().enumerate() {
                    let p = reloc_off + 8 + i * 2;
                    self.buf[p..p + 2].copy_from_slice(&entry.to_le_bytes());
                }
                reloc_off += block_size as usize;
                total_size += block_size as usize;
            }
            self.set_data_dir(IMAGE_DIRECTORY_ENTRY_BASERELOC, 0x4000, total_size as u32);
        } else {
            // Emit a minimal 12-byte `.reloc` block with padding `ABSOLUTE` entries so
            // images remain relocatable if the OS rebases away from `ImageBase`.
            let reloc_off = 0x3200usize;
            self.buf[reloc_off..reloc_off + 4].copy_from_slice(&0x1000u32.to_le_bytes());
            self.buf[reloc_off + 4..reloc_off + 8].copy_from_slice(&12u32.to_le_bytes());
            self.set_data_dir(IMAGE_DIRECTORY_ENTRY_BASERELOC, 0x4000, 12);
        }
        self.buf
    }
}

/// Encode `extern "win64" fn(hinst: usize, reason: u32, reserved: usize) -> i32`:
/// calls `iat_record_event((tag_prefix | (reason & 0xFF)) as u32)` and returns `ret_val`.
fn encode_event_callback_stub(
    code_rva: u32,
    iat_record_event_rva: u32,
    tag_prefix: u32,
    ret_val: u32,
) -> Vec<u8> {
    let mut code = Vec::new();
    // sub rsp, 0x28
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    // movzx eax, dl
    code.extend_from_slice(&[0x0F, 0xB6, 0xC2]);
    // or eax, tag_prefix
    code.push(0x0D);
    code.extend_from_slice(&tag_prefix.to_le_bytes());
    // mov ecx, eax
    code.extend_from_slice(&[0x89, 0xC1]);
    // mov rax, [rip + disp32]
    let next_ip = code_rva + code.len() as u32 + 7;
    let disp = (iat_record_event_rva as i64 - next_ip as i64) as i32;
    code.extend_from_slice(&[0x48, 0x8B, 0x05]);
    code.extend_from_slice(&disp.to_le_bytes());
    // call rax
    code.extend_from_slice(&[0xFF, 0xD0]);
    // mov eax, ret_val
    code.push(0xB8);
    code.extend_from_slice(&ret_val.to_le_bytes());
    // add rsp, 0x28
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28]);
    // ret
    code.push(0xC3);
    code
}

/// Encode `extern "win64" fn(arg: u64) -> u64`:
/// calls `dep_transform(arg)`, passes result to `delay_add(...)`, logs `0x9001` via
/// `record_event`, and returns the transformed value.
fn encode_exe_entry_stub(
    code_rva: u32,
    iat_dep_transform_rva: u32,
    iat_delay_add_rva: u32,
    iat_record_event_rva: u32,
) -> Vec<u8> {
    let mut code = Vec::new();
    // push rbx
    code.push(0x53);
    // sub rsp, 0x20
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x20]);
    // mov rax, [rip + disp_dep]
    let disp_dep =
        (iat_dep_transform_rva as i64 - (code_rva + code.len() as u32 + 7) as i64) as i32;
    code.extend_from_slice(&[0x48, 0x8B, 0x05]);
    code.extend_from_slice(&disp_dep.to_le_bytes());
    // call rax
    code.extend_from_slice(&[0xFF, 0xD0]);
    // mov rcx, rax
    code.extend_from_slice(&[0x48, 0x89, 0xC1]);
    // mov rax, [rip + disp_delay]
    let disp_delay = (iat_delay_add_rva as i64 - (code_rva + code.len() as u32 + 7) as i64) as i32;
    code.extend_from_slice(&[0x48, 0x8B, 0x05]);
    code.extend_from_slice(&disp_delay.to_le_bytes());
    // call rax
    code.extend_from_slice(&[0xFF, 0xD0]);
    // mov rbx, rax
    code.extend_from_slice(&[0x48, 0x89, 0xC3]);
    // mov ecx, 0x9001
    code.push(0xB9);
    code.extend_from_slice(&0x9001u32.to_le_bytes());
    // mov rax, [rip + disp_log]
    let disp_log = (iat_record_event_rva as i64 - (code_rva + code.len() as u32 + 7) as i64) as i32;
    code.extend_from_slice(&[0x48, 0x8B, 0x05]);
    code.extend_from_slice(&disp_log.to_le_bytes());
    // call rax
    code.extend_from_slice(&[0xFF, 0xD0]);
    // mov rax, rbx
    code.extend_from_slice(&[0x48, 0x89, 0xD8]);
    // add rsp, 0x20
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x20]);
    // pop rbx
    code.push(0x5B);
    // ret
    code.push(0xC3);
    code
}

/// Encode `extern "win64" fn(x: u64) -> u64 { x + imm8 }`.
fn encode_add_imm8_stub(imm: u8) -> Vec<u8> {
    vec![0x48, 0x89, 0xC8, 0x48, 0x83, 0xC0, imm, 0xC3]
}

fn make_test_exports() -> ExportRegistry {
    let mut exports = ExportRegistry::new();
    register_kernel_exports(&mut exports);
    register_win32_extra_exports(&mut exports);
    exports.register_fn(
        "test_hle.dll",
        "record_event",
        host_record_event as *const () as usize,
    );
    exports
}

fn build_multi_module_images() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    // 1. dep.dll: TLS callback (0x1000) -> DllMain (0x2000) -> dep_transform (+10)
    let mut dep = PeBuilder::new(0x1_8000_0000, true);
    let dep_iats = dep.add_imports(&[("test_hle.dll", &["record_event"])]);
    let dep_record_iat = dep_iats[0][0];

    let dep_tls_code = encode_event_callback_stub(0x1000, dep_record_iat, 0x1000, 1);
    let dep_tls_rva = dep.write_text_at(0x000, &dep_tls_code);

    let dep_dllmain_code = encode_event_callback_stub(0x1040, dep_record_iat, 0x2000, 1);
    let dep_dllmain_rva = dep.write_text_at(0x040, &dep_dllmain_code);
    dep.set_entry_point(dep_dllmain_rva);

    let dep_fn_code = encode_add_imm8_stub(10);
    let dep_fn_rva = dep.write_text_at(0x080, &dep_fn_code);

    dep.add_exports("dep.dll", &[("dep_transform", dep_fn_rva)]);
    dep.add_tls_callbacks(&[dep_tls_rva]);
    dep.add_pdata(&[
        RuntimeFunction {
            begin_address: dep_tls_rva,
            end_address: dep_tls_rva + dep_tls_code.len() as u32,
            unwind_info_address: 0x2000,
        },
        RuntimeFunction {
            begin_address: dep_dllmain_rva,
            end_address: dep_dllmain_rva + dep_dllmain_code.len() as u32,
            unwind_info_address: 0x2000,
        },
        RuntimeFunction {
            begin_address: dep_fn_rva,
            end_address: dep_fn_rva + dep_fn_code.len() as u32,
            unwind_info_address: 0x2000,
        },
    ]);

    // 2. delay_dep.dll: DllMain (0x3000) -> delay_add (+100)
    let mut delay = PeBuilder::new(0x1_9000_0000, true);
    let delay_iats = delay.add_imports(&[("test_hle.dll", &["record_event"])]);
    let delay_record_iat = delay_iats[0][0];

    let delay_dllmain_code = encode_event_callback_stub(0x1000, delay_record_iat, 0x3000, 1);
    let delay_dllmain_rva = delay.write_text_at(0x000, &delay_dllmain_code);
    delay.set_entry_point(delay_dllmain_rva);

    let delay_fn_code = encode_add_imm8_stub(100);
    let delay_fn_rva = delay.write_text_at(0x040, &delay_fn_code);

    delay.add_exports("delay_dep.dll", &[("delay_add", delay_fn_rva)]);
    delay.add_pdata(&[RuntimeFunction {
        begin_address: delay_dllmain_rva,
        end_address: delay_dllmain_rva + delay_dllmain_code.len() as u32,
        unwind_info_address: 0x2000,
    }]);

    // 3. app.exe: TLS callback (0x4000), eager import dep.dll!dep_transform + test_hle.dll!record_event,
    //             delay-load import delay_dep.dll!delay_add
    let mut exe = PeBuilder::new(0x1_4000_0000, false);
    let exe_iats = exe.add_imports(&[
        ("dep.dll", &["dep_transform"]),
        ("test_hle.dll", &["record_event"]),
    ]);
    let exe_delay_iats = exe.add_delay_imports(&[("delay_dep.dll", &["delay_add"])]);

    let exe_tls_code = encode_event_callback_stub(0x1000, exe_iats[1][0], 0x4000, 1);
    let exe_tls_rva = exe.write_text_at(0x000, &exe_tls_code);

    let exe_entry_code =
        encode_exe_entry_stub(0x1040, exe_iats[0][0], exe_delay_iats[0][0], exe_iats[1][0]);
    let exe_entry_rva = exe.write_text_at(0x040, &exe_entry_code);
    exe.set_entry_point(exe_entry_rva);
    exe.add_tls_callbacks(&[exe_tls_rva]);
    exe.add_pdata(&[
        RuntimeFunction {
            begin_address: exe_tls_rva,
            end_address: exe_tls_rva + exe_tls_code.len() as u32,
            unwind_info_address: 0x2000,
        },
        RuntimeFunction {
            begin_address: exe_entry_rva,
            end_address: exe_entry_rva + exe_entry_code.len() as u32,
            unwind_info_address: 0x2000,
        },
    ]);

    (exe.finish(), dep.finish(), delay.finish())
}

#[cfg(target_arch = "x86_64")]
#[test]
fn live_boot_session_multi_dll_pdata_delay_load_and_reverse_detach_e2e() {
    clear_events();

    let (exe_bytes, dep_bytes, delay_bytes) = build_multi_module_images();
    let dir = TempDir::new("live-boot");
    let src_dir = dir.path().join("src");
    fs::create_dir_all(src_dir.join("bin")).unwrap();
    fs::write(src_dir.join("bin/app.exe"), &exe_bytes).unwrap();
    fs::write(src_dir.join("bin/dep.dll"), &dep_bytes).unwrap();
    fs::write(src_dir.join("bin/delay_dep.dll"), &delay_bytes).unwrap();
    let szvd_path = dir.path().join("game.szvd");
    SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

    let vfs = SzvdReader::open(&szvd_path).unwrap();
    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let modules = Arc::new(ModuleManager::new(
        make_test_exports(),
        LoadOptions::default(),
    ));

    let mut session = unsafe {
        modules
            .boot_from_vfs(
                &vfs,
                &mem,
                "bin/app.exe",
                BootOptions {
                    resolve_delay_imports: true,
                    invoke_tls_callbacks: true,
                    invoke_dll_main: true,
                    load_options: LoadOptions {
                        force_rebase: true,
                        allow_stub_missing: false,
                        resolve_delay_imports: false,
                    },
                },
            )
            .unwrap()
    };

    // Topological order: dep before app.exe, then delay_dep resolved afterward.
    assert_eq!(
        take_events(),
        vec![
            0x1001, // dep.dll TLS attach
            0x2001, // dep.dll DllMain attach
            0x4001, // app.exe TLS attach
            0x3001, // delay_dep.dll DllMain attach (during delay-load resolution)
        ]
    );
    assert_eq!(
        session.loaded_module_names(),
        &["dep", "app.exe", "delay_dep"]
    );
    assert_eq!(modules.load_order(), vec!["dep", "app.exe", "delay_dep"]);
    assert_eq!(session.registered_pdata_entries(), 6);

    // Verify delay-load IAT in .rdata stayed ReadOnly after patching.
    assert_eq!(
        session.entry_image().section_protection(".rdata"),
        Some(MemoryProtection::ReadOnly)
    );

    let exe_base = session.entry_module_base();
    let dep_base = modules.get_module_handle(Some("dep.dll")).unwrap();
    let delay_base = modules.get_module_handle(Some("delay_dep.dll")).unwrap();
    let exe_pc = session.entry_point_va().unwrap();
    let dep_pc = dep_base + 0x1080;

    // Verify RtlPcToFileHeader via HLE export and direct lookup_module_base_for_pc.
    assert_eq!(lookup_module_base_for_pc(exe_pc), Some(exe_base));
    assert_eq!(lookup_module_base_for_pc(dep_pc), Some(dep_base));
    assert_eq!(
        lookup_module_base_for_pc(delay_base + 0x1000),
        Some(delay_base)
    );

    let k32 = modules.get_module_handle(Some("kernel32.dll")).unwrap();
    let rtl_pc_fn_addr = modules
        .get_proc_address(
            k32,
            &nyxia_hle::pe::ImportSymbol::Name {
                hint: 0,
                name: "RtlPcToFileHeader".into(),
            },
        )
        .unwrap();
    let rtl_pc_to_file_header: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(usize, *mut usize) -> usize
    ) = unsafe { std::mem::transmute(rtl_pc_fn_addr) };

    let mut out_base = 0usize;
    assert_eq!(
        unsafe { rtl_pc_to_file_header(exe_pc, &mut out_base) },
        exe_base
    );
    assert_eq!(out_base, exe_base);

    assert_eq!(
        unsafe { rtl_pc_to_file_header(dep_pc, &mut out_base) },
        dep_base
    );
    assert_eq!(out_base, dep_base);

    // Null base_of_image is handled safely.
    assert_eq!(
        unsafe { rtl_pc_to_file_header(exe_pc, std::ptr::null_mut()) },
        exe_base
    );

    // Unknown PC returns 0 and writes 0.
    out_base = 0xDEAD_BEEF;
    assert_eq!(unsafe { rtl_pc_to_file_header(0x1234, &mut out_base) }, 0);
    assert_eq!(out_base, 0);

    // Execute app.exe entry point: 7 -> dep_transform(7)=17 -> delay_add(17)=117 + logs 0x9001.
    let result = unsafe { session.entry_image().call_entry_u64(7).unwrap() };
    assert_eq!(result, 117);
    assert_eq!(take_events(), vec![0x9001]);

    // Explicit shutdown + subsequent Drop must not double-detach.
    session.shutdown();
    assert_eq!(session.registered_pdata_entries(), 0);
    assert_eq!(modules.loaded_count(), 0);
    assert_eq!(
        take_events(),
        vec![
            0x3000, // delay_dep.dll DllMain detach
            0x4000, // app.exe TLS detach
            0x1000, // dep.dll TLS detach
            0x2000, // dep.dll DllMain detach
        ]
    );
    assert_eq!(lookup_module_base_for_pc(exe_pc), None);
    assert_eq!(lookup_module_base_for_pc(dep_pc), None);
    assert_eq!(unsafe { rtl_pc_to_file_header(exe_pc, &mut out_base) }, 0);
    assert_eq!(out_base, 0);

    drop(session);
    assert!(take_events().is_empty());
}

#[cfg(target_arch = "x86_64")]
#[test]
fn live_boot_explicit_delay_load_and_dllmain_false_rollback() {
    clear_events();

    let (exe_bytes, dep_bytes, delay_bytes) = build_multi_module_images();
    let dir = TempDir::new("explicit-delay");
    let src1 = dir.path().join("case1");
    fs::create_dir_all(&src1).unwrap();
    fs::write(src1.join("app.exe"), &exe_bytes).unwrap();
    fs::write(src1.join("dep.dll"), &dep_bytes).unwrap();
    fs::write(src1.join("delay_dep.dll"), &delay_bytes).unwrap();
    let vfs = LooseDirVfs::open(&src1).unwrap();

    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let modules = Arc::new(ModuleManager::new(
        make_test_exports(),
        LoadOptions::default(),
    ));

    // 1. Boot with resolve_delay_imports = false: delay_dep.dll is NOT loaded eagerly.
    let session = unsafe {
        modules
            .boot_from_vfs(&vfs, &mem, "app.exe", BootOptions::default())
            .unwrap()
    };
    assert_eq!(modules.load_order(), vec!["dep", "app.exe"]);
    assert_eq!(take_events(), vec![0x1001, 0x2001, 0x4001]);

    // Explicitly resolve delay imports afterward.
    let patched = unsafe {
        modules
            .resolve_delay_imports_for_module(&vfs, &mem, "app.exe", None)
            .unwrap()
    };
    assert_eq!(patched, 1);
    assert_eq!(modules.load_order(), vec!["dep", "app.exe", "delay_dep"]);
    assert_eq!(take_events(), vec![0x3001]);

    let result = unsafe { session.entry_image().call_entry_u64(5).unwrap() };
    assert_eq!(result, 115);
    assert_eq!(take_events(), vec![0x9001]);

    drop(session);
    assert_eq!(take_events(), vec![0x3000, 0x4000, 0x1000, 0x2000]);

    // 2. Rollback test: fail.dll imports dep.dll, and fail.dll's DllMain returns FALSE (0).
    let mut fail_dll = PeBuilder::new(0x1_A000_0000, true);
    let fail_iats = fail_dll.add_imports(&[
        ("dep.dll", &["dep_transform"]),
        ("test_hle.dll", &["record_event"]),
    ]);
    let fail_dllmain = encode_event_callback_stub(0x1000, fail_iats[1][0], 0x5000, 0);
    let fail_rva = fail_dll.write_text_at(0x000, &fail_dllmain);
    fail_dll.set_entry_point(fail_rva);
    fail_dll.add_exports("fail.dll", &[("fail_fn", fail_rva)]);
    fail_dll.add_pdata(&[RuntimeFunction {
        begin_address: fail_rva,
        end_address: fail_rva + fail_dllmain.len() as u32,
        unwind_info_address: 0x2000,
    }]);

    let mut bad_exe = PeBuilder::new(0x1_4000_0000, false);
    bad_exe.add_imports(&[("fail.dll", &["fail_fn"])]);

    let src2 = dir.path().join("case2");
    fs::create_dir_all(&src2).unwrap();
    fs::write(src2.join("bad.exe"), bad_exe.finish()).unwrap();
    fs::write(src2.join("fail.dll"), fail_dll.finish()).unwrap();
    fs::write(src2.join("dep.dll"), build_multi_module_images().1).unwrap();
    let vfs2 = LooseDirVfs::open(&src2).unwrap();

    let err = unsafe {
        modules
            .boot_from_vfs(&vfs2, &mem, "bad.exe", BootOptions::default())
            .unwrap_err()
    };
    assert!(matches!(err, HleError::InvalidPe(msg) if msg.contains("returned FALSE")));
    assert_eq!(modules.loaded_count(), 0);
    assert_eq!(modules.total_runtime_functions(), 0);
    // dep.dll attached (TLS + DllMain), fail.dll returned FALSE, dep.dll rolled back (TLS + DllMain detach).
    assert_eq!(take_events(), vec![0x1001, 0x2001, 0x5001, 0x1000, 0x2000]);

    // 3. Delay-phase rollback test: delay_dep.dll attaches first, then patching a missing
    //    delay-load symbol fails -> all eager + delay modules must detach and unregister.
    let (exe_base_bytes, dep_base_bytes, delay_base_bytes) = build_multi_module_images();
    let _ = exe_base_bytes;
    let mut exe_bad_delay = PeBuilder::new(0x1_4000_0000, false);
    let iats = exe_bad_delay.add_imports(&[
        ("dep.dll", &["dep_transform"]),
        ("test_hle.dll", &["record_event"]),
    ]);
    let _ = exe_bad_delay.add_delay_imports(&[
        ("delay_dep.dll", &["delay_add"]),
        ("delay_dep.dll", &["missing_delay_symbol"]),
    ]);
    let tls_code = encode_event_callback_stub(0x1000, iats[1][0], 0x4000, 1);
    let tls_rva = exe_bad_delay.write_text_at(0x000, &tls_code);
    exe_bad_delay.add_tls_callbacks(&[tls_rva]);

    let src3 = dir.path().join("case3");
    fs::create_dir_all(&src3).unwrap();
    fs::write(src3.join("app.exe"), exe_bad_delay.finish()).unwrap();
    fs::write(src3.join("dep.dll"), dep_base_bytes).unwrap();
    fs::write(src3.join("delay_dep.dll"), delay_base_bytes).unwrap();
    let vfs3 = LooseDirVfs::open(&src3).unwrap();

    let err = unsafe {
        modules
            .boot_from_vfs(
                &vfs3,
                &mem,
                "app.exe",
                BootOptions {
                    resolve_delay_imports: true,
                    invoke_tls_callbacks: true,
                    invoke_dll_main: true,
                    load_options: LoadOptions::default(),
                },
            )
            .unwrap_err()
    };
    assert!(matches!(err, HleError::UnresolvedImport { .. }));
    assert_eq!(modules.loaded_count(), 0);
    assert_eq!(modules.total_runtime_functions(), 0);
    assert_eq!(
        take_events(),
        vec![
            0x1001, 0x2001, 0x4001, 0x3001, // attach dep, app TLS, delay_dep
            0x3000, 0x4000, 0x1000, 0x2000, // reverse detach delay_dep, app TLS, dep
        ]
    );
}

#[test]
fn live_boot_metadata_and_span_lookup_cross_platform() {
    let (exe_bytes, dep_bytes, delay_bytes) = build_multi_module_images();
    let dir = TempDir::new("metadata");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("app.exe"), &exe_bytes).unwrap();
    fs::write(src.join("dep.dll"), &dep_bytes).unwrap();
    fs::write(src.join("delay_dep.dll"), &delay_bytes).unwrap();
    let vfs = LooseDirVfs::open(&src).unwrap();

    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let modules = Arc::new(ModuleManager::new(
        make_test_exports(),
        LoadOptions::default(),
    ));

    let mut session = unsafe {
        modules
            .boot_from_vfs(
                &vfs,
                &mem,
                "app.exe",
                BootOptions {
                    resolve_delay_imports: true,
                    invoke_tls_callbacks: false,
                    invoke_dll_main: false,
                    load_options: LoadOptions::default(),
                },
            )
            .unwrap()
    };

    assert!(session.entry_point_va().is_some());
    assert_eq!(
        session.loaded_module_names(),
        &["dep", "app.exe", "delay_dep"]
    );
    assert_eq!(session.registered_pdata_entries(), 6);

    let exe_base = session.entry_module_base();
    let dep_base = modules.get_module_handle(Some("dep.dll")).unwrap();
    assert_eq!(lookup_module_base_for_pc(exe_base + 0x1040), Some(exe_base));
    assert_eq!(lookup_module_base_for_pc(dep_base + 0x1000), Some(dep_base));

    session.shutdown();
    assert_eq!(session.registered_pdata_entries(), 0);
    assert_eq!(lookup_module_base_for_pc(exe_base + 0x1040), None);
    assert_eq!(lookup_module_base_for_pc(dep_base + 0x1000), None);
}

#[test]
fn hle_trace_ring_buffer_wraps_at_256_and_preserves_order() {
    use nyxia_hle::{
        clear_hle_trace, hle_trace_stderr_enabled, recent_hle_calls, record_hle_call,
        set_hle_trace_stderr,
    };

    clear_hle_trace();
    assert!(recent_hle_calls(10).is_empty());

    let prev_stderr = hle_trace_stderr_enabled();
    set_hle_trace_stderr(false);
    assert!(!hle_trace_stderr_enabled());

    for i in 0..300 {
        record_hle_call(format!("call-{i}"));
    }

    let all = recent_hle_calls(300);
    assert_eq!(all.len(), 256);
    assert!(all.first().unwrap().ends_with("call-44"));
    assert!(all.last().unwrap().ends_with("call-299"));

    let tail5 = recent_hle_calls(5);
    assert_eq!(tail5.len(), 5);
    assert!(tail5[0].ends_with("call-295"));
    assert!(tail5[4].ends_with("call-299"));

    clear_hle_trace();
    assert!(recent_hle_calls(10).is_empty());

    // Instrumented HLE entrypoint records into the ring buffer.
    let rc = nyxia_hle::gdk::win64_xgame_runtime_initialize();
    assert_eq!(rc, 0);
    let recorded = recent_hle_calls(4);
    assert!(
        recorded
            .iter()
            .any(|line| line.contains("XGameRuntimeInitialize() -> S_OK")),
        "expected XGameRuntimeInitialize in trace: {recorded:?}"
    );

    clear_hle_trace();
    set_hle_trace_stderr(prev_stderr);
}

#[test]
fn static_tls_address_of_index_patching_and_unique_multi_module_indices() {
    let mut dep = PeBuilder::new(0x1_8000_0000, true);
    let dep_raw = [0xAAu8, 0xBB, 0xCC, 0xDD];
    let (_dep_idx_rva, _) = dep.add_static_tls(&dep_raw, 16, 0x0060_0000); // 32-byte align
    let dep_export_rva = dep.write_text_at(0, &[0xC3]);
    dep.add_exports("dep.dll", &[("dep_fn", dep_export_rva)]);
    let dep_bytes = dep.finish();

    let mut exe = PeBuilder::new(0x1_4000_0000, false);
    let exe_raw = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    let (_exe_idx_rva, _) = exe.add_static_tls(&exe_raw, 24, 0x0050_0000); // 16-byte align
    let _ = exe.add_imports(&[("dep.dll", &["dep_fn"])]);
    let entry_rva = exe.write_text_at(0, &[0xC3]);
    exe.set_entry_point(entry_rva);
    let exe_bytes = exe.finish();

    let dir = TempDir::new("static_tls_idx");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("app.exe"), &exe_bytes).unwrap();
    fs::write(src.join("dep.dll"), &dep_bytes).unwrap();
    let vfs = LooseDirVfs::open(&src).unwrap();

    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let modules = Arc::new(ModuleManager::new(
        make_test_exports(),
        LoadOptions {
            force_rebase: true,
            ..LoadOptions::default()
        },
    ));

    let mut session = unsafe {
        modules
            .boot_from_vfs(
                &vfs,
                &mem,
                "app.exe",
                BootOptions {
                    resolve_delay_imports: false,
                    invoke_tls_callbacks: false,
                    invoke_dll_main: false,
                    load_options: LoadOptions {
                        force_rebase: true,
                        ..LoadOptions::default()
                    },
                },
            )
            .unwrap()
    };

    let dep_idx = modules
        .static_tls_index("dep.dll")
        .expect("dep.dll static TLS index");
    let exe_idx = modules
        .static_tls_index("app.exe")
        .expect("app.exe static TLS index");
    assert_ne!(dep_idx, exe_idx);
    if nyxia_hle::tls_bridge::slot0_bridge_available() {
        assert_eq!(exe_idx, 0);
        assert!(dep_idx >= 1);
    } else {
        assert!(dep_idx >= nyxia_hle::GUEST_STATIC_TLS_BASE_INDEX);
        assert!(exe_idx >= nyxia_hle::GUEST_STATIC_TLS_BASE_INDEX);
    }

    let dep_img = modules.get_image("dep.dll").unwrap();
    let dep_tpl = dep_img.static_tls_template().unwrap();
    assert_eq!(dep_tpl.raw_data, dep_raw);
    assert_eq!(dep_tpl.size_of_zero_fill, 16);
    assert_eq!(dep_tpl.alignment, 32);
    let patched_dep_idx = unsafe {
        std::ptr::read_unaligned((dep_img.base() + dep_tpl.address_of_index_rva) as *const u32)
    };
    assert_eq!(patched_dep_idx, dep_idx);

    let exe_img = modules.get_image("app.exe").unwrap();
    let exe_tpl = exe_img.static_tls_template().unwrap();
    assert_eq!(exe_tpl.raw_data, exe_raw);
    assert_eq!(exe_tpl.size_of_zero_fill, 24);
    assert_eq!(exe_tpl.alignment, 16);
    let patched_exe_idx = unsafe {
        std::ptr::read_unaligned((exe_img.base() + exe_tpl.address_of_index_rva) as *const u32)
    };
    assert_eq!(patched_exe_idx, exe_idx);

    session.shutdown();
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn windows_x64_static_tls_gs_58_execution_and_host_tls_preservation() {
    use std::cell::Cell;

    thread_local! {
        static HOST_TLS_COUNTER: Cell<u32> = const { Cell::new(0) };
    }

    nyxia_guest_fn! {
    extern "win64" fn host_tls_tick() -> u32 {
            HOST_TLS_COUNTER.with(|c| {
                let next = c.get() + 1;
                c.set(next);
                next
            })
        }
    }

    let mut exports = make_test_exports();
    exports.register_fn(
        "host_test",
        "host_tls_tick",
        host_tls_tick as *const () as usize,
    );

    let mut exe = PeBuilder::new(0x1_4000_0000, false);
    let mut tls_raw = [0u8; 8];
    tls_raw[0..4].copy_from_slice(&0x1122_3344u32.to_le_bytes());
    tls_raw[4..8].copy_from_slice(&0x5566_7788u32.to_le_bytes());
    let (tls_idx_rva, _) = exe.add_static_tls(&tls_raw, 16, 0x0050_0000);
    let iat = exe.add_imports(&[("host_test.dll", &["host_tls_tick"])]);
    let tick_iat_rva = iat[0][0];

    // Assemble Win64 entry:
    //   sub rsp, 0x28
    //   call qword ptr [rip + disp_iat]
    //   mov eax, dword ptr [rip + disp_tls_idx]
    //   mov rcx, qword ptr gs:[0x58]
    //   mov rdx, qword ptr [rcx + rax*8]
    //   mov eax, dword ptr [rdx + 4]
    //   add rsp, 0x28
    //   ret
    let entry_rva = 0x1000u32;
    let mut code = Vec::new();
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
    let call_disp_ip = entry_rva + code.len() as u32 + 6;
    let call_disp = (tick_iat_rva as i32) - (call_disp_ip as i32);
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&call_disp.to_le_bytes());

    let idx_disp_ip = entry_rva + code.len() as u32 + 6;
    let idx_disp = (tls_idx_rva as i32) - (idx_disp_ip as i32);
    code.extend_from_slice(&[0x8B, 0x05]);
    code.extend_from_slice(&idx_disp.to_le_bytes());

    code.extend_from_slice(&[0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00]); // mov rcx, gs:[0x58]
    code.extend_from_slice(&[0x48, 0x8B, 0x14, 0xC1]); // mov rdx, [rcx + rax*8]
    code.extend_from_slice(&[0x8B, 0x42, 0x04]); // mov eax, [rdx + 4]
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28]); // add rsp, 0x28
    code.push(0xC3); // ret

    let written_rva = exe.write_text_at(0, &code);
    assert_eq!(written_rva, entry_rva);
    exe.set_entry_point(entry_rva);
    let exe_bytes = exe.finish();

    let dir = TempDir::new("static_tls_exec");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("app.exe"), &exe_bytes).unwrap();
    let vfs = LooseDirVfs::open(&src).unwrap();

    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let modules = Arc::new(ModuleManager::new(
        exports,
        LoadOptions {
            force_rebase: true,
            ..LoadOptions::default()
        },
    ));

    HOST_TLS_COUNTER.with(|c| c.set(1));
    assert_eq!(HOST_TLS_COUNTER.with(Cell::get), 1);

    let mut session = unsafe {
        modules
            .boot_from_vfs(
                &vfs,
                &mem,
                "app.exe",
                BootOptions {
                    resolve_delay_imports: false,
                    invoke_tls_callbacks: false,
                    invoke_dll_main: false,
                    load_options: LoadOptions {
                        force_rebase: true,
                        ..LoadOptions::default()
                    },
                },
            )
            .unwrap()
    };

    {
        let _tls_guard = modules.enter_guest_static_tls().unwrap();
        let val = unsafe { session.entry_image().call_entry_u64(0).unwrap() };
        assert_eq!(val, 0x5566_7788);
        assert_eq!(HOST_TLS_COUNTER.with(Cell::get), 2);
    }

    // After dropping GuestStaticTlsGuard, host thread_local! remains intact.
    assert_eq!(HOST_TLS_COUNTER.with(Cell::get), 2);
    HOST_TLS_COUNTER.with(|c| c.set(c.get() + 1));
    assert_eq!(HOST_TLS_COUNTER.with(Cell::get), 3);

    // Also verify `call_entry_u64` automatically enters guest static TLS without a manual guard
    // (the production `boot_cli` / `runtime` execution path).
    let val_auto = unsafe { session.entry_image().call_entry_u64(0).unwrap() };
    assert_eq!(val_auto, 0x5566_7788);
    assert_eq!(HOST_TLS_COUNTER.with(Cell::get), 4);

    session.shutdown();
}

#[test]
fn static_tls_rejects_oversized_zero_fill_with_bounds_violation() {
    let mut exe = PeBuilder::new(0x1_4000_0000, false);
    exe.add_static_tls(&[1, 2, 3, 4], 0xFFFF_FFFF, 0x0050_0000);
    let entry_rva = exe.write_text_at(0, &[0xC3]);
    exe.set_entry_point(entry_rva);
    let exe_bytes = exe.finish();

    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let err = nyxia_hle::PeLoader::load_bytes(
        &exe_bytes,
        mem,
        &make_test_exports(),
        LoadOptions::default(),
    )
    .unwrap_err();
    assert!(matches!(err, HleError::BoundsViolation(_)));
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn call_entry_without_kernel_context_rejects_unpatched_and_oversized_tls_index() {
    let mut exe = PeBuilder::new(0x1_4000_0000, false);
    exe.add_static_tls(&[1, 2, 3, 4], 16, 0x0050_0000);
    let entry_rva = exe.write_text_at(0, &[0xC3]);
    exe.set_entry_point(entry_rva);
    let exe_bytes = exe.finish();

    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let img = nyxia_hle::PeLoader::load_bytes(
        &exe_bytes,
        mem,
        &make_test_exports(),
        LoadOptions::default(),
    )
    .unwrap();

    // Unpatched slot (0) must fail closed without touching host slot 0.
    let err_unpatched = unsafe { img.call_entry_u64(0) }.unwrap_err();
    assert!(matches!(err_unpatched, HleError::BoundsViolation(_)));

    // Oversized slot (0xFFFF_FFFF) must fail closed without aborting.
    img.write_static_tls_index(0xFFFF_FFFF).unwrap();
    let err_oversized = unsafe { img.call_entry_u64(0) }.unwrap_err();
    assert!(matches!(err_oversized, HleError::BoundsViolation(_)));
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn windows_x64_runtime_load_library_refreshes_active_static_tls_table() {
    use nyxia_hle::KernelContext;
    use nyxia_hle::kernel::abi;

    let mut dll = PeBuilder::new(0x1_8000_0000, true);
    let mut dll_tls_raw = [0u8; 4];
    dll_tls_raw.copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
    let (dll_tls_idx_rva, _) = dll.add_static_tls(&dll_tls_raw, 16, 0x0050_0000);
    // Export `read_dll_tls() -> u32`: reads `gs:[0x58][dll_tls_idx][0]`.
    let dll_fn_rva = 0x1000u32;
    let mut dll_code = Vec::new();
    let idx_disp_ip = dll_fn_rva + 6;
    let idx_disp = (dll_tls_idx_rva as i32) - (idx_disp_ip as i32);
    dll_code.extend_from_slice(&[0x8B, 0x05]);
    dll_code.extend_from_slice(&idx_disp.to_le_bytes());
    dll_code.extend_from_slice(&[0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00]); // mov rcx, gs:[0x58]
    dll_code.extend_from_slice(&[0x48, 0x8B, 0x14, 0xC1]); // mov rdx, [rcx + rax*8]
    dll_code.extend_from_slice(&[0x8B, 0x02]); // mov eax, [rdx]
    dll_code.push(0xC3); // ret
    dll.write_text_at(0, &dll_code);
    dll.add_exports("runtime_dep.dll", &[("read_dll_tls", dll_fn_rva)]);
    let dll_bytes = dll.finish();

    let mut exe = PeBuilder::new(0x1_4000_0000, false);
    // Intentionally NO static TLS on `app.exe` so the worker starts with an unswapped
    // placeholder guard and upgrades in-place when `late_dep.dll` is loaded on main thread.
    let iat = exe.add_imports(&[("kernel32.dll", &["LoadLibraryA", "GetProcAddress"])]);
    let load_lib_iat_rva = iat[0][0];
    let get_proc_iat_rva = iat[0][1];
    let dll_name_rva = exe.write_cstr_rdata("runtime_dep.dll");
    let proc_name_rva = exe.write_cstr_rdata("read_dll_tls");

    // Entry:
    //   sub rsp, 0x28
    //   lea rcx, [rip + dll_name_rva]
    //   call [rip + load_lib_iat_rva]
    //   mov rcx, rax
    //   lea rdx, [rip + proc_name_rva]
    //   call [rip + get_proc_iat_rva]
    //   call rax
    //   add rsp, 0x28
    //   ret
    let entry_rva = 0x1000u32;
    let mut code = Vec::new();
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
    let lea1_ip = entry_rva + code.len() as u32 + 7;
    code.extend_from_slice(&[0x48, 0x8D, 0x0D]);
    code.extend_from_slice(&((dll_name_rva as i32) - (lea1_ip as i32)).to_le_bytes());
    let call1_ip = entry_rva + code.len() as u32 + 6;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&((load_lib_iat_rva as i32) - (call1_ip as i32)).to_le_bytes());
    code.extend_from_slice(&[0x48, 0x89, 0xC1]); // mov rcx, rax
    let lea2_ip = entry_rva + code.len() as u32 + 7;
    code.extend_from_slice(&[0x48, 0x8D, 0x15]);
    code.extend_from_slice(&((proc_name_rva as i32) - (lea2_ip as i32)).to_le_bytes());
    let call2_ip = entry_rva + code.len() as u32 + 6;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&((get_proc_iat_rva as i32) - (call2_ip as i32)).to_le_bytes());
    code.extend_from_slice(&[0xFF, 0xD0]); // call rax
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28]); // add rsp, 0x28
    code.push(0xC3); // ret
    exe.write_text_at(0, &code);
    exe.set_entry_point(entry_rva);
    let exe_bytes = exe.finish();

    let dir = TempDir::new("runtime_load_tls");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("app.exe"), &exe_bytes).unwrap();
    fs::write(src.join("runtime_dep.dll"), &dll_bytes).unwrap();
    let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(LooseDirVfs::open(&src).unwrap());
    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(nyxia_os::default_clock());
    let ctx = KernelContext::new(vfs, mem, clock);
    ctx.modules().register_export(
        "kernel32",
        "LoadLibraryA",
        abi::win64_load_library_a as *const () as usize,
    );
    ctx.modules().register_export(
        "kernel32",
        "GetProcAddress",
        abi::win64_get_proc_address as *const () as usize,
    );

    let _kernel_guard = KernelContext::enter(&ctx);
    let entry_img = unsafe { ctx.load_module("app.exe", None).unwrap() };
    let val = unsafe { entry_img.call_entry_u64(0).unwrap() };
    assert_eq!(val, 0xCAFE_BABE);
    unsafe { ctx.unload_modules() };
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn windows_x64_out_of_order_guard_drop_and_cross_thread_load_library_refresh() {
    use nyxia_hle::kernel::abi;
    use nyxia_hle::{GuestStaticTlsGuard, KernelContext, StaticTlsTemplate};

    // 1. Out-of-order drop of nested guards must remain safe for subsequent refresh_active.
    let tpl_a = StaticTlsTemplate {
        raw_data: vec![0x11, 0x22, 0x33, 0x44],
        size_of_zero_fill: 16,
        alignment: 16,
        address_of_index_rva: 0,
    };
    let tpl_b = StaticTlsTemplate {
        raw_data: vec![0x55, 0x66, 0x77, 0x88],
        size_of_zero_fill: 16,
        alignment: 16,
        address_of_index_rva: 0,
    };
    let base_idx = nyxia_hle::GUEST_STATIC_TLS_BASE_INDEX;
    let g_outer = GuestStaticTlsGuard::enter(&[(base_idx, tpl_a.clone())]).unwrap();
    let g_inner =
        GuestStaticTlsGuard::enter(&[(base_idx, tpl_a.clone()), (base_idx + 1, tpl_b.clone())])
            .unwrap();
    drop(g_outer); // Out-of-order drop!
    // `base_idx`'s block must remain valid and retain its initialized bytes through `g_inner`.
    let slot_val = {
        let _exec = nyxia_hle::tls_bridge::GuestTlsExecScope::enter();
        unsafe {
            let tls_table: *const *const u32;
            core::arch::asm!("mov {}, gs:[0x58]", out(reg) tls_table, options(nostack, readonly, preserves_flags));
            *(*tls_table.add(base_idx as usize))
        }
    };
    assert_eq!(slot_val, 0x4433_2211);
    assert!(GuestStaticTlsGuard::refresh_active(&[(base_idx + 2, tpl_b.clone())]).unwrap());
    drop(g_inner);

    // 1b. Swapped -> placeholder -> swapped interleaving: drop bottom first, then top, then
    // verify guest slot, host thread_local!, and refresh_active through the surviving placeholder.
    std::thread_local! {
        static HOST_INTERLEAVE_TLS: std::cell::Cell<u32> = const { std::cell::Cell::new(0x7777_8888) };
    }
    let g_bot = GuestStaticTlsGuard::enter(&[(base_idx, tpl_a)]).unwrap();
    let g_mid = GuestStaticTlsGuard::enter_upgradeable(&[]).unwrap();
    let g_top = GuestStaticTlsGuard::enter(&[(base_idx + 1, tpl_b.clone())]).unwrap();
    drop(g_bot);
    drop(g_top);
    let mid_guest_val = {
        let _exec = nyxia_hle::tls_bridge::GuestTlsExecScope::enter();
        unsafe {
            let tls_table: *const *const u32;
            core::arch::asm!("mov {}, gs:[0x58]", out(reg) tls_table, options(nostack, readonly, preserves_flags));
            *(*tls_table.add(base_idx as usize))
        }
    };
    assert_eq!(mid_guest_val, 0x4433_2211);
    assert_eq!(HOST_INTERLEAVE_TLS.with(std::cell::Cell::get), 0x7777_8888);
    assert!(GuestStaticTlsGuard::refresh_active(&[(base_idx + 2, tpl_b)]).unwrap());
    drop(g_mid);

    // 2. Cross-thread runtime LoadLibraryA refreshes a pre-existing suspended worker thread.
    let mut dll = PeBuilder::new(0x1_8000_0000, true);
    let mut dll_tls_raw = [0u8; 4];
    dll_tls_raw.copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    let (dll_tls_idx_rva, _) = dll.add_static_tls(&dll_tls_raw, 16, 0x0050_0000);
    let dll_fn_rva = 0x1000u32;
    let mut dll_code = Vec::new();
    let idx_disp_ip = dll_fn_rva + 6;
    let idx_disp = (dll_tls_idx_rva as i32) - (idx_disp_ip as i32);
    dll_code.extend_from_slice(&[0x8B, 0x05]);
    dll_code.extend_from_slice(&idx_disp.to_le_bytes());
    dll_code.extend_from_slice(&[0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00]); // mov rcx, gs:[0x58]
    dll_code.extend_from_slice(&[0x48, 0x8B, 0x14, 0xC1]); // mov rdx, [rcx + rax*8]
    dll_code.extend_from_slice(&[0x8B, 0x02]); // mov eax, [rdx]
    dll_code.push(0xC3); // ret
    dll.write_text_at(0, &dll_code);
    dll.add_exports("late_dep.dll", &[("read_late_tls", dll_fn_rva)]);
    let dll_bytes = dll.finish();

    let mut exe = PeBuilder::new(0x1_4000_0000, false);
    // Intentionally NO static TLS on `app.exe` so the worker starts with an unswapped
    // placeholder guard and upgrades in-place when `late_dep.dll` is loaded on main thread.
    let iat = exe.add_imports(&[("kernel32.dll", &["GetModuleHandleA", "GetProcAddress"])]);
    let get_mod_iat_rva = iat[0][0];
    let get_proc_iat_rva = iat[0][1];
    let dll_name_rva = exe.write_cstr_rdata("late_dep.dll");
    let proc_name_rva = exe.write_cstr_rdata("read_late_tls");

    // Worker entry(param) -> u32:
    //   sub rsp, 0x28
    //   lea rcx, [rip + dll_name_rva]
    //   call [rip + get_mod_iat_rva]
    //   mov rcx, rax
    //   lea rdx, [rip + proc_name_rva]
    //   call [rip + get_proc_iat_rva]
    //   call rax
    //   add rsp, 0x28
    //   ret
    let entry_rva = 0x1000u32;
    let mut code = Vec::new();
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
    let lea1_ip = entry_rva + code.len() as u32 + 7;
    code.extend_from_slice(&[0x48, 0x8D, 0x0D]);
    code.extend_from_slice(&((dll_name_rva as i32) - (lea1_ip as i32)).to_le_bytes());
    let call1_ip = entry_rva + code.len() as u32 + 6;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&((get_mod_iat_rva as i32) - (call1_ip as i32)).to_le_bytes());
    code.extend_from_slice(&[0x48, 0x89, 0xC1]); // mov rcx, rax
    let lea2_ip = entry_rva + code.len() as u32 + 7;
    code.extend_from_slice(&[0x48, 0x8D, 0x15]);
    code.extend_from_slice(&((proc_name_rva as i32) - (lea2_ip as i32)).to_le_bytes());
    let call2_ip = entry_rva + code.len() as u32 + 6;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&((get_proc_iat_rva as i32) - (call2_ip as i32)).to_le_bytes());
    code.extend_from_slice(&[0xFF, 0xD0]); // call rax
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28]); // add rsp, 0x28
    code.push(0xC3); // ret
    exe.write_text_at(0, &code);
    exe.set_entry_point(entry_rva);
    let exe_bytes = exe.finish();

    let dir = TempDir::new("cross_thread_tls");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("app.exe"), &exe_bytes).unwrap();
    fs::write(src.join("late_dep.dll"), &dll_bytes).unwrap();
    let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(LooseDirVfs::open(&src).unwrap());
    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(nyxia_os::default_clock());
    let ctx = KernelContext::new(vfs, mem, clock);
    ctx.modules().register_export(
        "kernel32",
        "GetModuleHandleA",
        abi::win64_get_module_handle_a as *const () as usize,
    );
    ctx.modules().register_export(
        "kernel32",
        "GetProcAddress",
        abi::win64_get_proc_address as *const () as usize,
    );

    let _kernel_guard = KernelContext::enter(&ctx);
    let entry_img = unsafe { ctx.load_module("app.exe", None).unwrap() };

    // Spawn worker thread BEFORE `late_dep.dll` is loaded (CREATE_SUSPENDED = 4).
    let (h_thread, _) = unsafe {
        ctx.create_thread(0, entry_img.entry_point_ptr(), 0, 4)
            .unwrap()
    };

    // Load `late_dep.dll` on the main thread AFTER the worker thread was spawned.
    let _dll_img = unsafe { ctx.load_module("late_dep.dll", None).unwrap() };

    // Resume worker thread; it must see `late_dep.dll`'s static TLS block!
    assert_eq!(ctx.resume_thread(h_thread), 1);
    assert_eq!(ctx.wait_for_single_object(h_thread, 5_000), 0);
    assert_eq!(ctx.get_exit_code_thread(h_thread).unwrap(), 0xDEAD_BEEF);
    ctx.close_handle(h_thread).unwrap();
    unsafe { ctx.unload_modules() };
}

#[test]
fn load_library_w_system32_falls_back_to_host_hle_and_resolves_gdk_procs() {
    use nyxia_hle::KernelContext;
    use nyxia_hle::kernel::abi;

    let dir = TempDir::new("sys32_gdk_fallback");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(LooseDirVfs::open(&src).unwrap());
    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(nyxia_os::default_clock());
    let ctx = KernelContext::new(vfs, mem, clock);
    let _kernel_guard = KernelContext::enter(&ctx);

    let wide_path: Vec<u16> = "C:\\Windows\\System32\\xgameruntime.dll\0"
        .encode_utf16()
        .collect();
    let h_mod = unsafe { abi::win64_load_library_w(wide_path.as_ptr()) };
    assert_ne!(h_mod, 0);
    assert_eq!(
        ctx.modules().module_name_for_handle(h_mod).as_deref(),
        Some("xgameruntime")
    );

    for sym in [
        b"XGameRuntimeInitialize\0".as_slice(),
        b"XGameRuntimeInitializeWithOptions\0".as_slice(),
        b"XGameRuntimeInitializeInternal\0".as_slice(),
        b"XTaskQueueGetCurrentProcessTaskQueue\0".as_slice(),
    ] {
        let addr = unsafe { abi::win64_get_proc_address(h_mod, sym.as_ptr()) };
        assert_ne!(addr, 0, "expected export {:?}", std::str::from_utf8(sym));
    }
}

#[test]
fn load_library_w_prefers_bundled_vfs_dll_when_path_exists() {
    use nyxia_hle::KernelContext;
    use nyxia_hle::kernel::abi;

    // Build a minimal valid Win64 DLL with an export `BundledMarker`.
    let mut dll = PeBuilder::new(0x1_8000_0000, true);
    let code = [0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]; // mov eax, 1; ret
    dll.write_text_at(0, &code);
    dll.add_exports("xgameruntime.dll", &[("BundledMarker", 0x1000)]);
    let dll_bytes = dll.finish();

    let dir = TempDir::new("vfs_dll_precedence");
    let src = dir.path().join("src");
    let sys_dir = src.join("Windows").join("System32");
    fs::create_dir_all(&sys_dir).unwrap();
    fs::write(sys_dir.join("xgameruntime.dll"), &dll_bytes).unwrap();

    let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(LooseDirVfs::open(&src).unwrap());
    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(nyxia_os::default_clock());
    let ctx = KernelContext::new(vfs, mem, clock);
    let _kernel_guard = KernelContext::enter(&ctx);

    let wide_path: Vec<u16> = "Windows\\System32\\xgameruntime.dll\0"
        .encode_utf16()
        .collect();
    let h_mod = unsafe { abi::win64_load_library_w(wide_path.as_ptr()) };
    assert_ne!(h_mod, 0);

    // Must resolve the bundled VFS DLL's export rather than the synthetic host HLE handle.
    let marker = unsafe { abi::win64_get_proc_address(h_mod, b"BundledMarker\0".as_ptr()) };
    assert_ne!(marker, 0);
    unsafe { ctx.unload_modules() };
}

#[test]
fn get_module_handle_ex_w_from_address_returns_mapped_module_base() {
    use nyxia_hle::KernelContext;
    use nyxia_hle::kernel::abi;

    let mut exe = PeBuilder::new(0x1_4000_0000, false);
    exe.write_text_at(0, &[0xB8, 0x00, 0x00, 0x00, 0x00, 0xC3]);
    exe.set_entry_point(0x1000);
    let exe_bytes = exe.finish();

    let mut dll = PeBuilder::new(0x1_8000_0000, true);
    let dll_code = [0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3];
    dll.write_text_at(0, &dll_code);
    dll.add_exports("sub.dll", &[("DllFn", 0x1000)]);
    let dll_bytes = dll.finish();

    let dir = TempDir::new("get_module_handle_ex_from_addr");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("app.exe"), &exe_bytes).unwrap();
    fs::write(src.join("sub.dll"), &dll_bytes).unwrap();

    let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(LooseDirVfs::open(&src).unwrap());
    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(nyxia_os::default_clock());
    let ctx = KernelContext::new(vfs, mem, clock);
    let _kernel_guard = KernelContext::enter(&ctx);

    let exe_img = unsafe { ctx.load_module("app.exe", None).unwrap() };
    let dll_img = unsafe { ctx.load_module("sub.dll", None).unwrap() };
    assert_ne!(exe_img.base(), dll_img.base());

    const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;
    let dll_code_ptr = (dll_img.base() + 0x1000) as *const u16;
    let mut out_base: usize = 0;
    let ok = unsafe {
        abi::win64_get_module_handle_ex_w(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
            dll_code_ptr,
            &mut out_base,
        )
    };
    assert_eq!(ok, 1);
    assert_eq!(out_base, dll_img.base());

    // Unmapped address must return 0 (FALSE) and zero out_base without dereferencing.
    let mut missing_base: usize = 0xDEAD;
    let ok_missing = unsafe {
        abi::win64_get_module_handle_ex_w(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
            0x0000_0000_0001_2340 as *const u16,
            &mut missing_base,
        )
    };
    assert_eq!(ok_missing, 0);
    assert_eq!(missing_base, 0);

    unsafe { ctx.unload_modules() };
}

#[test]
fn system_and_windows_directory_w_exports_work() {
    let mut reg = ExportRegistry::new();
    register_kernel_exports(&mut reg);
    register_win32_extra_exports(&mut reg);

    let sys_addr = reg
        .resolve(
            "kernel32.dll",
            &nyxia_hle::pe::ImportSymbol::Name {
                name: "GetSystemDirectoryW".into(),
                hint: 0,
            },
        )
        .expect("GetSystemDirectoryW must be registered");
    let win_addr = reg
        .resolve(
            "kernel32.dll",
            &nyxia_hle::pe::ImportSymbol::Name {
                name: "GetWindowsDirectoryW".into(),
                hint: 0,
            },
        )
        .expect("GetWindowsDirectoryW must be registered");

    let get_sys_dir: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut u16, u32) -> u32) =
        unsafe { std::mem::transmute(sys_addr) };
    let get_win_dir: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut u16, u32) -> u32) =
        unsafe { std::mem::transmute(win_addr) };

    let mut buf = [0u16; 64];
    let sys_len = unsafe { get_sys_dir(buf.as_mut_ptr(), buf.len() as u32) } as usize;
    assert_eq!(
        String::from_utf16_lossy(&buf[..sys_len]),
        "C:\\Windows\\System32"
    );

    let win_len = unsafe { get_win_dir(buf.as_mut_ptr(), buf.len() as u32) } as usize;
    assert_eq!(String::from_utf16_lossy(&buf[..win_len]), "C:\\Windows");
}

#[cfg(target_arch = "x86_64")]
#[test]
fn create_thread_invokes_thread_attach_and_detach_tls_callbacks() {
    use nyxia_hle::KernelContext;
    use std::sync::Mutex;

    static THREAD_TLS_EVENTS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    nyxia_guest_fn! {
    unsafe extern "win64" fn record_thread_tls_event(code: u32) -> u64 {
            THREAD_TLS_EVENTS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(code);
            1
        }
    }

    THREAD_TLS_EVENTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();

    let mut exe = PeBuilder::new(0x1_B000_0000, false);
    let iats = exe.add_imports(&[("test_hle.dll", &["record_thread_tls_event"])]);
    let record_iat = iats[0][0];

    // TLS callback at 0x1000: logs 0x3000 | (reason & 0xFF).
    let tls_code = encode_event_callback_stub(0x1000, record_iat, 0x3000, 1);
    let tls_rva = exe.write_text_at(0x000, &tls_code);
    exe.add_tls_callbacks(&[tls_rva]);

    // Thread start routine at 0x1040: logs 0x4000 and returns 0x42.
    let thread_start_rva = 0x1040u32;
    let mut thread_code = Vec::new();
    thread_code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
    thread_code.push(0xB9); // mov ecx, 0x4000
    thread_code.extend_from_slice(&0x4000u32.to_le_bytes());
    let call_ip = thread_start_rva + thread_code.len() as u32 + 6;
    thread_code.extend_from_slice(&[0xFF, 0x15]); // call [rip + disp32]
    thread_code.extend_from_slice(&((record_iat as i32) - (call_ip as i32)).to_le_bytes());
    thread_code.push(0xB8); // mov eax, 0x42
    thread_code.extend_from_slice(&0x42u32.to_le_bytes());
    thread_code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28]); // add rsp, 0x28
    thread_code.push(0xC3); // ret
    let start_rva = exe.write_text_at(0x040, &thread_code);
    exe.set_entry_point(start_rva);
    let exe_bytes = exe.finish();

    let dir = TempDir::new("thread_tls_attach_detach");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("app.exe"), &exe_bytes).unwrap();
    let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(LooseDirVfs::open(&src).unwrap());
    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(nyxia_os::default_clock());
    let ctx = KernelContext::new(vfs, mem, clock);
    ctx.modules().register_export(
        "test_hle.dll",
        "record_thread_tls_event",
        record_thread_tls_event as *const () as usize,
    );

    let _kernel_guard = KernelContext::enter(&ctx);
    let entry_img = unsafe { ctx.load_module("app.exe", None).unwrap() };
    let thread_entry = entry_img.base() + start_rva as usize;

    // Clear DLL_PROCESS_ATTACH event (0x3001) so we isolate the spawned thread's events.
    {
        let mut events = THREAD_TLS_EVENTS.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(*events, vec![0x3001]);
        events.clear();
    }

    let (h_thread, _) = unsafe { ctx.create_thread(0, thread_entry, 0, 0).unwrap() };
    assert_eq!(ctx.wait_for_single_object(h_thread, 5_000), 0);
    assert_eq!(ctx.get_exit_code_thread(h_thread).unwrap(), 0x42);
    ctx.close_handle(h_thread).unwrap();

    let events = THREAD_TLS_EVENTS.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(
        *events,
        vec![0x3002, 0x4000, 0x3003],
        "expected DLL_THREAD_ATTACH (0x3002), thread start (0x4000), DLL_THREAD_DETACH (0x3003)"
    );
    drop(events);

    unsafe { ctx.unload_modules() };
}

#[test]
fn load_library_handle_fallback_increments_refcount_for_loaded_guest_module() {
    use nyxia_hle::KernelContext;

    let mut dll = PeBuilder::new(0x1_A000_0000, true);
    let dll_fn_rva = dll.write_text_at(0x000, &encode_add_imm8_stub(1));
    dll.add_exports("sub.dll", &[("sub_fn", dll_fn_rva)]);
    let dll_bytes = dll.finish();

    let dir = TempDir::new("load_lib_fallback_refcount");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("sub.dll"), &dll_bytes).unwrap();
    let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(LooseDirVfs::open(&src).unwrap());
    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(nyxia_os::default_clock());
    let ctx = KernelContext::new(vfs.clone(), mem.clone(), clock);
    let _kernel_guard = KernelContext::enter(&ctx);

    let sub_img = unsafe { ctx.load_module("sub.dll", None).unwrap() };
    assert_eq!(
        ctx.modules().module_metadata("sub.dll").unwrap().ref_count,
        1
    );

    // A non-existent path with the same filename hits the NotFound fallback branch.
    let h_fallback = unsafe {
        ctx.modules()
            .load_library_handle(&*vfs, &mem, "C:\\Missing\\Dir\\sub.dll", None)
            .unwrap()
    };
    assert_eq!(h_fallback, sub_img.base());
    assert_eq!(
        ctx.modules().module_metadata("sub.dll").unwrap().ref_count,
        2
    );

    // First FreeLibrary must decrement refcount without unloading the module.
    assert!(unsafe { ctx.modules().free_library(sub_img.base()).unwrap() });
    assert_eq!(
        ctx.modules().module_metadata("sub.dll").unwrap().ref_count,
        1
    );

    // Second FreeLibrary unloads it cleanly.
    assert!(unsafe { ctx.modules().free_library(sub_img.base()).unwrap() });
    assert!(ctx.modules().module_metadata("sub.dll").is_none());
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn windows_x64_slot0_local_exec_and_6arg_trampoline_roundtrip() {
    use nyxia_hle::KernelContext;

    std::thread_local! {
        static HOST_SLOT0_COUNTER: std::cell::Cell<u64> = const { std::cell::Cell::new(100) };
    }

    nyxia_guest_fn! {
    unsafe extern "win64" fn six_arg_host_tls_thunk(
            a1: u64,
            a2: u64,
            a3: u64,
            a4: u64,
            a5: u64,
            a6: u64,
        ) -> u64 {
            let prev = HOST_SLOT0_COUNTER.with(|c| {
                let v = c.get();
                c.set(v + 1);
                v
            });
            a1 + a2 * 2 + a3 * 3 + a4 * 4 + a5 * 5 + a6 * 6 + prev
        }
    }

    assert!(nyxia_hle::tls_bridge::slot0_bridge_available());

    let mut exe = PeBuilder::new(0x1_4000_0000, false);
    let mut tls_raw = Vec::with_capacity(8);
    tls_raw.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    tls_raw.extend_from_slice(&0x1337_C0DEu32.to_le_bytes());
    let (_tls_idx_rva, _) = exe.add_static_tls(&tls_raw, 16, 0x0050_0000);
    let iat = exe.add_imports(&[("test_hle.dll", &["six_arg_host_tls"])]);
    let thunk_iat_rva = iat[0][0];

    let entry_rva = 0x1000u32;
    let mut code = Vec::new();
    // push rbx; push rbp; sub rsp, 0x38
    code.extend_from_slice(&[0x53, 0x55, 0x48, 0x83, 0xEC, 0x38]);
    // Local-Exec Slot 0 read BEFORE host call: mov rax, gs:[0x58]; mov rax, [rax]; mov ebx, [rax+4]
    code.extend_from_slice(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00]);
    code.extend_from_slice(&[0x48, 0x8B, 0x00]);
    code.extend_from_slice(&[0x8B, 0x58, 0x04]);
    // 6-arg call to imported host thunk(1, 2, 3, 4, 5, 6)
    code.extend_from_slice(&[0xB9, 0x01, 0x00, 0x00, 0x00]);
    code.extend_from_slice(&[0xBA, 0x02, 0x00, 0x00, 0x00]);
    code.extend_from_slice(&[0x41, 0xB8, 0x03, 0x00, 0x00, 0x00]);
    code.extend_from_slice(&[0x41, 0xB9, 0x04, 0x00, 0x00, 0x00]);
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x05, 0x00, 0x00, 0x00]);
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0x06, 0x00, 0x00, 0x00]);
    let call_next_ip = entry_rva + code.len() as u32 + 6;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&((thunk_iat_rva as i32) - (call_next_ip as i32)).to_le_bytes());
    code.extend_from_slice(&[0x48, 0x89, 0xC5]); // mov rbp, rax
    // Local-Exec Slot 0 read AFTER host call: mov rax, gs:[0x58]; mov rax, [rax]; mov eax, [rax]
    code.extend_from_slice(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00]);
    code.extend_from_slice(&[0x48, 0x8B, 0x00]);
    code.extend_from_slice(&[0x8B, 0x00]);
    // rax = slot0[0] + slot0[1] + thunk_ret
    code.extend_from_slice(&[0x48, 0x01, 0xD8]); // add rax, rbx
    code.extend_from_slice(&[0x48, 0x01, 0xE8]); // add rax, rbp
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x38, 0x5D, 0x5B, 0xC3]);

    exe.write_text_at(0, &code);
    exe.set_entry_point(entry_rva);
    let exe_bytes = exe.finish();

    let dir = TempDir::new("slot0_local_exec");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("slot0_app.exe"), &exe_bytes).unwrap();
    let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(LooseDirVfs::open(&src).unwrap());
    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(nyxia_os::default_clock());
    let ctx = KernelContext::new(vfs, mem, clock);
    ctx.modules().register_export(
        "test_hle",
        "six_arg_host_tls",
        six_arg_host_tls_thunk as *const () as usize,
    );

    let _kernel_guard = KernelContext::enter(&ctx);
    let entry_img = unsafe { ctx.load_module("slot0_app.exe", None).unwrap() };
    assert_eq!(ctx.modules().static_tls_index("slot0_app.exe"), Some(0));

    let val = unsafe { entry_img.call_entry_u64(0).unwrap() };
    let expected = 0xDEAD_BEEFu64 + 0x1337_C0DEu64 + (1 + 4 + 9 + 16 + 25 + 36 + 100);
    assert_eq!(val, expected);
    assert_eq!(HOST_SLOT0_COUNTER.with(std::cell::Cell::get), 101);

    unsafe { ctx.unload_modules() };
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn windows_x64_slot0_exit_process_restores_host_tls_and_ret_sp() {
    use nyxia_hle::KernelContext;
    use nyxia_hle::kernel::abi;

    std::thread_local! {
        static HOST_EXIT_CHECK: std::cell::Cell<u64> = const { std::cell::Cell::new(0xABCD_1234) };
    }

    assert!(nyxia_hle::tls_bridge::slot0_bridge_available());
    let host_ptr_before = unsafe {
        let p: *mut *mut u8;
        core::arch::asm!("mov {}, gs:[0x58]", out(reg) p, options(nostack, readonly, preserves_flags));
        p
    };

    let mut exe = PeBuilder::new(0x1_4000_0000, false);
    let mut tls_raw = Vec::with_capacity(4);
    tls_raw.extend_from_slice(&0x0000_0077u32.to_le_bytes());
    let (_tls_idx_rva, _) = exe.add_static_tls(&tls_raw, 16, 0x0050_0000);
    let iat = exe.add_imports(&[("kernel32.dll", &["ExitProcess"])]);
    let exit_iat_rva = iat[0][0];

    let entry_rva = 0x1000u32;
    let mut code = Vec::new();
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
    // Read slot 0 directly into ecx: mov rax, gs:[0x58]; mov rax, [rax]; mov ecx, [rax]
    code.extend_from_slice(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00]);
    code.extend_from_slice(&[0x48, 0x8B, 0x00]);
    code.extend_from_slice(&[0x8B, 0x08]);
    let call_next_ip = entry_rva + code.len() as u32 + 6;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&((exit_iat_rva as i32) - (call_next_ip as i32)).to_le_bytes());
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]);

    exe.write_text_at(0, &code);
    exe.set_entry_point(entry_rva);
    let exe_bytes = exe.finish();

    let dir = TempDir::new("slot0_exit_process");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("exit_app.exe"), &exe_bytes).unwrap();
    let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(LooseDirVfs::open(&src).unwrap());
    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(nyxia_os::default_clock());
    let ctx = KernelContext::new(vfs, mem, clock);
    ctx.modules().register_export(
        "kernel32",
        "ExitProcess",
        abi::win64_exit_process as *const () as usize,
    );

    let _kernel_guard = KernelContext::enter(&ctx);
    let entry_img = unsafe { ctx.load_module("exit_app.exe", None).unwrap() };
    assert_eq!(ctx.modules().static_tls_index("exit_app.exe"), Some(0));

    let code1 = unsafe { entry_img.call_entry_u64(0).unwrap() };
    assert_eq!(code1, 0x77);
    let host_ptr_after = unsafe {
        let p: *mut *mut u8;
        core::arch::asm!("mov {}, gs:[0x58]", out(reg) p, options(nostack, readonly, preserves_flags));
        p
    };
    assert_eq!(host_ptr_after, host_ptr_before);
    assert_eq!(HOST_EXIT_CHECK.with(std::cell::Cell::get), 0xABCD_1234);

    // Re-entering on the same thread confirms `ret_sp` was unwound cleanly.
    let code2 = unsafe { entry_img.call_entry_u64(0).unwrap() };
    assert_eq!(code2, 0x77);

    unsafe { ctx.unload_modules() };
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn windows_x64_slot0_seh_unwinds_through_bridge_to_guest_handler() {
    use nyxia_hle::{KernelContext, RuntimeFunction};

    nyxia_guest_fn! {
    unsafe extern "win64" fn host_raise_seh_thunk() -> u64 {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn RaiseException(
                    dw_exception_code: u32,
                    dw_exception_flags: u32,
                    n_number_of_arguments: u32,
                    lp_arguments: *const usize,
                );
            }
            // SAFETY: Raises a non-continuable-style custom SEH exception so Windows
            // `RtlDispatchException` walks through `nyxia_guest_to_host_bridge`'s `.pdata`
            // frame to the guest caller's `.pdata` exception handler.
            unsafe { RaiseException(0xE000_5E40, 0, 0, std::ptr::null()) };
            0
        }
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn RtlUnwind(
            target_frame: usize,
            target_ip: usize,
            exception_record: usize,
            return_value: usize,
        );
    }

    let mut exe = PeBuilder::new(0x1_4000_0000, false);
    let mut tls_raw = Vec::with_capacity(4);
    tls_raw.extend_from_slice(&0x5E40_0001u32.to_le_bytes());
    let (_tls_idx_rva, _) = exe.add_static_tls(&tls_raw, 16, 0x0050_0000);
    let iat = exe.add_imports(&[("test_hle.dll", &["raise_seh", "rtl_unwind"])]);
    let raise_iat_rva = iat[0][0];
    let unwind_iat_rva = iat[0][1];

    // Entry at RVA 0x1000:
    //   0x1000: sub rsp, 0x28          (4B)  -- prolog
    //   0x1004: call [rip + raise_iat] (6B)
    //   0x100A: xor eax, eax           (2B)  -- not reached if SEH unwinds
    //   0x100C: add rsp, 0x28          (4B)
    //   0x1010: ret                    (1B)
    //   0x1011: landing_pad (reads gs:[0x58][0][0], adds to rax, add rsp 0x28, ret)
    let entry_rva = 0x1000u32;
    let landing_rva = 0x1011u32;
    let handler_rva = 0x1030u32;

    let mut code = Vec::new();
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
    let call_next_ip = entry_rva + code.len() as u32 + 6;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&((raise_iat_rva as i32) - (call_next_ip as i32)).to_le_bytes());
    code.extend_from_slice(&[0x31, 0xC0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
    // landing_pad (0x1011): verify gs:[0x58] is guest_tls_ptr during unwind-phase landing!
    code.extend_from_slice(&[0x65, 0x4C, 0x8B, 0x14, 0x25, 0x58, 0x00, 0x00, 0x00]); // mov r10, gs:[0x58]
    code.extend_from_slice(&[0x4D, 0x8B, 0x12]); // mov r10, [r10]
    code.extend_from_slice(&[0x41, 0x8B, 0x0A]); // mov ecx, [r10]
    code.extend_from_slice(&[0x48, 0x01, 0xC8]); // add rax, rcx
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]);
    // Pad to 0x1030:
    while code.len() < (handler_rva - entry_rva) as usize {
        code.push(0xCC);
    }
    // Guest SEH handler (rcx=ExceptionRecord, rdx=EstablisherFrame, r8=ContextRecord, r9=DispatcherContext):
    //   if *(u32*)rcx == 0xE000_5E40 {
    //       RtlUnwind(EstablisherFrame, ImageBase + landing_rva, ExceptionRecord, 0x5E40_C0DE);
    //   }
    //   if *(u32*)rcx == 0xE000_5E41 {
    //       return 0; // ExceptionContinueExecution (resumes host thunk)
    //   }
    //   return 1; // ExceptionContinueSearch
    code.extend_from_slice(&[0x81, 0x39]); // cmp dword ptr [rcx], 0xE000_5E40
    code.extend_from_slice(&0xE000_5E40u32.to_le_bytes());
    code.extend_from_slice(&[0x74, 0x11]); // je +17 (to RtlUnwind path)
    code.extend_from_slice(&[0x81, 0x39]); // cmp dword ptr [rcx], 0xE000_5E41
    code.extend_from_slice(&0xE000_5E41u32.to_le_bytes());
    code.extend_from_slice(&[0x75, 0x03]); // jne +3
    code.extend_from_slice(&[0x31, 0xC0, 0xC3]); // xor eax, eax; ret (ExceptionContinueExecution)
    code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]); // mov eax, 1; ret (ExceptionContinueSearch)
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
    code.extend_from_slice(&[0x49, 0x89, 0xC8]); // mov r8, rcx (ExceptionRecord)
    code.extend_from_slice(&[0x48, 0x89, 0xD1]); // mov rcx, rdx (EstablisherFrame)
    code.extend_from_slice(&[0x49, 0x8B, 0x51, 0x08]); // mov rdx, [r9 + 8] (ImageBase)
    code.extend_from_slice(&[0x48, 0x81, 0xC2]); // add rdx, imm32 (landing_rva)
    code.extend_from_slice(&landing_rva.to_le_bytes());
    code.extend_from_slice(&[0x41, 0xB9]); // mov r9d, 0x5E40_C0DE
    code.extend_from_slice(&0x5E40_C0DEu32.to_le_bytes());
    let unwind_call_ip = entry_rva + code.len() as u32 + 6;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&((unwind_iat_rva as i32) - (unwind_call_ip as i32)).to_le_bytes());
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);

    exe.write_text_at(0, &code);
    exe.set_entry_point(entry_rva);

    // Emit UNWIND_INFO at RDATA_RVA + 0x200:
    //   Version=1, Flags=UNW_FLAG_EHANDLER (0x01) -> 0x09
    //   SizeOfProlog=4, CountOfCodes=1, FrameReg/Offset=0
    //   Code: OffsetInProlog=4, UWOP_ALLOC_SMALL (2), OpInfo=(0x28-8)/8 = 4 -> [0x04, 0x42]
    //   Pad to 4 bytes: [0x00, 0x00]
    //   ExceptionHandler RVA = handler_rva
    let unwind_rva = 0x1200u32;
    let mut unwind = Vec::new();
    unwind.extend_from_slice(&[0x09, 0x04, 0x01, 0x00]);
    unwind.extend_from_slice(&[0x04, 0x42, 0x00, 0x00]);
    unwind.extend_from_slice(&handler_rva.to_le_bytes());
    exe.write_text_at(0x200, &unwind);
    exe.add_pdata(&[RuntimeFunction {
        begin_address: entry_rva,
        end_address: entry_rva + 0x1B,
        unwind_info_address: unwind_rva,
    }]);

    let exe_bytes = exe.finish();

    let dir = TempDir::new("slot0_seh_unwind");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("seh_app.exe"), &exe_bytes).unwrap();
    let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(LooseDirVfs::open(&src).unwrap());
    let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(nyxia_os::default_clock());
    let ctx = KernelContext::new(vfs, mem, clock);
    ctx.modules().register_export(
        "test_hle",
        "raise_seh",
        host_raise_seh_thunk as *const () as usize,
    );
    ctx.modules()
        .register_export("test_hle", "rtl_unwind", RtlUnwind as *const () as usize);

    let _kernel_guard = KernelContext::enter(&ctx);
    let entry_img = unsafe { ctx.load_module("seh_app.exe", None).unwrap() };
    let val = unsafe { entry_img.call_entry_u64(0).unwrap() };
    assert_eq!(val, 0x5E40_C0DEu64 + 0x5E40_0001u64);

    // Also verify ExceptionContinueExecution (0xE000_5E41) preserves host TLS in the resumed
    // host thunk, and ExceptionContinueSearch preserves host TLS for outer host handlers.
    nyxia_guest_fn! {
    unsafe extern "win64" fn host_continue_exec_thunk() -> u64 {
            std::thread_local! {
                static HOST_RESUME_TLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0xBEEF_4242) };
            }
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn RaiseException(
                    dw_exception_code: u32,
                    dw_exception_flags: u32,
                    n_number_of_arguments: u32,
                    lp_arguments: *const usize,
                );
            }
            unsafe { RaiseException(0xE000_5E41, 0, 0, std::ptr::null()) };
            assert_eq!(HOST_RESUME_TLS.with(std::cell::Cell::get), 0xBEEF_4242);
            0xBEEF_4242
        }
    }
    ctx.modules().register_export(
        "test_hle",
        "raise_seh",
        host_continue_exec_thunk as *const () as usize,
    );
    unsafe { ctx.unload_modules() };
    let entry_img2 = unsafe { ctx.load_module("seh_app.exe", None).unwrap() };
    let val2 = unsafe { entry_img2.call_entry_u64(0).unwrap() };
    assert_eq!(val2, 0);

    unsafe { ctx.unload_modules() };
}

#[cfg(all(windows, target_arch = "x86_64"))]
mod dispatch164_tests {
    use super::*;
    use std::cell::Cell;
    use std::process::{Command, Stdio};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use nyxia_hle::pe::RuntimeFunction;
    use nyxia_hle::{
        ExceptionPointers, HostExceptionDispatchGuard, KernelContext, Win64ContextPrefix,
    };
    use nyxia_os::default_clock;

    const CHILD_ENV: &str = "NYXIA_HLE_DISPATCH164_CHILD";
    const TLS_VALUE: u32 = 0x1640_0001;
    const SENTINEL: u32 = 0x1640_5A5A;
    const SYMBOLIC_CODE: u32 = 0xE000_1640;
    const EXCEPTION_BREAKPOINT: u32 = 0x8000_0003;

    type HostFilterFn = unsafe extern "system" fn(*mut ExceptionPointers) -> i32;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetUnhandledExceptionFilter(filter: Option<HostFilterFn>) -> Option<HostFilterFn>;
        fn RtlUnwind(
            target_frame: usize,
            target_ip: usize,
            exception_record: usize,
            return_value: usize,
        );
    }

    unsafe extern "system" fn host_filter_zero(_ptrs: *mut ExceptionPointers) -> i32 {
        0
    }

    unsafe extern "system" fn host_filter_one(_ptrs: *mut ExceptionPointers) -> i32 {
        1
    }

    unsafe extern "system" fn host_filter_probe(_ptrs: *mut ExceptionPointers) -> i32 {
        0
    }

    #[derive(Clone, Copy)]
    struct GuestTlsProbe {
        tag: u32,
        gs: usize,
        slot0: u32,
        slot1: u32,
    }

    struct ObservationState {
        events: Vec<u32>,
        probes: Vec<GuestTlsProbe>,
        veh_observe_count: u32,
        filter_observe_count: u32,
        synthetic_observe_count: u32,
        unexpected_filter_calls: u32,
        host_tls_ok: bool,
        guest_tls_ok: bool,
        pointers_nonnull: bool,
        record_code_ok: bool,
        context_was_null: bool,
        exception_address_was_null: bool,
        rip_in_module: bool,
        expected_base: usize,
        expected_host_gs: usize,
    }

    static OBSERVATIONS: Mutex<Option<ObservationState>> = Mutex::new(None);

    thread_local! {
        static HOST_TLS_PROBE: Cell<u32> = const { Cell::new(0x1640_BEEF) };
    }

    fn read_gs_tls_raw() -> usize {
        let ptr: *mut *mut u8;
        // SAFETY: Reads the documented Win64 TEB `gs:[0x58]` TLS pointer on x64 Windows.
        unsafe {
            core::arch::asm!(
                "mov {}, gs:[0x58]",
                out(reg) ptr,
                options(nostack, readonly, preserves_flags)
            );
        }
        ptr as usize
    }

    fn host_tls_checks_pass(state: &ObservationState) -> bool {
        read_gs_tls_raw() == state.expected_host_gs && HOST_TLS_PROBE.with(Cell::get) == 0x1640_BEEF
    }

    fn reset_observations(expected_base: usize) {
        let host_gs = read_gs_tls_raw();
        let mut guard = OBSERVATIONS.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(ObservationState {
            events: Vec::new(),
            probes: Vec::new(),
            veh_observe_count: 0,
            filter_observe_count: 0,
            synthetic_observe_count: 0,
            unexpected_filter_calls: 0,
            host_tls_ok: true,
            guest_tls_ok: true,
            pointers_nonnull: true,
            record_code_ok: true,
            context_was_null: true,
            exception_address_was_null: true,
            rip_in_module: true,
            expected_base,
            expected_host_gs: host_gs,
        });
    }

    fn take_observations() -> ObservationState {
        OBSERVATIONS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .expect("child test observations initialized")
    }

    nyxia_guest_fn! {
    unsafe extern "win64" fn host_record_event(code: u32, guest_tls: u32) -> u64 {
            let mut guard = OBSERVATIONS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(state) = guard.as_mut() {
                state.host_tls_ok &= host_tls_checks_pass(state);
                state.guest_tls_ok &= guest_tls == TLS_VALUE;
                state.events.push(code);
            }
            1
        }
    }

    nyxia_guest_fn! {
    unsafe extern "win64" fn host_observe_veh(ptrs: *mut ExceptionPointers, guest_tls: u32) -> u64 {
            let mut guard = OBSERVATIONS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(state) = guard.as_mut() {
                state.host_tls_ok &= host_tls_checks_pass(state);
                state.guest_tls_ok &= guest_tls == TLS_VALUE;
                let mut pointers_nonnull = false;
                let mut record_code_ok = false;
                let mut context_was_null = true;
                let mut exception_address_was_null = true;
                let mut rip_in_module = false;
                if !ptrs.is_null() {
                    // SAFETY: OS-provided EXCEPTION_POINTERS supplied through the guest handler.
                    let pointers = unsafe { &*ptrs };
                    context_was_null = pointers.context_record.is_null();
                    if !pointers.exception_record.is_null() {
                        // SAFETY: OS-provided EXCEPTION_RECORD pointer.
                        let record = unsafe { &*pointers.exception_record };
                        pointers_nonnull = !pointers.context_record.is_null();
                        record_code_ok = record.exception_code == EXCEPTION_BREAKPOINT;
                        exception_address_was_null = record.exception_address.is_null();
                    }
                    if !pointers.context_record.is_null() {
                        // SAFETY: OS-provided CONTEXT pointer with documented Rip offset.
                        let context = unsafe { &*pointers.context_record.cast::<Win64ContextPrefix>() };
                        let rip = context.rip as usize;
                        rip_in_module =
                            nyxia_hle::lookup_module_base_for_pc(rip) == Some(state.expected_base);
                    }
                }
                state.pointers_nonnull &= pointers_nonnull;
                state.record_code_ok &= record_code_ok;
                state.context_was_null &= context_was_null;
                state.exception_address_was_null &= exception_address_was_null;
                state.rip_in_module &= rip_in_module;
                state.veh_observe_count = state.veh_observe_count.saturating_add(1);
                state.events.push(0xA0);
            }
            1
        }
    }

    nyxia_guest_fn! {
    unsafe extern "win64" fn host_observe_filter(
            ptrs: *mut ExceptionPointers,
            guest_tls: u32,
        ) -> u64 {
            let mut guard = OBSERVATIONS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(state) = guard.as_mut() {
                state.host_tls_ok &= host_tls_checks_pass(state);
                state.guest_tls_ok &= guest_tls == TLS_VALUE;
                let mut pointers_nonnull = false;
                let mut record_code_ok = false;
                let mut context_was_null = true;
                let mut exception_address_was_null = true;
                let mut rip_in_module = false;
                if !ptrs.is_null() {
                    // SAFETY: OS-provided EXCEPTION_POINTERS supplied through the guest filter.
                    let pointers = unsafe { &*ptrs };
                    context_was_null = pointers.context_record.is_null();
                    if !pointers.exception_record.is_null() {
                        // SAFETY: OS-provided EXCEPTION_RECORD pointer.
                        let record = unsafe { &*pointers.exception_record };
                        pointers_nonnull = !pointers.context_record.is_null();
                        record_code_ok = record.exception_code == EXCEPTION_BREAKPOINT;
                        exception_address_was_null = record.exception_address.is_null();
                    }
                    if !pointers.context_record.is_null() {
                        // SAFETY: OS-provided CONTEXT pointer with documented Rip offset.
                        let context = unsafe { &*pointers.context_record.cast::<Win64ContextPrefix>() };
                        let rip = context.rip as usize;
                        rip_in_module =
                            nyxia_hle::lookup_module_base_for_pc(rip) == Some(state.expected_base);
                    }
                }
                state.pointers_nonnull &= pointers_nonnull;
                state.record_code_ok &= record_code_ok;
                state.context_was_null &= context_was_null;
                state.exception_address_was_null &= exception_address_was_null;
                state.rip_in_module &= rip_in_module;
                state.filter_observe_count = state.filter_observe_count.saturating_add(1);
                state.events.push(0xF1);
            }
            1
        }
    }

    nyxia_guest_fn! {
    unsafe extern "win64" fn host_observe_synthetic(
            ptrs: *mut ExceptionPointers,
            guest_tls: u32,
        ) -> u64 {
            let mut guard = OBSERVATIONS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(state) = guard.as_mut() {
                state.host_tls_ok &= host_tls_checks_pass(state);
                state.guest_tls_ok &= guest_tls == TLS_VALUE;
                let mut pointers_nonnull = false;
                let mut record_code_ok = false;
                let mut context_was_null = false;
                let mut exception_address_was_null = false;
                if !ptrs.is_null() {
                    // SAFETY: Synthetic stack EXCEPTION_POINTERS supplied by the HLE helper.
                    let pointers = unsafe { &*ptrs };
                    context_was_null = pointers.context_record.is_null();
                    if !pointers.exception_record.is_null() {
                        // SAFETY: Synthetic stack EXCEPTION_RECORD from the HLE helper.
                        let record = unsafe { &*pointers.exception_record };
                        pointers_nonnull = true;
                        record_code_ok =
                            record.exception_code == SYMBOLIC_CODE && record.exception_record.is_null();
                        exception_address_was_null = record.exception_address.is_null();
                    }
                }
                state.pointers_nonnull &= pointers_nonnull;
                state.record_code_ok &= record_code_ok;
                state.context_was_null &= context_was_null;
                state.exception_address_was_null &= exception_address_was_null;
                state.synthetic_observe_count = state.synthetic_observe_count.saturating_add(1);
                state.events.push(0x516);
            }
            1
        }
    }

    nyxia_guest_fn! {
    unsafe extern "win64" fn host_unexpected_filter_called() -> u64 {
            let mut guard = OBSERVATIONS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(state) = guard.as_mut() {
                state.unexpected_filter_calls = state.unexpected_filter_calls.saturating_add(1);
                state.events.push(0xBAD);
            }
            1
        }
    }

    nyxia_guest_fn! {
    unsafe extern "win64" fn host_observe_guest_tls(
            tag: u32,
            gs_ptr: u64,
            slot0: u32,
            slot1: u32,
        ) -> u64 {
            let mut guard = OBSERVATIONS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(state) = guard.as_mut() {
                state.host_tls_ok &= host_tls_checks_pass(state);
                state.probes.push(GuestTlsProbe {
                    tag,
                    gs: gs_ptr as usize,
                    slot0,
                    slot1,
                });
                state.events.push(tag);
            }
            1
        }
    }

    fn is_child() -> bool {
        std::env::var_os(CHILD_ENV).is_some()
    }

    fn run_child_test(child_name: &str, marker: &str) -> String {
        let exe = std::env::current_exe().expect("current test executable");
        let mut command = Command::new(&exe);
        command
            .args(["--exact", child_name, "--nocapture", "--test-threads=1"])
            .env(CHILD_ENV, "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn().expect("spawn isolated child test");
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            match child.try_wait().expect("poll isolated child test") {
                Some(_) => break,
                None => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        panic!("isolated child test {child_name} timed out");
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        }
        let output = child
            .wait_with_output()
            .expect("collect isolated child output");
        let text = format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            output.status.success(),
            "isolated child test {child_name} failed:\n{text}"
        );
        assert!(
            text.contains(marker),
            "isolated child test {child_name} missing marker {marker}:\n{text}"
        );
        text
    }

    struct GuestCode {
        rva: u32,
        bytes: Vec<u8>,
    }

    impl GuestCode {
        fn new(rva: u32) -> Self {
            Self {
                rva,
                bytes: Vec::new(),
            }
        }

        fn current_rva(&self) -> u32 {
            self.rva + self.bytes.len() as u32
        }

        fn emit(&mut self, bytes: &[u8]) {
            self.bytes.extend_from_slice(bytes);
        }

        fn emit_u32(&mut self, value: u32) {
            self.bytes.extend_from_slice(&value.to_le_bytes());
        }

        fn call_iat(&mut self, iat_rva: u32) {
            let next_ip = self.current_rva() + 6;
            self.emit(&[0xFF, 0x15]);
            self.emit(&((iat_rva as i32) - (next_ip as i32)).to_le_bytes());
        }

        fn lea_rip(&mut self, rex: u8, modrm: u8, target_rva: u32) {
            let next_ip = self.current_rva() + 7;
            self.emit(&[rex, 0x8D, modrm]);
            self.emit(&((target_rva as i32) - (next_ip as i32)).to_le_bytes());
        }

        fn sub_rsp(&mut self, amount: u8) {
            self.emit(&[0x48, 0x83, 0xEC, amount]);
        }

        fn add_rsp(&mut self, amount: u8) {
            self.emit(&[0x48, 0x83, 0xC4, amount]);
        }

        fn push_rbx(&mut self) {
            self.emit(&[0x53]);
        }

        fn pop_rbx(&mut self) {
            self.emit(&[0x5B]);
        }

        fn ret(&mut self) {
            self.emit(&[0xC3]);
        }

        fn int3(&mut self) {
            self.emit(&[0xCC]);
        }

        fn mov_ecx_imm32(&mut self, value: u32) {
            self.emit(&[0xB9]);
            self.emit_u32(value);
        }

        fn mov_eax_imm32(&mut self, value: u32) {
            self.emit(&[0xB8]);
            self.emit_u32(value);
        }

        fn mov_rbx_rcx(&mut self) {
            self.emit(&[0x48, 0x89, 0xCB]);
        }

        fn mov_rcx_rbx(&mut self) {
            self.emit(&[0x48, 0x89, 0xD9]);
        }

        fn mov_rcx_ptr_rbx_plus8(&mut self) {
            self.emit(&[0x48, 0x8B, 0x4B, 0x08]);
        }

        fn mov_ptr_rcx_f8_rax(&mut self) {
            self.emit(&[0x48, 0x89, 0x81, 0xF8, 0x00, 0x00, 0x00]);
        }

        fn mov_stack20_rax(&mut self) {
            self.emit(&[0x48, 0x89, 0x44, 0x24, 0x20]);
        }

        fn mov_rcx_stack20(&mut self) {
            self.emit(&[0x48, 0x8B, 0x4C, 0x24, 0x20]);
        }

        fn mov_r8_rcx(&mut self) {
            self.emit(&[0x49, 0x89, 0xC8]);
        }

        fn mov_rcx_rdx(&mut self) {
            self.emit(&[0x48, 0x89, 0xD1]);
        }

        fn mov_rdx_r9_plus8(&mut self) {
            self.emit(&[0x49, 0x8B, 0x51, 0x08]);
        }

        fn add_rdx_imm32(&mut self, value: u32) {
            self.emit(&[0x48, 0x81, 0xC2]);
            self.emit_u32(value);
        }

        fn mov_r9d_imm32(&mut self, value: u32) {
            self.emit(&[0x41, 0xB9]);
            self.emit_u32(value);
        }

        fn mov_edx_guest_tls(&mut self) {
            // mov rax, gs:[0x58]; mov rax, [rax]; mov edx, [rax]
            self.emit(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00]);
            self.emit(&[0x48, 0x8B, 0x00]);
            self.emit(&[0x8B, 0x10]);
        }

        fn mov_rdx_gs_tls_ptr(&mut self) {
            // mov rdx, gs:[0x58]
            self.emit(&[0x65, 0x48, 0x8B, 0x14, 0x25, 0x58, 0x00, 0x00, 0x00]);
        }
    }

    fn write_text_block(exe: &mut PeBuilder, rva: u32, bytes: &[u8]) {
        assert!(
            rva >= 0x1000 && rva <= 0x1200,
            "text block RVA out of range"
        );
        let offset = (rva - 0x1000) as usize;
        exe.write_text_at(offset, bytes);
    }

    fn write_unwind_info(exe: &mut PeBuilder, rva: u32, handler_rva: Option<u32>) {
        let mut unwind = Vec::new();
        let flags = if handler_rva.is_some() { 0x09 } else { 0x01 };
        unwind.extend_from_slice(&[flags, 0x04, 0x01, 0x00]);
        unwind.extend_from_slice(&[0x04, 0x42, 0x00, 0x00]);
        if let Some(handler) = handler_rva {
            unwind.extend_from_slice(&handler.to_le_bytes());
        }
        write_text_block(exe, rva, &unwind);
    }

    fn write_guest_tls(exe: &mut PeBuilder) {
        let _ = exe.add_static_tls(&TLS_VALUE.to_le_bytes(), 16, 0x0050_0000);
    }

    fn setup_ctx(
        dir_name: &str,
        exe_name: &str,
        exe_bytes: &[u8],
        register: impl FnOnce(&Arc<KernelContext>),
    ) -> (TempDir, Arc<KernelContext>, Arc<nyxia_hle::LoadedImage>) {
        let dir = TempDir::new(dir_name);
        let src = dir.path().join("src");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join(exe_name), exe_bytes).unwrap();
        let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(LooseDirVfs::open(&src).unwrap());
        let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
        let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(default_clock());
        let ctx = KernelContext::new(vfs, mem, clock);
        register(&ctx);
        let _kernel_guard = KernelContext::enter(&ctx);
        let entry_img = unsafe { ctx.load_module(exe_name, None).unwrap() };
        drop(_kernel_guard);
        (dir, ctx, entry_img)
    }

    #[test]
    fn dispatch164_child_veh_continue_execution() {
        if !is_child() {
            return;
        }
        const ENTRY_RVA: u32 = 0x1000;
        const LANDING_A_RVA: u32 = 0x1040;
        const LANDING_B_RVA: u32 = 0x1080;
        const SEH_HANDLER_RVA: u32 = 0x10C0;
        const VEH_HANDLER_RVA: u32 = 0x1120;
        const UNWIND_RVA: u32 = 0x1200;
        const FUNCTION_END_RVA: u32 = 0x10C0;

        let mut exe = PeBuilder::new(0x1_4000_0000, false);
        write_guest_tls(&mut exe);
        let iat = exe.add_imports(&[
            (
                "kernel32.dll",
                &[
                    "AddVectoredExceptionHandler",
                    "RemoveVectoredExceptionHandler",
                ],
            ),
            (
                "test_hle.dll",
                &["observe_veh", "record_event", "rtl_unwind"],
            ),
        ]);
        let add_veh_iat = iat[0][0];
        let remove_veh_iat = iat[0][1];
        let observe_iat = iat[1][0];
        let record_iat = iat[1][1];
        let unwind_iat = iat[1][2];

        let mut entry = GuestCode::new(ENTRY_RVA);
        entry.sub_rsp(0x28);
        entry.mov_ecx_imm32(1);
        entry.lea_rip(0x48, 0x15, VEH_HANDLER_RVA);
        entry.call_iat(add_veh_iat);
        entry.mov_stack20_rax();
        entry.int3();
        assert!(entry.current_rva() <= LANDING_A_RVA);
        write_text_block(&mut exe, ENTRY_RVA, &entry.bytes);
        exe.set_entry_point(ENTRY_RVA);

        let mut landing_a = GuestCode::new(LANDING_A_RVA);
        landing_a.mov_edx_guest_tls();
        landing_a.mov_ecx_imm32(0xA1);
        landing_a.call_iat(record_iat);
        landing_a.mov_rcx_stack20();
        landing_a.call_iat(remove_veh_iat);
        landing_a.int3();
        assert!(landing_a.current_rva() <= LANDING_B_RVA);
        write_text_block(&mut exe, LANDING_A_RVA, &landing_a.bytes);

        let mut landing_b = GuestCode::new(LANDING_B_RVA);
        landing_b.mov_edx_guest_tls();
        landing_b.mov_ecx_imm32(0xB2);
        landing_b.call_iat(record_iat);
        landing_b.mov_eax_imm32(SENTINEL);
        landing_b.add_rsp(0x28);
        landing_b.ret();
        assert!(landing_b.current_rva() <= SEH_HANDLER_RVA);
        write_text_block(&mut exe, LANDING_B_RVA, &landing_b.bytes);

        let mut seh_handler = GuestCode::new(SEH_HANDLER_RVA);
        seh_handler.sub_rsp(0x28);
        seh_handler.mov_r8_rcx();
        seh_handler.mov_rcx_rdx();
        seh_handler.mov_rdx_r9_plus8();
        seh_handler.add_rdx_imm32(LANDING_B_RVA);
        seh_handler.mov_r9d_imm32(SENTINEL);
        seh_handler.call_iat(unwind_iat);
        seh_handler.add_rsp(0x28);
        seh_handler.mov_eax_imm32(1);
        seh_handler.ret();
        assert!(seh_handler.current_rva() <= VEH_HANDLER_RVA);
        write_text_block(&mut exe, SEH_HANDLER_RVA, &seh_handler.bytes);

        let mut veh_handler = GuestCode::new(VEH_HANDLER_RVA);
        veh_handler.push_rbx();
        veh_handler.sub_rsp(0x20);
        veh_handler.mov_rbx_rcx();
        veh_handler.mov_edx_guest_tls();
        veh_handler.mov_rcx_rbx();
        veh_handler.call_iat(observe_iat);
        veh_handler.mov_rcx_ptr_rbx_plus8();
        veh_handler.lea_rip(0x48, 0x05, LANDING_A_RVA);
        veh_handler.mov_ptr_rcx_f8_rax();
        veh_handler.mov_eax_imm32(u32::MAX);
        veh_handler.add_rsp(0x20);
        veh_handler.pop_rbx();
        veh_handler.ret();
        assert!(veh_handler.current_rva() <= UNWIND_RVA);
        write_text_block(&mut exe, VEH_HANDLER_RVA, &veh_handler.bytes);

        write_unwind_info(&mut exe, UNWIND_RVA, Some(SEH_HANDLER_RVA));
        exe.add_pdata(&[RuntimeFunction {
            begin_address: ENTRY_RVA,
            end_address: FUNCTION_END_RVA,
            unwind_info_address: UNWIND_RVA,
        }]);
        let exe_bytes = exe.finish();

        let (_dir, ctx, entry_img) = setup_ctx(
            "dispatch164-veh-continue",
            "dispatch_app.exe",
            &exe_bytes,
            |ctx| {
                ctx.modules().register_export(
                    "test_hle",
                    "observe_veh",
                    host_observe_veh as *const () as usize,
                );
                ctx.modules().register_export(
                    "test_hle",
                    "record_event",
                    host_record_event as *const () as usize,
                );
                ctx.modules().register_export(
                    "test_hle",
                    "rtl_unwind",
                    RtlUnwind as *const () as usize,
                );
            },
        );

        let _kernel_guard = KernelContext::enter(&ctx);
        reset_observations(entry_img.base());
        let host_gs_before = read_gs_tls_raw();
        let dispatch_guard = HostExceptionDispatchGuard::install();
        let value = unsafe { entry_img.call_entry_u64(0).unwrap() };
        assert_eq!(value, u64::from(SENTINEL));
        assert_eq!(read_gs_tls_raw(), host_gs_before);
        assert_eq!(HOST_TLS_PROBE.with(Cell::get), 0x1640_BEEF);
        drop(dispatch_guard);

        let obs = take_observations();
        assert!(obs.host_tls_ok, "host TLS check failed");
        assert!(obs.guest_tls_ok, "guest TLS slot value mismatch");
        assert!(obs.pointers_nonnull, "real pointers must be non-null");
        assert!(obs.record_code_ok, "breakpoint record code expected");
        assert!(!obs.context_was_null, "real CONTEXT must be present");
        assert!(
            !obs.exception_address_was_null,
            "real exception address expected"
        );
        assert!(obs.rip_in_module, "guest context RIP must be in module");
        assert_eq!(obs.veh_observe_count, 1, "removed handler must not run");
        assert_eq!(obs.events, vec![0xA0, 0xA1, 0xB2]);

        unsafe { ctx.unload_modules() };
        println!("DISPATCH164_VEH_CONTINUE_OK");
    }

    #[test]
    fn dispatch164_child_veh_search_then_seh() {
        if !is_child() {
            return;
        }
        const ENTRY_RVA: u32 = 0x1000;
        const LANDING_B_RVA: u32 = 0x1040;
        const SEH_HANDLER_RVA: u32 = 0x1080;
        const GUEST_FILTER_RVA: u32 = 0x1100;
        const VEH_HANDLER_RVA: u32 = 0x1140;
        const UNWIND_RVA: u32 = 0x1200;
        const FUNCTION_END_RVA: u32 = 0x1080;

        let mut exe = PeBuilder::new(0x1_4000_0000, false);
        write_guest_tls(&mut exe);
        let iat = exe.add_imports(&[
            (
                "kernel32.dll",
                &["AddVectoredExceptionHandler", "SetUnhandledExceptionFilter"],
            ),
            (
                "test_hle.dll",
                &["observe_veh", "record_event", "rtl_unwind", "filter_hit"],
            ),
        ]);
        let add_veh_iat = iat[0][0];
        let set_uef_iat = iat[0][1];
        let observe_iat = iat[1][0];
        let record_iat = iat[1][1];
        let unwind_iat = iat[1][2];
        let filter_hit_iat = iat[1][3];

        let mut entry = GuestCode::new(ENTRY_RVA);
        entry.sub_rsp(0x28);
        entry.mov_ecx_imm32(1);
        entry.lea_rip(0x48, 0x15, VEH_HANDLER_RVA);
        entry.call_iat(add_veh_iat);
        entry.lea_rip(0x48, 0x0D, GUEST_FILTER_RVA);
        entry.call_iat(set_uef_iat);
        entry.int3();
        assert!(entry.current_rva() <= LANDING_B_RVA);
        write_text_block(&mut exe, ENTRY_RVA, &entry.bytes);
        exe.set_entry_point(ENTRY_RVA);

        let mut landing_b = GuestCode::new(LANDING_B_RVA);
        landing_b.mov_edx_guest_tls();
        landing_b.mov_ecx_imm32(0xB2);
        landing_b.call_iat(record_iat);
        landing_b.mov_eax_imm32(SENTINEL);
        landing_b.add_rsp(0x28);
        landing_b.ret();
        assert!(landing_b.current_rva() <= SEH_HANDLER_RVA);
        write_text_block(&mut exe, LANDING_B_RVA, &landing_b.bytes);

        let mut seh_handler = GuestCode::new(SEH_HANDLER_RVA);
        seh_handler.sub_rsp(0x48);
        seh_handler.emit(&[0x48, 0x89, 0x4C, 0x24, 0x20]); // mov [rsp+0x20], rcx
        seh_handler.emit(&[0x48, 0x89, 0x54, 0x24, 0x28]); // mov [rsp+0x28], rdx
        seh_handler.emit(&[0x4C, 0x89, 0x44, 0x24, 0x30]); // mov [rsp+0x30], r8
        seh_handler.emit(&[0x4C, 0x89, 0x4C, 0x24, 0x38]); // mov [rsp+0x38], r9
        seh_handler.mov_edx_guest_tls();
        seh_handler.mov_ecx_imm32(0x5E1);
        seh_handler.call_iat(record_iat);
        seh_handler.emit(&[0x48, 0x8B, 0x4C, 0x24, 0x20]); // mov rcx, [rsp+0x20]
        seh_handler.emit(&[0x48, 0x8B, 0x54, 0x24, 0x28]); // mov rdx, [rsp+0x28]
        seh_handler.emit(&[0x4C, 0x8B, 0x44, 0x24, 0x30]); // mov r8, [rsp+0x30]
        seh_handler.emit(&[0x4C, 0x8B, 0x4C, 0x24, 0x38]); // mov r9, [rsp+0x38]
        seh_handler.mov_r8_rcx();
        seh_handler.mov_rcx_rdx();
        seh_handler.mov_rdx_r9_plus8();
        seh_handler.add_rdx_imm32(LANDING_B_RVA);
        seh_handler.mov_r9d_imm32(SENTINEL);
        seh_handler.call_iat(unwind_iat);
        seh_handler.add_rsp(0x48);
        seh_handler.mov_eax_imm32(1);
        seh_handler.ret();
        assert!(seh_handler.current_rva() <= GUEST_FILTER_RVA);
        write_text_block(&mut exe, SEH_HANDLER_RVA, &seh_handler.bytes);

        let mut guest_filter = GuestCode::new(GUEST_FILTER_RVA);
        guest_filter.sub_rsp(0x28);
        guest_filter.call_iat(filter_hit_iat);
        guest_filter.add_rsp(0x28);
        guest_filter.mov_eax_imm32(1);
        guest_filter.ret();
        assert!(guest_filter.current_rva() <= VEH_HANDLER_RVA);
        write_text_block(&mut exe, GUEST_FILTER_RVA, &guest_filter.bytes);

        let mut veh_handler = GuestCode::new(VEH_HANDLER_RVA);
        veh_handler.push_rbx();
        veh_handler.sub_rsp(0x20);
        veh_handler.mov_rbx_rcx();
        veh_handler.mov_edx_guest_tls();
        veh_handler.mov_rcx_rbx();
        veh_handler.call_iat(observe_iat);
        veh_handler.emit(&[0x31, 0xC0]); // xor eax, eax (EXCEPTION_CONTINUE_SEARCH)
        veh_handler.add_rsp(0x20);
        veh_handler.pop_rbx();
        veh_handler.ret();
        assert!(veh_handler.current_rva() <= UNWIND_RVA);
        write_text_block(&mut exe, VEH_HANDLER_RVA, &veh_handler.bytes);

        write_unwind_info(&mut exe, UNWIND_RVA, Some(SEH_HANDLER_RVA));
        exe.add_pdata(&[RuntimeFunction {
            begin_address: ENTRY_RVA,
            end_address: FUNCTION_END_RVA,
            unwind_info_address: UNWIND_RVA,
        }]);
        let exe_bytes = exe.finish();

        let (_dir, ctx, entry_img) = setup_ctx(
            "dispatch164-veh-search-seh",
            "dispatch_app.exe",
            &exe_bytes,
            |ctx| {
                ctx.modules().register_export(
                    "test_hle",
                    "observe_veh",
                    host_observe_veh as *const () as usize,
                );
                ctx.modules().register_export(
                    "test_hle",
                    "record_event",
                    host_record_event as *const () as usize,
                );
                ctx.modules().register_export(
                    "test_hle",
                    "rtl_unwind",
                    RtlUnwind as *const () as usize,
                );
                ctx.modules().register_export(
                    "test_hle",
                    "filter_hit",
                    host_unexpected_filter_called as *const () as usize,
                );
            },
        );

        let _kernel_guard = KernelContext::enter(&ctx);
        reset_observations(entry_img.base());
        let host_gs_before = read_gs_tls_raw();
        let dispatch_guard = HostExceptionDispatchGuard::install();
        let value = unsafe { entry_img.call_entry_u64(0).unwrap() };
        assert_eq!(value, u64::from(SENTINEL));
        assert_eq!(read_gs_tls_raw(), host_gs_before);
        assert_eq!(HOST_TLS_PROBE.with(Cell::get), 0x1640_BEEF);
        drop(dispatch_guard);

        let obs = take_observations();
        assert!(obs.host_tls_ok, "host TLS check failed");
        assert!(obs.guest_tls_ok, "guest TLS slot value mismatch");
        assert!(obs.pointers_nonnull);
        assert!(obs.record_code_ok);
        assert!(!obs.context_was_null);
        assert!(!obs.exception_address_was_null);
        assert!(obs.rip_in_module);
        assert_eq!(obs.veh_observe_count, 1);
        assert_eq!(
            obs.unexpected_filter_calls, 0,
            "guest unhandled filter must not run at VEH stage or after SEH handles"
        );
        assert_eq!(obs.events, vec![0xA0, 0x5E1, 0xB2]);
        assert_eq!(
            nyxia_hle::active_unhandled_exception_filter_state(),
            Some(nyxia_hle::UnhandledExceptionFilterState {
                filter: entry_img.base() + GUEST_FILTER_RVA as usize,
                configured: true,
            })
        );

        unsafe { ctx.unload_modules() };
        println!("DISPATCH164_VEH_SEARCH_SEH_OK");
    }

    #[test]
    fn dispatch164_child_post_seh_filter_continue_execution() {
        if !is_child() {
            return;
        }
        const ENTRY_RVA: u32 = 0x1000;
        const LANDING_RVA: u32 = 0x1040;
        const SEH_SEARCH_RVA: u32 = 0x1080;
        const GUEST_FILTER_RVA: u32 = 0x10C0;
        const UNWIND_RVA: u32 = 0x1200;
        const FUNCTION_END_RVA: u32 = 0x1080;

        let mut exe = PeBuilder::new(0x1_4000_0000, false);
        write_guest_tls(&mut exe);
        let iat = exe.add_imports(&[
            ("kernel32.dll", &["SetUnhandledExceptionFilter"]),
            ("test_hle.dll", &["observe_filter", "record_event"]),
        ]);
        let set_uef_iat = iat[0][0];
        let observe_iat = iat[1][0];
        let record_iat = iat[1][1];

        let mut entry = GuestCode::new(ENTRY_RVA);
        entry.sub_rsp(0x28);
        entry.lea_rip(0x48, 0x0D, GUEST_FILTER_RVA);
        entry.call_iat(set_uef_iat);
        entry.int3();
        assert!(entry.current_rva() <= LANDING_RVA);
        write_text_block(&mut exe, ENTRY_RVA, &entry.bytes);
        exe.set_entry_point(ENTRY_RVA);

        let mut landing = GuestCode::new(LANDING_RVA);
        landing.mov_edx_guest_tls();
        landing.mov_ecx_imm32(0x1A2);
        landing.call_iat(record_iat);
        landing.mov_eax_imm32(SENTINEL);
        landing.add_rsp(0x28);
        landing.ret();
        assert!(landing.current_rva() <= SEH_SEARCH_RVA);
        write_text_block(&mut exe, LANDING_RVA, &landing.bytes);

        let mut seh_search = GuestCode::new(SEH_SEARCH_RVA);
        seh_search.sub_rsp(0x28);
        seh_search.mov_edx_guest_tls();
        seh_search.mov_ecx_imm32(0x5E1);
        seh_search.call_iat(record_iat);
        seh_search.add_rsp(0x28);
        seh_search.mov_eax_imm32(1); // ExceptionContinueSearch
        seh_search.ret();
        assert!(seh_search.current_rva() <= GUEST_FILTER_RVA);
        write_text_block(&mut exe, SEH_SEARCH_RVA, &seh_search.bytes);

        let mut guest_filter = GuestCode::new(GUEST_FILTER_RVA);
        guest_filter.push_rbx();
        guest_filter.sub_rsp(0x20);
        guest_filter.mov_rbx_rcx();
        guest_filter.mov_edx_guest_tls();
        guest_filter.mov_rcx_rbx();
        guest_filter.call_iat(observe_iat);
        guest_filter.mov_rcx_ptr_rbx_plus8();
        guest_filter.lea_rip(0x48, 0x05, LANDING_RVA);
        guest_filter.mov_ptr_rcx_f8_rax();
        guest_filter.mov_eax_imm32(u32::MAX);
        guest_filter.add_rsp(0x20);
        guest_filter.pop_rbx();
        guest_filter.ret();
        assert!(guest_filter.current_rva() <= UNWIND_RVA);
        write_text_block(&mut exe, GUEST_FILTER_RVA, &guest_filter.bytes);

        write_unwind_info(&mut exe, UNWIND_RVA, Some(SEH_SEARCH_RVA));
        exe.add_pdata(&[RuntimeFunction {
            begin_address: ENTRY_RVA,
            end_address: FUNCTION_END_RVA,
            unwind_info_address: UNWIND_RVA,
        }]);
        let exe_bytes = exe.finish();

        let (_dir, ctx, entry_img) = setup_ctx(
            "dispatch164-post-seh-filter",
            "dispatch_app.exe",
            &exe_bytes,
            |ctx| {
                ctx.modules().register_export(
                    "test_hle",
                    "observe_filter",
                    host_observe_filter as *const () as usize,
                );
                ctx.modules().register_export(
                    "test_hle",
                    "record_event",
                    host_record_event as *const () as usize,
                );
            },
        );

        let _kernel_guard = KernelContext::enter(&ctx);
        reset_observations(entry_img.base());
        let host_gs_before = read_gs_tls_raw();
        let dispatch_guard = HostExceptionDispatchGuard::install();
        let value = unsafe { entry_img.call_entry_u64(0).unwrap() };
        assert_eq!(value, u64::from(SENTINEL));
        assert_eq!(read_gs_tls_raw(), host_gs_before);
        assert_eq!(HOST_TLS_PROBE.with(Cell::get), 0x1640_BEEF);
        drop(dispatch_guard);

        let obs = take_observations();
        assert!(obs.host_tls_ok, "host TLS check failed");
        assert!(obs.guest_tls_ok, "guest TLS slot value mismatch");
        assert!(obs.pointers_nonnull);
        assert!(obs.record_code_ok);
        assert!(!obs.context_was_null);
        assert!(!obs.exception_address_was_null);
        assert!(obs.rip_in_module);
        assert_eq!(obs.veh_observe_count, 0);
        assert_eq!(obs.filter_observe_count, 1);
        assert_eq!(obs.unexpected_filter_calls, 0);
        assert_eq!(
            obs.events,
            vec![0x5E1, 0xF1, 0x1A2],
            "frame SEH runs before the post-SEH unhandled filter, then context resumes"
        );
        assert_eq!(
            nyxia_hle::active_unhandled_exception_filter_state(),
            Some(nyxia_hle::UnhandledExceptionFilterState {
                filter: entry_img.base() + GUEST_FILTER_RVA as usize,
                configured: true,
            })
        );

        unsafe { ctx.unload_modules() };
        println!("DISPATCH164_POST_SEH_FILTER_OK");
    }

    #[test]
    fn dispatch164_child_synthetic_raise_exception_tls() {
        if !is_child() {
            return;
        }
        const ENTRY_RVA: u32 = 0x1000;
        const HANDLER_RVA: u32 = 0x1080;

        let mut exe = PeBuilder::new(0x1_4000_0000, false);
        write_guest_tls(&mut exe);
        let iat = exe.add_imports(&[
            (
                "kernel32.dll",
                &["AddVectoredExceptionHandler", "RaiseException"],
            ),
            ("test_hle.dll", &["observe_synthetic", "record_event"]),
        ]);
        let add_veh_iat = iat[0][0];
        let raise_iat = iat[0][1];
        let observe_iat = iat[1][0];
        let record_iat = iat[1][1];

        let mut entry = GuestCode::new(ENTRY_RVA);
        entry.sub_rsp(0x28);
        entry.mov_ecx_imm32(1);
        entry.lea_rip(0x48, 0x15, HANDLER_RVA);
        entry.call_iat(add_veh_iat);
        entry.mov_ecx_imm32(SYMBOLIC_CODE);
        entry.emit(&[0x31, 0xD2]); // xor edx, edx
        entry.emit(&[0x45, 0x31, 0xC0]); // xor r8d, r8d
        entry.emit(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
        entry.call_iat(raise_iat);
        entry.mov_edx_guest_tls();
        entry.mov_ecx_imm32(0x1A1);
        entry.call_iat(record_iat);
        entry.mov_eax_imm32(SENTINEL);
        entry.add_rsp(0x28);
        entry.ret();
        assert!(entry.current_rva() <= HANDLER_RVA);
        write_text_block(&mut exe, ENTRY_RVA, &entry.bytes);
        exe.set_entry_point(ENTRY_RVA);

        let mut handler = GuestCode::new(HANDLER_RVA);
        handler.push_rbx();
        handler.sub_rsp(0x20);
        handler.mov_rbx_rcx();
        handler.mov_edx_guest_tls();
        handler.mov_rcx_rbx();
        handler.call_iat(observe_iat);
        handler.mov_eax_imm32(u32::MAX);
        handler.add_rsp(0x20);
        handler.pop_rbx();
        handler.ret();
        assert!(handler.current_rva() <= 0x1200);
        write_text_block(&mut exe, HANDLER_RVA, &handler.bytes);
        let exe_bytes = exe.finish();

        let (_dir, ctx, entry_img) = setup_ctx(
            "dispatch164-synthetic-tls",
            "dispatch_app.exe",
            &exe_bytes,
            |ctx| {
                ctx.modules().register_export(
                    "test_hle",
                    "observe_synthetic",
                    host_observe_synthetic as *const () as usize,
                );
                ctx.modules().register_export(
                    "test_hle",
                    "record_event",
                    host_record_event as *const () as usize,
                );
            },
        );

        let _kernel_guard = KernelContext::enter(&ctx);
        reset_observations(entry_img.base());
        let host_gs_before = read_gs_tls_raw();
        let value = unsafe { entry_img.call_entry_u64(0).unwrap() };
        assert_eq!(value, u64::from(SENTINEL));
        assert_eq!(read_gs_tls_raw(), host_gs_before);
        assert_eq!(HOST_TLS_PROBE.with(Cell::get), 0x1640_BEEF);

        let obs = take_observations();
        assert!(obs.host_tls_ok, "host TLS check failed");
        assert!(obs.guest_tls_ok, "guest TLS slot value mismatch");
        assert!(obs.pointers_nonnull);
        assert!(obs.record_code_ok);
        assert!(
            obs.context_was_null,
            "synthetic RaiseException ContextRecord must be null"
        );
        assert!(
            obs.exception_address_was_null,
            "synthetic RaiseException ExceptionAddress must be zero"
        );
        assert_eq!(obs.synthetic_observe_count, 1);
        assert_eq!(obs.veh_observe_count, 0);
        assert_eq!(obs.events, vec![0x516, 0x1A1]);

        unsafe { ctx.unload_modules() };
        println!("DISPATCH164_SYNTHETIC_TLS_OK");
    }

    #[test]
    fn dispatch164_child_veh_loadlibrary_tls_refresh_seh() {
        if !is_child() {
            return;
        }
        const ENTRY_RVA: u32 = 0x1000;
        const LANDING_RVA: u32 = 0x1040;
        const SEH_HANDLER_RVA: u32 = 0x1080;
        const VEH_HANDLER_RVA: u32 = 0x1140;
        const UNWIND_RVA: u32 = 0x1200;
        const FUNCTION_END_RVA: u32 = 0x1080;
        const DLL_TLS_VALUE: u32 = 0x1640_0002;

        let mut dll = PeBuilder::new(0x1_8000_0000, true);
        let _ = dll.add_static_tls(&DLL_TLS_VALUE.to_le_bytes(), 16, 0x0050_0000);
        dll.write_text_at(0, &[0xC3]);
        dll.add_exports("refresh_tls.dll", &[("dummy", 0x1000)]);
        let dll_bytes = dll.finish();

        let mut exe = PeBuilder::new(0x1_4000_0000, false);
        write_guest_tls(&mut exe);
        let dll_name_rva = exe.write_cstr_rdata("refresh_tls.dll");
        let iat = exe.add_imports(&[
            (
                "kernel32.dll",
                &["AddVectoredExceptionHandler", "LoadLibraryA"],
            ),
            ("test_hle.dll", &["observe_tls", "rtl_unwind"]),
        ]);
        let add_veh_iat = iat[0][0];
        let load_lib_iat = iat[0][1];
        let observe_iat = iat[1][0];
        let unwind_iat = iat[1][1];

        let mut entry = GuestCode::new(ENTRY_RVA);
        entry.sub_rsp(0x28);
        entry.mov_ecx_imm32(1);
        entry.lea_rip(0x48, 0x15, VEH_HANDLER_RVA);
        entry.call_iat(add_veh_iat);
        entry.mov_rdx_gs_tls_ptr();
        entry.emit(&[0x48, 0x8B, 0x02]); // mov rax, [rdx] (slot 0 block)
        entry.emit(&[0x44, 0x8B, 0x00]); // mov r8d, [rax]
        entry.emit(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
        entry.mov_ecx_imm32(0x100);
        entry.call_iat(observe_iat);
        entry.int3();
        assert!(entry.current_rva() <= LANDING_RVA);
        write_text_block(&mut exe, ENTRY_RVA, &entry.bytes);
        exe.set_entry_point(ENTRY_RVA);

        let mut landing = GuestCode::new(LANDING_RVA);
        landing.mov_rdx_gs_tls_ptr();
        landing.emit(&[0x48, 0x8B, 0x02]); // mov rax, [rdx] (slot 0 block)
        landing.emit(&[0x44, 0x8B, 0x00]); // mov r8d, [rax]
        landing.emit(&[0x48, 0x8B, 0x42, 0x08]); // mov rax, [rdx + 8] (slot 1 block)
        landing.emit(&[0x44, 0x8B, 0x08]); // mov r9d, [rax]
        landing.mov_ecx_imm32(0x200);
        landing.call_iat(observe_iat);
        landing.mov_eax_imm32(SENTINEL);
        landing.add_rsp(0x28);
        landing.ret();
        assert!(landing.current_rva() <= SEH_HANDLER_RVA);
        write_text_block(&mut exe, LANDING_RVA, &landing.bytes);

        let mut seh_handler = GuestCode::new(SEH_HANDLER_RVA);
        seh_handler.sub_rsp(0x48);
        seh_handler.emit(&[0x48, 0x89, 0x4C, 0x24, 0x20]); // mov [rsp+0x20], rcx
        seh_handler.emit(&[0x48, 0x89, 0x54, 0x24, 0x28]); // mov [rsp+0x28], rdx
        seh_handler.emit(&[0x4C, 0x89, 0x4C, 0x24, 0x30]); // mov [rsp+0x30], r9
        // Probe guest TLS from inside the frame SEH handler before RtlUnwind.
        seh_handler.mov_rdx_gs_tls_ptr();
        seh_handler.emit(&[0x48, 0x8B, 0x02]); // mov rax, [rdx]
        seh_handler.emit(&[0x44, 0x8B, 0x00]); // mov r8d, [rax]
        seh_handler.emit(&[0x48, 0x8B, 0x42, 0x08]); // mov rax, [rdx + 8]
        seh_handler.emit(&[0x44, 0x8B, 0x08]); // mov r9d, [rax]
        seh_handler.mov_ecx_imm32(0x180);
        seh_handler.call_iat(observe_iat);
        seh_handler.emit(&[0x48, 0x8B, 0x4C, 0x24, 0x20]); // mov rcx, [rsp+0x20]
        seh_handler.emit(&[0x48, 0x8B, 0x54, 0x24, 0x28]); // mov rdx, [rsp+0x28]
        seh_handler.emit(&[0x4C, 0x8B, 0x4C, 0x24, 0x30]); // mov r9, [rsp+0x30]
        seh_handler.mov_r8_rcx();
        seh_handler.mov_rcx_rdx();
        seh_handler.mov_rdx_r9_plus8();
        seh_handler.add_rdx_imm32(LANDING_RVA);
        seh_handler.mov_r9d_imm32(SENTINEL);
        seh_handler.call_iat(unwind_iat);
        seh_handler.add_rsp(0x48);
        seh_handler.mov_eax_imm32(1);
        seh_handler.ret();
        assert!(seh_handler.current_rva() <= VEH_HANDLER_RVA);
        write_text_block(&mut exe, SEH_HANDLER_RVA, &seh_handler.bytes);

        let mut veh_handler = GuestCode::new(VEH_HANDLER_RVA);
        veh_handler.sub_rsp(0x28);
        veh_handler.lea_rip(0x48, 0x0D, dll_name_rva);
        veh_handler.call_iat(load_lib_iat);
        veh_handler.emit(&[0x31, 0xC0]); // xor eax, eax (EXCEPTION_CONTINUE_SEARCH)
        veh_handler.add_rsp(0x28);
        veh_handler.ret();
        assert!(veh_handler.current_rva() <= UNWIND_RVA);
        write_text_block(&mut exe, VEH_HANDLER_RVA, &veh_handler.bytes);

        write_unwind_info(&mut exe, UNWIND_RVA, Some(SEH_HANDLER_RVA));
        exe.add_pdata(&[RuntimeFunction {
            begin_address: ENTRY_RVA,
            end_address: FUNCTION_END_RVA,
            unwind_info_address: UNWIND_RVA,
        }]);
        let exe_bytes = exe.finish();

        let dir = TempDir::new("dispatch164-refresh-tls");
        let src_dir = dir.path().join("src");
        fs::create_dir_all(&src_dir).unwrap();
        fs::write(src_dir.join("dispatch_app.exe"), &exe_bytes).unwrap();
        fs::write(src_dir.join("refresh_tls.dll"), &dll_bytes).unwrap();
        let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(LooseDirVfs::open(&src_dir).unwrap());
        let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
        let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(default_clock());
        let ctx = KernelContext::new(vfs, mem, clock);
        ctx.modules().register_export(
            "kernel32",
            "LoadLibraryA",
            nyxia_hle::kernel::abi::win64_load_library_a as *const () as usize,
        );
        ctx.modules().register_export(
            "test_hle",
            "observe_tls",
            host_observe_guest_tls as *const () as usize,
        );
        ctx.modules()
            .register_export("test_hle", "rtl_unwind", RtlUnwind as *const () as usize);
        let _kernel_guard = KernelContext::enter(&ctx);
        let entry_img = unsafe { ctx.load_module("dispatch_app.exe", None).unwrap() };
        reset_observations(entry_img.base());
        let host_gs_before = read_gs_tls_raw();
        let dispatch_guard = HostExceptionDispatchGuard::install();
        let value = unsafe { entry_img.call_entry_u64(0).unwrap() };
        assert_eq!(value, u64::from(SENTINEL));
        assert_eq!(read_gs_tls_raw(), host_gs_before);
        assert_eq!(HOST_TLS_PROBE.with(Cell::get), 0x1640_BEEF);
        drop(dispatch_guard);

        assert_eq!(ctx.modules().static_tls_index("refresh_tls.dll"), Some(1));
        let obs = take_observations();
        assert!(obs.host_tls_ok, "host TLS check failed across refresh");
        assert_eq!(obs.events, vec![0x100, 0x180, 0x200]);
        assert_eq!(obs.probes.len(), 3);
        assert_eq!(obs.probes[0].tag, 0x100);
        assert_eq!(obs.probes[0].slot0, TLS_VALUE);
        assert_eq!(obs.probes[0].slot1, 0);
        assert_ne!(obs.probes[0].gs, 0);
        assert_eq!(obs.probes[1].tag, 0x180);
        assert_eq!(obs.probes[1].slot0, TLS_VALUE);
        assert_eq!(obs.probes[1].slot1, DLL_TLS_VALUE);
        assert_eq!(obs.probes[2].tag, 0x200);
        assert_eq!(obs.probes[2].slot0, TLS_VALUE);
        assert_eq!(obs.probes[2].slot1, DLL_TLS_VALUE);
        assert_ne!(
            obs.probes[1].gs, obs.probes[0].gs,
            "SEH handler must observe the refreshed guest TLS table buffer"
        );
        assert_eq!(
            obs.probes[2].gs, obs.probes[1].gs,
            "landing pad must observe the same refreshed guest TLS table buffer"
        );

        unsafe { ctx.unload_modules() };
        println!("DISPATCH164_REFRESH_TLS_OK");
    }

    #[test]
    fn dispatch164_child_guard_refcount_restore() {
        if !is_child() {
            return;
        }
        let previous = unsafe { SetUnhandledExceptionFilter(Some(host_filter_zero)) };
        let guard1 = HostExceptionDispatchGuard::install();
        let guard2 = HostExceptionDispatchGuard::install();
        drop(guard1);

        let displaced = unsafe { SetUnhandledExceptionFilter(Some(host_filter_one)) };
        let displaced_addr = displaced.map_or(0, |f| f as usize);
        assert_ne!(displaced_addr, 0, "active shim filter expected");
        assert_ne!(displaced_addr, host_filter_zero as *const () as usize);
        assert_ne!(displaced_addr, host_filter_one as *const () as usize);

        drop(guard2);
        let restored = unsafe { SetUnhandledExceptionFilter(Some(host_filter_probe)) };
        assert_eq!(
            restored.map_or(0, |f| f as usize),
            host_filter_zero as *const () as usize,
            "last guard drop must restore the saved previous host filter"
        );

        // Repeated install/drop lifecycle must restore the same previous host filter.
        let _ = unsafe { SetUnhandledExceptionFilter(Some(host_filter_zero)) };
        let guard3 = HostExceptionDispatchGuard::install();
        drop(guard3);
        let restored_again = unsafe { SetUnhandledExceptionFilter(Some(host_filter_probe)) };
        assert_eq!(
            restored_again.map_or(0, |f| f as usize),
            host_filter_zero as *const () as usize,
            "repeated guard drop must restore the saved previous host filter"
        );
        let _ = unsafe { SetUnhandledExceptionFilter(previous) };
        println!("DISPATCH164_GUARD_REFCOUNT_OK");
    }

    #[test]
    fn windows_x64_dispatch164_veh_continue_execution_child_process() {
        let _ = run_child_test(
            "dispatch164_tests::dispatch164_child_veh_continue_execution",
            "DISPATCH164_VEH_CONTINUE_OK",
        );
    }

    #[test]
    fn windows_x64_dispatch164_veh_search_then_seh_child_process() {
        let _ = run_child_test(
            "dispatch164_tests::dispatch164_child_veh_search_then_seh",
            "DISPATCH164_VEH_SEARCH_SEH_OK",
        );
    }

    #[test]
    fn windows_x64_dispatch164_post_seh_filter_child_process() {
        let _ = run_child_test(
            "dispatch164_tests::dispatch164_child_post_seh_filter_continue_execution",
            "DISPATCH164_POST_SEH_FILTER_OK",
        );
    }

    #[test]
    fn windows_x64_dispatch164_synthetic_raise_tls_child_process() {
        let _ = run_child_test(
            "dispatch164_tests::dispatch164_child_synthetic_raise_exception_tls",
            "DISPATCH164_SYNTHETIC_TLS_OK",
        );
    }

    #[test]
    fn windows_x64_dispatch164_guard_refcount_child_process() {
        let _ = run_child_test(
            "dispatch164_tests::dispatch164_child_guard_refcount_restore",
            "DISPATCH164_GUARD_REFCOUNT_OK",
        );
    }

    #[test]
    fn windows_x64_dispatch164_veh_loadlibrary_tls_refresh_child_process() {
        let _ = run_child_test(
            "dispatch164_tests::dispatch164_child_veh_loadlibrary_tls_refresh_seh",
            "DISPATCH164_REFRESH_TLS_OK",
        );
    }
}
