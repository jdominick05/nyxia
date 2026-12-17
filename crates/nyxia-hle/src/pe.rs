//! Pure-Rust, bounds-checked PE32+ (AMD64) parser.
//!
//! Written clean-room from the public Microsoft PE/COFF specification.

use crate::error::{HleError, HleResult};

/// DOS header magic (`"MZ"`).
pub const IMAGE_DOS_SIGNATURE: u16 = 0x5A4D;
/// PE signature (`"PE\0\0"`).
pub const IMAGE_NT_SIGNATURE: u32 = 0x0000_4550;
/// COFF machine ID for AMD64 / x86-64.
pub const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
/// COFF characteristic flag indicating a DLL image.
pub const IMAGE_FILE_DLL: u16 = 0x2000;
/// Optional header magic for PE32+ (64-bit).
pub const IMAGE_NT_OPTIONAL_HDR64_MAGIC: u16 = 0x020B;
/// Optional header magic for 32-bit PE32 (explicitly rejected).
pub const IMAGE_NT_OPTIONAL_HDR32_MAGIC: u16 = 0x010B;

/// Section characteristic: executable code.
pub const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
/// Section characteristic: readable.
pub const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
/// Section characteristic: writable.
pub const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

/// Data directory index for Export Table.
pub const IMAGE_DIRECTORY_ENTRY_EXPORT: usize = 0;
/// Data directory index for Import Table.
pub const IMAGE_DIRECTORY_ENTRY_IMPORT: usize = 1;
/// Data directory index for Exception Table (`.pdata`).
pub const IMAGE_DIRECTORY_ENTRY_EXCEPTION: usize = 3;
/// Data directory index for Certificate / Security Table (file offset, not RVA).
pub const IMAGE_DIRECTORY_ENTRY_SECURITY: usize = 4;
/// Data directory index for Base Relocation Table (`.reloc`).
pub const IMAGE_DIRECTORY_ENTRY_BASERELOC: usize = 5;
/// Data directory index for Thread Local Storage (TLS).
pub const IMAGE_DIRECTORY_ENTRY_TLS: usize = 9;
/// Data directory index for Import Address Table (IAT).
pub const IMAGE_DIRECTORY_ENTRY_IAT: usize = 12;
/// Data directory index for Delay-Load Import Table.
pub const IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT: usize = 13;

/// Base relocation type: padding / no-op.
pub const IMAGE_REL_BASED_ABSOLUTE: u8 = 0;
/// Base relocation type: 32-bit field adjustment.
pub const IMAGE_REL_BASED_HIGHLOW: u8 = 3;
/// Base relocation type: 64-bit field adjustment.
pub const IMAGE_REL_BASED_DIR64: u8 = 10;

const DOS_HEADER_SIZE: usize = 64;
const COFF_HEADER_SIZE: usize = 20;
const PE32PLUS_OPT_FIXED_SIZE: usize = 112;
const SECTION_HEADER_SIZE: usize = 40;
const MAX_DATA_DIRECTORIES: usize = 16;
const MAX_CSTR_BYTES: usize = 4096;
const MAX_IMPORT_THUNKS: usize = 65_536;

/// Parsed PE data directory entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DataDirectory {
    /// Relative virtual address of the directory.
    pub virtual_address: u32,
    /// Size in bytes of the directory.
    pub size: u32,
}

impl DataDirectory {
    /// Returns `true` when both address and size are non-zero.
    #[must_use]
    pub const fn is_present(self) -> bool {
        self.virtual_address != 0 && self.size != 0
    }
}

/// Parsed COFF file header fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoffHeader {
    /// Target machine architecture (`0x8664` for AMD64).
    pub machine: u16,
    /// Number of section headers following the optional header.
    pub number_of_sections: u16,
    /// Linker timestamp.
    pub time_date_stamp: u32,
    /// File offset of COFF symbol table (usually 0 in linked images).
    pub pointer_to_symbol_table: u32,
    /// Number of COFF symbols.
    pub number_of_symbols: u32,
    /// Size of the optional header in bytes.
    pub size_of_optional_header: u16,
    /// COFF image characteristic flags.
    pub characteristics: u16,
}

/// Parsed PE32+ optional header fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptionalHeader64 {
    /// PE32+ magic (`0x020B`).
    pub magic: u16,
    /// Entry point RVA relative to image base (`0` for DLLs without entry).
    pub address_of_entry_point: u32,
    /// Preferred virtual load base address.
    pub image_base: u64,
    /// In-memory section alignment in bytes.
    pub section_alignment: u32,
    /// On-disk section alignment in bytes.
    pub file_alignment: u32,
    /// Total virtual size of the mapped image in bytes.
    pub size_of_image: u32,
    /// Combined size of DOS, PE, optional, and section headers.
    pub size_of_headers: u32,
    /// Windows subsystem identifier.
    pub subsystem: u16,
    /// DLL characteristic flags.
    pub dll_characteristics: u16,
    /// Declared data directory entry count.
    pub number_of_rva_and_sizes: u32,
    /// Parsed data directories (`EXPORT`, `IMPORT`, `EXCEPTION`, `BASERELOC`, `TLS`, ...).
    pub data_directories: Vec<DataDirectory>,
}

/// Parsed section header entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SectionHeader {
    /// Raw 8-byte UTF-8/ASCII section name.
    pub raw_name: [u8; 8],
    /// Trimmed section name string.
    pub name: String,
    /// Total size of the section when loaded in memory.
    pub virtual_size: u32,
    /// Section RVA relative to image base.
    pub virtual_address: u32,
    /// Initialized data size in the file image.
    pub size_of_raw_data: u32,
    /// File offset to the section's raw data.
    pub pointer_to_raw_data: u32,
    /// Section memory and content flags (`IMAGE_SCN_*`).
    pub characteristics: u32,
}

impl SectionHeader {
    /// Effective virtual span in memory (`virtual_size`, falling back to `size_of_raw_data` if zero).
    #[must_use]
    pub const fn virtual_span(&self) -> u32 {
        if self.virtual_size != 0 {
            self.virtual_size
        } else {
            self.size_of_raw_data
        }
    }
}

/// One exported symbol from the PE Export Directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportSymbol {
    /// Exported symbol name, if exported by name.
    pub name: Option<String>,
    /// Exported ordinal value.
    pub ordinal: u32,
    /// Target RVA inside the image (unless forwarded).
    pub rva: u32,
    /// Forwarder string (`"DLL.Func"`), if the export RVA falls inside the export directory.
    pub forwarder: Option<String>,
}

/// Parsed PE Export Directory (`DataDirectory[0]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportDirectory {
    /// Internal DLL name declared by the export table.
    pub dll_name: String,
    /// Starting ordinal number.
    pub ordinal_base: u32,
    /// Exported symbols.
    pub symbols: Vec<ExportSymbol>,
}

/// Imported symbol identifier (by ASCII name or ordinal).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ImportSymbol {
    /// Imported by name (with optional hint).
    Name {
        /// Hint index into exporter's name table.
        hint: u16,
        /// Symbol name.
        name: String,
    },
    /// Imported by 16-bit ordinal.
    Ordinal(u16),
}

impl ImportSymbol {
    /// Human-readable symbol label for diagnostics.
    #[must_use]
    pub fn display_name(&self) -> String {
        match self {
            Self::Name { name, .. } => name.clone(),
            Self::Ordinal(ord) => format!("Ordinal(#{ord})"),
        }
    }
}

/// One IAT slot import entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportEntry {
    /// RVA of the 8-byte IAT slot to patch with the resolved host pointer.
    pub iat_rva: u32,
    /// Symbol name or ordinal.
    pub symbol: ImportSymbol,
}

/// One imported DLL descriptor and all of its IAT entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportModule {
    /// Imported DLL name (e.g. `"kernelbase.dll"`).
    pub name: String,
    /// RVA of the first IAT thunk slot.
    pub first_thunk_rva: u32,
    /// Entries to patch in the IAT.
    pub entries: Vec<ImportEntry>,
}

/// Alias for an imported or delay-loaded DLL descriptor.
pub type ImportDescriptor = ImportModule;

/// One `RUNTIME_FUNCTION` entry from the PE32+ `.pdata` Exception Directory (`DataDirectory[3]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeFunction {
    /// RVA of the start of the function.
    pub begin_address: u32,
    /// RVA of the end of the function.
    pub end_address: u32,
    /// RVA of the `UNWIND_INFO` structure.
    pub unwind_info_address: u32,
}

/// Decoded base relocation entry kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocKind {
    /// `IMAGE_REL_BASED_ABSOLUTE` (0): no-op padding.
    Absolute,
    /// `IMAGE_REL_BASED_HIGHLOW` (3): 32-bit adjustment.
    HighLow,
    /// `IMAGE_REL_BASED_DIR64` (10): 64-bit adjustment.
    Dir64,
    /// Any other relocation type code.
    Unsupported(u8),
}

/// One parsed relocation fixup targeting `rva`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RelocEntry {
    /// Image RVA of the field to adjust.
    pub rva: u32,
    /// Relocation fixup kind.
    pub kind: RelocKind,
}

/// Parsed `IMAGE_TLS_DIRECTORY64` metadata when `DataDirectory[9]` is present.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TlsDirectory64 {
    /// VA start of raw TLS template data.
    pub start_address_of_raw_data: u64,
    /// VA end of raw TLS template data.
    pub end_address_of_raw_data: u64,
    /// VA of TLS index slot.
    pub address_of_index: u64,
    /// VA of TLS callback pointer array.
    pub address_of_callbacks: u64,
    /// Trailing zero-fill byte count.
    pub size_of_zero_fill: u32,
    /// TLS alignment characteristics.
    pub characteristics: u32,
}

/// Parsed representation of a validated PE32+ (AMD64) binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeImage {
    /// Offset of the `"PE\0\0"` signature (`e_lfanew`).
    pub pe_offset: usize,
    /// COFF file header.
    pub coff: CoffHeader,
    /// PE32+ optional header.
    pub optional: OptionalHeader64,
    /// Section headers.
    pub sections: Vec<SectionHeader>,
    /// Export directory if present.
    pub exports: Option<ExportDirectory>,
    /// Imported modules and IAT slots.
    pub imports: Vec<ImportModule>,
    /// Delay-load imported modules and INT/IAT slots (`DataDirectory[13]`).
    pub delay_imports: Vec<ImportDescriptor>,
    /// Parsed base relocation entries.
    pub relocations: Vec<RelocEntry>,
    /// Parsed 64-bit TLS directory if present.
    pub tls: Option<TlsDirectory64>,
    /// Exception (`.pdata`) directory location if present.
    pub exception_directory: Option<DataDirectory>,
    /// Parsed `.pdata` `RUNTIME_FUNCTION` entries (`DataDirectory[3]`).
    pub runtime_functions: Vec<RuntimeFunction>,
}

impl PeImage {
    /// Parse and validate a PE32+ (AMD64) image from raw bytes.
    pub fn parse(bytes: &[u8]) -> HleResult<Self> {
        if bytes.len() < DOS_HEADER_SIZE {
            return Err(HleError::InvalidPe("file shorter than DOS header".into()));
        }

        let e_magic = read_u16(bytes, 0)?;
        if e_magic != IMAGE_DOS_SIGNATURE {
            return Err(HleError::InvalidPe(format!(
                "invalid DOS signature {e_magic:#06x} (expected 0x5A4D)"
            )));
        }

        let e_lfanew = read_u32(bytes, 0x3C)? as usize;
        if e_lfanew < DOS_HEADER_SIZE {
            return Err(HleError::BoundsViolation(format!(
                "e_lfanew ({e_lfanew:#x}) overlaps DOS header"
            )));
        }
        let pe_sig_end = e_lfanew
            .checked_add(4)
            .ok_or_else(|| HleError::BoundsViolation("e_lfanew overflow".into()))?;
        let coff_end = pe_sig_end
            .checked_add(COFF_HEADER_SIZE)
            .ok_or_else(|| HleError::BoundsViolation("COFF header offset overflow".into()))?;
        if coff_end > bytes.len() {
            return Err(HleError::BoundsViolation(
                "PE signature or COFF header extends past EOF".into(),
            ));
        }

        let pe_sig = read_u32(bytes, e_lfanew)?;
        if pe_sig != IMAGE_NT_SIGNATURE {
            return Err(HleError::InvalidPe(format!(
                "invalid PE signature {pe_sig:#010x}"
            )));
        }

        let coff = CoffHeader {
            machine: read_u16(bytes, pe_sig_end)?,
            number_of_sections: read_u16(bytes, pe_sig_end + 2)?,
            time_date_stamp: read_u32(bytes, pe_sig_end + 4)?,
            pointer_to_symbol_table: read_u32(bytes, pe_sig_end + 8)?,
            number_of_symbols: read_u32(bytes, pe_sig_end + 12)?,
            size_of_optional_header: read_u16(bytes, pe_sig_end + 16)?,
            characteristics: read_u16(bytes, pe_sig_end + 18)?,
        };

        if coff.machine != IMAGE_FILE_MACHINE_AMD64 {
            return Err(HleError::UnsupportedMachine(coff.machine));
        }

        let opt_start = coff_end;
        let opt_size = usize::from(coff.size_of_optional_header);
        if opt_size < PE32PLUS_OPT_FIXED_SIZE {
            return Err(HleError::InvalidPe(format!(
                "SizeOfOptionalHeader ({opt_size}) smaller than PE32+ header ({PE32PLUS_OPT_FIXED_SIZE})"
            )));
        }
        let opt_end = opt_start
            .checked_add(opt_size)
            .ok_or_else(|| HleError::BoundsViolation("optional header end overflow".into()))?;
        if opt_end > bytes.len() {
            return Err(HleError::BoundsViolation(
                "optional header extends past EOF".into(),
            ));
        }

        let magic = read_u16(bytes, opt_start)?;
        if magic == IMAGE_NT_OPTIONAL_HDR32_MAGIC {
            return Err(HleError::InvalidPe(
                "32-bit PE32 (0x010B) images are unsupported; PE32+ (0x020B) required".into(),
            ));
        }
        if magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC {
            return Err(HleError::InvalidPe(format!(
                "unsupported optional header magic {magic:#06x} (expected 0x020B)"
            )));
        }

        let address_of_entry_point = read_u32(bytes, opt_start + 16)?;
        let image_base = read_u64(bytes, opt_start + 24)?;
        let section_alignment = read_u32(bytes, opt_start + 32)?;
        let file_alignment = read_u32(bytes, opt_start + 36)?;
        let size_of_image = read_u32(bytes, opt_start + 56)?;
        let size_of_headers = read_u32(bytes, opt_start + 60)?;
        let subsystem = read_u16(bytes, opt_start + 68)?;
        let dll_characteristics = read_u16(bytes, opt_start + 70)?;
        let number_of_rva_and_sizes = read_u32(bytes, opt_start + 108)?;

        if section_alignment == 0 || !section_alignment.is_power_of_two() {
            return Err(HleError::InvalidPe(format!(
                "invalid SectionAlignment {section_alignment:#x}"
            )));
        }
        if file_alignment == 0 || !file_alignment.is_power_of_two() {
            return Err(HleError::InvalidPe(format!(
                "invalid FileAlignment {file_alignment:#x}"
            )));
        }
        if size_of_image == 0 || size_of_headers == 0 || size_of_headers > size_of_image {
            return Err(HleError::BoundsViolation(format!(
                "invalid header/image sizes: headers={size_of_headers:#x}, image={size_of_image:#x}"
            )));
        }
        if usize::try_from(size_of_headers).is_err() || (size_of_headers as usize) > bytes.len() {
            return Err(HleError::BoundsViolation(
                "SizeOfHeaders extends past EOF".into(),
            ));
        }

        let num_dirs = usize::try_from(number_of_rva_and_sizes)
            .map_err(|_| HleError::BoundsViolation("NumberOfRvaAndSizes overflow".into()))?;
        let dir_bytes = num_dirs
            .checked_mul(8)
            .and_then(|n| n.checked_add(PE32PLUS_OPT_FIXED_SIZE))
            .ok_or_else(|| HleError::BoundsViolation("data directory size overflow".into()))?;
        if dir_bytes > opt_size {
            return Err(HleError::BoundsViolation(
                "data directories exceed SizeOfOptionalHeader".into(),
            ));
        }

        let kept_dirs = num_dirs.min(MAX_DATA_DIRECTORIES);
        let mut data_directories = Vec::with_capacity(kept_dirs);
        for idx in 0..kept_dirs {
            let off = opt_start + PE32PLUS_OPT_FIXED_SIZE + idx * 8;
            let virtual_address = read_u32(bytes, off)?;
            let size = read_u32(bytes, off + 4)?;
            let dir = DataDirectory {
                virtual_address,
                size,
            };
            if dir.is_present() {
                if idx == IMAGE_DIRECTORY_ENTRY_SECURITY {
                    let sec_end = (dir.virtual_address as usize)
                        .checked_add(dir.size as usize)
                        .ok_or_else(|| {
                            HleError::BoundsViolation(
                                "Security directory offset + size overflow".into(),
                            )
                        })?;
                    if sec_end > bytes.len() {
                        return Err(HleError::BoundsViolation(format!(
                            "Security directory range {:#x}..{sec_end:#x} exceeds file length ({:#x})",
                            dir.virtual_address,
                            bytes.len()
                        )));
                    }
                } else {
                    validate_rva_range(
                        dir.virtual_address,
                        dir.size,
                        size_of_image,
                        "DataDirectory",
                    )?;
                }
            }
            data_directories.push(dir);
        }

        let optional = OptionalHeader64 {
            magic,
            address_of_entry_point,
            image_base,
            section_alignment,
            file_alignment,
            size_of_image,
            size_of_headers,
            subsystem,
            dll_characteristics,
            number_of_rva_and_sizes,
            data_directories,
        };

        let sec_count = usize::from(coff.number_of_sections);
        let sec_table_bytes = sec_count
            .checked_mul(SECTION_HEADER_SIZE)
            .ok_or_else(|| HleError::BoundsViolation("section table size overflow".into()))?;
        let sec_table_end = opt_end
            .checked_add(sec_table_bytes)
            .ok_or_else(|| HleError::BoundsViolation("section table end overflow".into()))?;
        if sec_table_end > bytes.len() || sec_table_end > size_of_headers as usize {
            return Err(HleError::BoundsViolation(
                "section headers extend past EOF or SizeOfHeaders".into(),
            ));
        }

        let mut sections = Vec::with_capacity(sec_count);
        for idx in 0..sec_count {
            let off = opt_end + idx * SECTION_HEADER_SIZE;
            let mut raw_name = [0u8; 8];
            raw_name.copy_from_slice(&bytes[off..off + 8]);
            let name_len = raw_name.iter().position(|&b| b == 0).unwrap_or(8);
            let name = String::from_utf8_lossy(&raw_name[..name_len]).into_owned();

            let virtual_size = read_u32(bytes, off + 8)?;
            let virtual_address = read_u32(bytes, off + 12)?;
            let size_of_raw_data = read_u32(bytes, off + 16)?;
            let pointer_to_raw_data = read_u32(bytes, off + 20)?;
            let characteristics = read_u32(bytes, off + 36)?;

            let sec = SectionHeader {
                raw_name,
                name,
                virtual_size,
                virtual_address,
                size_of_raw_data,
                pointer_to_raw_data,
                characteristics,
            };

            let span = sec.virtual_span();
            validate_rva_range(sec.virtual_address, span, size_of_image, "section virtual")?;
            if sec.size_of_raw_data > 0 {
                let raw_end = (sec.pointer_to_raw_data as usize)
                    .checked_add(sec.size_of_raw_data as usize)
                    .ok_or_else(|| {
                        HleError::BoundsViolation("section raw offset overflow".into())
                    })?;
                if raw_end > bytes.len() {
                    return Err(HleError::BoundsViolation(format!(
                        "section '{}' raw data ({raw_end:#x}) exceeds file length ({:#x})",
                        sec.name,
                        bytes.len()
                    )));
                }
            }

            sections.push(sec);
        }

        if address_of_entry_point != 0 && address_of_entry_point >= size_of_image {
            return Err(HleError::BoundsViolation(format!(
                "AddressOfEntryPoint ({address_of_entry_point:#x}) >= SizeOfImage ({size_of_image:#x})"
            )));
        }

        let mut pe = Self {
            pe_offset: e_lfanew,
            coff,
            optional,
            sections,
            exports: None,
            imports: Vec::new(),
            delay_imports: Vec::new(),
            relocations: Vec::new(),
            tls: None,
            exception_directory: None,
            runtime_functions: Vec::new(),
        };

        if let Some(dir) = pe.data_directory(IMAGE_DIRECTORY_ENTRY_EXCEPTION)
            && dir.is_present()
        {
            pe.exception_directory = Some(dir);
            pe.runtime_functions = pe.parse_exception_directory(bytes, dir)?;
        }

        if let Some(dir) = pe.data_directory(IMAGE_DIRECTORY_ENTRY_EXPORT)
            && dir.is_present()
        {
            pe.exports = Some(pe.parse_exports(bytes, dir)?);
        }

        if let Some(dir) = pe.data_directory(IMAGE_DIRECTORY_ENTRY_IMPORT)
            && dir.is_present()
        {
            pe.imports = pe.parse_imports(bytes, dir)?;
        }

        if let Some(dir) = pe.data_directory(IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT)
            && dir.is_present()
        {
            pe.delay_imports = pe.parse_delay_imports(bytes, dir)?;
        }

        if let Some(dir) = pe.data_directory(IMAGE_DIRECTORY_ENTRY_BASERELOC)
            && dir.is_present()
        {
            pe.relocations = pe.parse_relocations(bytes, dir)?;
        }

        if let Some(dir) = pe.data_directory(IMAGE_DIRECTORY_ENTRY_TLS)
            && dir.is_present()
        {
            pe.tls = Some(pe.parse_tls(bytes, dir)?);
        }

        Ok(pe)
    }

    /// Return the data directory at `index`, if present in the optional header.
    #[must_use]
    pub fn data_directory(&self, index: usize) -> Option<DataDirectory> {
        self.optional.data_directories.get(index).copied()
    }

    /// Return `true` if the COFF characteristics mark this image as a DLL (`IMAGE_FILE_DLL`).
    #[must_use]
    pub const fn is_dll(&self) -> bool {
        (self.coff.characteristics & IMAGE_FILE_DLL) != 0
    }

    /// Return `true` if a non-empty Base Relocation directory is declared.
    #[must_use]
    pub fn has_reloc_directory(&self) -> bool {
        self.data_directory(IMAGE_DIRECTORY_ENTRY_BASERELOC)
            .is_some_and(DataDirectory::is_present)
    }

    /// Return `true` if any delay-load import descriptors were parsed.
    #[must_use]
    pub fn has_delay_imports(&self) -> bool {
        !self.delay_imports.is_empty()
    }

    /// Return the parsed `.pdata` `RUNTIME_FUNCTION` entries.
    #[must_use]
    pub fn runtime_functions(&self) -> &[RuntimeFunction] {
        &self.runtime_functions
    }

    /// Translate an RVA into an initialized file byte offset, verifying at least `len` bytes remain.
    pub fn rva_to_file_offset(&self, bytes: &[u8], rva: u32, len: usize) -> HleResult<usize> {
        if rva < self.optional.size_of_headers {
            let start = rva as usize;
            let end = start
                .checked_add(len)
                .ok_or_else(|| HleError::BoundsViolation("header RVA + len overflow".into()))?;
            if end > self.optional.size_of_headers as usize || end > bytes.len() {
                return Err(HleError::BoundsViolation(format!(
                    "header RVA {rva:#x} + {len} out of bounds"
                )));
            }
            return Ok(start);
        }

        for sec in &self.sections {
            let span = sec.virtual_span();
            let sec_end = sec.virtual_address.saturating_add(span);
            if rva >= sec.virtual_address && rva < sec_end {
                let delta = (rva - sec.virtual_address) as usize;
                let end_in_raw = delta.checked_add(len).ok_or_else(|| {
                    HleError::BoundsViolation("section delta + len overflow".into())
                })?;
                if end_in_raw > sec.size_of_raw_data as usize {
                    return Err(HleError::BoundsViolation(format!(
                        "RVA {rva:#x} (+{len}) falls outside raw data of section '{}'",
                        sec.name
                    )));
                }
                let file_off = (sec.pointer_to_raw_data as usize)
                    .checked_add(delta)
                    .ok_or_else(|| HleError::BoundsViolation("file offset overflow".into()))?;
                let file_end = file_off
                    .checked_add(len)
                    .ok_or_else(|| HleError::BoundsViolation("file end overflow".into()))?;
                if file_end > bytes.len() {
                    return Err(HleError::BoundsViolation(format!(
                        "file range {file_off:#x}..{file_end:#x} past EOF"
                    )));
                }
                return Ok(file_off);
            }
        }

        Err(HleError::BoundsViolation(format!(
            "RVA {rva:#x} does not map into any PE section"
        )))
    }

    fn read_cstr_at_rva(&self, bytes: &[u8], rva: u32) -> HleResult<String> {
        let start = self.rva_to_file_offset(bytes, rva, 1)?;
        let limit = (start + MAX_CSTR_BYTES).min(bytes.len());
        let slice = &bytes[start..limit];
        let nul = slice.iter().position(|&b| b == 0).ok_or_else(|| {
            HleError::BoundsViolation(format!("unterminated string at RVA {rva:#x}"))
        })?;
        Ok(String::from_utf8_lossy(&slice[..nul]).into_owned())
    }

    fn parse_exports(&self, bytes: &[u8], dir: DataDirectory) -> HleResult<ExportDirectory> {
        if dir.size < 40 {
            return Err(HleError::BoundsViolation(
                "export directory shorter than 40 bytes".into(),
            ));
        }
        let off = self.rva_to_file_offset(bytes, dir.virtual_address, 40)?;
        let name_rva = read_u32(bytes, off + 12)?;
        let ordinal_base = read_u32(bytes, off + 16)?;
        let num_functions = read_u32(bytes, off + 20)? as usize;
        let num_names = read_u32(bytes, off + 24)? as usize;
        let addr_funcs_rva = read_u32(bytes, off + 28)?;
        let addr_names_rva = read_u32(bytes, off + 32)?;
        let addr_ords_rva = read_u32(bytes, off + 36)?;

        let dll_name = if name_rva != 0 {
            self.read_cstr_at_rva(bytes, name_rva)?
        } else {
            String::new()
        };

        let funcs_bytes = num_functions.checked_mul(4).ok_or_else(|| {
            HleError::BoundsViolation("export AddressOfFunctions overflow".into())
        })?;
        let names_bytes = num_names
            .checked_mul(4)
            .ok_or_else(|| HleError::BoundsViolation("export AddressOfNames overflow".into()))?;
        let ords_bytes = num_names.checked_mul(2).ok_or_else(|| {
            HleError::BoundsViolation("export AddressOfNameOrdinals overflow".into())
        })?;

        let funcs_off = if num_functions > 0 {
            self.rva_to_file_offset(bytes, addr_funcs_rva, funcs_bytes)?
        } else {
            0
        };
        let names_off = if num_names > 0 {
            self.rva_to_file_offset(bytes, addr_names_rva, names_bytes)?
        } else {
            0
        };
        let ords_off = if num_names > 0 {
            self.rva_to_file_offset(bytes, addr_ords_rva, ords_bytes)?
        } else {
            0
        };

        let mut func_names: Vec<Option<String>> = vec![None; num_functions];
        for i in 0..num_names {
            let ord_idx = usize::from(read_u16(bytes, ords_off + i * 2)?);
            if ord_idx >= num_functions {
                return Err(HleError::BoundsViolation(format!(
                    "export name ordinal index {ord_idx} >= NumberOfFunctions {num_functions}"
                )));
            }
            let sym_name_rva = read_u32(bytes, names_off + i * 4)?;
            func_names[ord_idx] = Some(self.read_cstr_at_rva(bytes, sym_name_rva)?);
        }

        let dir_end = dir.virtual_address.saturating_add(dir.size);
        let mut symbols = Vec::with_capacity(num_functions);
        for (idx, name) in func_names.into_iter().enumerate() {
            let rva = read_u32(bytes, funcs_off + idx * 4)?;
            let ordinal = ordinal_base.saturating_add(idx as u32);
            let forwarder = if rva >= dir.virtual_address && rva < dir_end && rva != 0 {
                Some(self.read_cstr_at_rva(bytes, rva)?)
            } else {
                None
            };
            symbols.push(ExportSymbol {
                name,
                ordinal,
                rva,
                forwarder,
            });
        }

        Ok(ExportDirectory {
            dll_name,
            ordinal_base,
            symbols,
        })
    }

    fn parse_imports(&self, bytes: &[u8], dir: DataDirectory) -> HleResult<Vec<ImportModule>> {
        let mut modules = Vec::new();
        let max_descs = (dir.size as usize) / 20;
        if max_descs == 0 {
            return Err(HleError::BoundsViolation(
                "import directory smaller than one 20-byte descriptor".into(),
            ));
        }
        let base_off = self.rva_to_file_offset(bytes, dir.virtual_address, max_descs * 20)?;

        for desc_idx in 0..max_descs {
            let off = base_off + desc_idx * 20;
            let orig_first_thunk = read_u32(bytes, off)?;
            let time_date_stamp = read_u32(bytes, off + 4)?;
            let forwarder_chain = read_u32(bytes, off + 8)?;
            let name_rva = read_u32(bytes, off + 12)?;
            let first_thunk = read_u32(bytes, off + 16)?;

            if orig_first_thunk == 0
                && time_date_stamp == 0
                && forwarder_chain == 0
                && name_rva == 0
                && first_thunk == 0
            {
                break;
            }
            if name_rva == 0 || first_thunk == 0 {
                return Err(HleError::InvalidPe(
                    "import descriptor missing module name or FirstThunk RVA".into(),
                ));
            }

            let module_name = self.read_cstr_at_rva(bytes, name_rva)?;
            let lookup_rva = if orig_first_thunk != 0 {
                orig_first_thunk
            } else {
                first_thunk
            };
            let entries = self.parse_import_thunks(bytes, lookup_rva, first_thunk)?;

            modules.push(ImportModule {
                name: module_name,
                first_thunk_rva: first_thunk,
                entries,
            });
        }

        Ok(modules)
    }

    fn parse_delay_imports(
        &self,
        bytes: &[u8],
        dir: DataDirectory,
    ) -> HleResult<Vec<ImportDescriptor>> {
        const DELAY_DESC_SIZE: usize = 32;
        let max_descs = (dir.size as usize) / DELAY_DESC_SIZE;
        if max_descs == 0 {
            return Err(HleError::BoundsViolation(
                "delay import directory smaller than one 32-byte descriptor".into(),
            ));
        }
        let base_off =
            self.rva_to_file_offset(bytes, dir.virtual_address, max_descs * DELAY_DESC_SIZE)?;

        let mut modules = Vec::new();
        for desc_idx in 0..max_descs {
            let off = base_off + desc_idx * DELAY_DESC_SIZE;
            let gr_attrs = read_u32(bytes, off)?;
            let raw_dll_name = read_u32(bytes, off + 4)?;
            let raw_hmod = read_u32(bytes, off + 8)?;
            let raw_iat = read_u32(bytes, off + 12)?;
            let raw_int = read_u32(bytes, off + 16)?;
            let raw_bound_iat = read_u32(bytes, off + 20)?;
            let raw_unload_iat = read_u32(bytes, off + 24)?;
            let dw_time_stamp = read_u32(bytes, off + 28)?;

            if gr_attrs == 0
                && raw_dll_name == 0
                && raw_hmod == 0
                && raw_iat == 0
                && raw_int == 0
                && raw_bound_iat == 0
                && raw_unload_iat == 0
                && dw_time_stamp == 0
            {
                break;
            }
            if raw_dll_name == 0 || raw_iat == 0 || raw_int == 0 {
                return Err(HleError::InvalidPe(
                    "delay import descriptor missing DLL name, rvaIAT, or rvaINT".into(),
                ));
            }

            let is_rva_based = (gr_attrs & 1) != 0;
            let dll_name_rva = self.delay_field_to_rva(raw_dll_name, is_rva_based, "rvaDLLName")?;
            let iat_rva = self.delay_field_to_rva(raw_iat, is_rva_based, "rvaIAT")?;
            let int_rva = self.delay_field_to_rva(raw_int, is_rva_based, "rvaINT")?;

            let module_name = self.read_cstr_at_rva(bytes, dll_name_rva)?;
            let entries = self.parse_import_thunks(bytes, int_rva, iat_rva)?;

            modules.push(ImportDescriptor {
                name: module_name,
                first_thunk_rva: iat_rva,
                entries,
            });
        }

        Ok(modules)
    }

    fn delay_field_to_rva(&self, raw: u32, is_rva_based: bool, field: &str) -> HleResult<u32> {
        let rva = if is_rva_based {
            raw
        } else {
            let delta = u64::from(raw)
                .checked_sub(self.optional.image_base)
                .ok_or_else(|| {
                    HleError::BoundsViolation(format!(
                        "delay import {field} VA {raw:#x} is below ImageBase {:#x}",
                        self.optional.image_base
                    ))
                })?;
            u32::try_from(delta).map_err(|_| {
                HleError::BoundsViolation(format!(
                    "delay import {field} RVA {delta:#x} overflows u32"
                ))
            })?
        };
        if rva >= self.optional.size_of_image {
            return Err(HleError::BoundsViolation(format!(
                "delay import {field} RVA {rva:#x} >= SizeOfImage ({:#x})",
                self.optional.size_of_image
            )));
        }
        Ok(rva)
    }

    fn parse_import_thunks(
        &self,
        bytes: &[u8],
        lookup_rva: u32,
        first_thunk_rva: u32,
    ) -> HleResult<Vec<ImportEntry>> {
        let mut entries = Vec::new();
        for thunk_idx in 0..MAX_IMPORT_THUNKS {
            let slot_offset_bytes = u32::try_from(thunk_idx * 8)
                .map_err(|_| HleError::BoundsViolation("import thunk offset overflow".into()))?;
            let int_slot_rva = lookup_rva
                .checked_add(slot_offset_bytes)
                .ok_or_else(|| HleError::BoundsViolation("import lookup RVA overflow".into()))?;
            let iat_slot_rva = first_thunk_rva
                .checked_add(slot_offset_bytes)
                .ok_or_else(|| HleError::BoundsViolation("IAT slot RVA overflow".into()))?;

            let thunk_file_off = self.rva_to_file_offset(bytes, int_slot_rva, 8)?;
            let thunk_val = read_u64(bytes, thunk_file_off)?;
            if thunk_val == 0 {
                break;
            }

            validate_rva_range(iat_slot_rva, 8, self.optional.size_of_image, "IAT slot")?;

            let symbol = if (thunk_val & (1u64 << 63)) != 0 {
                ImportSymbol::Ordinal((thunk_val & 0xFFFF) as u16)
            } else {
                if (thunk_val >> 32) != 0 {
                    return Err(HleError::BoundsViolation(format!(
                        "import Hint/Name RVA exceeds 32-bit range: {thunk_val:#x}"
                    )));
                }
                let hint_name_rva = thunk_val as u32;
                let hint_off = self.rva_to_file_offset(bytes, hint_name_rva, 3)?;
                let hint = read_u16(bytes, hint_off)?;
                let name_rva = hint_name_rva
                    .checked_add(2)
                    .ok_or_else(|| HleError::BoundsViolation("import name RVA overflow".into()))?;
                let name = self.read_cstr_at_rva(bytes, name_rva)?;
                ImportSymbol::Name { hint, name }
            };

            entries.push(ImportEntry {
                iat_rva: iat_slot_rva,
                symbol,
            });
        }
        Ok(entries)
    }

    fn parse_exception_directory(
        &self,
        bytes: &[u8],
        dir: DataDirectory,
    ) -> HleResult<Vec<RuntimeFunction>> {
        const RUNTIME_FN_SIZE: usize = 12;
        let dir_size = dir.size as usize;
        if !dir_size.is_multiple_of(RUNTIME_FN_SIZE) {
            return Err(HleError::BoundsViolation(format!(
                "exception directory size {dir_size} is not a multiple of {RUNTIME_FN_SIZE} bytes"
            )));
        }
        let base_off = self.rva_to_file_offset(bytes, dir.virtual_address, dir_size)?;
        let count = dir_size / RUNTIME_FN_SIZE;
        let mut funcs = Vec::with_capacity(count);
        for idx in 0..count {
            let off = base_off + idx * RUNTIME_FN_SIZE;
            let begin_address = read_u32(bytes, off)?;
            let end_address = read_u32(bytes, off + 4)?;
            let unwind_info_address = read_u32(bytes, off + 8)?;
            if begin_address == 0 && end_address == 0 && unwind_info_address == 0 {
                continue;
            }
            if begin_address >= end_address {
                return Err(HleError::BoundsViolation(format!(
                    ".pdata RUNTIME_FUNCTION[{idx}] has begin_address ({begin_address:#x}) >= end_address ({end_address:#x})"
                )));
            }
            if end_address > self.optional.size_of_image {
                return Err(HleError::BoundsViolation(format!(
                    ".pdata RUNTIME_FUNCTION[{idx}] end_address ({end_address:#x}) > SizeOfImage ({:#x})",
                    self.optional.size_of_image
                )));
            }
            if unwind_info_address != 0 && unwind_info_address >= self.optional.size_of_image {
                return Err(HleError::BoundsViolation(format!(
                    ".pdata RUNTIME_FUNCTION[{idx}] unwind_info_address ({unwind_info_address:#x}) >= SizeOfImage ({:#x})",
                    self.optional.size_of_image
                )));
            }
            funcs.push(RuntimeFunction {
                begin_address,
                end_address,
                unwind_info_address,
            });
        }
        Ok(funcs)
    }

    fn parse_relocations(&self, bytes: &[u8], dir: DataDirectory) -> HleResult<Vec<RelocEntry>> {
        let dir_size = dir.size as usize;
        let base_off = self.rva_to_file_offset(bytes, dir.virtual_address, dir_size)?;
        let end_off = base_off + dir_size;

        let mut cursor = base_off;
        let mut entries = Vec::new();
        while cursor < end_off {
            if end_off - cursor < 8 {
                return Err(HleError::RelocationOutOfBounds(
                    "truncated IMAGE_BASE_RELOCATION block header".into(),
                ));
            }
            let page_rva = read_u32(bytes, cursor)?;
            let block_size = read_u32(bytes, cursor + 4)? as usize;
            if block_size < 8 || !block_size.is_multiple_of(2) || cursor + block_size > end_off {
                return Err(HleError::RelocationOutOfBounds(format!(
                    "invalid relocation block size {block_size} at offset {cursor:#x}"
                )));
            }
            let count = (block_size - 8) / 2;
            for idx in 0..count {
                let word = read_u16(bytes, cursor + 8 + idx * 2)?;
                let kind_bits = (word >> 12) as u8;
                let page_off = u32::from(word & 0x0FFF);
                let kind = match kind_bits {
                    IMAGE_REL_BASED_ABSOLUTE => RelocKind::Absolute,
                    IMAGE_REL_BASED_HIGHLOW => RelocKind::HighLow,
                    IMAGE_REL_BASED_DIR64 => RelocKind::Dir64,
                    other => RelocKind::Unsupported(other),
                };
                if kind == RelocKind::Absolute {
                    continue;
                }
                let rva = page_rva.checked_add(page_off).ok_or_else(|| {
                    HleError::RelocationOutOfBounds("relocation RVA overflow".into())
                })?;
                let field_len = match kind {
                    RelocKind::HighLow => 4,
                    RelocKind::Dir64 => 8,
                    RelocKind::Absolute | RelocKind::Unsupported(_) => 1,
                };
                validate_rva_range(rva, field_len, self.optional.size_of_image, "relocation")
                    .map_err(|e| HleError::RelocationOutOfBounds(e.to_string()))?;
                entries.push(RelocEntry { rva, kind });
            }
            cursor += block_size;
        }

        Ok(entries)
    }

    fn parse_tls(&self, bytes: &[u8], dir: DataDirectory) -> HleResult<TlsDirectory64> {
        if dir.size < 40 {
            return Err(HleError::BoundsViolation(
                "TLS directory shorter than 40 bytes".into(),
            ));
        }
        let off = self.rva_to_file_offset(bytes, dir.virtual_address, 40)?;
        Ok(TlsDirectory64 {
            start_address_of_raw_data: read_u64(bytes, off)?,
            end_address_of_raw_data: read_u64(bytes, off + 8)?,
            address_of_index: read_u64(bytes, off + 16)?,
            address_of_callbacks: read_u64(bytes, off + 24)?,
            size_of_zero_fill: read_u32(bytes, off + 32)?,
            characteristics: read_u32(bytes, off + 36)?,
        })
    }
}

fn validate_rva_range(rva: u32, size: u32, image_size: u32, label: &str) -> HleResult<()> {
    let end = rva
        .checked_add(size)
        .ok_or_else(|| HleError::BoundsViolation(format!("{label} RVA + size overflow")))?;
    if end > image_size {
        return Err(HleError::BoundsViolation(format!(
            "{label} range {rva:#x}..{end:#x} exceeds SizeOfImage ({image_size:#x})"
        )));
    }
    Ok(())
}

fn read_u16(bytes: &[u8], offset: usize) -> HleResult<u16> {
    let end = offset
        .checked_add(2)
        .ok_or_else(|| HleError::BoundsViolation("u16 read offset overflow".into()))?;
    let slice = bytes.get(offset..end).ok_or_else(|| {
        HleError::BoundsViolation(format!("u16 read at {offset:#x} out of bounds"))
    })?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32(bytes: &[u8], offset: usize) -> HleResult<u32> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| HleError::BoundsViolation("u32 read offset overflow".into()))?;
    let slice = bytes.get(offset..end).ok_or_else(|| {
        HleError::BoundsViolation(format!("u32 read at {offset:#x} out of bounds"))
    })?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64(bytes: &[u8], offset: usize) -> HleResult<u64> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| HleError::BoundsViolation("u64 read offset overflow".into()))?;
    let slice = bytes.get(offset..end).ok_or_else(|| {
        HleError::BoundsViolation(format!("u64 read at {offset:#x} out of bounds"))
    })?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}
