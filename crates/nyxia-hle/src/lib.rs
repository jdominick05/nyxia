//! Clean-room PE32+ (AMD64) loader and Win64/kernel HLE over `nyxia-os` and `nyxia-vfs`.

pub mod error;
pub mod exports;
pub mod handles;
pub mod kernel;
pub mod loader;
pub mod pe;

pub use error::{HleError, HleResult};
pub use exports::{ExportKey, ExportRegistry, normalize_module_name};
pub use handles::{FileHandleState, HandleObject, HandleTable, HleHandle, INVALID_HANDLE_VALUE};
pub use kernel::{KernelContext, KernelGuard, register_kernel_exports, translate_guest_path};
pub use loader::{LoadOptions, LoadedImage, PeLoader};
pub use pe::{
    CoffHeader, DataDirectory, ExportDirectory, ExportSymbol, ImportEntry, ImportModule,
    ImportSymbol, OptionalHeader64, PeImage, RelocEntry, RelocKind, SectionHeader, TlsDirectory64,
};
