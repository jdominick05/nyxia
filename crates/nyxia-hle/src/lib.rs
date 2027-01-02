//! Clean-room PE32+ (AMD64) loader and Win64/kernel HLE over `nyxia-os` and `nyxia-vfs`.

#[macro_use]
mod guest_abi;

pub mod audio_dsp;
pub mod audit;
pub mod bcpack;
pub mod console_model;
pub mod dstorage;
pub mod error;
pub mod etw_crypt;
pub mod exception_dispatch;
pub mod exports;
pub mod gamecore;
pub mod gdk;
pub mod guest_cpu;
pub mod guest_registry;
pub mod handles;
pub mod heap;
pub mod kernel;
pub mod loader;
pub mod media;
pub mod modules;
pub mod pe;
pub mod seh;
pub mod threadpool;
pub mod tls;
pub mod tls_bridge;
pub mod ucrt;
pub mod user32;
pub mod wasapi;
pub mod win32_extra;
pub mod winhttp;
pub mod winrt;
pub mod winsock;
pub mod xaudio2;

pub use audio_dsp::register_audio_dsp_exports;
pub use audit::{
    DllImportAudit, ImportedSymbolAudit, PeImportAudit, SymbolAuditStatus, VfsImportAudit,
    audit_pe_imports, audit_pe_imports_with_registry, audit_vfs_imports,
};
pub use error::{HleError, HleResult, may_invoke_guest_callback, require_x86_64_guest_execution};
pub use etw_crypt::register_etw_crypt_exports;
pub use exception_dispatch::{
    EXCEPTION_ACCESS_VIOLATION, EXCEPTION_BREAKPOINT, EXCEPTION_CONTINUE_EXECUTION,
    EXCEPTION_CONTINUE_SEARCH, EXCEPTION_EXECUTE_HANDLER, EXCEPTION_ILLEGAL_INSTRUCTION,
    EXCEPTION_INT_DIVIDE_BY_ZERO, EXCEPTION_MAXIMUM_PARAMETERS, EXCEPTION_NONCONTINUABLE,
    EXCEPTION_PRIV_INSTRUCTION, EXCEPTION_SINGLE_STEP, EXCEPTION_STACK_OVERFLOW, ExceptionPointers,
    ExceptionRecord, HostExceptionDispatchGuard, MAX_VEH_HANDLERS, Win64ContextPrefix,
    clear_all_veh_slots, clear_veh_handlers_in_range, dispatch_synthetic_raise_exception,
    dispatch_unhandled_exception_filter, dispatch_vectored_exception,
    register_vectored_exception_handler, unregister_vectored_exception_handler,
};
pub use exports::{ExportKey, ExportRegistry, normalize_module_name};
pub use gamecore::{
    GuestLogicalExtent, GuestLogicalExtentSource, XMemTitleHookAllocOutcome,
    XMemVirtualAllocStatsSnapshot, query_xmem_logical_extent, register_gamecore_exports,
    xmem_alloc_guest, xmem_alloc_through_title_hooks, xmem_free_guest, xmem_virtual_alloc_stats,
};
pub use gdk::{
    DEFAULT_USER_GAMERTAG, DEFAULT_USER_LOCAL_ID, DEFAULT_USER_XUID, GameSaveBlobSummary,
    GameSaveBrowseError, GameSaveContainerSummary, GameSaveExportError, GameSaveInventory,
    GameSavePartitionSummary, GameSaveRootGuard, ImportConflictPolicy, LOOSE_EXPORT_FORMAT,
    LOOSE_EXPORT_MANIFEST_FILENAME, LOOSE_EXPORT_SCHEMA_VERSION, LocalUserProfile,
    LooseExportSummary, LooseImportSummary, MAX_USER_GAMERTAG_BYTES, XGAMESAVE_DEFAULT_QUOTA_BYTES,
    browse_gamesave_root, clear_gamesave_root, delete_gamesave_container, enter_gamesave_root,
    export_loose_saves, import_loose_saves, local_user_profile, register_gdk_exports,
    sanitize_user_gamertag, set_local_user_profile,
};
pub use handles::{
    FileHandleState, HandleObject, HandleTable, HleHandle, INVALID_HANDLE_VALUE, ThreadHandleState,
    WaitableHandle,
};
pub use heap::{HEAP_ALIGNMENT, HEAP_ZERO_MEMORY, HeapManager};
pub use kernel::{
    GUEST_VA_LIMIT_40BIT, GpuHeapAllocation, GuestEntryOutcome, GuestGpuHeapAllocator,
    KernelContext, KernelGuard, RebarEligibilityMode, UnhandledExceptionFilterState,
    VirtualAllocationInfo, VirtualAllocationOrigin, VirtualMemoryBusy, XInputCapabilities,
    XInputGamepad, XInputState, XInputVibration, active_unhandled_exception_filter_state,
    register_kernel_exports, run_guest_entry_catching_faults, translate_guest_path,
};
pub use kernel::{GuestMemoryLedger, GuestMemoryLedgerSnapshot, detached_guest_memory_snapshot};
pub use loader::{LoadOptions, LoadedImage, PeLoader};
pub use media::register_media_exports;
pub use modules::{
    BootOptions, DllInitOrder, LaunchPlan, LiveBootSession, ModuleManager, ModuleMetadata,
    PlannedModule, compute_dll_main_init_order, dry_run_load_plan_from_vfs,
};
pub use pe::{
    CoffHeader, DataDirectory, ExportDirectory, ExportSymbol, IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT,
    IMAGE_FILE_DLL, ImportDescriptor, ImportEntry, ImportModule, ImportSymbol, OptionalHeader64,
    PeImage, RelocEntry, RelocKind, RuntimeFunction, SectionHeader, TlsDirectory64,
};
pub use seh::{
    MAX_LOCK_FREE_MODULE_SPANS, RegisteredModuleSpan, SehRegistrationGuard,
    lookup_module_base_for_pc,
};
pub use threadpool::register_threadpool_exports;
pub use tls::{
    DEFAULT_TLS_CAPACITY, DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH, DLL_THREAD_ATTACH,
    DLL_THREAD_DETACH, GUEST_STATIC_TLS_BASE_INDEX, GuestStaticTlsGuard, StaticTlsTemplate,
    TLS_OUT_OF_INDEXES, TlsManager,
};
pub mod trace;
pub use trace::{
    clear_hle_trace, diag_elapsed_ms, hle_trace_stderr_enabled, init_diag_clock, recent_hle_calls,
    record_hle_call, set_hle_trace_stderr,
};
pub use ucrt::register_ucrt_exports;
pub use user32::{MSG, POINT, RECT, VirtualWindowManager, WNDCLASSEXW, register_user32_exports};
pub use win32_extra::register_win32_extra_exports;
pub use winhttp::register_winhttp_exports;
pub use winrt::register_winrt_exports;
pub use winsock::register_winsock_exports;
