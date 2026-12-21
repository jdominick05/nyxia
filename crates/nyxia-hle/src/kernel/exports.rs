//! Export registration table for built-in Win64 kernel HLE thunks.

use crate::exports::ExportRegistry;

use super::abi;

/// Register all built-in clean-room Win64 kernel HLE thunks under `"kernelbase"`.
pub fn register_kernel_exports(registry: &mut ExportRegistry) {
    let m = "kernelbase";
    registry.register_fn(
        m,
        "CreateFileA",
        abi::win64_create_file_a as *const () as usize,
    );
    registry.register_fn(
        m,
        "CreateFileW",
        abi::win64_create_file_w as *const () as usize,
    );
    registry.register_fn(m, "ReadFile", abi::win64_read_file as *const () as usize);
    registry.register_fn(
        m,
        "SetFilePointerEx",
        abi::win64_set_file_pointer_ex as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetFileSizeEx",
        abi::win64_get_file_size_ex as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetOverlappedResult",
        abi::win64_get_overlapped_result as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetOverlappedResultEx",
        abi::win64_get_overlapped_result_ex as *const () as usize,
    );
    registry.register_fn(
        m,
        "CloseHandle",
        abi::win64_close_handle as *const () as usize,
    );
    registry.register_fn(
        m,
        "VirtualAlloc",
        abi::win64_virtual_alloc as *const () as usize,
    );
    registry.register_fn(
        m,
        "VirtualProtect",
        abi::win64_virtual_protect as *const () as usize,
    );
    registry.register_fn(
        m,
        "VirtualFree",
        abi::win64_virtual_free as *const () as usize,
    );
    registry.register_fn(
        m,
        "QueryPerformanceCounter",
        abi::win64_query_performance_counter as *const () as usize,
    );
    registry.register_fn(
        m,
        "QueryPerformanceFrequency",
        abi::win64_query_performance_frequency as *const () as usize,
    );
    registry.register_fn(m, "Sleep", abi::win64_sleep as *const () as usize);
    registry.register_fn(
        m,
        "CreateEventA",
        abi::win64_create_event_a as *const () as usize,
    );
    registry.register_fn(m, "SetEvent", abi::win64_set_event as *const () as usize);
    registry.register_fn(
        m,
        "ResetEvent",
        abi::win64_reset_event as *const () as usize,
    );
    registry.register_fn(
        m,
        "WaitForSingleObject",
        abi::win64_wait_for_single_object as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetLastError",
        abi::win64_get_last_error as *const () as usize,
    );
    registry.register_fn(
        m,
        "SetLastError",
        abi::win64_set_last_error as *const () as usize,
    );

    // Dynamic loader & TLS
    registry.register_fn(
        m,
        "LoadLibraryA",
        abi::win64_load_library_a as *const () as usize,
    );
    registry.register_fn(
        m,
        "LoadLibraryW",
        abi::win64_load_library_w as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetModuleHandleA",
        abi::win64_get_module_handle_a as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetModuleHandleW",
        abi::win64_get_module_handle_w as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetProcAddress",
        abi::win64_get_proc_address as *const () as usize,
    );
    registry.register_fn(
        m,
        "FreeLibrary",
        abi::win64_free_library as *const () as usize,
    );
    registry.register_fn(m, "TlsAlloc", abi::win64_tls_alloc as *const () as usize);
    registry.register_fn(m, "TlsFree", abi::win64_tls_free as *const () as usize);
    registry.register_fn(
        m,
        "TlsGetValue",
        abi::win64_tls_get_value as *const () as usize,
    );
    registry.register_fn(
        m,
        "TlsSetValue",
        abi::win64_tls_set_value as *const () as usize,
    );

    // Threading & multi-wait
    registry.register_fn(
        m,
        "CreateThread",
        abi::win64_create_thread as *const () as usize,
    );
    registry.register_fn(
        m,
        "ResumeThread",
        abi::win64_resume_thread as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetCurrentThreadId",
        abi::win64_get_current_thread_id as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetCurrentProcessId",
        abi::win64_get_current_process_id as *const () as usize,
    );
    registry.register_fn(
        m,
        "SwitchToThread",
        abi::win64_switch_to_thread as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetExitCodeThread",
        abi::win64_get_exit_code_thread as *const () as usize,
    );
    registry.register_fn(
        m,
        "WaitForMultipleObjects",
        abi::win64_wait_for_multiple_objects as *const () as usize,
    );

    // Synchronization
    registry.register_fn(
        m,
        "InitializeCriticalSection",
        abi::win64_initialize_critical_section as *const () as usize,
    );
    registry.register_fn(
        m,
        "InitializeCriticalSectionAndSpinCount",
        abi::win64_initialize_critical_section_and_spin_count as *const () as usize,
    );
    registry.register_fn(
        m,
        "EnterCriticalSection",
        abi::win64_enter_critical_section as *const () as usize,
    );
    registry.register_fn(
        m,
        "TryEnterCriticalSection",
        abi::win64_try_enter_critical_section as *const () as usize,
    );
    registry.register_fn(
        m,
        "LeaveCriticalSection",
        abi::win64_leave_critical_section as *const () as usize,
    );
    registry.register_fn(
        m,
        "DeleteCriticalSection",
        abi::win64_delete_critical_section as *const () as usize,
    );
    registry.register_fn(
        m,
        "InitializeSRWLock",
        abi::win64_initialize_srw_lock as *const () as usize,
    );
    registry.register_fn(
        m,
        "AcquireSRWLockExclusive",
        abi::win64_acquire_srw_lock_exclusive as *const () as usize,
    );
    registry.register_fn(
        m,
        "ReleaseSRWLockExclusive",
        abi::win64_release_srw_lock_exclusive as *const () as usize,
    );
    registry.register_fn(
        m,
        "AcquireSRWLockShared",
        abi::win64_acquire_srw_lock_shared as *const () as usize,
    );
    registry.register_fn(
        m,
        "ReleaseSRWLockShared",
        abi::win64_release_srw_lock_shared as *const () as usize,
    );
    registry.register_fn(
        m,
        "TryAcquireSRWLockExclusive",
        abi::win64_try_acquire_srw_lock_exclusive as *const () as usize,
    );
    registry.register_fn(
        m,
        "TryAcquireSRWLockShared",
        abi::win64_try_acquire_srw_lock_shared as *const () as usize,
    );
    registry.register_fn(
        m,
        "InitializeConditionVariable",
        abi::win64_initialize_condition_variable as *const () as usize,
    );
    registry.register_fn(
        m,
        "SleepConditionVariableCS",
        abi::win64_sleep_condition_variable_cs as *const () as usize,
    );
    registry.register_fn(
        m,
        "SleepConditionVariableSRW",
        abi::win64_sleep_condition_variable_srw as *const () as usize,
    );
    registry.register_fn(
        m,
        "WakeConditionVariable",
        abi::win64_wake_condition_variable as *const () as usize,
    );
    registry.register_fn(
        m,
        "WakeAllConditionVariable",
        abi::win64_wake_all_condition_variable as *const () as usize,
    );
    registry.register_fn(
        m,
        "CreateSemaphoreA",
        abi::win64_create_semaphore_a as *const () as usize,
    );
    registry.register_fn(
        m,
        "CreateSemaphoreW",
        abi::win64_create_semaphore_w as *const () as usize,
    );
    registry.register_fn(
        m,
        "ReleaseSemaphore",
        abi::win64_release_semaphore as *const () as usize,
    );
    registry.register_fn(
        m,
        "CreateMutexA",
        abi::win64_create_mutex_a as *const () as usize,
    );
    registry.register_fn(
        m,
        "CreateMutexW",
        abi::win64_create_mutex_w as *const () as usize,
    );
    registry.register_fn(
        m,
        "ReleaseMutex",
        abi::win64_release_mutex as *const () as usize,
    );
    registry.register_fn(
        m,
        "WaitOnAddress",
        abi::win64_wait_on_address as *const () as usize,
    );
    registry.register_fn(
        m,
        "WakeByAddressSingle",
        abi::win64_wake_by_address_single as *const () as usize,
    );
    registry.register_fn(
        m,
        "WakeByAddressAll",
        abi::win64_wake_by_address_all as *const () as usize,
    );

    // Heap
    registry.register_fn(
        m,
        "GetProcessHeap",
        abi::win64_get_process_heap as *const () as usize,
    );
    registry.register_fn(
        m,
        "HeapCreate",
        abi::win64_heap_create as *const () as usize,
    );
    registry.register_fn(
        m,
        "HeapDestroy",
        abi::win64_heap_destroy as *const () as usize,
    );
    registry.register_fn(m, "HeapAlloc", abi::win64_heap_alloc as *const () as usize);
    registry.register_fn(
        m,
        "HeapReAlloc",
        abi::win64_heap_realloc as *const () as usize,
    );
    registry.register_fn(m, "HeapFree", abi::win64_heap_free as *const () as usize);
    registry.register_fn(m, "HeapSize", abi::win64_heap_size as *const () as usize);

    // Input (XInput)
    let xi = "xinput1_4";
    registry.register_alias("xinput1_3", xi);
    registry.register_alias("xinput9_1_0", xi);
    registry.register_fn(
        xi,
        "XInputGetState",
        abi::win64_xinput_get_state as *const () as usize,
    );
    registry.register_fn(
        xi,
        "XInputGetCapabilities",
        abi::win64_xinput_get_capabilities as *const () as usize,
    );

    // CRT / Process / Console / String / Exception HLE
    let crt_fns: [(&str, usize); 33] = [
        (
            "GetCommandLineA",
            abi::win64_get_command_line_a as *const () as usize,
        ),
        (
            "GetCommandLineW",
            abi::win64_get_command_line_w as *const () as usize,
        ),
        (
            "GetEnvironmentStringsW",
            abi::win64_get_environment_strings_w as *const () as usize,
        ),
        (
            "FreeEnvironmentStringsW",
            abi::win64_free_environment_strings_w as *const () as usize,
        ),
        (
            "GetStdHandle",
            abi::win64_get_std_handle as *const () as usize,
        ),
        (
            "GetFileType",
            abi::win64_get_file_type as *const () as usize,
        ),
        ("WriteFile", abi::win64_write_file as *const () as usize),
        (
            "WriteConsoleA",
            abi::win64_write_console_a as *const () as usize,
        ),
        (
            "WriteConsoleW",
            abi::win64_write_console_w as *const () as usize,
        ),
        ("ExitProcess", abi::win64_exit_process as *const () as usize),
        (
            "GetModuleFileNameA",
            abi::win64_get_module_file_name_a as *const () as usize,
        ),
        (
            "GetModuleFileNameW",
            abi::win64_get_module_file_name_w as *const () as usize,
        ),
        (
            "GetStartupInfoW",
            abi::win64_get_startup_info_w as *const () as usize,
        ),
        (
            "GetSystemTimeAsFileTime",
            abi::win64_get_system_time_as_file_time as *const () as usize,
        ),
        (
            "IsProcessorFeaturePresent",
            abi::win64_is_processor_feature_present as *const () as usize,
        ),
        (
            "IsDebuggerPresent",
            abi::win64_is_debugger_present as *const () as usize,
        ),
        (
            "SetUnhandledExceptionFilter",
            abi::win64_set_unhandled_exception_filter as *const () as usize,
        ),
        (
            "UnhandledExceptionFilter",
            abi::win64_unhandled_exception_filter as *const () as usize,
        ),
        (
            "EncodePointer",
            abi::win64_encode_pointer as *const () as usize,
        ),
        (
            "DecodePointer",
            abi::win64_decode_pointer as *const () as usize,
        ),
        ("FlsAlloc", abi::win64_fls_alloc as *const () as usize),
        ("FlsFree", abi::win64_fls_free as *const () as usize),
        (
            "FlsGetValue",
            abi::win64_fls_get_value as *const () as usize,
        ),
        (
            "FlsSetValue",
            abi::win64_fls_set_value as *const () as usize,
        ),
        (
            "InitializeSListHead",
            abi::win64_initialize_slist_head as *const () as usize,
        ),
        ("GetACP", abi::win64_get_acp as *const () as usize),
        ("GetCPInfo", abi::win64_get_cp_info as *const () as usize),
        (
            "MultiByteToWideChar",
            abi::win64_multi_byte_to_wide_char as *const () as usize,
        ),
        (
            "WideCharToMultiByte",
            abi::win64_wide_char_to_multi_byte as *const () as usize,
        ),
        (
            "OutputDebugStringA",
            abi::win64_output_debug_string_a as *const () as usize,
        ),
        (
            "OutputDebugStringW",
            abi::win64_output_debug_string_w as *const () as usize,
        ),
        (
            "GetTickCount64",
            abi::win64_get_tick_count64 as *const () as usize,
        ),
        ("LocalFree", abi::win64_local_free as *const () as usize),
    ];
    for (name, addr) in crt_fns {
        registry.register_fn(m, name, addr);
    }

    // Additional Win64 kernel / exception-unwinding / CRT-startup exports
    let extra_kernel_fns: [(&str, usize); 10] = [
        (
            "GetCurrentProcess",
            abi::win64_get_current_process as *const () as usize,
        ),
        (
            "GetModuleHandleExA",
            abi::win64_get_module_handle_ex_a as *const () as usize,
        ),
        (
            "GetModuleHandleExW",
            abi::win64_get_module_handle_ex_w as *const () as usize,
        ),
        (
            "InitializeCriticalSectionEx",
            abi::win64_initialize_critical_section_ex as *const () as usize,
        ),
        (
            "TerminateProcess",
            abi::win64_terminate_process as *const () as usize,
        ),
        (
            "RtlCaptureContext",
            abi::win64_rtl_capture_context as *const () as usize,
        ),
        (
            "RtlLookupFunctionEntry",
            abi::win64_rtl_lookup_function_entry as *const () as usize,
        ),
        (
            "RtlVirtualUnwind",
            abi::win64_rtl_virtual_unwind as *const () as usize,
        ),
        (
            "RtlAddFunctionTable",
            abi::win64_rtl_add_function_table as *const () as usize,
        ),
        (
            "RtlDeleteFunctionTable",
            abi::win64_rtl_delete_function_table as *const () as usize,
        ),
    ];
    for (name, addr) in extra_kernel_fns {
        registry.register_fn(m, name, addr);
        if name.starts_with("Rtl") {
            registry.register_fn("ntdll", name, addr);
        }
    }

    // Clean-room UCRT / VCRuntime exports (`ucrtbase`, `vcruntime140`, `vcruntime140_1`, `msvcp140`)
    let ucrt_fns: [(&str, usize); 33] = [
        ("_initterm", abi::win64_crt_initterm as *const () as usize),
        (
            "_initterm_e",
            abi::win64_crt_initterm_e as *const () as usize,
        ),
        ("_crt_atexit", abi::win64_crt_atexit as *const () as usize),
        (
            "_configure_narrow_argv",
            abi::win64_crt_configure_narrow_argv as *const () as usize,
        ),
        (
            "_configure_wide_argv",
            abi::win64_crt_configure_wide_argv as *const () as usize,
        ),
        (
            "_initialize_narrow_environment",
            abi::win64_crt_initialize_narrow_environment as *const () as usize,
        ),
        (
            "_initialize_wide_environment",
            abi::win64_crt_initialize_wide_environment as *const () as usize,
        ),
        ("__p___argc", abi::win64_crt_p_argc as *const () as usize),
        ("__p___argv", abi::win64_crt_p_argv as *const () as usize),
        ("__p___wargv", abi::win64_crt_p_wargv as *const () as usize),
        (
            "_set_app_type",
            abi::win64_crt_set_app_type as *const () as usize,
        ),
        ("_set_fmode", abi::win64_crt_set_fmode as *const () as usize),
        ("memcpy", abi::win64_crt_memcpy as *const () as usize),
        ("memmove", abi::win64_crt_memmove as *const () as usize),
        ("memset", abi::win64_crt_memset as *const () as usize),
        ("memcmp", abi::win64_crt_memcmp as *const () as usize),
        ("strlen", abi::win64_crt_strlen as *const () as usize),
        ("malloc", abi::win64_crt_malloc as *const () as usize),
        ("calloc", abi::win64_crt_calloc as *const () as usize),
        ("realloc", abi::win64_crt_realloc as *const () as usize),
        ("free", abi::win64_crt_free as *const () as usize),
        (
            "__C_specific_handler",
            abi::win64_crt_c_specific_handler as *const () as usize,
        ),
        ("_cexit", abi::win64_crt_cexit as *const () as usize),
        ("_exit", abi::win64_exit_process as *const () as usize),
        ("exit", abi::win64_exit_process as *const () as usize),
        (
            "_register_onexit_function",
            abi::win64_crt_register_onexit_function as *const () as usize,
        ),
        (
            "_initialize_onexit_table",
            abi::win64_crt_initialize_onexit_table as *const () as usize,
        ),
        (
            "_seh_filter_exe",
            abi::win64_crt_seh_filter as *const () as usize,
        ),
        (
            "_seh_filter_dll",
            abi::win64_crt_seh_filter as *const () as usize,
        ),
        (
            "_get_initial_narrow_environment",
            abi::win64_crt_get_initial_narrow_environment as *const () as usize,
        ),
        (
            "_get_initial_wide_environment",
            abi::win64_crt_get_initial_wide_environment as *const () as usize,
        ),
        ("abort", abi::win64_crt_abort as *const () as usize),
        ("terminate", abi::win64_crt_abort as *const () as usize),
    ];
    for (name, addr) in ucrt_fns {
        registry.register_fn("ucrtbase", name, addr);
        registry.register_fn("vcruntime140", name, addr);
    }

    // Virtual shell32.dll
    registry.register_fn(
        "shell32",
        "CommandLineToArgvW",
        abi::win64_command_line_to_argv_w as *const () as usize,
    );

    // Virtual headless user32.dll
    crate::user32::register_user32_exports(registry);

    // Expanded Win32 kernelbase, advapi32, bcrypt, and ole32 exports
    crate::win32_extra::register_win32_extra_exports(registry);
    crate::threadpool::register_threadpool_exports(registry);
    crate::winrt::register_winrt_exports(registry);
    crate::etw_crypt::register_etw_crypt_exports(registry);

    // Expanded UCRT / ISO C exports
    crate::ucrt::register_ucrt_exports(registry);

    // Xbox GDK / XAudio2 / DirectStorage / GameCore
    crate::gdk::register_gdk_exports(registry);
    crate::gamecore::register_gamecore_exports(registry);

    // Offline-safe Winsock2, WinHTTP, Media Foundation, and Xbox Audio/DSP
    crate::winsock::register_winsock_exports(registry);
    crate::winhttp::register_winhttp_exports(registry);
    crate::media::register_media_exports(registry);
    crate::audio_dsp::register_audio_dsp_exports(registry);
}
