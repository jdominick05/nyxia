use crate::exports::ExportRegistry;

use super::com_registry::{
    win64_bcrypt_close_algorithm_provider, win64_bcrypt_gen_random,
    win64_bcrypt_open_algorithm_provider, win64_co_create_guid, win64_co_create_instance,
    win64_co_initialize_ex, win64_co_task_mem_free, win64_co_uninitialize,
    win64_prop_variant_clear, win64_reg_close_key, win64_reg_get_value_a, win64_reg_get_value_w,
    win64_reg_open_key_a, win64_reg_open_key_ex_a, win64_reg_open_key_ex_w, win64_reg_open_key_w,
    win64_reg_query_value_ex_a, win64_reg_query_value_ex_w, win64_string_from_guid2,
};
use super::console_except::{
    win64_add_vectored_exception_handler, win64_debug_break, win64_get_console_screen_buffer_info,
    win64_get_console_window, win64_raise_exception, win64_raise_fail_fast_exception,
    win64_remove_vectored_exception_handler, win64_rtl_capture_stack_back_trace,
    win64_rtl_pc_to_file_header, win64_rtl_unwind, win64_rtl_unwind_ex,
};
use super::fs::{
    win64_copy_file2, win64_create_directory_w, win64_create_file2, win64_create_hard_link_w,
    win64_create_symbolic_link_w, win64_delete_file_w, win64_duplicate_handle, win64_find_close,
    win64_find_first_file_ex_w, win64_find_first_file_w, win64_find_next_file_w,
    win64_flush_file_buffers, win64_get_disk_free_space_ex_w, win64_get_file_attributes_a,
    win64_get_file_attributes_ex_w, win64_get_file_attributes_w,
    win64_get_file_information_by_handle, win64_get_file_time, win64_get_temp_path_w,
    win64_global_free, win64_local_alloc, win64_move_file_ex_w, win64_remove_directory_w,
    win64_set_end_of_file, win64_set_file_attributes_w, win64_set_file_pointer,
    win64_set_file_time,
};
use super::locale::{
    win64_compare_string_ex, win64_disable_thread_library_calls, win64_find_resource_ex_w,
    win64_format_message_a, win64_format_message_w, win64_get_date_format_ex,
    win64_get_locale_info_ex, win64_get_string_type_ex_w, win64_get_string_type_w,
    win64_get_time_format_ex, win64_get_user_default_geo_name, win64_get_user_default_locale_name,
    win64_get_user_default_ui_language, win64_lc_map_string_ex, win64_load_resource,
    win64_locale_name_to_lcid, win64_lstrcmp_w, win64_lstrcmpi_w, win64_lstrlen_w,
};
use super::process::{
    win64_create_event_ex_w, win64_create_remote_thread_ex,
    win64_delete_proc_thread_attribute_list, win64_flush_process_write_buffers,
    win64_get_current_thread, win64_get_current_thread_stack_limits,
    win64_get_environment_variable_a, win64_get_environment_variable_w, win64_get_process_id,
    win64_get_system_directory_w, win64_get_system_time_adjustment, win64_get_thread_priority,
    win64_get_tick_count, win64_get_windows_directory_w, win64_init_once_execute_once,
    win64_initialize_proc_thread_attribute_list, win64_load_library_ex_a, win64_load_library_ex_w,
    win64_open_thread, win64_register_app_notification, win64_set_environment_variable_a,
    win64_set_named_pipe_handle_state, win64_set_process_priority_boost, win64_set_thread_priority,
    win64_suspend_thread, win64_unregister_app_notification, win64_update_proc_thread_attribute,
    win64_wait_for_multiple_objects_ex, win64_wait_named_pipe_w, win64_wer_register_file,
};
use super::processor::{
    win64_get_active_processor_count, win64_get_active_processor_group_count,
    win64_get_current_processor_number, win64_get_current_processor_number_ex,
    win64_get_logical_processor_information, win64_get_logical_processor_information_ex,
    win64_get_native_system_info, win64_get_process_affinity_mask, win64_get_system_info,
    win64_get_thread_group_affinity, win64_get_thread_ideal_processor_ex,
    win64_set_process_affinity_mask, win64_set_thread_affinity_mask,
    win64_set_thread_group_affinity, win64_set_thread_ideal_processor,
    win64_set_thread_ideal_processor_ex,
};
use super::time_memory::{
    win64_create_event_w, win64_create_semaphore_ex_w, win64_file_time_to_local_file_time,
    win64_file_time_to_system_time, win64_get_system_time,
    win64_get_system_time_precise_as_file_time, win64_global_memory_status_ex,
    win64_interlocked_flush_slist, win64_interlocked_pop_entry_slist,
    win64_interlocked_push_entry_slist, win64_query_depth_slist, win64_system_time_to_file_time,
    win64_virtual_query_ex, win64_wait_for_single_object_ex,
};

/// Register additional `kernelbase`/`kernel32`, `ole32`, `advapi32`, and `bcrypt` exports.
pub fn register_win32_extra_exports(registry: &mut ExportRegistry) {
    let m = "kernelbase";
    let kernel_fns: [(&str, usize); 56] = [
        (
            "SetProcessPriorityBoost",
            win64_set_process_priority_boost as *const () as usize,
        ),
        ("GetProcessId", win64_get_process_id as *const () as usize),
        (
            "GetThreadPriority",
            win64_get_thread_priority as *const () as usize,
        ),
        ("OpenThread", win64_open_thread as *const () as usize),
        (
            "SetThreadPriority",
            win64_set_thread_priority as *const () as usize,
        ),
        ("SuspendThread", win64_suspend_thread as *const () as usize),
        (
            "LoadLibraryExA",
            win64_load_library_ex_a as *const () as usize,
        ),
        (
            "LoadLibraryExW",
            win64_load_library_ex_w as *const () as usize,
        ),
        (
            "GetSystemDirectoryW",
            win64_get_system_directory_w as *const () as usize,
        ),
        (
            "GetWindowsDirectoryW",
            win64_get_windows_directory_w as *const () as usize,
        ),
        (
            "CreateDirectoryW",
            win64_create_directory_w as *const () as usize,
        ),
        ("DeleteFileW", win64_delete_file_w as *const () as usize),
        (
            "FileTimeToLocalFileTime",
            win64_file_time_to_local_file_time as *const () as usize,
        ),
        ("FindClose", win64_find_close as *const () as usize),
        (
            "FindFirstFileW",
            win64_find_first_file_w as *const () as usize,
        ),
        (
            "FindNextFileW",
            win64_find_next_file_w as *const () as usize,
        ),
        (
            "FlushFileBuffers",
            win64_flush_file_buffers as *const () as usize,
        ),
        (
            "GetDiskFreeSpaceExW",
            win64_get_disk_free_space_ex_w as *const () as usize,
        ),
        (
            "GetFileAttributesA",
            win64_get_file_attributes_a as *const () as usize,
        ),
        (
            "GetFileAttributesExW",
            win64_get_file_attributes_ex_w as *const () as usize,
        ),
        (
            "GetFileAttributesW",
            win64_get_file_attributes_w as *const () as usize,
        ),
        ("GetFileTime", win64_get_file_time as *const () as usize),
        (
            "LocalFileTimeToFileTime",
            win64_file_time_to_local_file_time as *const () as usize,
        ),
        (
            "RemoveDirectoryW",
            win64_remove_directory_w as *const () as usize,
        ),
        ("SetEndOfFile", win64_set_end_of_file as *const () as usize),
        (
            "SetFileAttributesW",
            win64_set_file_attributes_w as *const () as usize,
        ),
        ("SetFileTime", win64_set_file_time as *const () as usize),
        ("MoveFileExW", win64_move_file_ex_w as *const () as usize),
        (
            "GetUserDefaultGeoName",
            win64_get_user_default_geo_name as *const () as usize,
        ),
        (
            "VirtualQueryEx",
            win64_virtual_query_ex as *const () as usize,
        ),
        (
            "FormatMessageA",
            win64_format_message_a as *const () as usize,
        ),
        (
            "GetUserDefaultLocaleName",
            win64_get_user_default_locale_name as *const () as usize,
        ),
        (
            "LocaleNameToLCID",
            win64_locale_name_to_lcid as *const () as usize,
        ),
        ("CreateEventW", win64_create_event_w as *const () as usize),
        (
            "CreateSemaphoreExW",
            win64_create_semaphore_ex_w as *const () as usize,
        ),
        (
            "WaitForSingleObjectEx",
            win64_wait_for_single_object_ex as *const () as usize,
        ),
        (
            "RegisterAppStateChangeNotification",
            win64_register_app_notification as *const () as usize,
        ),
        (
            "UnregisterAppStateChangeNotification",
            win64_unregister_app_notification as *const () as usize,
        ),
        (
            "RegisterAppConstrainedChangeNotification",
            win64_register_app_notification as *const () as usize,
        ),
        (
            "UnregisterAppConstrainedChangeNotification",
            win64_unregister_app_notification as *const () as usize,
        ),
        (
            "GetCurrentThreadStackLimits",
            win64_get_current_thread_stack_limits as *const () as usize,
        ),
        (
            "GetThreadGroupAffinity",
            win64_get_thread_group_affinity as *const () as usize,
        ),
        (
            "SetThreadGroupAffinity",
            win64_set_thread_group_affinity as *const () as usize,
        ),
        ("GetLocalTime", win64_get_system_time as *const () as usize),
        (
            "GetLogicalProcessorInformation",
            win64_get_logical_processor_information as *const () as usize,
        ),
        ("GetSystemTime", win64_get_system_time as *const () as usize),
        (
            "GlobalMemoryStatusEx",
            win64_global_memory_status_ex as *const () as usize,
        ),
        (
            "WerRegisterFile",
            win64_wer_register_file as *const () as usize,
        ),
        (
            "FileTimeToSystemTime",
            win64_file_time_to_system_time as *const () as usize,
        ),
        (
            "SystemTimeToFileTime",
            win64_system_time_to_file_time as *const () as usize,
        ),
        (
            "GetSystemTimePreciseAsFileTime",
            win64_get_system_time_precise_as_file_time as *const () as usize,
        ),
        ("lstrcmpW", win64_lstrcmp_w as *const () as usize),
        (
            "SetNamedPipeHandleState",
            win64_set_named_pipe_handle_state as *const () as usize,
        ),
        (
            "WaitNamedPipeW",
            win64_wait_named_pipe_w as *const () as usize,
        ),
        (
            "GetDateFormatEx",
            win64_get_date_format_ex as *const () as usize,
        ),
        (
            "GetTimeFormatEx",
            win64_get_time_format_ex as *const () as usize,
        ),
    ];
    for (name, addr) in kernel_fns {
        registry.register_fn(m, name, addr);
    }

    let m6j_kernel_fns: [(&str, usize); 67] = [
        // Console / Debug / Exceptions (11)
        (
            "GetConsoleScreenBufferInfo",
            win64_get_console_screen_buffer_info as *const () as usize,
        ),
        (
            "GetConsoleWindow",
            win64_get_console_window as *const () as usize,
        ),
        ("DebugBreak", win64_debug_break as *const () as usize),
        (
            "RaiseException",
            win64_raise_exception as *const () as usize,
        ),
        (
            "AddVectoredExceptionHandler",
            win64_add_vectored_exception_handler as *const () as usize,
        ),
        (
            "RemoveVectoredExceptionHandler",
            win64_remove_vectored_exception_handler as *const () as usize,
        ),
        (
            "RaiseFailFastException",
            win64_raise_fail_fast_exception as *const () as usize,
        ),
        (
            "RtlCaptureStackBackTrace",
            win64_rtl_capture_stack_back_trace as *const () as usize,
        ),
        (
            "RtlPcToFileHeader",
            win64_rtl_pc_to_file_header as *const () as usize,
        ),
        ("RtlUnwind", win64_rtl_unwind as *const () as usize),
        ("RtlUnwindEx", win64_rtl_unwind_ex as *const () as usize),
        // Files / Handles / Heap (11)
        (
            "FindFirstFileExW",
            win64_find_first_file_ex_w as *const () as usize,
        ),
        (
            "GetFileInformationByHandle",
            win64_get_file_information_by_handle as *const () as usize,
        ),
        ("CreateFile2", win64_create_file2 as *const () as usize),
        ("GetTempPathW", win64_get_temp_path_w as *const () as usize),
        ("CopyFile2", win64_copy_file2 as *const () as usize),
        (
            "CreateHardLinkW",
            win64_create_hard_link_w as *const () as usize,
        ),
        (
            "CreateSymbolicLinkW",
            win64_create_symbolic_link_w as *const () as usize,
        ),
        (
            "SetFilePointer",
            win64_set_file_pointer as *const () as usize,
        ),
        (
            "DuplicateHandle",
            win64_duplicate_handle as *const () as usize,
        ),
        ("LocalAlloc", win64_local_alloc as *const () as usize),
        ("GlobalFree", win64_global_free as *const () as usize),
        // Interlocked SList (4)
        (
            "InterlockedPushEntrySList",
            win64_interlocked_push_entry_slist as *const () as usize,
        ),
        (
            "InterlockedPopEntrySList",
            win64_interlocked_pop_entry_slist as *const () as usize,
        ),
        (
            "InterlockedFlushSList",
            win64_interlocked_flush_slist as *const () as usize,
        ),
        (
            "QueryDepthSList",
            win64_query_depth_slist as *const () as usize,
        ),
        // Loader / Resources / Locale / Strings (12)
        (
            "DisableThreadLibraryCalls",
            win64_disable_thread_library_calls as *const () as usize,
        ),
        (
            "FindResourceExW",
            win64_find_resource_ex_w as *const () as usize,
        ),
        ("LoadResource", win64_load_resource as *const () as usize),
        (
            "FormatMessageW",
            win64_format_message_w as *const () as usize,
        ),
        (
            "GetLocaleInfoEx",
            win64_get_locale_info_ex as *const () as usize,
        ),
        (
            "LCMapStringEx",
            win64_lc_map_string_ex as *const () as usize,
        ),
        (
            "GetUserDefaultUILanguage",
            win64_get_user_default_ui_language as *const () as usize,
        ),
        (
            "CompareStringEx",
            win64_compare_string_ex as *const () as usize,
        ),
        (
            "GetStringTypeW",
            win64_get_string_type_w as *const () as usize,
        ),
        (
            "GetStringTypeExW",
            win64_get_string_type_ex_w as *const () as usize,
        ),
        ("lstrcmpiW", win64_lstrcmpi_w as *const () as usize),
        ("lstrlenW", win64_lstrlen_w as *const () as usize),
        // Process / Env / Sync / SysInfo (18)
        (
            "GetEnvironmentVariableA",
            win64_get_environment_variable_a as *const () as usize,
        ),
        (
            "GetEnvironmentVariableW",
            win64_get_environment_variable_w as *const () as usize,
        ),
        (
            "SetEnvironmentVariableA",
            win64_set_environment_variable_a as *const () as usize,
        ),
        (
            "CreateRemoteThreadEx",
            win64_create_remote_thread_ex as *const () as usize,
        ),
        (
            "InitializeProcThreadAttributeList",
            win64_initialize_proc_thread_attribute_list as *const () as usize,
        ),
        (
            "UpdateProcThreadAttribute",
            win64_update_proc_thread_attribute as *const () as usize,
        ),
        (
            "DeleteProcThreadAttributeList",
            win64_delete_proc_thread_attribute_list as *const () as usize,
        ),
        (
            "FlushProcessWriteBuffers",
            win64_flush_process_write_buffers as *const () as usize,
        ),
        (
            "GetCurrentThread",
            win64_get_current_thread as *const () as usize,
        ),
        (
            "SetThreadIdealProcessorEx",
            win64_set_thread_ideal_processor_ex as *const () as usize,
        ),
        (
            "SetThreadAffinityMask",
            win64_set_thread_affinity_mask as *const () as usize,
        ),
        (
            "CreateEventExW",
            win64_create_event_ex_w as *const () as usize,
        ),
        (
            "WaitForMultipleObjectsEx",
            win64_wait_for_multiple_objects_ex as *const () as usize,
        ),
        (
            "InitOnceExecuteOnce",
            win64_init_once_execute_once as *const () as usize,
        ),
        (
            "GetLogicalProcessorInformationEx",
            win64_get_logical_processor_information_ex as *const () as usize,
        ),
        (
            "GetSystemTimeAdjustment",
            win64_get_system_time_adjustment as *const () as usize,
        ),
        ("GetTickCount", win64_get_tick_count as *const () as usize),
        (
            "GetNativeSystemInfo",
            win64_get_native_system_info as *const () as usize,
        ),
        ("GetSystemInfo", win64_get_system_info as *const () as usize),
        (
            "GetActiveProcessorCount",
            win64_get_active_processor_count as *const () as usize,
        ),
        (
            "GetMaximumProcessorCount",
            win64_get_active_processor_count as *const () as usize,
        ),
        (
            "GetActiveProcessorGroupCount",
            win64_get_active_processor_group_count as *const () as usize,
        ),
        (
            "GetMaximumProcessorGroupCount",
            win64_get_active_processor_group_count as *const () as usize,
        ),
        (
            "GetCurrentProcessorNumber",
            win64_get_current_processor_number as *const () as usize,
        ),
        (
            "GetCurrentProcessorNumberEx",
            win64_get_current_processor_number_ex as *const () as usize,
        ),
        (
            "GetProcessAffinityMask",
            win64_get_process_affinity_mask as *const () as usize,
        ),
        (
            "SetProcessAffinityMask",
            win64_set_process_affinity_mask as *const () as usize,
        ),
        (
            "SetThreadIdealProcessor",
            win64_set_thread_ideal_processor as *const () as usize,
        ),
        (
            "GetThreadIdealProcessorEx",
            win64_get_thread_ideal_processor_ex as *const () as usize,
        ),
    ];
    for (name, addr) in m6j_kernel_fns {
        registry.register_fn(m, name, addr);
    }

    // COM exports (registered on kernelbase, ole32, and combase)
    let com_fns: [(&str, usize); 7] = [
        ("CoCreateGuid", win64_co_create_guid as *const () as usize),
        (
            "CoCreateInstance",
            win64_co_create_instance as *const () as usize,
        ),
        (
            "CoInitializeEx",
            win64_co_initialize_ex as *const () as usize,
        ),
        (
            "CoTaskMemFree",
            win64_co_task_mem_free as *const () as usize,
        ),
        (
            "CoUninitialize",
            win64_co_uninitialize as *const () as usize,
        ),
        (
            "PropVariantClear",
            win64_prop_variant_clear as *const () as usize,
        ),
        (
            "StringFromGUID2",
            win64_string_from_guid2 as *const () as usize,
        ),
    ];
    for (name, addr) in com_fns {
        registry.register_fn(m, name, addr);
        registry.register_fn("ole32", name, addr);
        registry.register_fn("combase", name, addr);
    }

    // advapi32.dll & kernelbase.dll registry exports
    let reg_fns: [(&str, usize); 9] = [
        ("RegOpenKeyW", win64_reg_open_key_w as *const () as usize),
        ("RegOpenKeyA", win64_reg_open_key_a as *const () as usize),
        (
            "RegOpenKeyExW",
            win64_reg_open_key_ex_w as *const () as usize,
        ),
        (
            "RegOpenKeyExA",
            win64_reg_open_key_ex_a as *const () as usize,
        ),
        (
            "RegQueryValueExW",
            win64_reg_query_value_ex_w as *const () as usize,
        ),
        (
            "RegQueryValueExA",
            win64_reg_query_value_ex_a as *const () as usize,
        ),
        ("RegGetValueW", win64_reg_get_value_w as *const () as usize),
        ("RegGetValueA", win64_reg_get_value_a as *const () as usize),
        ("RegCloseKey", win64_reg_close_key as *const () as usize),
    ];
    for (name, addr) in reg_fns {
        registry.register_fn("advapi32", name, addr);
        registry.register_fn("kernelbase", name, addr);
    }

    // bcrypt.dll
    registry.register_fn(
        "bcrypt",
        "BCryptOpenAlgorithmProvider",
        win64_bcrypt_open_algorithm_provider as *const () as usize,
    );
    registry.register_fn(
        "bcrypt",
        "BCryptGenRandom",
        win64_bcrypt_gen_random as *const () as usize,
    );
    registry.register_fn(
        "bcrypt",
        "BCryptCloseAlgorithmProvider",
        win64_bcrypt_close_algorithm_provider as *const () as usize,
    );
}
