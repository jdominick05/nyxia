//! Additional clean-room Win32 `kernelbase`/`kernel32`, `advapi32`, `bcrypt`, and `ole32` HLE exports.

mod com_registry;
mod common;
mod console_except;
mod exports;
mod fs;
mod locale;
mod process;
mod processor;
mod time_memory;

#[cfg(test)]
pub(crate) use self::com_registry::win64_co_create_instance;
pub use self::common::{
    FILETIME, GROUP_AFFINITY, GUID, MEMORYSTATUSEX, SYSTEMTIME, WIN32_FILE_ATTRIBUTE_DATA,
    WIN32_FIND_DATAW,
};
pub use self::console_except::{CONSOLE_SCREEN_BUFFER_INFO, COORD, SMALL_RECT};
pub use self::exports::register_win32_extra_exports;
pub use self::fs::BY_HANDLE_FILE_INFORMATION;
pub use self::processor::{PROCESSOR_NUMBER, SYSTEM_INFO};
pub use self::time_memory::{SListEntry, SListHeader};
