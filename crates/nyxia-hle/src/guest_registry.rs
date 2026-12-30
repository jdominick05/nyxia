//! Registry values that the host gives to the guest from a file.
//!
//! Nothing is loaded by default, and every registry query then ends in
//! `ERROR_FILE_NOT_FOUND`, except for the one value that tells a Series S (see
//! [`crate::console_model`]). A file has one value per line, UTF-8:
//!
//! ```text
//! # comment
//! key path|value name|type|data
//! ```
//!
//! The key path starts with `HKLM`, `HKCU`, `HKCR`, `HKU` or the long name of one of them. An
//! empty value name is the default value of the key. Types are `REG_SZ` (text), `REG_DWORD` and
//! `REG_QWORD` (decimal or `0x` hex) and `REG_BINARY` (hex bytes, spaces allowed). Key paths and
//! value names ignore case.
//!
//! The calls follow the public Win32 documentation of `RegOpenKeyEx`, `RegQueryValueEx` and
//! `RegGetValue`.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::console_model::{ConsoleModel, active_console_model};
use crate::kernel::{ERROR_FILE_NOT_FOUND, ERROR_INVALID_PARAMETER, ERROR_SUCCESS};

const ERROR_MORE_DATA: u32 = 234;
const ERROR_UNSUPPORTED_TYPE: u32 = 1630;

const REG_SZ: u32 = 1;
const REG_BINARY: u32 = 3;
const REG_DWORD: u32 = 4;
const REG_QWORD: u32 = 11;

const RRF_RT_REG_SZ: u32 = 0x02;
const RRF_RT_REG_BINARY: u32 = 0x08;
const RRF_RT_REG_DWORD: u32 = 0x10;
const RRF_RT_REG_QWORD: u32 = 0x40;
const RRF_RT_ANY: u32 = 0xFFFF;
const RRF_ZEROONFAILURE: u32 = 0x2000_0000;

/// First handle given out for a key below a predefined root.
const FIRST_HANDLE: usize = 0x5247_0001;

/// The longest name the registry allows, in characters.
const MAX_NAME: usize = 16_383;

#[derive(Debug, Clone, PartialEq, Eq)]
enum Data {
    Text(String),
    Bytes(Vec<u8>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Value {
    kind: u32,
    data: Data,
}

impl Value {
    /// The bytes a query returns: text with its terminator, in UTF-16 or ANSI.
    fn bytes(&self, wide: bool) -> Vec<u8> {
        match &self.data {
            Data::Bytes(bytes) => bytes.clone(),
            Data::Text(text) if wide => text
                .encode_utf16()
                .chain([0])
                .flat_map(u16::to_le_bytes)
                .collect(),
            Data::Text(text) => text
                .chars()
                .map(|c| if c.is_ascii() { c as u8 } else { b'?' })
                .chain([0])
                .collect(),
        }
    }
}

/// Where a query writes its answer. Each pointer may be null.
#[derive(Clone, Copy)]
pub(crate) struct Answer {
    pub(crate) kind: *mut u32,
    pub(crate) data: *mut u8,
    pub(crate) size: *mut u32,
}

impl Answer {
    /// Write `bytes` as `RegQueryValueEx` does.
    ///
    /// # Safety
    ///
    /// Each non-null pointer is writable, and `data` holds at least `*size` bytes.
    unsafe fn write(self, kind: u32, bytes: &[u8]) -> u32 {
        if !self.data.is_null() && self.size.is_null() {
            return ERROR_INVALID_PARAMETER;
        }
        // SAFETY: the caller's contract.
        unsafe {
            if !self.kind.is_null() {
                self.kind.write_unaligned(kind);
            }
            if self.size.is_null() {
                return ERROR_SUCCESS;
            }
            let room = self.size.read_unaligned() as usize;
            self.size.write_unaligned(bytes.len() as u32);
            if self.data.is_null() {
                return ERROR_SUCCESS;
            }
            if room < bytes.len() {
                return ERROR_MORE_DATA;
            }
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data, bytes.len());
        }
        ERROR_SUCCESS
    }

    /// Clear the caller's buffer after a failed `RegGetValue` that asked for it.
    ///
    /// # Safety
    ///
    /// As for [`Answer::write`], with `room` the size the caller passed in.
    unsafe fn zero(self, room: usize) {
        if !self.data.is_null() {
            // SAFETY: the caller's contract.
            unsafe { std::ptr::write_bytes(self.data, 0, room) };
        }
    }
}

#[derive(Default)]
struct Registry {
    /// Keyed by lower-case key path and value name.
    values: HashMap<(String, String), Value>,
    open: HashMap<usize, String>,
    handles: usize,
    /// Value queries that the file answered.
    answered: u64,
    /// Value queries and key opens that found nothing.
    not_found: u64,
}

/// The short name of a predefined root handle. The handle may be sign-extended.
fn root_of(handle: usize) -> Option<&'static str> {
    if !matches!(handle as u64 >> 32, 0 | 0xFFFF_FFFF) {
        return None;
    }
    match handle as u32 {
        0x8000_0000 => Some("hkcr"),
        0x8000_0001 => Some("hkcu"),
        0x8000_0002 => Some("hklm"),
        0x8000_0003 => Some("hku"),
        _ => None,
    }
}

/// Lower-case path without empty parts, with `parent` in front.
fn join(parent: &str, sub_key: &str) -> String {
    let mut path = parent.to_string();
    for part in sub_key.split('\\').filter(|p| !p.is_empty()) {
        if !path.is_empty() {
            path.push('\\');
        }
        path.push_str(&part.to_lowercase());
    }
    path
}

fn parse_number(text: &str) -> Option<u64> {
    match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None => text.parse().ok(),
    }
}

fn parse_hex_bytes(text: &str) -> Option<Vec<u8>> {
    let digits: Vec<u32> = text
        .chars()
        .filter(|c| !c.is_whitespace())
        .map(|c| c.to_digit(16))
        .collect::<Option<_>>()?;
    (digits.len() % 2 == 0).then(|| {
        digits
            .chunks_exact(2)
            .map(|pair| (pair[0] * 16 + pair[1]) as u8)
            .collect()
    })
}

fn parse_line(line: &str) -> Option<((String, String), Value)> {
    let mut fields = line.splitn(4, '|');
    let (path, name, kind, data) = (
        fields.next()?.trim(),
        fields.next()?.trim(),
        fields.next()?.trim(),
        fields.next()?.trim(),
    );
    let (root, sub_key) = path.split_once('\\').unwrap_or((path, ""));
    let root = match root.to_ascii_uppercase().as_str() {
        "HKCR" | "HKEY_CLASSES_ROOT" => "hkcr",
        "HKCU" | "HKEY_CURRENT_USER" => "hkcu",
        "HKLM" | "HKEY_LOCAL_MACHINE" => "hklm",
        "HKU" | "HKEY_USERS" => "hku",
        _ => return None,
    };
    let value = match kind.to_ascii_uppercase().as_str() {
        "REG_SZ" => Value {
            kind: REG_SZ,
            data: Data::Text(data.to_string()),
        },
        "REG_DWORD" => Value {
            kind: REG_DWORD,
            data: Data::Bytes(
                u32::try_from(parse_number(data)?)
                    .ok()?
                    .to_le_bytes()
                    .to_vec(),
            ),
        },
        "REG_QWORD" => Value {
            kind: REG_QWORD,
            data: Data::Bytes(parse_number(data)?.to_le_bytes().to_vec()),
        },
        "REG_BINARY" => Value {
            kind: REG_BINARY,
            data: Data::Bytes(parse_hex_bytes(data)?),
        },
        _ => return None,
    };
    Some(((join(root, sub_key), name.to_lowercase()), value))
}

/// Key path and value name, in lower case.
type Place = (String, String);

/// The value that tells a Series S, and its place. Series X has nothing there.
fn series_s_value() -> &'static (Place, Value) {
    static VALUE: OnceLock<(Place, Value)> = OnceLock::new();
    VALUE.get_or_init(|| {
        parse_line(ConsoleModel::SERIES_S_REGISTRY_LINE).expect("a line of the known form")
    })
}

impl Registry {
    /// Every place that has a value for the title that asks: the session's console model decides
    /// about its own value, whatever a file says.
    fn places(&self, model: ConsoleModel) -> impl Iterator<Item = &Place> {
        let (console, _) = series_s_value();
        let told = model == ConsoleModel::SeriesS;
        self.values
            .keys()
            .filter(move |place| *place != console)
            .chain(told.then_some(console))
    }

    fn is_empty(&self, model: ConsoleModel) -> bool {
        self.places(model).next().is_none()
    }

    fn value_at(&self, place: &Place, model: ConsoleModel) -> Option<Value> {
        let (console, value) = series_s_value();
        if place == console {
            return (model == ConsoleModel::SeriesS).then(|| value.clone());
        }
        self.values.get(place).cloned()
    }

    /// Replace the values with those in `text`. Returns the numbers of the lines that were not
    /// understood.
    fn load(&mut self, text: &str) -> Vec<usize> {
        self.values.clear();
        let mut skipped = Vec::new();
        for (index, line) in text.lines().enumerate() {
            let line = line.trim_start_matches('\u{feff}').trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            match parse_line(line) {
                Some((place, value)) => {
                    self.values.insert(place, value);
                }
                None => skipped.push(index + 1),
            }
        }
        skipped
    }

    fn path_of(&self, handle: usize) -> Option<String> {
        root_of(handle)
            .map(str::to_string)
            .or_else(|| self.open.get(&handle).cloned())
    }

    /// Open `sub_key` below `handle`. A key exists when a value is in it or below it.
    fn open_key(
        &mut self,
        model: ConsoleModel,
        handle: usize,
        sub_key: &str,
    ) -> Result<usize, u32> {
        if self.is_empty(model) {
            return Err(ERROR_FILE_NOT_FOUND);
        }
        if root_of(handle).is_some() && sub_key.is_empty() {
            return Ok(handle);
        }
        let found = self.path_of(handle).map(|parent| join(&parent, sub_key));
        let found = found.filter(|path| {
            self.places(model).any(|(key, _)| {
                key.strip_prefix(path.as_str())
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with('\\'))
            })
        });
        let Some(path) = found else {
            self.count(false);
            return Err(ERROR_FILE_NOT_FOUND);
        };
        let opened = FIRST_HANDLE + self.handles;
        self.handles += 1;
        self.open.insert(opened, path);
        Ok(opened)
    }

    fn close_key(&mut self, handle: usize) {
        self.open.remove(&handle);
    }

    fn find(
        &mut self,
        model: ConsoleModel,
        handle: usize,
        sub_key: &str,
        name: &str,
    ) -> Option<Value> {
        if self.is_empty(model) {
            return None;
        }
        let value = self.path_of(handle).and_then(|parent| {
            self.value_at(&(join(&parent, sub_key), name.to_lowercase()), model)
        });
        self.count(value.is_some());
        value
    }

    /// `RegQueryValueEx`.
    ///
    /// # Safety
    ///
    /// As for [`Answer::write`].
    unsafe fn query(
        &mut self,
        model: ConsoleModel,
        handle: usize,
        name: &str,
        wide: bool,
        answer: Answer,
    ) -> u32 {
        match self.find(model, handle, "", name) {
            // SAFETY: the caller's contract.
            Some(value) => unsafe { answer.write(value.kind, &value.bytes(wide)) },
            None => ERROR_FILE_NOT_FOUND,
        }
    }

    /// `RegGetValue`, which also restricts the types the caller accepts.
    ///
    /// # Safety
    ///
    /// As for [`Answer::write`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn get(
        &mut self,
        model: ConsoleModel,
        handle: usize,
        sub_key: &str,
        name: &str,
        flags: u32,
        wide: bool,
        answer: Answer,
    ) -> u32 {
        let allowed = flags & RRF_RT_ANY;
        if allowed == 0 {
            return ERROR_INVALID_PARAMETER;
        }
        let room = if answer.size.is_null() {
            0
        } else {
            // SAFETY: the caller's contract.
            unsafe { answer.size.read_unaligned() as usize }
        };
        let status = match self.find(model, handle, sub_key, name) {
            None => ERROR_FILE_NOT_FOUND,
            Some(value) => {
                let bytes = value.bytes(wide);
                let bit = match value.kind {
                    REG_SZ => RRF_RT_REG_SZ,
                    REG_BINARY => RRF_RT_REG_BINARY,
                    REG_DWORD => RRF_RT_REG_DWORD,
                    _ => RRF_RT_REG_QWORD,
                };
                // Asking for a 32-bit or 64-bit number takes binary data of that size only.
                let size_wanted = match allowed {
                    a if a == RRF_RT_REG_BINARY | RRF_RT_REG_DWORD => Some(4),
                    a if a == RRF_RT_REG_BINARY | RRF_RT_REG_QWORD => Some(8),
                    _ => None,
                };
                if allowed & bit == 0 || size_wanted.is_some_and(|size| size != bytes.len()) {
                    ERROR_UNSUPPORTED_TYPE
                } else {
                    // SAFETY: the caller's contract.
                    unsafe { answer.write(value.kind, &bytes) }
                }
            }
        };
        if status != ERROR_SUCCESS && flags & RRF_ZEROONFAILURE != 0 {
            // SAFETY: the caller's contract.
            unsafe { answer.zero(room) };
        }
        status
    }

    /// Count a query and report the totals now and then. No key or value names.
    fn count(&mut self, answered: bool) {
        if answered {
            self.answered += 1;
        } else {
            self.not_found += 1;
        }
        let total = self.answered + self.not_found;
        if (answered && self.answered <= 8) || total.is_power_of_two() {
            eprintln!(
                "[nyxia-registry] queries answered={} not_found={}",
                self.answered, self.not_found
            );
        }
    }
}

fn registry() -> MutexGuard<'static, Registry> {
    static REGISTRY: OnceLock<Mutex<Registry>> = OnceLock::new();
    REGISTRY
        .get_or_init(|| Mutex::new(Registry::default()))
        .lock()
        .unwrap_or_else(|p| p.into_inner())
}

/// Give the guest the registry values in the file at `path`, replacing any given before.
/// Lines that are not understood are skipped and named by number only.
///
/// # Errors
///
/// The file cannot be read as UTF-8 text.
pub fn load_guest_registry(path: &Path) -> std::io::Result<()> {
    let text = std::fs::read_to_string(path)?;
    let mut registry = registry();
    let skipped = registry.load(&text);
    eprintln!(
        "[nyxia-registry] loaded values={} skipped_lines={skipped:?}",
        registry.values.len()
    );
    Ok(())
}

/// A NUL-terminated guest string, UTF-16 or ANSI. A null pointer is an empty string.
///
/// # Safety
///
/// A non-null `text` points to a NUL-terminated string of the given width.
pub(crate) unsafe fn guest_string(text: *const u8, wide: bool) -> String {
    if text.is_null() {
        return String::new();
    }
    if wide {
        let text = text.cast::<u16>();
        let units: Vec<u16> = (0..MAX_NAME)
            // SAFETY: the string is read up to its terminator only.
            .map(|i| unsafe { text.add(i).read_unaligned() })
            .take_while(|&u| u != 0)
            .collect();
        String::from_utf16_lossy(&units)
    } else {
        (0..MAX_NAME)
            // SAFETY: the string is read up to its terminator only.
            .map(|i| unsafe { text.add(i).read() })
            .take_while(|&b| b != 0)
            .map(char::from)
            .collect()
    }
}

pub(crate) fn open_key(handle: usize, sub_key: &str) -> Result<usize, u32> {
    registry().open_key(active_console_model(), handle, sub_key)
}

pub(crate) fn close_key(handle: usize) {
    registry().close_key(handle);
}

/// # Safety
///
/// As for [`Answer::write`].
pub(crate) unsafe fn query(handle: usize, name: &str, wide: bool, answer: Answer) -> u32 {
    // SAFETY: the caller's contract.
    unsafe { registry().query(active_console_model(), handle, name, wide, answer) }
}

/// # Safety
///
/// As for [`Answer::write`].
pub(crate) unsafe fn get(
    handle: usize,
    sub_key: &str,
    name: &str,
    flags: u32,
    wide: bool,
    answer: Answer,
) -> u32 {
    // SAFETY: the caller's contract.
    unsafe {
        registry().get(
            active_console_model(),
            handle,
            sub_key,
            name,
            flags,
            wide,
            answer,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HKLM: usize = 0xFFFF_FFFF_8000_0002;
    const HKCU: usize = 0x8000_0001;
    const SERIES_X: ConsoleModel = ConsoleModel::SeriesX;

    const FILE: &str = "# invented values\n\
        \n\
        HKLM\\Software\\Nyxia Test\\Sample|Number|REG_DWORD|0x1234\n\
        HKEY_LOCAL_MACHINE\\Software\\Nyxia Test\\Sample|Big|REG_QWORD|5000000000\n\
        HKLM\\Software\\Nyxia Test\\Sample|Name|REG_SZ|ab|c\n\
        HKLM\\Software\\Nyxia Test\\Sample|Blob|REG_BINARY|01 0a FF\n\
        HKCU\\Software\\Nyxia Test||REG_SZ|default\n";

    fn loaded() -> Registry {
        let mut registry = Registry::default();
        assert_eq!(registry.load(FILE), Vec::<usize>::new());
        registry
    }

    /// Status, type, size and the bytes written, for a buffer of `room` bytes.
    fn query(registry: &mut Registry, key: usize, name: &str, room: usize) -> (u32, u32, Vec<u8>) {
        let (mut kind, mut size, mut data) = (0u32, room as u32, vec![0xEEu8; room]);
        let answer = Answer {
            kind: &mut kind,
            data: data.as_mut_ptr(),
            size: &mut size,
        };
        // SAFETY: the buffer holds `size` bytes.
        let status = unsafe { registry.query(SERIES_X, key, name, false, answer) };
        data.truncate(room.min(size as usize));
        (status, kind, data)
    }

    fn sample(registry: &mut Registry) -> usize {
        registry
            .open_key(SERIES_X, HKLM, "software\\NYXIA TEST\\sample")
            .expect("key")
    }

    #[test]
    fn without_a_file_every_call_finds_nothing_and_nothing_is_counted() {
        let mut registry = Registry::default();
        assert_eq!(
            registry.open_key(SERIES_X, HKLM, ""),
            Err(ERROR_FILE_NOT_FOUND)
        );
        assert_eq!(
            registry.open_key(SERIES_X, HKLM, "Software"),
            Err(ERROR_FILE_NOT_FOUND)
        );
        assert_eq!(
            query(&mut registry, HKLM, "Number", 8).0,
            ERROR_FILE_NOT_FOUND
        );
        assert_eq!((registry.answered, registry.not_found), (0, 0));
    }

    #[test]
    fn no_file_changes_the_value_that_tells_the_console_model() {
        let ((key, name), value) = series_s_value();
        let key = key.strip_prefix("hklm\\").expect("below HKLM");
        let line = ConsoleModel::SERIES_S_REGISTRY_LINE;
        for file in [line.to_string(), line.replace("0x60", "0x1")] {
            let mut registry = Registry::default();
            assert!(registry.load(&file).is_empty());
            assert_eq!(
                registry.open_key(SERIES_X, HKLM, key),
                Err(ERROR_FILE_NOT_FOUND)
            );
            assert_eq!(registry.find(SERIES_X, HKLM, key, name), None);
            let series_s = ConsoleModel::SeriesS;
            assert!(registry.open_key(series_s, HKLM, key).is_ok());
            assert_eq!(
                registry.find(series_s, HKLM, key, name).as_ref(),
                Some(value)
            );
        }
    }

    #[test]
    fn values_of_each_type_are_returned_from_an_opened_key() {
        let mut registry = loaded();
        let key = sample(&mut registry);
        assert_eq!(
            query(&mut registry, key, "NUMBER", 16),
            (ERROR_SUCCESS, REG_DWORD, 0x1234u32.to_le_bytes().to_vec())
        );
        assert_eq!(
            query(&mut registry, key, "big", 8),
            (
                ERROR_SUCCESS,
                REG_QWORD,
                5_000_000_000u64.to_le_bytes().to_vec()
            )
        );
        assert_eq!(
            query(&mut registry, key, "Name", 16),
            (ERROR_SUCCESS, REG_SZ, b"ab|c\0".to_vec())
        );
        assert_eq!(
            query(&mut registry, key, "Blob", 3),
            (ERROR_SUCCESS, REG_BINARY, vec![1, 10, 255])
        );
        assert_eq!(
            query(&mut registry, key, "Missing", 8).0,
            ERROR_FILE_NOT_FOUND
        );
        assert_eq!((registry.answered, registry.not_found), (4, 1));
    }

    #[test]
    fn keys_open_step_by_step_and_close() {
        let mut registry = loaded();
        let software = registry
            .open_key(SERIES_X, HKLM, "Software")
            .expect("parent key");
        let key = registry
            .open_key(SERIES_X, software, "Nyxia Test\\Sample")
            .expect("key");
        assert_eq!(query(&mut registry, key, "Number", 4).0, ERROR_SUCCESS);
        // A part of a name is not a key.
        assert!(registry.open_key(SERIES_X, HKLM, "Soft").is_err());
        assert!(
            registry
                .open_key(SERIES_X, HKCU, "Software\\Nyxia Test\\Sample")
                .is_err()
        );
        assert_eq!(registry.open_key(SERIES_X, HKCU, ""), Ok(HKCU));
        let user = registry
            .open_key(SERIES_X, HKCU, "Software\\Nyxia Test")
            .expect("key");
        assert_eq!(query(&mut registry, user, "", 16).2, b"default\0");
        registry.close_key(key);
        assert_eq!(
            query(&mut registry, key, "Number", 4).0,
            ERROR_FILE_NOT_FOUND
        );
    }

    #[test]
    fn sizes_and_null_pointers_follow_reg_query_value_ex() {
        let mut registry = loaded();
        let key = sample(&mut registry);
        let (status, kind, written) = query(&mut registry, key, "Number", 2);
        assert_eq!((status, kind), (ERROR_MORE_DATA, REG_DWORD));
        assert_eq!(written, [0xEE, 0xEE], "a small buffer is left alone");

        let mut size = 0u32;
        let null = Answer {
            kind: std::ptr::null_mut(),
            data: std::ptr::null_mut(),
            size: &mut size,
        };
        // SAFETY: only `size` is written.
        assert_eq!(
            unsafe { registry.query(SERIES_X, key, "Name", true, null) },
            ERROR_SUCCESS
        );
        assert_eq!(size, 10, "four characters and the terminator, in UTF-16");

        let mut byte = 0u8;
        let no_size = Answer {
            kind: std::ptr::null_mut(),
            data: &mut byte,
            size: std::ptr::null_mut(),
        };
        // SAFETY: nothing is written without a size.
        assert_eq!(
            unsafe { registry.query(SERIES_X, key, "Number", false, no_size) },
            ERROR_INVALID_PARAMETER
        );
    }

    #[test]
    fn reg_get_value_refuses_types_that_were_not_asked_for() {
        let mut registry = loaded();
        let sub = "Software\\Nyxia Test\\Sample";
        let mut get = |name: &str, flags: u32| {
            let (mut size, mut data) = (16u32, [0xEEu8; 16]);
            let answer = Answer {
                kind: std::ptr::null_mut(),
                data: data.as_mut_ptr(),
                size: &mut size,
            };
            // SAFETY: the buffer holds `size` bytes.
            let status = unsafe { registry.get(SERIES_X, HKLM, sub, name, flags, false, answer) };
            (status, data[0])
        };
        let dword = RRF_RT_REG_BINARY | RRF_RT_REG_DWORD;
        assert_eq!(get("Number", dword), (ERROR_SUCCESS, 0x34));
        assert_eq!(get("Name", dword), (ERROR_UNSUPPORTED_TYPE, 0xEE));
        assert_eq!(get("Blob", dword).0, ERROR_UNSUPPORTED_TYPE, "three bytes");
        assert_eq!(get("Blob", RRF_RT_REG_BINARY), (ERROR_SUCCESS, 1));
        assert_eq!(
            get("Name", RRF_RT_REG_DWORD | RRF_ZEROONFAILURE),
            (ERROR_UNSUPPORTED_TYPE, 0)
        );
        assert_eq!(get("Number", 0).0, ERROR_INVALID_PARAMETER);
    }

    #[test]
    fn lines_that_are_not_understood_are_reported_by_number() {
        let mut registry = Registry::default();
        let text = "HKLM\\A|n|REG_DWORD|1\n\
            HKLM\\A|n|REG_DWORD|0x100000000\n\
            HKXX\\A|n|REG_SZ|x\n\
            HKLM\\A|n|REG_NONE|x\n\
            HKLM\\A|n|REG_BINARY|abc\n\
            only two|fields\n";
        assert_eq!(registry.load(text), [2, 3, 4, 5, 6]);
        assert_eq!(registry.values.len(), 1);
    }

    #[test]
    fn guest_strings_are_read_in_either_width() {
        let wide: Vec<u16> = "Sample\0".encode_utf16().collect();
        // SAFETY: both strings are NUL-terminated.
        unsafe {
            assert_eq!(guest_string(wide.as_ptr().cast(), true), "Sample");
            assert_eq!(guest_string(b"Sample\0".as_ptr(), false), "Sample");
            assert_eq!(guest_string(std::ptr::null(), true), "");
        }
    }
}
