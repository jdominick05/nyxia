//! Thread-safe kernel object handle table (`HleHandle`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use nyxia_os::HostEvent;
use nyxia_vfs::VfsFileHandle;

use crate::error::{HleError, HleResult};

/// Sentinel Win64 `INVALID_HANDLE_VALUE` (`(HANDLE)-1`).
pub const INVALID_HANDLE_VALUE: u64 = u64::MAX;

/// Opaque 64-bit guest kernel handle managed by [`HandleTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HleHandle(pub u64);

impl HleHandle {
    /// Construct a handle from a raw guest `u64`.
    #[must_use]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// Extract the raw `u64` handle value.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// State associated with an opened read-only [`TitleVfs`](nyxia_vfs::TitleVfs) file handle.
#[derive(Debug, Clone)]
pub struct FileHandleState {
    /// Underlying lock-free VFS file handle.
    pub vfs_handle: VfsFileHandle,
    /// Normalized VFS path used to open the file.
    pub path: String,
    /// Current sequential read cursor in bytes.
    pub cursor: u64,
    /// Uncompressed byte length of the file.
    pub size: u64,
}

/// Kernel object stored behind an [`HleHandle`].
#[derive(Debug)]
pub enum HandleObject {
    /// Read-only virtual filesystem file.
    File(FileHandleState),
    /// Synchronization event primitive.
    Event(Arc<HostEvent>),
}

#[derive(Debug)]
struct HandleTableInner {
    next_id: u64,
    entries: HashMap<u64, HandleObject>,
}

/// Thread-safe handle table mapping [`HleHandle`] IDs to [`HandleObject`] instances.
#[derive(Debug)]
pub struct HandleTable {
    inner: Mutex<HandleTableInner>,
}

impl Default for HandleTable {
    fn default() -> Self {
        Self::new()
    }
}

impl HandleTable {
    /// Create an empty [`HandleTable`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(HandleTableInner {
                next_id: 0x100,
                entries: HashMap::new(),
            }),
        }
    }

    fn alloc_id(inner: &mut HandleTableInner) -> u64 {
        loop {
            let candidate = inner.next_id;
            inner.next_id = inner.next_id.wrapping_add(4);
            if inner.next_id < 0x100 || inner.next_id == INVALID_HANDLE_VALUE {
                inner.next_id = 0x100;
            }
            if candidate != 0
                && candidate != INVALID_HANDLE_VALUE
                && !inner.entries.contains_key(&candidate)
            {
                return candidate;
            }
        }
    }

    /// Insert an opened file object and return its allocated [`HleHandle`].
    pub fn insert_file(&self, state: FileHandleState) -> HleHandle {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let id = Self::alloc_id(&mut guard);
        guard.entries.insert(id, HandleObject::File(state));
        HleHandle(id)
    }

    /// Insert a synchronization event object and return its allocated [`HleHandle`].
    pub fn insert_event(&self, event: Arc<HostEvent>) -> HleHandle {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let id = Self::alloc_id(&mut guard);
        guard.entries.insert(id, HandleObject::Event(event));
        HleHandle(id)
    }

    /// Access a file handle mutably while holding the handle-table lock.
    pub fn with_file_mut<R>(
        &self,
        handle: HleHandle,
        f: impl FnOnce(&mut FileHandleState) -> HleResult<R>,
    ) -> HleResult<R> {
        if handle.0 == 0 || handle.0 == INVALID_HANDLE_VALUE {
            return Err(HleError::InvalidHandle(handle.0));
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match guard.entries.get_mut(&handle.0) {
            Some(HandleObject::File(file)) => f(file),
            _ => Err(HleError::InvalidHandle(handle.0)),
        }
    }

    /// Clone the [`HostEvent`] referenced by `handle`.
    pub fn get_event(&self, handle: HleHandle) -> HleResult<Arc<HostEvent>> {
        if handle.0 == 0 || handle.0 == INVALID_HANDLE_VALUE {
            return Err(HleError::InvalidHandle(handle.0));
        }
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match guard.entries.get(&handle.0) {
            Some(HandleObject::Event(ev)) => Ok(Arc::clone(ev)),
            _ => Err(HleError::InvalidHandle(handle.0)),
        }
    }

    /// Close and remove `handle`, returning [`HleError::InvalidHandle`] if unknown.
    pub fn close(&self, handle: HleHandle) -> HleResult<()> {
        if handle.0 == 0 || handle.0 == INVALID_HANDLE_VALUE {
            return Err(HleError::InvalidHandle(handle.0));
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.entries.remove(&handle.0).is_some() {
            Ok(())
        } else {
            Err(HleError::InvalidHandle(handle.0))
        }
    }

    /// Number of currently open handles.
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .len()
    }

    /// Returns `true` when no handles are currently open.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
