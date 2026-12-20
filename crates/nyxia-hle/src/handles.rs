//! Thread-safe kernel object handle table (`HleHandle`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, TryLockError};

use nyxia_os::{HostEvent, HostMutex, HostSemaphore, HostThreadHandle};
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
///
/// Stored behind an `Arc` in [`HandleObject::File`] so [`HandleTable`] only clones the
/// reference under its global mutex and releases that mutex before backing VFS I/O runs.
#[derive(Debug)]
pub struct FileHandleState {
    /// Underlying lock-free VFS file handle.
    pub vfs_handle: VfsFileHandle,
    /// Normalized VFS path used to open the file.
    pub path: String,
    /// Sequential read cursor in bytes, protected by a per-file mutex (shared across
    /// `DuplicateHandle` via `Arc<FileHandleState>`).
    ///
    /// Positioned (`OVERLAPPED`) reads bypass this mutex and call
    /// [`TitleVfs::read_at`](nyxia_vfs::TitleVfs::read_at) concurrently.
    cursor: Mutex<u64>,
    /// Uncompressed byte length of the file.
    pub size: u64,
}

impl FileHandleState {
    /// Construct a new open file handle state positioned at byte offset `0`.
    #[must_use]
    pub fn new(vfs_handle: VfsFileHandle, path: String) -> Self {
        let size = vfs_handle.size();
        Self {
            vfs_handle,
            path,
            cursor: Mutex::new(0),
            size,
        }
    }

    /// Return the current sequential read cursor offset in bytes.
    #[must_use]
    pub fn cursor(&self) -> u64 {
        *self.cursor.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Execute `f` with exclusive access to this file description's sequential cursor.
    ///
    /// Callers must not acquire [`HandleTable`]'s lock while inside `f`.
    pub fn with_cursor_mut<R>(&self, f: impl FnOnce(&mut u64) -> HleResult<R>) -> HleResult<R> {
        let mut guard = self.cursor.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut guard)
    }
}

/// Runtime state for a guest thread handle created via `CreateThread`.
#[derive(Debug)]
pub struct ThreadHandleState {
    /// Platform-neutral thread ID (`HostThreadHandle::id()`).
    pub thread_id: AtomicU64,
    /// Exit code returned by the thread entry function.
    pub exit_code: AtomicU32,
    /// Whether the thread has finished executing.
    pub finished: AtomicBool,
    /// Manual-reset event signaled upon thread exit (used for waits).
    pub done_event: Arc<HostEvent>,
    /// Optional start gate for `CREATE_SUSPENDED` threads.
    pub start_gate: Option<Arc<HostEvent>>,
    /// Current suspension count (`0` when running/resumed).
    pub suspend_count: Mutex<u32>,
    /// Underlying OS thread join handle.
    pub join_handle: Mutex<Option<HostThreadHandle>>,
}

impl ThreadHandleState {
    /// Return the OS/host thread ID as a 32-bit guest thread ID.
    #[must_use]
    pub fn guest_thread_id(&self) -> u32 {
        self.thread_id.load(Ordering::Acquire) as u32
    }

    /// Return `true` once the guest thread has finished.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.finished.load(Ordering::Acquire)
    }

    /// Return the exit code if finished, or `None` if still active.
    #[must_use]
    pub fn exit_code(&self) -> Option<u32> {
        if self.is_finished() {
            Some(self.exit_code.load(Ordering::Acquire))
        } else {
            None
        }
    }
}

/// Owned reference to a waitable kernel object extracted from [`HandleTable`].
#[derive(Debug, Clone)]
pub enum WaitableHandle {
    /// Synchronization event.
    Event(Arc<HostEvent>),
    /// Counting semaphore.
    Semaphore(Arc<HostSemaphore>),
    /// Recursive owner-tracked mutex.
    Mutex(Arc<HostMutex>),
    /// Spawned guest thread (waits on `done_event`).
    Thread(Arc<ThreadHandleState>),
}

/// Kernel object stored behind an [`HleHandle`].
#[derive(Debug)]
pub enum HandleObject {
    /// Read-only virtual filesystem file.
    File(Arc<FileHandleState>),
    /// Synchronization event primitive.
    Event(Arc<HostEvent>),
    /// Counting semaphore primitive.
    Semaphore(Arc<HostSemaphore>),
    /// Recursive mutex primitive.
    Mutex(Arc<HostMutex>),
    /// Spawned guest thread.
    Thread(Arc<ThreadHandleState>),
}

#[derive(Debug)]
struct HandleTableInner {
    next_id: u64,
    entries: HashMap<u64, HandleObject>,
}

/// Maximum number of pending thread handle values included in a [`ThreadSummary`].
pub const THREAD_SUMMARY_PENDING_HANDLE_LIMIT: usize = 16;

/// Non-blocking snapshot of guest thread handles in a [`HandleTable`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ThreadSummary {
    /// Total guest threads registered via `CreateThread` (monotonic atomic counter).
    pub created: u64,
    /// Open handle entries whose object is `HandleObject::Thread`.
    pub open_thread_handles: usize,
    /// Open, not finished, suspend count == 0.
    pub running: usize,
    /// Open, not finished, suspend count > 0.
    pub suspended: usize,
    /// Open and finished (`finished == true`).
    pub exited: usize,
    /// Open, not finished, suspend-count mutex contended (state not read).
    pub unknown: usize,
    /// True when `HandleTable`'s own mutex `try_lock` failed; all counts except
    /// `created` are then placeholders (zero) and `pending_handles` is empty.
    pub table_contended: bool,
    /// Up to `THREAD_SUMMARY_PENDING_HANDLE_LIMIT` open thread handle raw ids, sorted ascending.
    pub pending_handles: Vec<u64>,
}

/// Thread-safe handle table mapping [`HleHandle`] IDs to [`HandleObject`] instances.
#[derive(Debug)]
pub struct HandleTable {
    inner: Mutex<HandleTableInner>,
    threads_created: AtomicU64,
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
            threads_created: AtomicU64::new(0),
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
    pub fn insert_file(&self, state: Arc<FileHandleState>) -> HleHandle {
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

    /// Insert a counting semaphore object and return its allocated [`HleHandle`].
    pub fn insert_semaphore(&self, semaphore: Arc<HostSemaphore>) -> HleHandle {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let id = Self::alloc_id(&mut guard);
        guard.entries.insert(id, HandleObject::Semaphore(semaphore));
        HleHandle(id)
    }

    /// Insert a mutex object and return its allocated [`HleHandle`].
    pub fn insert_mutex(&self, mutex: Arc<HostMutex>) -> HleHandle {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let id = Self::alloc_id(&mut guard);
        guard.entries.insert(id, HandleObject::Mutex(mutex));
        HleHandle(id)
    }

    /// Insert a spawned thread object and return its allocated [`HleHandle`].
    pub fn insert_thread(&self, thread: Arc<ThreadHandleState>) -> HleHandle {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let id = Self::alloc_id(&mut guard);
        guard.entries.insert(id, HandleObject::Thread(thread));
        self.threads_created.fetch_add(1, Ordering::Relaxed);
        HleHandle(id)
    }

    /// Clone the [`FileHandleState`] referenced by `handle` without holding the table lock during I/O.
    pub fn get_file(&self, handle: HleHandle) -> HleResult<Arc<FileHandleState>> {
        if handle.0 == 0 || handle.0 == INVALID_HANDLE_VALUE {
            return Err(HleError::InvalidHandle(handle.0));
        }
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match guard.entries.get(&handle.0) {
            Some(HandleObject::File(file)) => Ok(Arc::clone(file)),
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

    /// Clone the [`HostSemaphore`] referenced by `handle`.
    pub fn get_semaphore(&self, handle: HleHandle) -> HleResult<Arc<HostSemaphore>> {
        if handle.0 == 0 || handle.0 == INVALID_HANDLE_VALUE {
            return Err(HleError::InvalidHandle(handle.0));
        }
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match guard.entries.get(&handle.0) {
            Some(HandleObject::Semaphore(sem)) => Ok(Arc::clone(sem)),
            _ => Err(HleError::InvalidHandle(handle.0)),
        }
    }

    /// Clone the [`HostMutex`] referenced by `handle`.
    pub fn get_mutex(&self, handle: HleHandle) -> HleResult<Arc<HostMutex>> {
        if handle.0 == 0 || handle.0 == INVALID_HANDLE_VALUE {
            return Err(HleError::InvalidHandle(handle.0));
        }
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match guard.entries.get(&handle.0) {
            Some(HandleObject::Mutex(mtx)) => Ok(Arc::clone(mtx)),
            _ => Err(HleError::InvalidHandle(handle.0)),
        }
    }

    /// Clone the [`ThreadHandleState`] referenced by `handle`.
    pub fn get_thread(&self, handle: HleHandle) -> HleResult<Arc<ThreadHandleState>> {
        if handle.0 == 0 || handle.0 == INVALID_HANDLE_VALUE {
            return Err(HleError::InvalidHandle(handle.0));
        }
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match guard.entries.get(&handle.0) {
            Some(HandleObject::Thread(th)) => Ok(Arc::clone(th)),
            _ => Err(HleError::InvalidHandle(handle.0)),
        }
    }

    /// Extract a waitable object reference for `handle` without holding the table lock during wait.
    pub fn get_waitable(&self, handle: HleHandle) -> HleResult<WaitableHandle> {
        if handle.0 == 0 || handle.0 == INVALID_HANDLE_VALUE {
            return Err(HleError::InvalidHandle(handle.0));
        }
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match guard.entries.get(&handle.0) {
            Some(HandleObject::Event(ev)) => Ok(WaitableHandle::Event(Arc::clone(ev))),
            Some(HandleObject::Semaphore(sem)) => Ok(WaitableHandle::Semaphore(Arc::clone(sem))),
            Some(HandleObject::Mutex(mtx)) => Ok(WaitableHandle::Mutex(Arc::clone(mtx))),
            Some(HandleObject::Thread(th)) => Ok(WaitableHandle::Thread(Arc::clone(th))),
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

    /// Take a non-blocking snapshot of guest thread handles in this table.
    ///
    /// Uses only `try_lock` and atomics so it never blocks on a guest-held handle table,
    /// a thread's `suspend_count`, or a thread join handle.
    #[must_use]
    pub fn try_thread_summary(&self) -> ThreadSummary {
        let created = self.threads_created.load(Ordering::Relaxed);
        let guard = match self.inner.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => {
                return ThreadSummary {
                    created,
                    table_contended: true,
                    ..ThreadSummary::default()
                };
            }
        };
        let mut summary = ThreadSummary {
            created,
            ..ThreadSummary::default()
        };
        for (&raw, object) in &guard.entries {
            let HandleObject::Thread(thread) = object else {
                continue;
            };
            summary.open_thread_handles += 1;
            if summary.pending_handles.len() < THREAD_SUMMARY_PENDING_HANDLE_LIMIT {
                summary.pending_handles.push(raw);
            }
            if thread.is_finished() {
                summary.exited += 1;
                continue;
            }
            let suspend_count = match thread.suspend_count.try_lock() {
                Ok(count) => *count,
                Err(TryLockError::Poisoned(poisoned)) => *poisoned.into_inner(),
                Err(TryLockError::WouldBlock) => {
                    summary.unknown += 1;
                    continue;
                }
            };
            if suspend_count > 0 {
                summary.suspended += 1;
            } else {
                summary.running += 1;
            }
        }
        summary.pending_handles.sort_unstable();
        summary
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nyxia_os::{EventResetMode, HostEvent};

    #[test]
    fn try_thread_summary_reports_contended_table_without_blocking() {
        let table = HandleTable::new();
        let thread = Arc::new(ThreadHandleState {
            thread_id: AtomicU64::new(7),
            exit_code: AtomicU32::new(0),
            finished: AtomicBool::new(false),
            done_event: Arc::new(HostEvent::new(EventResetMode::Manual, false)),
            start_gate: None,
            suspend_count: Mutex::new(1),
            join_handle: Mutex::new(None),
        });
        let handle = table.insert_thread(thread);

        let guard = table.inner.lock().unwrap_or_else(|e| e.into_inner());
        let contended = table.try_thread_summary();
        assert!(contended.table_contended);
        assert_eq!(contended.created, 1);
        assert_eq!(contended.open_thread_handles, 0);
        assert_eq!(contended.running, 0);
        assert_eq!(contended.suspended, 0);
        assert_eq!(contended.exited, 0);
        assert_eq!(contended.unknown, 0);
        assert!(contended.pending_handles.is_empty());
        drop(guard);

        let summary = table.try_thread_summary();
        assert!(!summary.table_contended);
        assert_eq!(summary.created, 1);
        assert_eq!(summary.open_thread_handles, 1);
        assert_eq!(summary.suspended, 1);
        assert_eq!(summary.running, 0);
        assert_eq!(summary.exited, 0);
        assert_eq!(summary.unknown, 0);
        assert_eq!(summary.pending_handles, vec![handle.raw()]);
    }
}
