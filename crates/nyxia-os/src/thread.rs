//! Cross-platform neutral thread spawning, identification, and metadata.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::error::{OsError, OsResult};
use crate::stubs::ThreadPriority;
use crate::sync::{EventResetMode, HostEvent, WaitResult};

static NEXT_THREAD_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static THREAD_ID: u64 = NEXT_THREAD_ID.fetch_add(1, Ordering::Relaxed);
    static THREAD_NAME: RefCell<Option<String>> = const { RefCell::new(None) };
    static THREAD_PRIORITY: RefCell<ThreadPriority> = const { RefCell::new(ThreadPriority::Normal) };
}

/// Return a monotonically unique, platform-neutral `u64` identifier for the calling thread.
#[must_use]
pub fn current_thread_id() -> u64 {
    THREAD_ID.with(|&id| id)
}

/// Return the neutral debug name set on the calling thread, if any.
#[must_use]
pub fn current_thread_name() -> Option<String> {
    THREAD_NAME.with(|cell| cell.borrow().clone())
}

/// Configuration for spawning a managed host thread via [`HostThread::spawn`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ThreadConfig<'a> {
    /// Optional human-readable thread name.
    pub name: Option<&'a str>,
    /// Optional stack size in bytes (`None` uses the OS default).
    pub stack_size: Option<usize>,
    /// Scheduling priority hint applied inside the new thread.
    pub priority: ThreadPriority,
}

/// Owned handle to a spawned host thread.
#[derive(Debug)]
pub struct HostThreadHandle {
    id: u64,
    join: Option<std::thread::JoinHandle<()>>,
    done_event: Arc<HostEvent>,
}

impl HostThreadHandle {
    /// Platform-neutral `u64` identifier matching [`HostThread::current_thread_id`] inside the thread.
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Returns `true` once the thread entry function has finished executing.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.done_event.is_signaled()
    }

    /// Access the manual-reset completion [`HostEvent`] signaled when this thread exits.
    #[must_use]
    pub const fn completion_event(&self) -> &Arc<HostEvent> {
        &self.done_event
    }

    /// Wait for the thread to signal completion, returning [`WaitResult::TimedOut`] if `timeout` elapses.
    pub fn wait_timeout(&self, timeout: std::time::Duration) -> WaitResult {
        self.done_event.wait_timeout(timeout)
    }

    /// Wait for the thread to terminate.
    pub fn join(mut self) -> OsResult<()> {
        if let Some(handle) = self.join.take() {
            handle
                .join()
                .map_err(|_| OsError::InvalidArgument("spawned host thread panicked"))?;
        }
        Ok(())
    }
}

/// Neutral host thread management interface.
pub trait HostThread: Send + Sync {
    /// Spawn a new thread with `config` running `entry`.
    fn spawn(
        &self,
        config: ThreadConfig<'_>,
        entry: Box<dyn FnOnce() + Send + 'static>,
    ) -> OsResult<HostThreadHandle>;

    /// Return the platform-neutral `u64` ID of the calling thread.
    fn current_thread_id(&self) -> u64;

    /// Hint to the OS scheduler to yield the calling thread's time slice.
    fn yield_now(&self);

    /// Set a human-readable debug name for the calling thread.
    fn set_current_name(&self, name: &str) -> OsResult<()>;

    /// Apply a scheduling priority hint to the calling thread.
    fn set_current_priority(&self, priority: ThreadPriority) -> OsResult<()>;

    /// Logical hardware concurrency count.
    fn hardware_concurrency(&self) -> usize;
}

/// Cross-platform [`HostThread`] implementation backed by `std::thread`.
#[derive(Debug, Default, Clone, Copy)]
pub struct StdHostThread;

impl StdHostThread {
    /// Create a [`StdHostThread`] manager.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

fn apply_os_thread_name(name: &str) {
    THREAD_NAME.with(|cell| {
        *cell.borrow_mut() = Some(name.to_string());
    });
    #[cfg(target_os = "linux")]
    {
        // Linux prctl(PR_SET_NAME) accepts up to 15 bytes + NUL terminator.
        let mut buf = [0u8; 16];
        let bytes = name.as_bytes();
        let copy_len = bytes.len().min(15);
        for (idx, &b) in bytes[..copy_len].iter().enumerate() {
            buf[idx] = if b == 0 { b'_' } else { b };
        }
        // SAFETY: `buf` is a NUL-terminated 16-byte buffer passed to `PR_SET_NAME`.
        unsafe {
            libc::prctl(libc::PR_SET_NAME, buf.as_ptr() as libc::c_ulong, 0, 0, 0);
        }
    }
    #[cfg(target_os = "macos")]
    {
        // macOS pthread_setname_np sets the calling thread's name from a
        // NUL-terminated C string; MAXTHREADNAMESIZE is 64 bytes including the
        // NUL terminator, leaving at most 63 bytes of content. Truncate on a
        // UTF-8 character boundary so multi-byte sequences are never split.
        const MAX_NAME_BYTES: usize = 63;
        let mut buf = [0u8; MAX_NAME_BYTES + 1];
        let bytes = name.as_bytes();
        let mut copy_len = bytes.len().min(MAX_NAME_BYTES);
        while copy_len > 0 && !name.is_char_boundary(copy_len) {
            copy_len -= 1;
        }
        for (idx, &b) in bytes[..copy_len].iter().enumerate() {
            buf[idx] = if b == 0 { b'_' } else { b };
        }
        // SAFETY: `buf` is a zero-initialized 64-byte buffer holding at most 63
        // content bytes followed by a NUL terminator, passed to pthread_setname_np.
        unsafe {
            libc::pthread_setname_np(buf.as_ptr().cast::<libc::c_char>());
        }
    }
}

impl HostThread for StdHostThread {
    fn spawn(
        &self,
        config: ThreadConfig<'_>,
        entry: Box<dyn FnOnce() + Send + 'static>,
    ) -> OsResult<HostThreadHandle> {
        let mut builder = std::thread::Builder::new();
        let owned_name = config.name.map(str::to_string);
        if let Some(name) = &owned_name {
            if name.contains('\0') {
                return Err(OsError::InvalidArgument("thread name contains NUL byte"));
            }
            builder = builder.name(name.clone());
        }
        if let Some(stack_size) = config.stack_size {
            if stack_size == 0 {
                return Err(OsError::InvalidArgument(
                    "thread stack_size must be non-zero",
                ));
            }
            builder = builder.stack_size(stack_size);
        }

        let id_slot = Arc::new((Mutex::new(None::<u64>), Condvar::new()));
        let id_slot_child = Arc::clone(&id_slot);
        let done_event = Arc::new(HostEvent::new(EventResetMode::Manual, false));
        let done_event_child = Arc::clone(&done_event);
        let priority = config.priority;

        struct SignalOnDrop(Arc<HostEvent>);
        impl Drop for SignalOnDrop {
            fn drop(&mut self) {
                self.0.set();
            }
        }

        let join = builder
            .spawn(move || {
                let _done_guard = SignalOnDrop(done_event_child);
                let tid = current_thread_id();
                if let Some(name) = &owned_name {
                    apply_os_thread_name(name);
                }
                THREAD_PRIORITY.with(|cell| {
                    *cell.borrow_mut() = priority;
                });
                {
                    let (lock, cv) = &*id_slot_child;
                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    *guard = Some(tid);
                    cv.notify_one();
                }
                entry();
            })
            .map_err(OsError::Io)?;

        let (lock, cv) = &*id_slot;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        while guard.is_none() {
            guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        let id = guard.unwrap_or(0);

        Ok(HostThreadHandle {
            id,
            join: Some(join),
            done_event,
        })
    }

    fn current_thread_id(&self) -> u64 {
        current_thread_id()
    }

    fn yield_now(&self) {
        std::thread::yield_now();
    }

    fn set_current_name(&self, name: &str) -> OsResult<()> {
        if name.contains('\0') {
            return Err(OsError::InvalidArgument("thread name contains NUL byte"));
        }
        apply_os_thread_name(name);
        Ok(())
    }

    fn set_current_priority(&self, priority: ThreadPriority) -> OsResult<()> {
        THREAD_PRIORITY.with(|cell| {
            *cell.borrow_mut() = priority;
        });
        Ok(())
    }

    fn hardware_concurrency(&self) -> usize {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
    }
}
