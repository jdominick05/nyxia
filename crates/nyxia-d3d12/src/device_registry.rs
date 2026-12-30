//! Process-wide registry of live `ID3D12Device` COM object pointers.
//!
//! The registry is used to disambiguate the two struct-return calling conventions accepted by the
//! aggregate-returning device vtable slots (25, 26, 56, 68):
//!
//! - **Guest sret-first (live Xbox guest):** `arg1` is the hidden result buffer and `arg2` is the
//!   device `this`. The result buffer is never a registered device pointer.
//! - **MSVC C++ instance member:** `arg1` is the device `this` and `arg2` is the hidden result
//!   buffer.
//!
//! Resolution is pointer-value-only: addresses are cast to `usize` for set membership tests and no
//! pointer is ever dereferenced, traced, or used to fabricate another pointer. The registry lock is
//! a leaf lock and is never held across tracing, host calls, or writes. The one dereference under it
//! is [`with_live_device`], which keeps a device from being freed while a reference is taken.
//!
//! Each registration has a serial number, so that a [`DeviceId`] held by an object of a device never
//! matches a later device at the same address.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

/// One registration of a device: its address and the serial number it was registered under.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DeviceId {
    this: usize,
    serial: u64,
}

/// Resolution of a two-leading-pointer struct-return call.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ResolvedSret {
    /// The pointer classified as the device `this`.
    pub this: *mut c_void,
    /// The pointer classified as the writable result buffer, or null when refused.
    pub result: *mut c_void,
    /// Whether `this` was found in the live-device registry.
    pub this_is_device: bool,
    /// True when both arguments were registered devices and the write was refused.
    pub result_refused_device: bool,
}

/// A poison-tolerant set of live device COM pointers, each with its serial number.
struct ActiveDevices {
    inner: RwLock<HashMap<usize, u64>>,
}

impl ActiveDevices {
    fn new() -> Self {
        Self {
            inner: RwLock::new(HashMap::new()),
        }
    }

    /// Insert `this` (null is ignored).
    fn register(&self, this: usize) {
        if this == 0 {
            return;
        }
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        static NEXT_SERIAL: AtomicU64 = AtomicU64::new(1);
        guard
            .entry(this)
            .or_insert_with(|| NEXT_SERIAL.fetch_add(1, Ordering::Relaxed));
    }

    /// Remove `this` (null and absent keys are ignored).
    fn unregister(&self, this: usize) {
        if this == 0 {
            return;
        }
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        guard.remove(&this);
    }

    /// Return whether `this` is a registered live device (null is never registered).
    fn contains(&self, this: usize) -> bool {
        if this == 0 {
            return false;
        }
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        guard.contains_key(&this)
    }

    /// The registration of `this`, if it is a live device.
    fn identify(&self, this: usize) -> Option<DeviceId> {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let serial = *guard.get(&this)?;
        Some(DeviceId { this, serial })
    }

    /// Run `f` on the address of `id` if that registration is still there. It cannot be
    /// unregistered while `f` runs.
    fn with_live<R>(&self, id: DeviceId, f: impl FnOnce(*mut c_void) -> R) -> Option<R> {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        (guard.get(&id.this) == Some(&id.serial)).then(|| f(id.this as *mut c_void))
    }

    /// Classify a struct-return call using only pointer-value membership.
    fn resolve(&self, arg1: *mut c_void, arg2: *mut c_void) -> ResolvedSret {
        let a1 = arg1 as usize;
        let a2 = arg2 as usize;
        let (a1_is_device, a2_is_device) = {
            let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
            (
                a1 != 0 && guard.contains_key(&a1),
                a2 != 0 && guard.contains_key(&a2),
            )
        };
        if a1_is_device {
            if a2_is_device {
                ResolvedSret {
                    this: arg1,
                    result: std::ptr::null_mut(),
                    this_is_device: true,
                    result_refused_device: true,
                }
            } else {
                ResolvedSret {
                    this: arg1,
                    result: arg2,
                    this_is_device: true,
                    result_refused_device: false,
                }
            }
        } else {
            ResolvedSret {
                this: arg2,
                result: arg1,
                this_is_device: a2_is_device,
                result_refused_device: false,
            }
        }
    }
}

static ACTIVE_DEVICES: OnceLock<ActiveDevices> = OnceLock::new();

fn active_devices() -> &'static ActiveDevices {
    ACTIVE_DEVICES.get_or_init(ActiveDevices::new)
}

/// Register a live `ID3D12Device` COM pointer.
pub(crate) fn register_device(this: *mut c_void) {
    active_devices().register(this as usize);
}

/// Unregister a destroyed `ID3D12Device` COM pointer.
pub(crate) fn unregister_device(this: *mut c_void) {
    active_devices().unregister(this as usize);
}

/// Return whether `this` is a currently live registered device pointer.
pub(crate) fn is_active_device(this: *const c_void) -> bool {
    active_devices().contains(this as usize)
}

/// The registration of the live device at `this`.
pub(crate) fn identify_device(this: *const c_void) -> Option<DeviceId> {
    active_devices().identify(this as usize)
}

/// Run `f` on a device that is still registered, keeping it from being freed until `f` returns.
/// The device may be on its way out: `f` may read its reference count and must not release a
/// reference, which could free it under the lock.
pub(crate) fn with_live_device<R>(id: DeviceId, f: impl FnOnce(*mut c_void) -> R) -> Option<R> {
    active_devices().with_live(id, f)
}

/// Resolve the `(this, result)` roles of a two-leading-pointer struct-return call.
pub(crate) fn resolve_sret_call(arg1: *mut c_void, arg2: *mut c_void) -> ResolvedSret {
    active_devices().resolve(arg1, arg2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ptr(addr: usize) -> *mut c_void {
        addr as *mut c_void
    }

    #[test]
    fn resolve_matrix_handles_empty_unknown_registered_and_refused() {
        let devices = ActiveDevices::new();

        // Empty registry and unknown pointers use the sret-first classification.
        let r = devices.resolve(ptr(0x1000), ptr(0x2000));
        assert_eq!(r.this, ptr(0x2000));
        assert_eq!(r.result, ptr(0x1000));
        assert!(!r.this_is_device);
        assert!(!r.result_refused_device);

        devices.register(0x2000);
        let r = devices.resolve(ptr(0x1000), ptr(0x2000));
        assert_eq!(r.this, ptr(0x2000));
        assert_eq!(r.result, ptr(0x1000));
        assert!(r.this_is_device);
        assert!(!r.result_refused_device);

        // Registered arg1 is the MSVC this-first form.
        devices.register(0x1000);
        let r = devices.resolve(ptr(0x1000), ptr(0x3000));
        assert_eq!(r.this, ptr(0x1000));
        assert_eq!(r.result, ptr(0x3000));
        assert!(r.this_is_device);
        assert!(!r.result_refused_device);

        // Both registered (distinct or identical) refuses the write.
        devices.register(0x3000);
        let r = devices.resolve(ptr(0x1000), ptr(0x3000));
        assert_eq!(r.this, ptr(0x1000));
        assert!(r.result.is_null());
        assert!(r.this_is_device);
        assert!(r.result_refused_device);

        let r = devices.resolve(ptr(0x1000), ptr(0x1000));
        assert_eq!(r.this, ptr(0x1000));
        assert!(r.result.is_null());
        assert!(r.this_is_device);
        assert!(r.result_refused_device);
    }

    #[test]
    fn resolve_matrix_handles_null_combinations() {
        let devices = ActiveDevices::new();
        devices.register(0x2000);

        let r = devices.resolve(std::ptr::null_mut(), std::ptr::null_mut());
        assert!(r.this.is_null());
        assert!(r.result.is_null());
        assert!(!r.this_is_device);
        assert!(!r.result_refused_device);

        let r = devices.resolve(std::ptr::null_mut(), ptr(0x2000));
        assert_eq!(r.this, ptr(0x2000));
        assert!(r.result.is_null());
        assert!(r.this_is_device);
        assert!(!r.result_refused_device);

        let r = devices.resolve(ptr(0x2000), std::ptr::null_mut());
        assert_eq!(r.this, ptr(0x2000));
        assert!(r.result.is_null());
        assert!(r.this_is_device);
        assert!(!r.result_refused_device);

        let r = devices.resolve(std::ptr::null_mut(), ptr(0x9999));
        assert_eq!(r.this, ptr(0x9999));
        assert!(r.result.is_null());
        assert!(!r.this_is_device);
        assert!(!r.result_refused_device);

        let r = devices.resolve(ptr(0x9999), std::ptr::null_mut());
        assert!(r.this.is_null());
        assert_eq!(r.result, ptr(0x9999));
        assert!(!r.this_is_device);
        assert!(!r.result_refused_device);
    }

    #[test]
    fn register_unregister_contains_are_idempotent_and_independent() {
        let devices = ActiveDevices::new();
        assert!(!devices.contains(0));
        assert!(!devices.contains(0x1111));

        devices.register(0);
        assert!(!devices.contains(0));

        devices.register(0x1111);
        devices.register(0x1111);
        assert!(devices.contains(0x1111));

        devices.register(0x2222);
        assert!(devices.contains(0x1111));
        assert!(devices.contains(0x2222));

        devices.unregister(0x1111);
        assert!(!devices.contains(0x1111));
        assert!(devices.contains(0x2222));

        devices.unregister(0x9999);
        devices.unregister(0);
        assert!(devices.contains(0x2222));

        devices.register(0x1111);
        assert!(devices.contains(0x1111));

        devices.unregister(0x2222);
        assert!(!devices.contains(0x2222));
        assert!(devices.contains(0x1111));
    }

    #[test]
    fn a_new_device_at_an_old_address_is_not_the_old_one() {
        let devices = ActiveDevices::new();
        devices.register(0x1111);
        let first = devices.identify(0x1111).expect("registered");
        assert_eq!(devices.with_live(first, |p| p), Some(ptr(0x1111)));

        devices.unregister(0x1111);
        assert_eq!(devices.with_live(first, |p| p), None);
        assert!(devices.identify(0x1111).is_none());

        devices.register(0x1111);
        assert_eq!(devices.with_live(first, |p| p), None);
    }

    #[test]
    fn poisoned_lock_recovers_for_all_operations() {
        let devices = std::sync::Arc::new(ActiveDevices::new());
        let poisoner = std::sync::Arc::clone(&devices);
        let result = std::thread::spawn(move || {
            let _guard = poisoner.inner.write().unwrap_or_else(|e| e.into_inner());
            panic!("poison the registry lock on purpose");
        })
        .join();
        assert!(result.is_err());
        assert!(devices.inner.is_poisoned());

        devices.register(0x4444);
        assert!(devices.contains(0x4444));

        let r = devices.resolve(ptr(0x5555), ptr(0x4444));
        assert_eq!(r.this, ptr(0x4444));
        assert_eq!(r.result, ptr(0x5555));
        assert!(r.this_is_device);
        assert!(!r.result_refused_device);

        devices.unregister(0x4444);
        assert!(!devices.contains(0x4444));
    }
}
