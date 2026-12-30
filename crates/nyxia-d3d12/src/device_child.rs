//! `ID3D12DeviceChild::GetDevice`: the device that made an object.

use std::ffi::c_void;
use std::sync::OnceLock;

use crate::com::{
    ComImpl, ComObject, E_FAIL, E_INVALIDARG, E_NOTIMPL, E_POINTER, GUID, HRESULT, IUnknownVtbl,
};
use crate::device::ID3D12Device;
use crate::device_registry::{DeviceId, identify_device, with_live_device};

/// The device that made an object. The link does not keep the device alive, so releasing the
/// last reference on a device tears it down as before. An object made without a device has none.
#[derive(Default)]
pub struct DeviceLink(OnceLock<DeviceId>);

impl DeviceLink {
    /// Remember the device `id`. A second call changes nothing.
    pub(crate) fn set(&self, id: DeviceId) {
        let _ = self.0.set(id);
    }

    /// Take the device of `other`, if it has one.
    pub(crate) fn share(&self, other: &DeviceLink) {
        if let Some(id) = other.0.get() {
            let _ = self.0.set(*id);
        }
    }
}

/// An object state that remembers its device.
pub trait DeviceChild: ComImpl {
    fn device_link(&self) -> &DeviceLink;
}

/// Record in `child` the device that is making it. Only the pointer value is looked at.
pub(crate) fn adopt(child: &impl DeviceChild, device: *mut c_void) {
    if let Some(id) = identify_device(device) {
        let _ = child.device_link().0.set(id);
    }
}

impl<V: 'static, S: DeviceChild> ComObject<V, S> {
    nyxia_guest_fn! {
    /// `ID3D12DeviceChild::GetDevice`.
    ///
    /// # Safety
    /// `this` must be null or a live `ComObject<V, S>`, `riid` null or readable and
    /// `ppv_device` null or writable.
    pub(crate) unsafe extern "win64" fn get_device(
        this: *mut c_void,
        riid: *const GUID,
        ppv_device: *mut *mut c_void,
    ) -> HRESULT {
        if ppv_device.is_null() {
            return E_POINTER;
        }
        if !ppv_device.is_aligned() {
            return E_INVALIDARG;
        }
        // SAFETY: Checked non-null and aligned.
        unsafe { *ppv_device = std::ptr::null_mut() };
        // SAFETY: The caller passes null or a live object of this type.
        let Some(obj) = (unsafe { Self::from_raw(this) }) else {
            return E_INVALIDARG;
        };
        if riid.is_null() {
            return E_INVALIDARG;
        }
        let Some(id) = obj.state.device_link().0.get() else {
            return E_NOTIMPL;
        };
        // SAFETY: A registered device is allocated, and stays so inside the closure.
        let device = with_live_device(*id, |p| unsafe { ID3D12Device::try_add_ref(p) });
        // The program released the device and kept the object.
        let Some(device) = device.flatten() else {
            return E_FAIL;
        };
        let raw = device.as_void_ptr();
        // SAFETY: `device` holds a reference, and the pointers were checked.
        unsafe {
            let vtbl = *(raw as *const *const IUnknownVtbl);
            ((*vtbl).query_interface)(raw, riid, ppv_device)
        }
    }
    }
}
