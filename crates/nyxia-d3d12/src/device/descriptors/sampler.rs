//! Sampler (CreateSampler and CreateSampler2) descriptor handlers.

use crate::com::{HRESULT, S_OK};
use crate::heap::CpuDescriptorSlot;
use crate::trace::{trace_create_sampler2, trace_device_slot};
use crate::types::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_SAMPLER_DESC,
    D3D12_SAMPLER_DESC2, d3d12_sampler_desc2_to_gantry, d3d12_sampler_to_gantry,
};
use gantry_host_api::GpuError;
use gantry_host_api::descriptor::{Descriptor, DescriptorRange, SamplerBorder, SamplerReduction};
use std::ffi::c_void;

use super::super::{ID3D12Device, is_active_device};
use super::copy::write_shader_descriptor;
use super::resolve::resolve_descriptor_destination;

nyxia_guest_fn! {
pub(in crate::device) unsafe extern "win64" fn dev_create_sampler(
    this: *mut c_void,
    desc: *const D3D12_SAMPLER_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    trace_device_slot(22, "CreateSampler", this);
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return;
    };
    if desc.is_null() {
        return;
    }
    let Some(resolved) =
        resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
    else {
        return;
    };
    // SAFETY: Checked non-null.
    let sampler = d3d12_sampler_to_gantry(unsafe { &*desc });
    let _ = write_shader_descriptor(
        &dev.state,
        &resolved.entry,
        resolved.slot,
        Descriptor::Sampler(sampler),
    );
}
}

struct CreateSampler2Trace {
    desc: Option<D3D12_SAMPLER_DESC2>,
    status: &'static str,
}

nyxia_guest_fn! {
/// `ID3D12Device11::CreateSampler2` (slot 79, Windows-origin public ABI).
///
/// ABI-widened wrapper: on Windows-origin devices `rdx` is `pDesc` and `r8` is the 8-byte
/// `DestDescriptor` handle value; any trailing words are unread. The public method returns
/// `void`, so the wrapper returns `S_OK` in `eax` and callers ignore it.
pub(in crate::device) unsafe extern "win64" fn dev_create_sampler2(
    this: *mut c_void,
    a1: usize,
    a2: usize,
    _a3: usize,
    _a4: usize,
) -> HRESULT {
    let mut trace = CreateSampler2Trace {
        desc: None,
        status: "skipped-invalid-device",
    };
    let dest = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: a2 };
    // SAFETY: Windows-origin slot 79 passes the public `(pDesc, DestDescriptor)` layout.
    unsafe { sampler2_inner(this, a1 as *const D3D12_SAMPLER_DESC2, dest, &mut trace) };
    trace_create_sampler2(this, trace.desc, dest, trace.status);
    S_OK
}
}

/// Checked `CreateSampler2` core: validates the destination sampler-heap handle before reading
/// `p_desc`, converts `D3D12_SAMPLER_DESC2` to a legacy or extended Gantry sampler descriptor,
/// and only flushes/updates the local slot after a successful host descriptor write.
unsafe fn sampler2_inner(
    this: *mut c_void,
    p_desc: *const D3D12_SAMPLER_DESC2,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    trace: &mut CreateSampler2Trace,
) {
    trace_device_slot(79, "CreateSampler2", this);
    if !is_active_device(this) {
        trace.status = "skipped-invalid-device";
        return;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        trace.status = "skipped-invalid-device";
        return;
    };
    // Validate the destination handle before touching `p_desc`.
    let Some(resolved) =
        resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
    else {
        trace.status = "skipped-invalid-handle";
        return;
    };
    let slot = resolved.slot;
    let heap = resolved.entry;
    if heap.host_heap.is_none() {
        trace.status = "skipped-invalid-handle";
        return;
    }
    {
        let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
        if slots.get(slot as usize).is_none() {
            trace.status = "skipped-invalid-handle";
            return;
        }
    }
    let Some(host_heap) = heap.host_heap_id() else {
        trace.status = "skipped-invalid-handle";
        return;
    };
    if p_desc.is_null() {
        trace.status = "skipped-null-desc";
        return;
    }
    // SAFETY: Non-null guest descriptor pointer; copied once with an unaligned 56-byte read.
    let desc = unsafe { std::ptr::read_unaligned(p_desc) };
    trace.desc = Some(desc);
    let Some(ex) = d3d12_sampler_desc2_to_gantry(&desc) else {
        trace.status = "skipped-unsupported-desc";
        return;
    };
    let descriptor = if let Some(legacy) = ex.to_legacy() {
        Descriptor::Sampler(legacy)
    } else {
        let features = dev.state.host.features();
        if !features.extended_samplers {
            trace.status = "skipped-unsupported-feature";
            return;
        }
        if ex.reduction != SamplerReduction::WeightedAverage && !features.sampler_reduction {
            trace.status = "skipped-unsupported-feature";
            return;
        }
        if matches!(ex.border.canonical(), SamplerBorder::CustomFloat(_))
            && !features.sampler_custom_border_colors
        {
            trace.status = "skipped-unsupported-feature";
            return;
        }
        Descriptor::SamplerEx(ex)
    };
    let _ordered = heap.order.some(std::iter::once(slot));
    match dev
        .state
        .host
        .write_descriptors(host_heap, slot, &[descriptor])
    {
        Ok(()) => {
            dev.state
                .host
                .descriptors_written(DescriptorRange::new(host_heap, slot, 1));
            let mut slots = heap.slots.write().unwrap_or_else(|p| p.into_inner());
            if let Some(target) = slots.get_mut(slot as usize) {
                *target = CpuDescriptorSlot::Shader(descriptor);
                heap.mark_slot_written(slot);
                heap.set_uav_subresource(slot, None);
            }
            trace.status = "written";
        }
        Err(error) => {
            trace.status = match error {
                GpuError::InvalidArgument(_) => "skipped-invalid",
                GpuError::Unsupported(_) => "skipped-unsupported",
                GpuError::OutOfRange => "skipped-out-of-range",
                _ => "skipped-host-error",
            };
        }
    }
}
