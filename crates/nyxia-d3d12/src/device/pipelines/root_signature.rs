//! Root-signature creation, ownership lookup, and Xbox unavailable-PSO fallback helpers.

use crate::com::{ComPtr, E_FAIL, E_INVALIDARG, E_POINTER, GUID, HRESULT};
#[cfg(test)]
use crate::compute_translation::get_or_create_augmented_root_signature_in;
use crate::host_handle::{OwnedRootSignature, RetiringRootSignatureHost};
use crate::pipeline::{ID3D12PipelineState, UnavailablePsoInfo, new_unavailable_pipeline};
use crate::pipeline_usage::root_signature_content_digest_with_visibilities;
#[cfg(test)]
use crate::root_sig::NyrsRootSignature;
use crate::root_sig::new_root_signature;
use crate::root_sig_container::decode_root_signature_blob_with_visibilities;
use crate::root_sig_host::create_on_host_with_visibilities;
#[cfg(test)]
use crate::shader::InlineStaticSampler;
use crate::trace::{
    PsoTraceStage, d3d12_trace_enabled, record_unavailable_pso_created,
    trace_create_root_signature_failure, trace_device_slot, trace_root_signature_decode_refusal,
};
use gantry_host_api::RootSignatureId;
use std::ffi::c_void;
use std::sync::Arc;

use super::super::{DeviceOrigin, ID3D12Device, return_com_interface};

nyxia_guest_fn! {
pub(in crate::device) unsafe extern "win64" fn dev_create_root_signature(
    this: *mut c_void,
    _node_mask: u32,
    blob_with_root_signature: *const c_void,
    blob_length_in_bytes: usize,
    riid: *const GUID,
    pp_root_signature: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(16, "CreateRootSignature", this);
    if pp_root_signature.is_null() {
        trace_create_root_signature_failure("arg", E_POINTER, "null_pp_root_signature", None);
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_root_signature = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        trace_create_root_signature_failure("arg", E_INVALIDARG, "invalid_device", None);
        return E_INVALIDARG;
    };
    if blob_with_root_signature.is_null()
        || blob_length_in_bytes == 0
        || blob_length_in_bytes > isize::MAX as usize
    {
        trace_create_root_signature_failure("arg", E_INVALIDARG, "null_or_empty_blob", None);
        return E_INVALIDARG;
    }
    // SAFETY: Caller passes valid blob pointer of `blob_length_in_bytes` (<= `isize::MAX`).
    let bytes = unsafe {
        std::slice::from_raw_parts(blob_with_root_signature as *const u8, blob_length_in_bytes)
    };
    let (nyrs, visibilities) = match decode_root_signature_blob_with_visibilities(bytes) {
        Ok(decoded) => decoded,
        Err(err) => {
            trace_root_signature_decode_refusal(err.refusal_info());
            return E_INVALIDARG;
        }
    };
    let vis_ref = visibilities
        .has_stage_restriction()
        .then_some(&visibilities);
    let id = match create_on_host_with_visibilities(&nyrs, vis_ref, &*dev.state.host) {
        Ok(id) => id,
        Err(err) => {
            if d3d12_trace_enabled() {
                trace_create_root_signature_failure("host", E_FAIL, &err.to_string(), Some(&nyrs));
            }
            return E_FAIL;
        }
    };
    let rs_for_trace = d3d12_trace_enabled().then(|| nyrs.clone());
    let content_digest =
        root_signature_content_digest_with_visibilities(&nyrs, &nyrs.encode(), &[], vis_ref);
    let mut owned_rs = OwnedRootSignature::new(
        Arc::clone(&dev.state.host),
        id,
        Arc::clone(&dev.state.deferred_host_handle_reaper),
    )
    .with_content_digest(content_digest)
    .with_owner_registry(Arc::downgrade(&dev.state.root_sig_owners));
    if visibilities.has_stage_restriction() {
        owned_rs = owned_rs.with_visibilities(visibilities);
    }
    let owned_rs = Arc::new(owned_rs);
    dev.state
        .root_sig_owners
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(id, Arc::downgrade(&owned_rs));
    let rs_host = Arc::new(RetiringRootSignatureHost::new(
        Arc::clone(&dev.state.host),
        owned_rs,
    ));
    let rs = new_root_signature(rs_host, id, nyrs.parameters, nyrs.static_samplers);
    let hr = return_com_interface(rs, riid, pp_root_signature);
    if hr < 0 {
        trace_create_root_signature_failure(
            "com",
            hr,
            "return_com_interface_failed",
            rs_for_trace.as_ref(),
        );
    }
    hr
}
}

/// Resolve the base `RootSignatureId` or a device-cached augmented
/// [`OwnedRootSignature`] when a compiled shader carries inline
/// constant `SQ_IMG_SAMP` descriptors.
#[cfg(test)]
pub(in crate::device) fn get_or_create_augmented_root_signature(
    dev: &ID3D12Device,
    base_id: RootSignatureId,
    rs_meta: &NyrsRootSignature,
    inline_samplers: &[InlineStaticSampler],
) -> gantry_host_api::GpuResult<(RootSignatureId, Option<Arc<OwnedRootSignature>>)> {
    let base_owner = lookup_root_signature_owner(dev, base_id);
    get_or_create_augmented_root_signature_in(
        &dev.state.host,
        &dev.state.deferred_host_handle_reaper,
        &dev.state.inline_sampler_root_sigs,
        base_id,
        rs_meta,
        base_owner
            .as_deref()
            .and_then(OwnedRootSignature::visibilities),
        inline_samplers,
    )
}

pub(super) fn lookup_root_signature_owner(
    dev: &ID3D12Device,
    id: RootSignatureId,
) -> Option<Arc<OwnedRootSignature>> {
    dev.state
        .root_sig_owners
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&id)
        .and_then(std::sync::Weak::upgrade)
}

/// On Xbox-origin devices, convert a helper `E_FAIL` shader-translation,
/// SPIR-V word-budget, augmented-root-signature, or host-pipeline-creation
/// failure into an observable `PipelineKind::Unavailable` COM object so guest
/// inline `SetPipelineState` sequences never dereference `NULL`. Windows-origin
/// devices remain strictly `E_FAIL`.
///
/// Graphics host-pipeline creation failures reach this path only in the eager diagnostic mode
/// (`NYXIA_EAGER_PIPELINES=1`); by default the host pipeline is materialized at first bind and a
/// failure there latches a command-list recording error instead.
pub(super) fn xbox_unavailable_or_fail(
    dev: &ID3D12Device,
    stage: PsoTraceStage,
    ordinal: Option<u64>,
    reason: &'static str,
) -> Result<ComPtr<ID3D12PipelineState>, HRESULT> {
    if dev.state.device_origin == DeviceOrigin::Xbox {
        record_unavailable_pso_created();
        Ok(new_unavailable_pipeline(
            Arc::clone(&dev.state.host),
            UnavailablePsoInfo {
                stage,
                ordinal,
                reason,
            },
        ))
    } else {
        Err(E_FAIL)
    }
}
