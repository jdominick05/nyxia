//! `ID3D12PipelineState` COM object state, vtable wiring, and constructors.

use crate::device_child::{DeviceChild, DeviceLink};
use crate::skip_ledger::PipelineIdentity;
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::AtomicU64;

use gantry_host_api::{ComputePipelineId, HostGpu};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_NOTIMPL, GUID, HRESULT, IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT,
    IID_ID3D12PAGEABLE, IID_ID3D12PIPELINE_STATE, S_OK, unknown_vtbl,
};
use crate::host_handle::{DeferredHostHandleReaper, OwnedComputePipeline, OwnedRootSignature};
use crate::mesh_compute_templates::{ComputePipelineTemplate, MeshPipelineTemplate};
use crate::root_sig::{RootParamMeta, intern_root_param_meta};

use super::{
    ComputeSpirvMeta, GraphicsPipelineTemplate, GraphicsSpirvMeta, ID3D12PipelineStateVtbl,
    IndirectVaRootDesc, PipelineKind, RootConstShiftedVa, RootConstVaPair, UnavailablePsoInfo,
    parse_graphics_spirv_meta_with_roots, parse_spirv_uses_directly_indexed_heap,
    sanitize_workgroup_size, scan_mutating_va_sources,
};

/// Inner state of `ID3D12PipelineState`.
///
/// Field declaration order ensures pipeline handles (`kind`) drop before
/// `owned_root_signature`.
#[repr(C, align(16))]
pub struct PipelineState {
    /// 16-byte-aligned zeroed 32-byte inline header pad mapped to COM object offsets
    /// `+0x10..+0x30` so Xbox inline `SetPipelineState` fast paths
    /// (`vmovaps xmm0, [rdx + 0x10]` / `[rdx + 0x20]`) always read valid, aligned
    /// zeroed memory.
    pub(super) inline_header_pad: [AtomicU64; 4],
    /// Which guest pipeline this is, for skipped-work attribution.
    pub(super) identity: OnceLock<Arc<PipelineIdentity>>,
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Pipeline handle/template.
    pub kind: PipelineKind,
    /// Shared RAII owner for the effective root signature (`base` or augmented with
    /// inline static samplers) kept alive for the lifetime of this PSO.
    pub(crate) owned_root_signature: Option<Arc<OwnedRootSignature>>,
    /// Root-signature parameter metadata the PSO was created with, when known.
    ///
    /// Retained so deferred descriptor-table flushes stay aligned with the bound pipeline's
    /// declared table layout and can report scalar mismatch diagnostics.
    pub(crate) root_params: Option<Arc<Vec<RootParamMeta>>>,
    /// Compute workgroup size (`LocalSize` / resolved `LocalSizeId`), defaulting to `[1, 1, 1]`.
    pub(crate) workgroup_size: [u32; 3],
    /// Whether the pipeline (compute, vertex, or fragment stage) converts unrooted addresses to
    /// `PhysicalStorageBuffer` (`5349`).
    pub(crate) uses_unrooted_bda: bool,
    /// Whether any stage reachable from the entry point may read a `ResourceHeap` or `SamplerHeap`
    /// push-constant member. Defaults conservatively to `true` when metadata or root-parameter
    /// layout is unavailable.
    pub(crate) uses_directly_indexed_heap: bool,
    /// Whether this compute pipeline is structurally proven guarded by the `#934`/`#935` VA->BDA
    /// translation helper and requires host VA-table synchronization and root-constant binding.
    pub(crate) uses_va_translated_bda: bool,
    /// Whether this compute pipeline is structurally proven to use `#935`'s guarded software BVH
    /// VA-translation hook (always implies `uses_va_translated_bda`).
    pub(crate) uses_bvh_software_traversal: bool,
    /// Optional caller-supplied compute shader digest override for synthetic/test pipelines
    /// constructed from pre-materialized handles; production PSOs derive their digest from
    /// [`ComputePipelineTemplate::shader_digest`].
    pub(crate) compute_shader_digest_override: Option<[u8; 32]>,
    /// Private appended root-parameter index carrying the 8-dword `VaTableHeader` push constants
    /// when `uses_va_translated_bda` is `true`.
    pub(crate) va_table_root_param: Option<u32>,
    /// Appended private root-parameter index carrying the 2-dword `#1019` software BVH telemetry
    /// counter BDA (`[lo, hi]`) when compiled with `BvhTelemetry::CountersAt`.
    pub(crate) bvh_telemetry_root_param: Option<u32>,
    /// Whether the pipeline has an unguarded / untracked / non-converged non-PSB -> PSB bitcast.
    pub(crate) uses_unguarded_psb_bitcast: bool,
    /// Whether `!uses_unguarded_psb_bitcast` and a `#715`-guarded PSB bitcast reaches a proven
    /// mutating memory op (`OpStore` dest, `OpCopyMemory*` dest, or mutating `OpAtomic*`).
    pub(crate) uses_guarded_mutating_psb_bitcast: bool,
    /// Legacy union (`uses_unguarded_psb_bitcast || uses_guarded_mutating_psb_bitcast`).
    pub(crate) uses_unbounded_psb_bitcast: bool,
    /// Bitmask of guest root descriptor parameters (`0..64`) that may flow into a mutating PSB
    /// sink.
    pub(crate) mutating_root_param_mask: u64,
    /// `true` when any mutating PSB sink may derive from an unknown/untracked root, when
    /// `root_params` is absent, or when metadata is unavailable.
    pub(crate) mutating_unknown_root: bool,
    /// `true` when any mutating PSB sink may derive from a verified `#935` VA-table helper call
    /// (`va_guarded_ids` / `va_guarded_convert_ids`).
    pub(crate) mutating_va_translated: bool,
    /// SPIR-V-proven root-constant `(param, dword)` pairs whose assembled 64-bit guest VA reaches a
    /// mutating `F_va(..., is_write != false)` call (`#1058`). Empty for non-mutating PSOs.
    pub(crate) mutating_root_const_va_pairs: Arc<[RootConstVaPair]>,
    /// SPIR-V-proven single-dword shifted 40-bit root-constant VAs (`va >> shift_bits`) reaching a
    /// mutating `F_va(..., is_write != false)` call (`#1135`). Empty for non-mutating PSOs.
    pub(crate) mutating_root_const_shifted_vas: Arc<[RootConstShiftedVa]>,
    /// SPIR-V-proven root-descriptor structured task buffers whose 64-bit guest VA fields reach a
    /// mutating `F_va(..., is_write != false)` call (`#1060`). Empty for non-mutating PSOs.
    pub(crate) mutating_indirect_va_descs: Arc<[IndirectVaRootDesc]>,
    /// Memory ledger count.
    pub(super) _live: crate::mem_ledger::LiveObject,
    /// The device that made the object, for `GetDevice`.
    pub(crate) device: DeviceLink,
}

impl DeviceChild for PipelineState {
    fn device_link(&self) -> &DeviceLink {
        &self.device
    }
}

/// Normalize caller-supplied PSB bitcast flags so a legacy caller setting only
/// `uses_unbounded_psb_bitcast = true` fails closed as `uses_unguarded_psb_bitcast = true` and
/// `uses_unguarded_psb_bitcast` always dominates `uses_guarded_mutating_psb_bitcast`.
#[inline]
const fn normalize_psb_bitcast_flags(
    unguarded: bool,
    guarded_mutating: bool,
    unbounded: bool,
) -> (bool, bool, bool) {
    let eff_unguarded = unguarded || (unbounded && !guarded_mutating);
    let eff_guarded_mutating = !eff_unguarded && guarded_mutating;
    let eff_unbounded = eff_unguarded || eff_guarded_mutating;
    (eff_unguarded, eff_guarded_mutating, eff_unbounded)
}

/// Normalize mutating-root provenance fail-closed: if `uses_guarded_mutating_psb_bitcast` is set
/// with neither a proven root bit, `unknown`, nor `va_translated`, force `(0, true, false)`.
#[inline]
const fn normalize_mutating_root_provenance(
    guarded_mutating: bool,
    mask: u64,
    unknown: bool,
    va_translated: bool,
) -> (u64, bool, bool) {
    if guarded_mutating && mask == 0 && !unknown && !va_translated {
        (0, true, false)
    } else {
        (mask, unknown, va_translated)
    }
}

impl PipelineState {
    /// Set once, by the create call that made this object.
    pub(crate) fn set_identity(&self, identity: Arc<PipelineIdentity>) {
        let _ = self.identity.set(identity);
    }

    pub(crate) fn identity(&self) -> Option<&Arc<PipelineIdentity>> {
        self.identity.get()
    }

    /// SPIR-V-derived compute metadata (workgroup size and BDA/PSB guard flags) to apply when
    /// this PSO is bound.
    ///
    /// A compute template that translated its own shader (eagerly, or lazily on Xbox-origin
    /// devices, #783) is the source of truth: its resolved metadata is returned, so a deferred
    /// PSO can never bind with the construction-time placeholder defaults. Templates wrapping a
    /// pre-created host pipeline, and non-compute kinds, fall back to the metadata stored on this
    /// COM object.
    #[must_use]
    pub fn compute_meta(&self) -> ComputeSpirvMeta {
        if let PipelineKind::Compute(template) = &self.kind
            && let Some(meta) = template.resolved_meta()
        {
            return meta;
        }
        ComputeSpirvMeta {
            workgroup_size: self.workgroup_size,
            uses_unrooted_bda: self.uses_unrooted_bda,
            uses_va_translated_bda: self.uses_va_translated_bda,
            uses_bvh_software_traversal: self.uses_bvh_software_traversal,
            va_table_root_param: self.va_table_root_param,
            bvh_telemetry_root_param: self.bvh_telemetry_root_param,
            uses_unguarded_psb_bitcast: self.uses_unguarded_psb_bitcast,
            uses_guarded_mutating_psb_bitcast: self.uses_guarded_mutating_psb_bitcast,
            uses_unbounded_psb_bitcast: self.uses_unbounded_psb_bitcast,
            mutating_root_param_mask: self.mutating_root_param_mask,
            mutating_unknown_root: self.mutating_unknown_root,
            mutating_va_translated: self.mutating_va_translated,
        }
    }

    /// SPIR-V-proven mutating root-constant VA pairs to apply when this compute PSO is bound
    /// (`#1058`). Prefers the compute template's resolved pairs (so deferred Xbox PSOs populate
    /// after single-flight translation) and falls back to the pairs stored on this COM object.
    #[must_use]
    pub(crate) fn compute_mutating_root_const_va_pairs(&self) -> Arc<[RootConstVaPair]> {
        if let PipelineKind::Compute(template) = &self.kind
            && let Some(pairs) = template.resolved_mutating_root_const_va_pairs()
        {
            return pairs;
        }
        Arc::clone(&self.mutating_root_const_va_pairs)
    }

    /// SPIR-V-proven mutating single-dword shifted 40-bit root-constant VAs to apply when this
    /// compute PSO is bound (`#1135`). Prefers the compute template's resolved entries and falls
    /// back to those stored on this COM object.
    #[must_use]
    pub(crate) fn compute_mutating_root_const_shifted_vas(&self) -> Arc<[RootConstShiftedVa]> {
        if let PipelineKind::Compute(template) = &self.kind
            && let Some(shifted) = template.resolved_mutating_root_const_shifted_vas()
        {
            return shifted;
        }
        Arc::clone(&self.mutating_root_const_shifted_vas)
    }

    /// SPIR-V-proven mutating indirect-VA root-descriptor task buffers to apply when this compute
    /// PSO is bound (`#1060`). Prefers the compute template's resolved descriptors and falls back
    /// to those stored on this COM object.
    #[must_use]
    pub(crate) fn compute_mutating_indirect_va_descs(&self) -> Arc<[IndirectVaRootDesc]> {
        if let PipelineKind::Compute(template) = &self.kind
            && let Some(descs) = template.resolved_mutating_indirect_va_descs()
        {
            return descs;
        }
        Arc::clone(&self.mutating_indirect_va_descs)
    }

    /// Deterministic 32-byte BLAKE3 shader digest of a compute PSO, used for RT PSO allow/deny
    /// prefix matching, `frame_inspect` skip attribution, and per-PSO GPU timestamp reports.
    #[must_use]
    pub fn compute_shader_digest(&self) -> Option<[u8; 32]> {
        if let Some(digest) = self.compute_shader_digest_override {
            return Some(digest);
        }
        match &self.kind {
            PipelineKind::Compute(template) => Some(template.shader_digest()),
            _ => None,
        }
    }

    /// Verified `#934`/`#935` VA-table metadata to apply when this mesh PSO is bound.
    ///
    /// Prefers the mesh template's resolved metadata (for deferred Xbox PSOs) and falls back to
    /// the metadata scanned into this COM object.
    #[must_use]
    pub(crate) fn mesh_va_table_meta(&self) -> super::MeshVaTableMeta {
        if let PipelineKind::Mesh(template) = &self.kind
            && let Some(va_meta) = template.resolved_va_table_meta()
        {
            return va_meta;
        }
        super::MeshVaTableMeta {
            uses_va_translated_bda: self.uses_va_translated_bda,
            va_table_root_param: self.va_table_root_param,
        }
    }

    /// Whether any stage reachable from the entry point may read a `ResourceHeap` or `SamplerHeap`
    /// push-constant member. Prefers the template's resolved flag (for deferred Xbox PSOs) and
    /// falls back to the flag stored on this COM object (conservatively `true` when unknown).
    #[must_use]
    pub(crate) fn uses_directly_indexed_heap(&self) -> bool {
        match &self.kind {
            PipelineKind::Compute(template) => template
                .resolved_uses_directly_indexed_heap()
                .unwrap_or(self.uses_directly_indexed_heap),
            PipelineKind::Graphics(template) => template
                .resolved_uses_directly_indexed_heap()
                .unwrap_or(self.uses_directly_indexed_heap),
            PipelineKind::Mesh(template) => template
                .resolved_uses_directly_indexed_heap()
                .unwrap_or(self.uses_directly_indexed_heap),
            PipelineKind::Unavailable(_) => self.uses_directly_indexed_heap,
        }
    }

    /// BDA/PSB guard flags to apply when this graphics-family PSO is bound.
    ///
    /// A graphics or mesh template that translated its own shaders (eagerly, or lazily on
    /// Xbox-origin devices, #783) is the source of truth, so a deferred PSO can never bind with
    /// the construction-time `false` placeholders. Other kinds, and templates wrapping caller
    /// supplied words, use the flags scanned into this COM object.
    #[must_use]
    pub(crate) fn graphics_guard_flags(&self) -> GraphicsSpirvMeta {
        match &self.kind {
            PipelineKind::Graphics(template) => {
                if let Some(meta) = template.resolved_meta() {
                    return meta;
                }
            }
            PipelineKind::Mesh(template) => {
                if let Some(meta) = template.resolved_meta() {
                    return meta;
                }
            }
            _ => {}
        }
        GraphicsSpirvMeta {
            uses_unrooted_bda: self.uses_unrooted_bda,
            uses_unguarded_psb_bitcast: self.uses_unguarded_psb_bitcast,
            uses_guarded_mutating_psb_bitcast: self.uses_guarded_mutating_psb_bitcast,
            uses_unbounded_psb_bitcast: self.uses_unbounded_psb_bitcast,
            mutating_root_param_mask: self.mutating_root_param_mask,
            mutating_unknown_root: self.mutating_unknown_root,
            mutating_va_translated: self.mutating_va_translated,
        }
    }
}

impl Drop for PipelineState {
    fn drop(&mut self) {
        // Compute pipelines, graphics template variants, and effective root
        // signatures are owned via `Arc<Owned*>` wrappers and retire into the
        // device-scoped `DeferredHostHandleReaper` when the last reference
        // across this PSO and every command list drops. Never drain
        // `template.variants` here while a command list may still hold the
        // `Arc<GraphicsPipelineTemplate>`.
    }
}

impl ComImpl for PipelineState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
        IID_ID3D12PIPELINE_STATE,
    ];
}

/// `ID3D12PipelineState` COM object type.
pub type ID3D12PipelineState = ComObject<ID3D12PipelineStateVtbl, PipelineState>;

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::offset_of!(ID3D12PipelineState, state) == 0x10);
    assert!(std::mem::offset_of!(PipelineState, inline_header_pad) == 0);
    assert!(std::mem::size_of::<[AtomicU64; 4]>() == 32);
    assert!(std::mem::align_of::<PipelineState>() >= 16);
    assert!(std::mem::align_of::<ID3D12PipelineState>() >= 16);
};

static PSO_VTBL: ID3D12PipelineStateVtbl = ID3D12PipelineStateVtbl {
    unknown: unknown_vtbl::<ID3D12PipelineStateVtbl, PipelineState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: ID3D12PipelineState::get_device,
    get_cached_blob: stub_get_cached_blob,
};

/// Wrap a [`ComputePipelineId`] in an `ID3D12PipelineState` COM object.
pub fn new_compute_pipeline(
    host: Arc<dyn HostGpu>,
    id: ComputePipelineId,
) -> ComPtr<ID3D12PipelineState> {
    new_compute_pipeline_with_meta(host, id, ComputeSpirvMeta::default())
}

/// Wrap a [`ComputePipelineId`] together with parsed SPIR-V compute metadata in an
/// `ID3D12PipelineState` COM object.
pub fn new_compute_pipeline_with_meta(
    host: Arc<dyn HostGpu>,
    id: ComputePipelineId,
    meta: ComputeSpirvMeta,
) -> ComPtr<ID3D12PipelineState> {
    let (uses_unguarded_psb_bitcast, uses_guarded_mutating_psb_bitcast, uses_unbounded_psb_bitcast) =
        normalize_psb_bitcast_flags(
            meta.uses_unguarded_psb_bitcast,
            meta.uses_guarded_mutating_psb_bitcast,
            meta.uses_unbounded_psb_bitcast,
        );
    let (mutating_root_param_mask, mutating_unknown_root, mutating_va_translated) =
        normalize_mutating_root_provenance(
            uses_guarded_mutating_psb_bitcast,
            meta.mutating_root_param_mask,
            meta.mutating_unknown_root,
            meta.mutating_va_translated,
        );
    let owned_compute = Arc::new(OwnedComputePipeline::new_detached(Arc::clone(&host), id));
    ComObject::new(
        &PSO_VTBL,
        PipelineState {
            _live: crate::mem_ledger::LiveObject::pipeline_state(),
            inline_header_pad: std::array::from_fn(|_| AtomicU64::new(0)),
            identity: OnceLock::new(),
            host,
            kind: PipelineKind::Compute(Arc::new(ComputePipelineTemplate::from_materialized(
                owned_compute,
                None,
            ))),
            owned_root_signature: None,
            root_params: None,
            workgroup_size: sanitize_workgroup_size(meta.workgroup_size),
            uses_unrooted_bda: meta.uses_unrooted_bda,
            uses_directly_indexed_heap: true,
            uses_va_translated_bda: meta.uses_va_translated_bda,
            uses_bvh_software_traversal: meta.uses_va_translated_bda
                && meta.uses_bvh_software_traversal,
            compute_shader_digest_override: None,
            va_table_root_param: meta.va_table_root_param,
            bvh_telemetry_root_param: meta.bvh_telemetry_root_param,
            uses_unguarded_psb_bitcast,
            uses_guarded_mutating_psb_bitcast,
            uses_unbounded_psb_bitcast,
            mutating_root_param_mask,
            mutating_unknown_root,
            mutating_va_translated,
            mutating_root_const_va_pairs: Arc::from([]),
            mutating_root_const_shifted_vas: Arc::from([]),
            mutating_indirect_va_descs: Arc::from([]),
            device: Default::default(),
        },
    )
}

/// Wrap a [`ComputePipelineId`] together with its root-signature parameter metadata in an
/// `ID3D12PipelineState` COM object.
pub fn new_compute_pipeline_with_root_params(
    host: Arc<dyn HostGpu>,
    id: ComputePipelineId,
    root_params: Vec<RootParamMeta>,
) -> ComPtr<ID3D12PipelineState> {
    new_compute_pipeline_with_root_params_and_meta(
        host,
        id,
        root_params,
        ComputeSpirvMeta::default(),
    )
}

/// Wrap a [`ComputePipelineId`] together with its root-signature parameter metadata and parsed
/// SPIR-V compute metadata in an `ID3D12PipelineState` COM object.
pub fn new_compute_pipeline_with_root_params_and_meta(
    host: Arc<dyn HostGpu>,
    id: ComputePipelineId,
    root_params: Vec<RootParamMeta>,
    meta: ComputeSpirvMeta,
) -> ComPtr<ID3D12PipelineState> {
    let owned_compute = Arc::new(OwnedComputePipeline::new_detached(Arc::clone(&host), id));
    new_compute_pipeline_with_owner(host, owned_compute, None, root_params, meta)
}

/// Wrap a [`ComputePipelineId`] backed by a caller-supplied [`DeferredHostHandleReaper`]
/// (for example a device's reaper in integration tests).
pub fn new_compute_pipeline_with_reaper(
    host: Arc<dyn HostGpu>,
    id: ComputePipelineId,
    reaper: Arc<DeferredHostHandleReaper>,
) -> ComPtr<ID3D12PipelineState> {
    let owned_compute = Arc::new(OwnedComputePipeline::new(Arc::clone(&host), id, reaper));
    new_compute_pipeline_with_owner(
        host,
        owned_compute,
        None,
        Vec::new(),
        ComputeSpirvMeta::default(),
    )
}

/// Wrap an owning [`OwnedComputePipeline`] and optional effective [`OwnedRootSignature`]
/// together with root metadata and parsed SPIR-V compute metadata in an `ID3D12PipelineState`.
pub(crate) fn new_compute_pipeline_with_owner(
    host: Arc<dyn HostGpu>,
    owned_compute: Arc<OwnedComputePipeline>,
    owned_root_signature: Option<Arc<OwnedRootSignature>>,
    root_params: Vec<RootParamMeta>,
    meta: ComputeSpirvMeta,
) -> ComPtr<ID3D12PipelineState> {
    let template = Arc::new(ComputePipelineTemplate::from_materialized(
        owned_compute,
        owned_root_signature,
    ));
    new_compute_pipeline_with_shared_template(host, template, root_params, meta)
}

/// Wrap a (possibly canonically shared) [`ComputePipelineTemplate`] together with its
/// root-signature parameter metadata and parsed SPIR-V compute metadata in a **distinct**
/// `ID3D12PipelineState` COM object.
///
/// Several COM objects may share one template, so guest `Release` only drops this object's
/// strong reference; the template (and its host pipeline) lives until the last owner drops.
pub(crate) fn new_compute_pipeline_with_shared_template(
    host: Arc<dyn HostGpu>,
    template: Arc<ComputePipelineTemplate>,
    root_params: Vec<RootParamMeta>,
    meta: ComputeSpirvMeta,
) -> ComPtr<ID3D12PipelineState> {
    let (uses_unguarded_psb_bitcast, uses_guarded_mutating_psb_bitcast, uses_unbounded_psb_bitcast) =
        normalize_psb_bitcast_flags(
            meta.uses_unguarded_psb_bitcast,
            meta.uses_guarded_mutating_psb_bitcast,
            meta.uses_unbounded_psb_bitcast,
        );
    let (mutating_root_param_mask, mutating_unknown_root, mutating_va_translated) =
        normalize_mutating_root_provenance(
            uses_guarded_mutating_psb_bitcast,
            meta.mutating_root_param_mask,
            meta.mutating_unknown_root,
            meta.mutating_va_translated,
        );
    let owned_root_signature = template.owned_root_signature.clone();
    let uses_directly_indexed_heap = template
        .resolved_uses_directly_indexed_heap()
        .unwrap_or_else(|| match template.cs_words() {
            Some(words) if !words.is_empty() => {
                parse_spirv_uses_directly_indexed_heap(&[&words], Some(&root_params))
            }
            _ => true,
        });
    let (mutating_root_const_va_pairs, mutating_root_const_shifted_vas, mutating_indirect_va_descs) =
        if let (Some(pairs), Some(shifted), Some(descs)) = (
            template.resolved_mutating_root_const_va_pairs(),
            template.resolved_mutating_root_const_shifted_vas(),
            template.resolved_mutating_indirect_va_descs(),
        ) {
            (pairs, shifted, descs)
        } else if mutating_va_translated
            && let Some(words) = template.cs_words()
            && !words.is_empty()
        {
            let scanned = scan_mutating_va_sources(&words, &root_params);
            (
                Arc::from(scanned.root_const_va_pairs),
                Arc::from(scanned.root_const_shifted_vas),
                Arc::from(scanned.indirect_va_descs),
            )
        } else {
            (Arc::from([]), Arc::from([]), Arc::from([]))
        };
    ComObject::new(
        &PSO_VTBL,
        PipelineState {
            _live: crate::mem_ledger::LiveObject::pipeline_state(),
            inline_header_pad: std::array::from_fn(|_| AtomicU64::new(0)),
            identity: OnceLock::new(),
            host,
            kind: PipelineKind::Compute(template),
            owned_root_signature,
            root_params: Some(intern_root_param_meta(root_params)),
            workgroup_size: sanitize_workgroup_size(meta.workgroup_size),
            uses_unrooted_bda: meta.uses_unrooted_bda,
            uses_directly_indexed_heap,
            uses_va_translated_bda: meta.uses_va_translated_bda,
            uses_bvh_software_traversal: meta.uses_va_translated_bda
                && meta.uses_bvh_software_traversal,
            compute_shader_digest_override: None,
            va_table_root_param: meta.va_table_root_param,
            bvh_telemetry_root_param: meta.bvh_telemetry_root_param,
            uses_unguarded_psb_bitcast,
            uses_guarded_mutating_psb_bitcast,
            uses_unbounded_psb_bitcast,
            mutating_root_param_mask,
            mutating_unknown_root,
            mutating_va_translated,
            mutating_root_const_va_pairs,
            mutating_root_const_shifted_vas,
            mutating_indirect_va_descs,
            device: Default::default(),
        },
    )
}

/// Wrap a [`GraphicsPipelineTemplate`] in an `ID3D12PipelineState` COM object.
pub fn new_graphics_pipeline(
    host: Arc<dyn HostGpu>,
    template: GraphicsPipelineTemplate,
) -> ComPtr<ID3D12PipelineState> {
    let meta = match template.resolved() {
        Some(resolved) => match resolved.meta {
            Some(meta) => meta,
            // Only born-resolved templates lack it, and their words are never released.
            None => match (resolved.vs_words.words(), resolved.ps_words.words()) {
                (Ok(vs), Ok(ps)) => parse_graphics_spirv_meta_with_roots(&[&vs, &ps], None),
                _ => GraphicsSpirvMeta::default(),
            },
        },
        None => GraphicsSpirvMeta::default(),
    };
    let (mutating_root_param_mask, mutating_unknown_root, mutating_va_translated) =
        normalize_mutating_root_provenance(
            meta.uses_guarded_mutating_psb_bitcast,
            meta.mutating_root_param_mask,
            meta.mutating_unknown_root,
            meta.mutating_va_translated,
        );
    let owned_root_signature = template.owned_root_signature.clone();
    ComObject::new(
        &PSO_VTBL,
        PipelineState {
            _live: crate::mem_ledger::LiveObject::pipeline_state(),
            inline_header_pad: std::array::from_fn(|_| AtomicU64::new(0)),
            identity: OnceLock::new(),
            host,
            kind: PipelineKind::Graphics(Arc::new(template)),
            owned_root_signature,
            root_params: None,
            workgroup_size: [1, 1, 1],
            uses_unrooted_bda: meta.uses_unrooted_bda,
            uses_directly_indexed_heap: true,
            uses_va_translated_bda: false,
            uses_bvh_software_traversal: false,
            compute_shader_digest_override: None,
            va_table_root_param: None,
            bvh_telemetry_root_param: None,
            uses_unguarded_psb_bitcast: meta.uses_unguarded_psb_bitcast,
            uses_guarded_mutating_psb_bitcast: meta.uses_guarded_mutating_psb_bitcast,
            uses_unbounded_psb_bitcast: meta.uses_unbounded_psb_bitcast,
            mutating_root_param_mask,
            mutating_unknown_root,
            mutating_va_translated,
            mutating_root_const_va_pairs: Arc::from([]),
            mutating_root_const_shifted_vas: Arc::from([]),
            mutating_indirect_va_descs: Arc::from([]),
            device: Default::default(),
        },
    )
}

/// Wrap a [`GraphicsPipelineTemplate`] together with its root-signature parameter metadata in an
/// `ID3D12PipelineState` COM object.
pub fn new_graphics_pipeline_with_root_params(
    host: Arc<dyn HostGpu>,
    template: GraphicsPipelineTemplate,
    root_params: Vec<RootParamMeta>,
) -> ComPtr<ID3D12PipelineState> {
    new_graphics_pipeline_with_shared_template(host, Arc::new(template), root_params)
}

/// Wrap a (possibly canonically shared) [`GraphicsPipelineTemplate`] together with its
/// root-signature parameter metadata in a **distinct** `ID3D12PipelineState` COM object.
///
/// Several COM objects may share one template, so guest `Release` only drops this object's
/// strong reference; the template (and its host pipelines) lives until the last owner drops.
pub(crate) fn new_graphics_pipeline_with_shared_template(
    host: Arc<dyn HostGpu>,
    template: Arc<GraphicsPipelineTemplate>,
    root_params: Vec<RootParamMeta>,
) -> ComPtr<ID3D12PipelineState> {
    // A template that translated its own shaders already carries its scanned flags; a deferred
    // (pending) template keeps `false` placeholders here because `SetPipelineState` reads the
    // resolved flags back from the template (`PipelineState::graphics_guard_flags`).
    let (meta, uses_directly_indexed_heap) = match template.resolved() {
        Some(resolved) => {
            let meta = match resolved.meta {
                Some(meta) => meta,
                // Only born-resolved templates lack it, and their words are never released.
                None => match (resolved.vs_words.words(), resolved.ps_words.words()) {
                    (Ok(vs), Ok(ps)) => {
                        parse_graphics_spirv_meta_with_roots(&[&vs, &ps], Some(&root_params))
                    }
                    _ => GraphicsSpirvMeta::default(),
                },
            };
            let uses_heap = match resolved.uses_directly_indexed_heap {
                Some(uses) => uses,
                None => match (resolved.vs_words.words(), resolved.ps_words.words()) {
                    (Ok(vs), Ok(ps)) => {
                        parse_spirv_uses_directly_indexed_heap(&[&vs, &ps], Some(&root_params))
                    }
                    _ => true,
                },
            };
            (meta, uses_heap)
        }
        None => (GraphicsSpirvMeta::default(), true),
    };
    let (mutating_root_param_mask, mutating_unknown_root, mutating_va_translated) =
        normalize_mutating_root_provenance(
            meta.uses_guarded_mutating_psb_bitcast,
            meta.mutating_root_param_mask,
            meta.mutating_unknown_root,
            meta.mutating_va_translated,
        );
    let owned_root_signature = template.owned_root_signature.clone();
    ComObject::new(
        &PSO_VTBL,
        PipelineState {
            _live: crate::mem_ledger::LiveObject::pipeline_state(),
            inline_header_pad: std::array::from_fn(|_| AtomicU64::new(0)),
            identity: OnceLock::new(),
            host,
            kind: PipelineKind::Graphics(template),
            owned_root_signature,
            root_params: Some(intern_root_param_meta(root_params)),
            workgroup_size: [1, 1, 1],
            uses_unrooted_bda: meta.uses_unrooted_bda,
            uses_directly_indexed_heap,
            uses_va_translated_bda: false,
            uses_bvh_software_traversal: false,
            compute_shader_digest_override: None,
            va_table_root_param: None,
            bvh_telemetry_root_param: None,
            uses_unguarded_psb_bitcast: meta.uses_unguarded_psb_bitcast,
            uses_guarded_mutating_psb_bitcast: meta.uses_guarded_mutating_psb_bitcast,
            uses_unbounded_psb_bitcast: meta.uses_unbounded_psb_bitcast,
            mutating_root_param_mask,
            mutating_unknown_root,
            mutating_va_translated,
            mutating_root_const_va_pairs: Arc::from([]),
            mutating_root_const_shifted_vas: Arc::from([]),
            mutating_indirect_va_descs: Arc::from([]),
            device: Default::default(),
        },
    )
}

/// Wrap a [`MeshPipelineTemplate`] together with its root-signature parameter metadata and
/// SPIR-V bytecode slices (for PSB/BDA provenance scanning) in an `ID3D12PipelineState`.
pub fn new_mesh_pipeline_with_root_params(
    host: Arc<dyn HostGpu>,
    mesh: MeshPipelineTemplate,
    ms_words: &[u32],
    ps_words: &[u32],
    root_params: Vec<RootParamMeta>,
) -> ComPtr<ID3D12PipelineState> {
    new_mesh_pipeline_from_shared_template(host, Arc::new(mesh), ms_words, ps_words, root_params)
}

/// Wrap a (possibly canonically shared) [`MeshPipelineTemplate`] in a **distinct**
/// `ID3D12PipelineState` COM object, scanning the template's own SPIR-V words.
///
/// Several COM objects may share one template, so guest `Release` only drops this object's
/// strong reference; the template (and its host pipeline) lives until the last owner drops.
pub(crate) fn new_mesh_pipeline_with_shared_template(
    host: Arc<dyn HostGpu>,
    template: Arc<MeshPipelineTemplate>,
    root_params: Vec<RootParamMeta>,
) -> ComPtr<ID3D12PipelineState> {
    // A template that already translated carries its own scanned flags; a deferred (pending)
    // template has none yet and keeps `false` placeholders here, because `SetPipelineState`
    // reads the resolved flags back from the template (`PipelineState::graphics_guard_flags`).
    let (meta, va_meta, uses_directly_indexed_heap) = match template.resolved() {
        Some(resolved) => {
            // Only born-resolved templates lack these, and their words are never released.
            let meta = match resolved.meta {
                Some(meta) => meta,
                None => match (resolved.ms_words.words(), resolved.ps_words.words()) {
                    (Ok(ms), Ok(ps)) => {
                        parse_graphics_spirv_meta_with_roots(&[&ms, &ps], Some(&root_params))
                    }
                    _ => GraphicsSpirvMeta::default(),
                },
            };
            let va_meta = match resolved.va_table_meta {
                Some(va_meta) => va_meta,
                None => resolved.ms_words.words().map_or_else(
                    |_| super::MeshVaTableMeta::default(),
                    |ms| super::parse_mesh_spirv_va_meta(&ms, &root_params),
                ),
            };
            let uses_heap = match resolved.uses_directly_indexed_heap {
                Some(uses) => uses,
                None => match (resolved.ms_words.words(), resolved.ps_words.words()) {
                    (Ok(ms), Ok(ps)) => {
                        parse_spirv_uses_directly_indexed_heap(&[&ms, &ps], Some(&root_params))
                    }
                    _ => true,
                },
            };
            (meta, va_meta, uses_heap)
        }
        None => (
            GraphicsSpirvMeta::default(),
            super::MeshVaTableMeta::default(),
            true,
        ),
    };
    new_mesh_pipeline_with_flags(
        host,
        template,
        meta,
        va_meta,
        uses_directly_indexed_heap,
        root_params,
    )
}

fn new_mesh_pipeline_from_shared_template(
    host: Arc<dyn HostGpu>,
    mesh: Arc<MeshPipelineTemplate>,
    ms_words: &[u32],
    ps_words: &[u32],
    root_params: Vec<RootParamMeta>,
) -> ComPtr<ID3D12PipelineState> {
    let meta = parse_graphics_spirv_meta_with_roots(&[ms_words, ps_words], Some(&root_params));
    let va_meta = super::parse_mesh_spirv_va_meta(ms_words, &root_params);
    let uses_directly_indexed_heap =
        parse_spirv_uses_directly_indexed_heap(&[ms_words, ps_words], Some(&root_params));
    new_mesh_pipeline_with_flags(
        host,
        mesh,
        meta,
        va_meta,
        uses_directly_indexed_heap,
        root_params,
    )
}

fn new_mesh_pipeline_with_flags(
    host: Arc<dyn HostGpu>,
    mesh: Arc<MeshPipelineTemplate>,
    meta: GraphicsSpirvMeta,
    va_meta: super::MeshVaTableMeta,
    uses_directly_indexed_heap: bool,
    root_params: Vec<RootParamMeta>,
) -> ComPtr<ID3D12PipelineState> {
    let (uses_unguarded_psb_bitcast, uses_guarded_mutating_psb_bitcast, uses_unbounded_psb_bitcast) =
        normalize_psb_bitcast_flags(
            meta.uses_unguarded_psb_bitcast,
            meta.uses_guarded_mutating_psb_bitcast,
            meta.uses_unbounded_psb_bitcast,
        );
    let (mutating_root_param_mask, mutating_unknown_root, mutating_va_translated) =
        normalize_mutating_root_provenance(
            uses_guarded_mutating_psb_bitcast,
            meta.mutating_root_param_mask,
            meta.mutating_unknown_root,
            meta.mutating_va_translated,
        );
    let owned_root_signature = mesh.owned_root_signature.clone();
    ComObject::new(
        &PSO_VTBL,
        PipelineState {
            _live: crate::mem_ledger::LiveObject::pipeline_state(),
            inline_header_pad: std::array::from_fn(|_| AtomicU64::new(0)),
            identity: OnceLock::new(),
            host,
            kind: PipelineKind::Mesh(mesh),
            owned_root_signature,
            root_params: Some(intern_root_param_meta(root_params)),
            workgroup_size: [1, 1, 1],
            uses_unrooted_bda: meta.uses_unrooted_bda,
            uses_directly_indexed_heap,
            uses_va_translated_bda: va_meta.uses_va_translated_bda,
            uses_bvh_software_traversal: false,
            compute_shader_digest_override: None,
            va_table_root_param: va_meta.va_table_root_param,
            bvh_telemetry_root_param: None,
            uses_unguarded_psb_bitcast,
            uses_guarded_mutating_psb_bitcast,
            uses_unbounded_psb_bitcast,
            mutating_root_param_mask,
            mutating_unknown_root,
            mutating_va_translated,
            mutating_root_const_va_pairs: Arc::from([]),
            mutating_root_const_shifted_vas: Arc::from([]),
            mutating_indirect_va_descs: Arc::from([]),
            device: Default::default(),
        },
    )
}

/// Wrap an [`UnavailablePsoInfo`] Xbox fallback in an `ID3D12PipelineState` COM object.
pub fn new_unavailable_pipeline(
    host: Arc<dyn HostGpu>,
    info: UnavailablePsoInfo,
) -> ComPtr<ID3D12PipelineState> {
    ComObject::new(
        &PSO_VTBL,
        PipelineState {
            _live: crate::mem_ledger::LiveObject::pipeline_state(),
            inline_header_pad: std::array::from_fn(|_| AtomicU64::new(0)),
            identity: OnceLock::new(),
            host,
            kind: PipelineKind::Unavailable(info),
            owned_root_signature: None,
            root_params: None,
            workgroup_size: [1, 1, 1],
            uses_unrooted_bda: false,
            uses_directly_indexed_heap: true,
            uses_va_translated_bda: false,
            uses_bvh_software_traversal: false,
            compute_shader_digest_override: None,
            va_table_root_param: None,
            bvh_telemetry_root_param: None,
            uses_unguarded_psb_bitcast: false,
            uses_guarded_mutating_psb_bitcast: false,
            uses_unbounded_psb_bitcast: false,
            mutating_root_param_mask: 0,
            mutating_unknown_root: true,
            mutating_va_translated: false,
            mutating_root_const_va_pairs: Arc::from([]),
            mutating_root_const_shifted_vas: Arc::from([]),
            mutating_indirect_va_descs: Arc::from([]),
            device: Default::default(),
        },
    )
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_get_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: u32,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_name(_this: *mut c_void, _name: *const u16) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_get_cached_blob(
    _this: *mut c_void,
    pp_blob: *mut *mut c_void,
) -> HRESULT {
    if !pp_blob.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pp_blob = std::ptr::null_mut() };
    }
    E_NOTIMPL
}
}
