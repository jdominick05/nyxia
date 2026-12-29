use super::tests::OverlapCheckingMockHost;
use super::*;

use std::ffi::c_void;
use std::io::Write;
use std::sync::{Arc, Mutex};

use flate2::Compression;
use flate2::write::ZlibEncoder;
use gantry_host_api::GpuError;
use gantry_host_api::descriptor::SamplerDesc;
use gantry_host_api::pipeline::{ShaderStage, StaticSampler, TableRange};

use crate::com::{ComPtr, IID_ID3D12ROOT_SIGNATURE, S_OK};
use crate::compute_translation::{
    ComputeMaterializerContext, PendingComputeTranslation, translate_compute,
};
use crate::device::{ID3D12Device, create_device};
use crate::graphics_translation::{
    GraphicsMaterializerContext, PendingGraphicsTranslation, ResolvedGraphics,
    translate_graphics_with_stage,
};
use crate::host_handle::{DeferredHostHandleReaper, OwnedRootSignature};
use crate::pipeline_usage::{
    root_signature_content_digest, root_signature_content_digest_with_visibilities,
};
use crate::root_sig::{ID3D12RootSignature, serialize_root_signature_desc};
use crate::shader::{ShaderCache, ShaderCompileOptions, TranslatorBucket, classify_shader_bucket};
use crate::trace::PsoTraceStage;
use crate::types::{
    D3D12_DESCRIPTOR_RANGE, D3D12_DESCRIPTOR_RANGE_TYPE_CBV, D3D12_ROOT_DESCRIPTOR,
    D3D12_ROOT_DESCRIPTOR_TABLE, D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_TYPE_CBV,
    D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, D3D12_ROOT_PARAMETER_UNION,
    D3D12_ROOT_SIGNATURE_DESC, D3D12_ROOT_SIGNATURE_FLAG_NONE,
};

/// The encoded view or the refusal, to compare: the signature type has no `PartialEq`.
fn encoded(
    view: Result<std::borrow::Cow<'_, NyrsRootSignature>, StageRootRefusal>,
) -> Result<Vec<u8>, StageRootRefusal> {
    view.map(|rs| rs.encode())
}

fn build_dxbc_sig(entries: &[(&str, u32, u32, u32, u32, u8)]) -> Vec<u8> {
    let count = entries.len();
    let header_size = 8 + count * 24;
    let mut names = Vec::new();
    let mut offs = Vec::new();
    for &(name, ..) in entries {
        offs.push((header_size + names.len()) as u32);
        names.extend_from_slice(name.as_bytes());
        names.push(0);
    }
    let mut out = Vec::with_capacity(header_size + names.len());
    out.extend_from_slice(&(count as u32).to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    for (i, &(_, sem_idx, sys_val, comp_type, reg, mask)) in entries.iter().enumerate() {
        out.extend_from_slice(&offs[i].to_le_bytes());
        out.extend_from_slice(&sem_idx.to_le_bytes());
        out.extend_from_slice(&sys_val.to_le_bytes());
        out.extend_from_slice(&comp_type.to_le_bytes());
        out.extend_from_slice(&reg.to_le_bytes());
        out.extend_from_slice(&[mask, mask, 0, 0]);
    }
    out.extend_from_slice(&names);
    out
}

fn build_dxbc_container(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header = 32 + chunks.len() * 4;
    let mut body = Vec::new();
    let mut offsets = Vec::new();
    for &(tag, data) in chunks {
        offsets.push((header + body.len()) as u32);
        body.extend_from_slice(tag);
        body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        body.extend_from_slice(data);
    }
    let total = (header + body.len()) as u32;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&total.to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(&body);
    out
}

fn build_shex(stage: u32, major: u32, minor: u32, body: &[u32]) -> Vec<u8> {
    let len = (2 + body.len()) as u32;
    let mut words = Vec::with_capacity(len as usize);
    words.push((stage << 16) | (major << 4) | minor);
    words.push(len);
    words.extend_from_slice(body);
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn sm_inst(op: u32, flags: u32, operands: &[u32]) -> Vec<u32> {
    let len = 1 + operands.len() as u32;
    let mut out = Vec::with_capacity(len as usize);
    out.push(op | flags | (len << 24));
    out.extend_from_slice(operands);
    out
}

fn op_mask(kind: u32, mask: u32, idx: u32) -> [u32; 2] {
    [2 | (mask << 4) | (kind << 12) | (1 << 20), idx]
}

fn op_swiz(kind: u32, s: [u32; 4], idx: u32) -> [u32; 2] {
    let sw = s[0] | (s[1] << 2) | (s[2] << 4) | (s[3] << 6);
    [2 | (1 << 2) | (sw << 4) | (kind << 12) | (1 << 20), idx]
}

fn op_cb(slot: u32, vec4_idx: u32) -> [u32; 3] {
    // 2D immediate-indexed ConstantBuffer (reg_type=8), 4-component xyzw swizzle (sel_mode=1).
    let tok = 2 | (1 << 2) | (0xE4 << 4) | (8 << 12) | (2 << 20);
    [tok, slot, vec4_idx]
}

/// SM5 vertex shader reading `cb0[0]`: `o0 = v0 + cb0[0]`.
fn dxbc_vs_read_b0() -> Vec<u8> {
    let isgn = build_dxbc_sig(&[("POSITION", 0, 0, 3, 0, 0xF)]);
    let osgn = build_dxbc_sig(&[("SV_Position", 0, 1, 3, 0, 0xF)]);
    let cb_dcl_tok = 2 | (0xF << 4) | (8 << 12) | (2 << 20);
    let o0 = op_mask(2, 0xF, 0);
    let v0_dcl = op_mask(1, 0xF, 0);
    let v0_src = op_swiz(1, [0, 1, 2, 3], 0);
    let cb0 = op_cb(0, 0);

    let mut body = Vec::new();
    body.extend(sm_inst(0x59, 0, &[cb_dcl_tok, 0, 1])); // dcl_constantbuffer cb0[1]
    body.extend(sm_inst(0x5F, 0, &v0_dcl)); // dcl_input v0
    body.extend(sm_inst(0x67, 0, &[o0[0], o0[1], 1])); // dcl_output_siv o0, position
    body.extend(sm_inst(
        0x00,
        0,
        &[o0[0], o0[1], v0_src[0], v0_src[1], cb0[0], cb0[1], cb0[2]],
    )); // add o0, v0, cb0[0]
    body.extend(sm_inst(0x3E, 0, &[])); // ret
    build_dxbc_container(&[
        (b"ISGN", &isgn),
        (b"OSGN", &osgn),
        (b"SHEX", &build_shex(1, 5, 0, &body)),
    ])
}

/// SM5 pixel shader reading `cb0[0]`: `o0 = cb0[0]`.
fn dxbc_ps_read_b0() -> Vec<u8> {
    let isgn = build_dxbc_sig(&[("SV_Position", 0, 1, 3, 0, 0xF)]);
    let osgn = build_dxbc_sig(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let cb_dcl_tok = 2 | (0xF << 4) | (8 << 12) | (2 << 20);
    let o0 = op_mask(2, 0xF, 0);
    let cb0 = op_cb(0, 0);

    let mut body = Vec::new();
    body.extend(sm_inst(0x59, 0, &[cb_dcl_tok, 0, 1])); // dcl_constantbuffer cb0[1]
    body.extend(sm_inst(0x65, 0, &o0)); // dcl_output o0
    body.extend(sm_inst(0x36, 0, &[o0[0], o0[1], cb0[0], cb0[1], cb0[2]])); // mov o0, cb0[0]
    body.extend(sm_inst(0x3E, 0, &[])); // ret
    build_dxbc_container(&[
        (b"ISGN", &isgn),
        (b"OSGN", &osgn),
        (b"SHEX", &build_shex(0, 5, 0, &body)),
    ])
}

/// Minimal console-format (`NOBC`/`FSSM`) compute shader containing `isa_words`.
fn nobc_compute(isa_words: &[u32]) -> Vec<u8> {
    let isa: Vec<u8> = isa_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let code_off = 0x140;
    let code_end = code_off + isa.len();
    let mut fssm = vec![0u8; code_end];
    fssm[0x00..0x04].copy_from_slice(&crate::nobc_fssm::FSSM_MAGIC);
    fssm[0x04..0x08].copy_from_slice(&crate::nobc_fssm::FSSM_VERSION.to_le_bytes());
    fssm[0x08..0x0C].copy_from_slice(&((code_end - 16) as u32).to_le_bytes());
    fssm[0x10..0x14].copy_from_slice(&3u32.to_le_bytes());
    fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    fssm[0xC8..0xCC].copy_from_slice(&(isa.len() as u32).to_le_bytes());
    fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    fssm[0x13C..0x140].copy_from_slice(&1u32.to_le_bytes());
    fssm[code_off..].copy_from_slice(&isa);

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&fssm).expect("zlib write");
    let compressed = enc.finish().expect("zlib finish");

    let mut xbch = vec![0u8; crate::nobc_fssm::XBCH_HEADER_BYTES + compressed.len()];
    xbch[0x00..0x04].copy_from_slice(&crate::nobc_fssm::XBCH_MAGIC);
    xbch[0x04..0x08].copy_from_slice(&crate::nobc_fssm::XBCH_VERSION.to_le_bytes());
    xbch[0x08..0x0C].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
    xbch[0x10..0x14].copy_from_slice(&(fssm.len() as u32).to_le_bytes());
    xbch[crate::nobc_fssm::XBCH_HEADER_BYTES..].copy_from_slice(&compressed);

    let magic = crate::nobc_fssm::NOBC_MAGIC;
    let total = 24 + magic.len() + xbch.len();
    let mut dxil = Vec::with_capacity(total);
    dxil.extend_from_slice(&((5u32 << 16) | (6 << 4)).to_le_bytes());
    dxil.extend_from_slice(&(total.div_ceil(4) as u32).to_le_bytes());
    dxil.extend_from_slice(b"DXIL");
    dxil.extend_from_slice(&0x0001_0000u32.to_le_bytes());
    dxil.extend_from_slice(&16u32.to_le_bytes());
    dxil.extend_from_slice(&(magic.len() as u32).to_le_bytes());
    dxil.extend_from_slice(&magic);
    dxil.extend_from_slice(&xbch);
    build_dxbc_container(&[(b"DXIL", &dxil)])
}

/// Extract ordered PushConstant struct member byte offsets and every member ordinal indexed
/// through `OpAccessChain` on the PushConstant variable.
fn inspect_push_constant_usage(spv: &[u32]) -> (Vec<u32>, Vec<u32>) {
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_CONSTANT: u32 = 43;
    const OP_VARIABLE: u32 = 59;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_MEMBER_DECORATE: u32 = 72;
    const SC_PUSH_CONSTANT: u32 = 9;
    const DEC_OFFSET: u32 = 35;

    let mut ty_u32 = None;
    let mut ptr_to_pointee: HashMap<u32, u32> = HashMap::new();
    let mut pc_var: Option<(u32, u32)> = None;
    let mut u32_consts: HashMap<u32, u32> = HashMap::new();

    let mut i = 5;
    while i < spv.len() {
        let wc = (spv[i] >> 16) as usize;
        let op = spv[i] & 0xFFFF;
        if wc == 0 || i + wc > spv.len() {
            break;
        }
        match op {
            OP_TYPE_INT if wc >= 4 && spv[i + 2] == 32 && spv[i + 3] == 0 => {
                ty_u32 = Some(spv[i + 1]);
            }
            OP_TYPE_POINTER if wc >= 4 && spv[i + 2] == SC_PUSH_CONSTANT => {
                ptr_to_pointee.insert(spv[i + 1], spv[i + 3]);
            }
            OP_VARIABLE if wc >= 4 && spv[i + 3] == SC_PUSH_CONSTANT => {
                pc_var = Some((spv[i + 1], spv[i + 2]));
            }
            OP_CONSTANT if wc >= 4 && Some(spv[i + 1]) == ty_u32 => {
                u32_consts.insert(spv[i + 2], spv[i + 3]);
            }
            _ => {}
        }
        i += wc;
    }

    let (pc_ptr_ty, var_pc) = pc_var.expect("expected PushConstant OpVariable");
    let pc_struct_ty = *ptr_to_pointee
        .get(&pc_ptr_ty)
        .expect("expected PushConstant struct pointer type");

    let mut member_offsets: Vec<(u32, u32)> = Vec::new();
    let mut accessed_ordinals: Vec<u32> = Vec::new();

    let mut j = 5;
    while j < spv.len() {
        let wc = (spv[j] >> 16) as usize;
        let op = spv[j] & 0xFFFF;
        if wc == 0 || j + wc > spv.len() {
            break;
        }
        if op == OP_MEMBER_DECORATE
            && wc >= 5
            && spv[j + 1] == pc_struct_ty
            && spv[j + 3] == DEC_OFFSET
        {
            member_offsets.push((spv[j + 2], spv[j + 4]));
        } else if op == OP_ACCESS_CHAIN && wc >= 5 && spv[j + 3] == var_pc {
            let member_idx = *u32_consts
                .get(&spv[j + 4])
                .expect("expected constant u32 PushConstant member index");
            accessed_ordinals.push(member_idx);
        }
        j += wc;
    }
    member_offsets.sort_unstable_by_key(|&(idx, _)| idx);
    let offsets = member_offsets.into_iter().map(|(_, off)| off).collect();
    (offsets, accessed_ordinals)
}

fn create_device_root_sig(
    dev: &ComPtr<ID3D12Device>,
    blob: &[u8],
) -> (RootSignatureId, NyrsRootSignature, Arc<OwnedRootSignature>) {
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_root_signature)(
            dev.as_void_ptr(),
            0,
            blob.as_ptr().cast(),
            blob.len(),
            &IID_ID3D12ROOT_SIGNATURE,
            &mut rs_ptr,
        )
    };
    assert_eq!(hr, S_OK, "CreateRootSignature should succeed");
    assert!(!rs_ptr.is_null());

    let rs_obj = unsafe { &*(rs_ptr as *const ID3D12RootSignature) };
    let id = rs_obj.state.id;
    let rs_meta = NyrsRootSignature {
        parameters: rs_obj.state.parameters.clone(),
        static_samplers: rs_obj.state.static_samplers.clone(),
    };
    let owner = dev
        .state
        .root_sig_owners
        .lock()
        .unwrap()
        .get(&id)
        .and_then(std::sync::Weak::upgrade)
        .expect("root signature owner registered on device");
    unsafe { ((*rs_obj.vtbl).unknown.release)(rs_ptr) };
    (id, rs_meta, owner)
}

fn translate_dxbc_graphics(
    host: &Arc<dyn HostGpu>,
    cache: &Arc<ShaderCache>,
    base_id: RootSignatureId,
    base_owner: Option<&Arc<OwnedRootSignature>>,
    rs_meta: &NyrsRootSignature,
    vs: &[u8],
    ps: &[u8],
) -> Result<ResolvedGraphics, (PsoTraceStage, GpuError)> {
    let pending = PendingGraphicsTranslation {
        vs_bytes: vs.into(),
        ps_bytes: Some(ps.into()),
        rs_meta: rs_meta.clone(),
        render_targets: Vec::new(),
        ctx: GraphicsMaterializerContext {
            shader_cache: Arc::clone(cache),
            host: Arc::clone(host),
            reaper: Arc::new(DeferredHostHandleReaper::new_detached()),
            inline_sampler_root_sigs: Arc::new(Mutex::new(HashMap::new())),
        },
        mem_charge: Default::default(),
    };
    translate_graphics_with_stage(&pending, base_id, base_owner, 0, None)
}

fn serialize_two_root_cbv_b0(vis0: u32, vis1: u32) -> Vec<u8> {
    let params = [
        D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_CBV,
            u: D3D12_ROOT_PARAMETER_UNION {
                descriptor: D3D12_ROOT_DESCRIPTOR {
                    shader_register: 0,
                    register_space: 0,
                },
            },
            shader_visibility: vis0,
        },
        D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_CBV,
            u: D3D12_ROOT_PARAMETER_UNION {
                descriptor: D3D12_ROOT_DESCRIPTOR {
                    shader_register: 0,
                    register_space: 0,
                },
            },
            shader_visibility: vis1,
        },
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        num_parameters: params.len() as u32,
        p_parameters: params.as_ptr(),
        num_static_samplers: 0,
        p_static_samplers: std::ptr::null(),
        flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    unsafe { serialize_root_signature_desc(&desc) }.expect("serialize two root CBVs")
}

fn serialize_two_cbv_table_b0(vis0: u32, vis1: u32) -> Vec<u8> {
    let r0 = [D3D12_DESCRIPTOR_RANGE {
        range_type: D3D12_DESCRIPTOR_RANGE_TYPE_CBV,
        num_descriptors: 1,
        base_shader_register: 0,
        register_space: 0,
        offset_in_descriptors_from_table_start: 0,
    }];
    let r1 = [D3D12_DESCRIPTOR_RANGE {
        range_type: D3D12_DESCRIPTOR_RANGE_TYPE_CBV,
        num_descriptors: 1,
        base_shader_register: 0,
        register_space: 0,
        offset_in_descriptors_from_table_start: 0,
    }];
    let params = [
        D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            u: D3D12_ROOT_PARAMETER_UNION {
                descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE {
                    num_descriptor_ranges: 1,
                    p_descriptor_ranges: r0.as_ptr(),
                },
            },
            shader_visibility: vis0,
        },
        D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            u: D3D12_ROOT_PARAMETER_UNION {
                descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE {
                    num_descriptor_ranges: 1,
                    p_descriptor_ranges: r1.as_ptr(),
                },
            },
            shader_visibility: vis1,
        },
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        num_parameters: params.len() as u32,
        p_parameters: params.as_ptr(),
        num_static_samplers: 0,
        p_static_samplers: std::ptr::null(),
        flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    unsafe { serialize_root_signature_desc(&desc) }.expect("serialize two CBV tables")
}

#[test]
fn dxbc_vs_and_ps_root_cbv_b0_get_distinct_parameter_ordinals_and_cache_keys() {
    let host: Arc<dyn HostGpu> = Arc::new(OverlapCheckingMockHost::new());
    let dev = create_device(Arc::clone(&host));
    let cache = Arc::new(ShaderCache::new_uncaptured());
    let vs_dxbc = dxbc_vs_read_b0();
    let ps_dxbc = dxbc_ps_read_b0();

    // Variant 1: param 0 = b0 (VERTEX), param 1 = b0 (PIXEL).
    let blob_vp = serialize_two_root_cbv_b0(
        D3D12_SHADER_VISIBILITY_VERTEX,
        D3D12_SHADER_VISIBILITY_PIXEL,
    );
    let (id_vp, rs_vp, owner_vp) = create_device_root_sig(&dev, &blob_vp);
    let res_vp = translate_dxbc_graphics(
        &host,
        &cache,
        id_vp,
        Some(&owner_vp),
        &rs_vp,
        &vs_dxbc,
        &ps_dxbc,
    )
    .expect("translate VS+PS with stage-disjoint root CBVs");

    let vs_words_vp = res_vp.vs_words.words().expect("VS SPIR-V");
    let ps_words_vp = res_vp.ps_words.words().expect("PS SPIR-V");
    let (vs_offs_vp, vs_access_vp) = inspect_push_constant_usage(&vs_words_vp);
    let (ps_offs_vp, ps_access_vp) = inspect_push_constant_usage(&ps_words_vp);
    assert_eq!(vs_offs_vp, vec![0, 16]);
    assert_eq!(ps_offs_vp, vec![0, 16]);
    assert_eq!(vs_access_vp, vec![0], "VS must bind root CBV parameter 0");
    assert_eq!(ps_access_vp, vec![1], "PS must bind root CBV parameter 1");

    // Variant 2 on the same cache: param 0 = b0 (PIXEL), param 1 = b0 (VERTEX).
    let blob_pv = serialize_two_root_cbv_b0(
        D3D12_SHADER_VISIBILITY_PIXEL,
        D3D12_SHADER_VISIBILITY_VERTEX,
    );
    let (id_pv, rs_pv, owner_pv) = create_device_root_sig(&dev, &blob_pv);
    assert_eq!(
        rs_vp.encode(),
        rs_pv.encode(),
        "NYRS layouts match; only visibilities differ"
    );
    assert_ne!(
        owner_vp.content_digest(),
        owner_pv.content_digest(),
        "pipeline usage journal digest must distinguish swapped visibilities"
    );

    let res_pv = translate_dxbc_graphics(
        &host,
        &cache,
        id_pv,
        Some(&owner_pv),
        &rs_pv,
        &vs_dxbc,
        &ps_dxbc,
    )
    .expect("translate VS+PS with swapped stage-disjoint root CBVs");
    assert!(
        !res_pv.vs_cache_hit && !res_pv.ps_cache_hit,
        "cached shaders of [VS, PS] variant must never be reused for [PS, VS]"
    );

    let vs_words_pv = res_pv.vs_words.words().expect("swapped VS SPIR-V");
    let ps_words_pv = res_pv.ps_words.words().expect("swapped PS SPIR-V");
    let (vs_offs_pv, vs_access_pv) = inspect_push_constant_usage(&vs_words_pv);
    let (ps_offs_pv, ps_access_pv) = inspect_push_constant_usage(&ps_words_pv);
    assert_eq!(vs_offs_pv, vec![0, 16]);
    assert_eq!(ps_offs_pv, vec![0, 16]);
    assert_eq!(vs_access_pv, vec![1], "swapped VS must bind parameter 1");
    assert_eq!(ps_access_pv, vec![0], "swapped PS must bind parameter 0");

    // Re-translating Variant 1 hits its own cached entries cleanly with ordinals intact.
    let res_vp_again = translate_dxbc_graphics(
        &host,
        &cache,
        id_vp,
        Some(&owner_vp),
        &rs_vp,
        &vs_dxbc,
        &ps_dxbc,
    )
    .expect("re-translate Variant 1");
    assert!(res_vp_again.vs_cache_hit && res_vp_again.ps_cache_hit);
    assert_eq!(
        inspect_push_constant_usage(&res_vp_again.vs_words.words().unwrap()).1,
        vec![0]
    );
    assert_eq!(
        inspect_push_constant_usage(&res_vp_again.ps_words.words().unwrap()).1,
        vec![1]
    );
}

#[test]
fn dxbc_vs_and_ps_cbv_table_b0_get_distinct_parameter_ordinals_and_cache_keys() {
    let host: Arc<dyn HostGpu> = Arc::new(OverlapCheckingMockHost::new());
    let dev = create_device(Arc::clone(&host));
    let cache = Arc::new(ShaderCache::new_uncaptured());
    let vs_dxbc = dxbc_vs_read_b0();
    let ps_dxbc = dxbc_ps_read_b0();

    // Variant 1: param 0 = Table[CBV(b0)] (VERTEX), param 1 = Table[CBV(b0)] (PIXEL).
    let blob_vp = serialize_two_cbv_table_b0(
        D3D12_SHADER_VISIBILITY_VERTEX,
        D3D12_SHADER_VISIBILITY_PIXEL,
    );
    let (id_vp, rs_vp, owner_vp) = create_device_root_sig(&dev, &blob_vp);
    let res_vp = translate_dxbc_graphics(
        &host,
        &cache,
        id_vp,
        Some(&owner_vp),
        &rs_vp,
        &vs_dxbc,
        &ps_dxbc,
    )
    .expect("translate VS+PS with stage-disjoint CBV tables");

    let vs_words_vp = res_vp.vs_words.words().expect("VS SPIR-V");
    let ps_words_vp = res_vp.ps_words.words().expect("PS SPIR-V");
    let (vs_offs_vp, vs_access_vp) = inspect_push_constant_usage(&vs_words_vp);
    let (ps_offs_vp, ps_access_vp) = inspect_push_constant_usage(&ps_words_vp);
    assert_eq!(vs_offs_vp, vec![0, 8]);
    assert_eq!(ps_offs_vp, vec![0, 8]);
    assert_eq!(vs_access_vp, vec![0], "VS must bind CBV table parameter 0");
    assert_eq!(ps_access_vp, vec![1], "PS must bind CBV table parameter 1");

    // Variant 2 on the same cache: param 0 = Table[CBV(b0)] (PIXEL), param 1 = Table[CBV(b0)] (VERTEX).
    let blob_pv = serialize_two_cbv_table_b0(
        D3D12_SHADER_VISIBILITY_PIXEL,
        D3D12_SHADER_VISIBILITY_VERTEX,
    );
    let (id_pv, rs_pv, owner_pv) = create_device_root_sig(&dev, &blob_pv);
    assert_ne!(owner_vp.content_digest(), owner_pv.content_digest());

    let res_pv = translate_dxbc_graphics(
        &host,
        &cache,
        id_pv,
        Some(&owner_pv),
        &rs_pv,
        &vs_dxbc,
        &ps_dxbc,
    )
    .expect("translate VS+PS with swapped stage-disjoint CBV tables");
    assert!(
        !res_pv.vs_cache_hit && !res_pv.ps_cache_hit,
        "cached table shaders of [VS, PS] must never be reused for [PS, VS]"
    );

    let vs_words_pv = res_pv.vs_words.words().expect("swapped VS SPIR-V");
    let ps_words_pv = res_pv.ps_words.words().expect("swapped PS SPIR-V");
    let (vs_offs_pv, vs_access_pv) = inspect_push_constant_usage(&vs_words_pv);
    let (ps_offs_pv, ps_access_pv) = inspect_push_constant_usage(&ps_words_pv);
    assert_eq!(vs_offs_pv, vec![0, 8]);
    assert_eq!(ps_offs_pv, vec![0, 8]);
    assert_eq!(vs_access_pv, vec![1], "swapped VS must bind table param 1");
    assert_eq!(ps_access_pv, vec![0], "swapped PS must bind table param 0");
}

#[test]
fn non_duplicate_signatures_reach_translator_and_usage_digest_unchanged() {
    let cases: [(&str, NyrsRootSignature, Option<RootSignatureVisibilities>); 3] = [
        (
            "plain_all",
            NyrsRootSignature {
                parameters: vec![
                    RootParamMeta::Cbv {
                        shader_register: 0,
                        register_space: 0,
                    },
                    RootParamMeta::Table {
                        shader_register: 0,
                        register_space: 0,
                        ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
                    },
                ],
                static_samplers: Vec::new(),
            },
            None,
        ),
        (
            "host_only_kind_merged_tables",
            NyrsRootSignature {
                parameters: vec![
                    RootParamMeta::Table {
                        shader_register: 0,
                        register_space: 0,
                        ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
                    },
                    RootParamMeta::Table {
                        shader_register: 0,
                        register_space: 0,
                        ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 1)],
                    },
                ],
                static_samplers: Vec::new(),
            },
            None,
        ),
        (
            "stage_restricted_disjoint_registers",
            NyrsRootSignature {
                parameters: vec![
                    RootParamMeta::Cbv {
                        shader_register: 0,
                        register_space: 0,
                    },
                    RootParamMeta::Cbv {
                        shader_register: 1,
                        register_space: 0,
                    },
                ],
                static_samplers: Vec::new(),
            },
            Some(RootSignatureVisibilities {
                params: vec![
                    D3D12_SHADER_VISIBILITY_VERTEX,
                    D3D12_SHADER_VISIBILITY_PIXEL,
                ],
                static_samplers: Vec::new(),
            }),
        ),
    ];

    for (label, rs, vis) in &cases {
        assert!(
            !has_stage_disjoint_duplicate(rs, vis.as_ref()),
            "{label} has no stage-disjoint duplicate"
        );
        let encoded = rs.encode();
        assert_eq!(
            root_signature_content_digest_with_visibilities(rs, &encoded, &[], vis.as_ref()),
            root_signature_content_digest(&encoded, &[]),
            "{label} must preserve legacy pipeline usage digest"
        );
        for bucket in [TranslatorBucket::Dxbc, TranslatorBucket::Dxil] {
            for stage in [
                ShaderStage::Vertex,
                ShaderStage::Fragment,
                ShaderStage::Compute,
            ] {
                let view = prepare_for_stage(rs, vis.as_ref(), stage, bucket)
                    .expect("non-duplicate signature passes through");
                assert!(
                    matches!(view, Cow::Borrowed(_)),
                    "{label} ({stage:?}, {bucket:?}) must borrow original signature"
                );
                assert!(std::ptr::eq(view.as_ref(), rs));
            }
        }
    }

    // End-to-end cache-key check: a non-duplicate ALL signature is cached under the exact
    // unmodified `NyrsRootSignature`.
    let host: Arc<dyn HostGpu> = Arc::new(OverlapCheckingMockHost::new());
    let dev = create_device(Arc::clone(&host));
    let cache = Arc::new(ShaderCache::new_uncaptured());
    let vs_dxbc = dxbc_vs_read_b0();
    let ps_dxbc = dxbc_ps_read_b0();

    let params = [D3D12_ROOT_PARAMETER {
        parameter_type: D3D12_ROOT_PARAMETER_TYPE_CBV,
        u: D3D12_ROOT_PARAMETER_UNION {
            descriptor: D3D12_ROOT_DESCRIPTOR {
                shader_register: 0,
                register_space: 0,
            },
        },
        shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
    }];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        num_parameters: 1,
        p_parameters: params.as_ptr(),
        num_static_samplers: 0,
        p_static_samplers: std::ptr::null(),
        flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    let blob = unsafe { serialize_root_signature_desc(&desc) }.expect("serialize ALL CBV");
    let (id, rs, owner) = create_device_root_sig(&dev, &blob);
    assert_eq!(
        owner.content_digest(),
        Some(root_signature_content_digest(&rs.encode(), &[]))
    );

    translate_dxbc_graphics(&host, &cache, id, Some(&owner), &rs, &vs_dxbc, &ps_dxbc)
        .expect("translate non-duplicate DXBC graphics pipeline");

    let f32_denorm_mode = crate::nobc_fssm::resolve_f32_denorm_mode(
        crate::nobc_fssm::fssm_f32_denorm_mode_override(),
        host.features().shader_denorm_flush_to_zero_float32,
    );
    let opts = ShaderCompileOptions {
        f32_denorm_mode,
        ..ShaderCompileOptions::default()
    };
    assert!(
        cache.contains_entry(&vs_dxbc, ShaderStage::Vertex, Some(&rs), opts),
        "VS cache entry must use the exact unmodified root signature"
    );
    assert!(
        cache.contains_entry(&ps_dxbc, ShaderStage::Fragment, Some(&rs), opts),
        "PS cache entry must use the exact unmodified root signature"
    );
}

#[test]
fn console_nobc_fssm_path_unchanged_even_with_stage_disjoint_duplicates() {
    let nobc_cs = nobc_compute(&[0xbf80_0000, 0xbf80_0000, 0xbf80_0000, 0xbf81_0000]);
    assert_eq!(classify_shader_bucket(&nobc_cs), TranslatorBucket::NobcFssm);

    let dup_rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 0,
            },
        ],
        static_samplers: Vec::new(),
    };
    let vis = RootSignatureVisibilities {
        params: vec![
            D3D12_SHADER_VISIBILITY_VERTEX,
            D3D12_SHADER_VISIBILITY_PIXEL,
        ],
        static_samplers: Vec::new(),
    };

    // Both with and without visibilities, console-format shaders pass through untouched.
    let view_with_vis =
        prepare_root_sig_for_stage(&nobc_cs, ShaderStage::Compute, &dup_rs, Some(&vis))
            .expect("NOBC/FSSM with visibilities passes through");
    assert!(matches!(view_with_vis, Cow::Borrowed(_)));
    assert!(std::ptr::eq(view_with_vis.as_ref(), &dup_rs));

    let view_no_vis = prepare_root_sig_for_stage(&nobc_cs, ShaderStage::Compute, &dup_rs, None)
        .expect("NOBC/FSSM without visibilities passes through");
    assert!(matches!(view_no_vis, Cow::Borrowed(_)));
    assert!(std::ptr::eq(view_no_vis.as_ref(), &dup_rs));

    // End-to-end `translate_compute` caches under the exact unmodified `dup_rs`.
    let host: Arc<dyn HostGpu> = Arc::new(OverlapCheckingMockHost::new());
    let cache = Arc::new(ShaderCache::new_uncaptured());
    let base_id = create_on_host_with_visibilities(&dup_rs, Some(&vis), host.as_ref())
        .expect("host accepts stage-disjoint duplicate RS");
    let pending = PendingComputeTranslation {
        raw_bytecode: nobc_cs.as_slice().into(),
        rs_meta: dup_rs.clone(),
        ctx: ComputeMaterializerContext {
            shader_cache: Arc::clone(&cache),
            host: Arc::clone(&host),
            reaper: Arc::new(DeferredHostHandleReaper::new_detached()),
            inline_sampler_root_sigs: Arc::new(Mutex::new(HashMap::new())),
        },
        mem_charge: Default::default(),
    };
    let resolved = translate_compute(&pending, base_id, None, 0, None)
        .expect("NOBC/FSSM compute translates even without visibilities on base_owner");
    assert!(!resolved.cs_words.words().expect("CS SPIR-V").is_empty());

    let bvh_float_mode = crate::nobc_fssm::resolve_bvh_float_mode(
        crate::nobc_fssm::fssm_bvh_float_mode_requested(),
        host.features().shader_signed_zero_inf_nan_preserve_float32,
    );
    let f32_denorm_mode = crate::nobc_fssm::resolve_f32_denorm_mode(
        crate::nobc_fssm::fssm_f32_denorm_mode_override(),
        host.features().shader_denorm_flush_to_zero_float32,
    );
    let opts = ShaderCompileOptions {
        force_bvh_stub: crate::nobc_fssm::fssm_force_bvh_stub_enabled(),
        bvh_float_mode,
        bvh_telemetry: crate::nobc_fssm::fssm_bvh_telemetry_enabled(),
        f32_denorm_mode,
        ..ShaderCompileOptions::default()
    };
    assert!(
        cache.contains_entry(&nobc_cs, ShaderStage::Compute, Some(&dup_rs), opts),
        "NOBC/FSSM cache entry must use the exact unmodified root signature"
    );
}

#[test]
fn dxil_stage_view_preserves_ordinals_constants_unbounded_tables_and_static_samplers() {
    let rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 3,
            },
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 5,
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(
                    DescriptorKind::ShaderResourceView,
                    u32::MAX,
                )],
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ],
        static_samplers: vec![
            StaticSampler {
                shader_register: 0,
                register_space: 0,
                desc: SamplerDesc::default(),
            },
            StaticSampler {
                shader_register: 0,
                register_space: 0,
                desc: SamplerDesc::default(),
            },
        ],
    };
    let vis = RootSignatureVisibilities {
        params: vec![
            D3D12_SHADER_VISIBILITY_VERTEX,
            D3D12_SHADER_VISIBILITY_PIXEL,
            D3D12_SHADER_VISIBILITY_VERTEX,
            D3D12_SHADER_VISIBILITY_PIXEL,
            D3D12_SHADER_VISIBILITY_ALL,
        ],
        static_samplers: vec![
            D3D12_SHADER_VISIBILITY_VERTEX,
            D3D12_SHADER_VISIBILITY_PIXEL,
        ],
    };
    assert!(has_stage_disjoint_duplicate(&rs, Some(&vis)));

    // Vertex view keeps params 0, 2, 4 and static sampler 0; moves params 1, 3 and static sampler 1.
    let vs_view = prepare_for_stage(&rs, Some(&vis), ShaderStage::Vertex, TranslatorBucket::Dxil)
        .expect("DXIL vertex view");
    assert_eq!(vs_view.parameters.len(), rs.parameters.len());
    assert_eq!(vs_view.static_samplers.len(), rs.static_samplers.len());
    assert_eq!(vs_view.parameters[0], rs.parameters[0]);
    assert_eq!(vs_view.parameters[2], rs.parameters[2]);
    assert_eq!(vs_view.parameters[4], rs.parameters[4]);
    assert_eq!(vs_view.static_samplers[0].shader_register, 0);
    assert_eq!(vs_view.static_samplers[0].register_space, 0);
    match &vs_view.parameters[1] {
        RootParamMeta::Constants {
            register_space,
            dword_count,
            ..
        } => {
            assert_eq!(
                *dword_count, 5,
                "invisible root-constant width must stay intact"
            );
            assert_ne!(*register_space, 0);
        }
        other => panic!("expected parked Constants at param 1, got {other:?}"),
    }
    match &vs_view.parameters[3] {
        RootParamMeta::Table {
            register_space,
            ranges,
            ..
        } => {
            assert_ne!(*register_space, 0);
            assert_eq!(
                ranges,
                &vec![TableRange::new(DescriptorKind::UnorderedAccessView, 1)]
            );
        }
        other => panic!("expected parked Table at param 3, got {other:?}"),
    }
    assert_ne!(vs_view.static_samplers[1].register_space, 0);

    // Pixel view keeps params 1, 3, 4 and static sampler 1; parks unbounded VS table (param 2)
    // as a 1-slot UAV table without iterating `u32::MAX`.
    let ps_view = prepare_for_stage(
        &rs,
        Some(&vis),
        ShaderStage::Fragment,
        TranslatorBucket::Dxil,
    )
    .expect("DXIL pixel view");
    assert_eq!(ps_view.parameters.len(), rs.parameters.len());
    assert_eq!(ps_view.static_samplers.len(), rs.static_samplers.len());
    assert_eq!(ps_view.parameters[1], rs.parameters[1]);
    assert_eq!(ps_view.parameters[3], rs.parameters[3]);
    assert_eq!(ps_view.parameters[4], rs.parameters[4]);
    assert_eq!(ps_view.static_samplers[1].shader_register, 0);
    assert_eq!(ps_view.static_samplers[1].register_space, 0);
    match &ps_view.parameters[0] {
        RootParamMeta::Constants {
            register_space,
            dword_count,
            ..
        } => {
            assert_eq!(*dword_count, 3);
            assert_ne!(*register_space, 0);
        }
        other => panic!("expected parked Constants at param 0, got {other:?}"),
    }
    match &ps_view.parameters[2] {
        RootParamMeta::Table {
            register_space,
            ranges,
            ..
        } => {
            assert_ne!(*register_space, 0);
            assert_eq!(
                ranges,
                &vec![TableRange::new(DescriptorKind::UnorderedAccessView, 1)]
            );
        }
        other => panic!("expected parked unbounded Table at param 2, got {other:?}"),
    }
    assert_ne!(ps_view.static_samplers[0].register_space, 0);

    // Compute view sees only `ALL` entries (param 4); every stage-restricted entry is moved out.
    let cs_view = prepare_for_stage(
        &rs,
        Some(&vis),
        ShaderStage::Compute,
        TranslatorBucket::Dxil,
    )
    .expect("DXIL compute view");
    assert_eq!(cs_view.parameters[4], rs.parameters[4]);
    for idx in [0usize, 1, 2, 3] {
        assert_ne!(param_space(&cs_view.parameters[idx]), Some(0));
    }
    for ss in &cs_view.static_samplers {
        assert_ne!(ss.register_space, 0);
    }
    assert!(visibility_matches_stage(
        D3D12_SHADER_VISIBILITY_ALL,
        ShaderStage::Compute
    ));
    assert!(!visibility_matches_stage(
        D3D12_SHADER_VISIBILITY_VERTEX,
        ShaderStage::Compute
    ));
}

#[test]
fn signature_the_host_accepts_unchanged_is_never_refused() {
    // The table's CBV range is read as `b0..b2`, on top of the root constants at `b0`. The host
    // sees the whole table as `t` registers, takes the signature and always has.
    let rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 1,
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![
                    TableRange::new(DescriptorKind::UnorderedAccessView, 1),
                    TableRange::new(DescriptorKind::ConstantBufferView, 2),
                ],
            },
        ],
        static_samplers: Vec::new(),
    };
    let all_stage = RootSignatureVisibilities {
        params: vec![D3D12_SHADER_VISIBILITY_ALL, D3D12_SHADER_VISIBILITY_ALL],
        static_samplers: Vec::new(),
    };
    for bucket in [TranslatorBucket::Dxbc, TranslatorBucket::Dxil] {
        for visibilities in [None, Some(&all_stage)] {
            assert!(matches!(
                prepare_for_stage(&rs, visibilities, ShaderStage::Compute, bucket),
                Ok(std::borrow::Cow::Borrowed(_))
            ));
        }
    }
}

#[test]
fn stated_duplicate_is_refused_although_the_host_accepts_the_signature() {
    // The table's one range is stated to be `b0`, as is a root CBV. The host takes the table
    // as `t` registers and sees no collision.
    let cbv = |register_space| RootParamMeta::Cbv {
        shader_register: 0,
        register_space,
    };
    let table = RootParamMeta::Table {
        shader_register: 0,
        register_space: 0,
        ranges: vec![TableRange::new(DescriptorKind::ConstantBufferView, 1)],
    };
    let signature = |parameters| NyrsRootSignature {
        parameters,
        static_samplers: Vec::new(),
    };
    let visible = |params| RootSignatureVisibilities {
        params,
        static_samplers: Vec::new(),
    };

    // Without visibilities, as when shaders are translated from a capture, nothing tells the
    // two apart.
    let pair = signature(vec![cbv(0), table.clone()]);
    for bucket in [TranslatorBucket::Dxbc, TranslatorBucket::Dxil] {
        assert!(matches!(
            prepare_for_stage(&pair, None, ShaderStage::Vertex, bucket),
            Err(StageRootRefusal::MissingVisibilities)
        ));
    }

    // DXBC ignores register spaces, so the vertex stage's two root CBVs cannot be separated,
    // and the unchanged signature would bind the pixel stage's table for them.
    let three = signature(vec![cbv(0), cbv(1), table]);
    let vis = visible(vec![
        D3D12_SHADER_VISIBILITY_VERTEX,
        D3D12_SHADER_VISIBILITY_VERTEX,
        D3D12_SHADER_VISIBILITY_PIXEL,
    ]);
    assert!(matches!(
        prepare_for_stage(
            &three,
            Some(&vis),
            ShaderStage::Vertex,
            TranslatorBucket::Dxbc
        ),
        Err(StageRootRefusal::ConflictingVisibleEntries)
    ));
    assert!(matches!(
        prepare_for_stage(
            &three,
            Some(&vis),
            ShaderStage::Vertex,
            TranslatorBucket::Dxil
        ),
        Ok(std::borrow::Cow::Owned(_))
    ));
}

#[test]
fn unsafe_cases_are_refused_with_clear_bounded_log_line_and_no_cache_entry() {
    let dup_cbv = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 0,
            },
        ],
        static_samplers: Vec::new(),
    };

    // 1. Missing visibilities on a duplicate signature -> refused for DXBC and DXIL.
    for bucket in [TranslatorBucket::Dxbc, TranslatorBucket::Dxil] {
        assert_eq!(
            encoded(prepare_for_stage(
                &dup_cbv,
                None,
                ShaderStage::Vertex,
                bucket
            )),
            Err(StageRootRefusal::MissingVisibilities)
        );
    }

    // 2. Same-stage overlap -> refused for DXBC and DXIL.
    let same_stage = RootSignatureVisibilities {
        params: vec![
            D3D12_SHADER_VISIBILITY_VERTEX,
            D3D12_SHADER_VISIBILITY_VERTEX,
        ],
        static_samplers: Vec::new(),
    };
    assert_eq!(
        encoded(prepare_for_stage(
            &dup_cbv,
            Some(&same_stage),
            ShaderStage::Vertex,
            TranslatorBucket::Dxbc,
        )),
        Err(StageRootRefusal::ConflictingVisibleEntries)
    );
    let all_stage = RootSignatureVisibilities {
        params: vec![D3D12_SHADER_VISIBILITY_ALL, D3D12_SHADER_VISIBILITY_ALL],
        static_samplers: Vec::new(),
    };
    assert_eq!(
        encoded(prepare_for_stage(
            &dup_cbv,
            Some(&all_stage),
            ShaderStage::Vertex,
            TranslatorBucket::Dxil,
        )),
        Err(StageRootRefusal::ConflictingVisibleEntries)
    );

    // 3. Cross-space visible clash in SM4/5 DXBC (which ignores register_space): refused for
    // DXBC, allowed for DXIL (which keys by `(register, space)`).
    let cross_space_rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
            },
            RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 1,
            },
        ],
        static_samplers: Vec::new(),
    };
    let cross_space_vis = RootSignatureVisibilities {
        params: vec![
            D3D12_SHADER_VISIBILITY_VERTEX,
            D3D12_SHADER_VISIBILITY_PIXEL,
            D3D12_SHADER_VISIBILITY_ALL,
            D3D12_SHADER_VISIBILITY_ALL,
        ],
        static_samplers: Vec::new(),
    };
    assert_eq!(
        encoded(prepare_for_stage(
            &cross_space_rs,
            Some(&cross_space_vis),
            ShaderStage::Vertex,
            TranslatorBucket::Dxbc,
        )),
        Err(StageRootRefusal::ConflictingVisibleEntries)
    );
    assert!(
        prepare_for_stage(
            &cross_space_rs,
            Some(&cross_space_vis),
            ShaderStage::Vertex,
            TranslatorBucket::Dxil,
        )
        .is_ok()
    );

    // 4. Exhausted DXBC `s` registers (0..=u32::MAX all occupied by visible entries) with an
    // invisible static sampler: DXBC refuses with `NoUnusedSlot`, DXIL succeeds via unused space.
    let full_sampler_rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
            },
            RootParamMeta::Table {
                shader_register: 1,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::Sampler, u32::MAX)],
            },
        ],
        static_samplers: vec![
            StaticSampler {
                shader_register: 0,
                register_space: 0,
                desc: SamplerDesc::default(),
            },
            StaticSampler {
                shader_register: 0,
                register_space: 0,
                desc: SamplerDesc::default(),
            },
        ],
    };
    let full_sampler_vis = RootSignatureVisibilities {
        params: vec![
            D3D12_SHADER_VISIBILITY_VERTEX,
            D3D12_SHADER_VISIBILITY_PIXEL,
            D3D12_SHADER_VISIBILITY_VERTEX,
        ],
        static_samplers: vec![
            D3D12_SHADER_VISIBILITY_VERTEX,
            D3D12_SHADER_VISIBILITY_PIXEL,
        ],
    };
    assert_eq!(
        encoded(prepare_for_stage(
            &full_sampler_rs,
            Some(&full_sampler_vis),
            ShaderStage::Vertex,
            TranslatorBucket::Dxbc,
        )),
        Err(StageRootRefusal::NoUnusedSlot)
    );
    assert!(
        prepare_for_stage(
            &full_sampler_rs,
            Some(&full_sampler_vis),
            ShaderStage::Vertex,
            TranslatorBucket::Dxil,
        )
        .is_ok()
    );

    // 5. End-to-end graphics pipeline refusal when `base_owner` is missing on a duplicate RS:
    // refused before translating either shader and without populating the shader cache.
    let host: Arc<dyn HostGpu> = Arc::new(OverlapCheckingMockHost::new());
    let cache = Arc::new(ShaderCache::new_uncaptured());
    let vs_dxbc = dxbc_vs_read_b0();
    let ps_dxbc = dxbc_ps_read_b0();
    let vis_vp = RootSignatureVisibilities {
        params: vec![
            D3D12_SHADER_VISIBILITY_VERTEX,
            D3D12_SHADER_VISIBILITY_PIXEL,
        ],
        static_samplers: Vec::new(),
    };
    let base_id = create_on_host_with_visibilities(&dup_cbv, Some(&vis_vp), host.as_ref())
        .expect("host creates stage-disjoint duplicate RS");
    let err = translate_dxbc_graphics(&host, &cache, base_id, None, &dup_cbv, &vs_dxbc, &ps_dxbc)
        .err()
        .expect("DXBC pipeline without visibilities must be refused");
    assert_eq!(
        err,
        (
            PsoTraceStage::Pixel,
            GpuError::InvalidArgument(STAGE_ROOT_OVERLAP_REFUSAL_ERROR),
        )
    );
    assert_eq!(
        cache.stats().entries,
        0,
        "refused pipeline must never populate the shader cache"
    );

    // 6. Bounded, single-line, privacy-safe log format.
    const { assert!(MAX_STAGE_ROOT_REFUSAL_LOG_LINES > 0) };
    let line = format_stage_root_refusal(
        ShaderStage::Vertex,
        TranslatorBucket::Dxbc,
        StageRootRefusal::MissingVisibilities,
        2,
        0,
    );
    assert!(!line.contains('\n') && !line.contains('\r'));
    assert!(line.len() <= 160);
    assert!(line.contains("stage=vertex"));
    assert!(line.contains("format=dxbc"));
    assert!(line.contains("reason=missing_shader_visibilities"));
    assert!(line.contains("params=2"));
    assert!(line.contains("static_samplers=0"));
}
