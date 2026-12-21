use std::collections::HashMap;

use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::pipeline::ShaderStage;

use crate::dxbc::{DxbcContainer, SpvBuilder};
use crate::root_sig::{NyrsRootSignature, RootParamMeta};
use crate::shader::ShaderBridgeError;

use super::cfg::*;
use super::consts::*;
use super::inline::*;
use super::ir::*;
use super::values::*;

pub(super) fn emit_dxil_spirv(
    container: &DxbcContainer<'_>,
    module: &DxilModule,
    func: &LlvmFunction,
    cfg_meta: &crate::dxil_cfg::NormalizedCfgMeta,
    root_sig: Option<&NyrsRootSignature>,
) -> Result<Vec<u32>, ShaderBridgeError> {
    let mut b = SpvBuilder::new();
    let mut emitted_caps: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let ensure_cap =
        |b: &mut SpvBuilder, emitted_caps: &mut std::collections::HashSet<u32>, cap: u32| {
            if emitted_caps.insert(cap) {
                SpvBuilder::emit(&mut b.caps, OP_CAPABILITY, &[cap]);
            }
        };
    ensure_cap(&mut b, &mut emitted_caps, CAP_SHADER);

    let glsl_ext = b.alloc();
    SpvBuilder::emit_str(
        &mut b.ext_imports,
        OP_EXT_INST_IMPORT,
        &[glsl_ext],
        "GLSL.std.450",
        &[],
    );

    let ty_void = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VOID, &[ty_void]);
    let ty_bool = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_BOOL, &[ty_bool]);
    let ty_u32 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_INT, &[ty_u32, 32, 0]);
    let ty_i32 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_INT, &[ty_i32, 32, 1]);
    let ty_f32 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FLOAT, &[ty_f32, 32]);

    let ty_v2u32 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v2u32, ty_u32, 2]);
    let ty_v2i32 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v2i32, ty_i32, 2]);
    let ty_v3u32 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v3u32, ty_u32, 3]);
    let ty_v4u32 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v4u32, ty_u32, 4]);
    let ty_v2f32 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v2f32, ty_f32, 2]);
    let ty_v3f32 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v3f32, ty_f32, 3]);
    let ty_v4f32 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v4f32, ty_f32, 4]);

    let ptr_in_v4f32 = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_POINTER,
        &[ptr_in_v4f32, SC_INPUT, ty_v4f32],
    );
    let ptr_out_v4f32 = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_POINTER,
        &[ptr_out_v4f32, SC_OUTPUT, ty_v4f32],
    );
    let ptr_in_v3u32 = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_POINTER,
        &[ptr_in_v3u32, SC_INPUT, ty_v3u32],
    );
    let ptr_out_f32 = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_POINTER,
        &[ptr_out_f32, SC_OUTPUT, ty_f32],
    );
    let ptr_in_f32 = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_POINTER,
        &[ptr_in_f32, SC_INPUT, ty_f32],
    );
    let ptr_in_u32 = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_POINTER,
        &[ptr_in_u32, SC_INPUT, ty_u32],
    );

    let ty_fn_void = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_FUNCTION,
        &[ty_fn_void, ty_void],
    );

    let c_u32_0 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_u32, c_u32_0, 0]);
    let c_i32_0 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_i32, c_i32_0, 0]);
    let c_f32_0 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_f32, c_f32_0, 0]);
    let c_f32_1 = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_CONSTANT,
        &[ty_f32, c_f32_1, 1.0f32.to_bits()],
    );
    let c_bool_false = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        42, /* OpConstantFalse */
        &[ty_bool, c_bool_false],
    );
    let c_v2u32_0 = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_CONSTANT_COMPOSITE,
        &[ty_v2u32, c_v2u32_0, c_u32_0, c_u32_0],
    );

    // Check which resources & builtins are used
    let mut uses_tid = false;
    let mut uses_gid = false;
    let mut uses_gtid = false;
    let mut uses_srv_tex = false;
    let mut uses_uav_tex = false;
    let mut uses_sampler = false;
    let mut uses_global_mem = false;

    let get_const_u32 = |vid: usize| -> Option<u32> {
        func.consts
            .get(&vid)
            .or_else(|| module.global_consts.get(&vid))
            .and_then(|c| match c {
                LlvmConst::Int(_, v) => Some(*v as u32),
                LlvmConst::Null(_) => Some(0),
                _ => None,
            })
    };

    for inst in func.all_insts() {
        if let LlvmInst::Call { callee, args, .. } = inst {
            let cname = module.function_name(*callee).unwrap_or("");
            if cname.starts_with("dx.op.") {
                let dxop = args
                    .first()
                    .and_then(|&a| get_const_u32(a))
                    .unwrap_or(u32::MAX);
                match dxop {
                    DXOP_THREAD_ID => uses_tid = true,
                    DXOP_GROUP_ID => uses_gid = true,
                    DXOP_THREAD_ID_IN_GROUP => uses_gtid = true,
                    DXOP_SAMPLE | DXOP_SAMPLE_LEVEL => {
                        uses_srv_tex = true;
                        uses_sampler = true;
                    }
                    DXOP_TEXTURE_LOAD => {
                        uses_srv_tex = true;
                        if module.resources.iter().any(|r| r.class == 1 && r.kind == 2) {
                            uses_uav_tex = true;
                        }
                    }
                    DXOP_TEXTURE_STORE => {
                        uses_uav_tex = true;
                    }
                    DXOP_ANNOTATE_HANDLE => {
                        if let Some(&props_vid) = args.get(2) {
                            if let Some(LlvmConst::Aggregate(elems)) = func
                                .consts
                                .get(&props_vid)
                                .or_else(|| module.global_consts.get(&props_vid))
                            {
                                let word0 =
                                    elems.first().and_then(|&a| get_const_u32(a)).unwrap_or(0);
                                if (word0 & 0xFF) == 2 && (word0 & 0x1000) != 0 {
                                    uses_uav_tex = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            } else if console_global_store_kind(cname).is_some()
                || console_global_load_kind(cname).is_some()
                || crate::dxil_console_mem::console_mem_kind(cname).is_some()
            {
                uses_global_mem = true;
            }
        }
    }

    let mut iface_vars = Vec::new();
    let mut input_vars: HashMap<u32, u32> = HashMap::new();
    let mut scalar_input_regs: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for elem in &container.inputs {
        let is_vs = module.header.stage == ShaderStage::Vertex;
        let by_name_vid = elem.semantic_name.eq_ignore_ascii_case("SV_VertexID");
        let by_name_iid = elem.semantic_name.eq_ignore_ascii_case("SV_InstanceID");
        let is_vertex_id = is_vs && (by_name_vid || (!by_name_iid && elem.system_value_type == 6));
        let is_instance_id =
            is_vs && (by_name_iid || (!by_name_vid && elem.system_value_type == 7));
        let var_id = b.alloc();
        if is_vertex_id || is_instance_id {
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_VARIABLE,
                &[ptr_in_u32, var_id, SC_INPUT],
            );
            let builtin = if is_vertex_id {
                BUILTIN_VERTEX_INDEX
            } else {
                BUILTIN_INSTANCE_INDEX
            };
            SpvBuilder::emit(
                &mut b.decorations,
                OP_DECORATE,
                &[var_id, DEC_BUILTIN, builtin],
            );
            scalar_input_regs.insert(elem.register);
        } else {
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_VARIABLE,
                &[ptr_in_v4f32, var_id, SC_INPUT],
            );
            if elem.system_value_type == 1 && module.header.stage == ShaderStage::Fragment {
                SpvBuilder::emit(
                    &mut b.decorations,
                    OP_DECORATE,
                    &[var_id, DEC_BUILTIN, BUILTIN_POSITION],
                );
            } else {
                SpvBuilder::emit(
                    &mut b.decorations,
                    OP_DECORATE,
                    &[var_id, DEC_LOCATION, elem.register],
                );
            }
        }
        iface_vars.push(var_id);
        input_vars.insert(elem.register, var_id);
    }

    let mut output_vars: HashMap<u32, u32> = HashMap::new();
    for elem in &container.outputs {
        let var_id = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_VARIABLE,
            &[ptr_out_v4f32, var_id, SC_OUTPUT],
        );
        if elem.system_value_type == 1 && module.header.stage == ShaderStage::Vertex {
            SpvBuilder::emit(
                &mut b.decorations,
                OP_DECORATE,
                &[var_id, DEC_BUILTIN, BUILTIN_POSITION],
            );
        } else {
            SpvBuilder::emit(
                &mut b.decorations,
                OP_DECORATE,
                &[var_id, DEC_LOCATION, elem.register],
            );
        }
        iface_vars.push(var_id);
        output_vars.insert(elem.register, var_id);
    }

    let mut tid_var = None;
    let mut gid_var = None;
    let mut gtid_var = None;
    for (used, builtin, slot) in [
        (uses_tid, BUILTIN_GLOBAL_INVOCATION_ID, &mut tid_var),
        (uses_gid, BUILTIN_WORKGROUP_ID, &mut gid_var),
        (uses_gtid, BUILTIN_LOCAL_INVOCATION_ID, &mut gtid_var),
    ] {
        if used {
            let v = b.alloc();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_VARIABLE,
                &[ptr_in_v3u32, v, SC_INPUT],
            );
            SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[v, DEC_BUILTIN, builtin]);
            iface_vars.push(v);
            *slot = Some(v);
        }
    }

    let use_psb64 = root_sig.is_some() || uses_global_mem;
    if use_psb64 {
        SpvBuilder::emit(
            &mut b.caps,
            OP_CAPABILITY,
            &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES],
        );
        SpvBuilder::emit_str(
            &mut b.exts,
            OP_EXTENSION,
            &[],
            "SPV_KHR_physical_storage_buffer",
            &[],
        );
    }

    let ptr_psb_v4u32 = b.alloc();
    let ptr_psb_v4f32 = b.alloc();
    let ptr_psb_u32 = b.alloc();
    let ptr_psb_f32 = b.alloc();
    if use_psb64 {
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[ptr_psb_v4u32, SC_PHYSICAL_STORAGE_BUFFER, ty_v4u32],
        );
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[ptr_psb_v4f32, SC_PHYSICAL_STORAGE_BUFFER, ty_v4f32],
        );
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[ptr_psb_u32, SC_PHYSICAL_STORAGE_BUFFER, ty_u32],
        );
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[ptr_psb_f32, SC_PHYSICAL_STORAGE_BUFFER, ty_f32],
        );
    }
    let ty_carry_struct: std::cell::Cell<Option<u32>> = std::cell::Cell::new(None);
    let ensure_carry_struct = |b: &mut SpvBuilder| -> u32 {
        if let Some(id) = ty_carry_struct.get() {
            return id;
        }
        let id = b.alloc();
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_STRUCT, &[id, ty_u32, ty_u32]);
        ty_carry_struct.set(Some(id));
        id
    };
    let split_u64 = |b: &mut SpvBuilder, v2_id: u32| -> (u32, u32) {
        let lo = b.alloc();
        SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, lo, v2_id, 0]);
        let hi = b.alloc();
        SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, hi, v2_id, 1]);
        (lo, hi)
    };
    let pack_u64 = |b: &mut SpvBuilder, lo: u32, hi: u32| -> u32 {
        let out = b.alloc();
        SpvBuilder::emit(
            &mut b.body,
            OP_COMPOSITE_CONSTRUCT,
            &[ty_v2u32, out, lo, hi],
        );
        out
    };

    // Textures & samplers (Gantry set 0 binding 0 = sampled images, binding 1 = samplers)
    let ty_img2d = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_IMAGE,
        &[ty_img2d, ty_f32, 1, 0, 0, 0, 1, 0],
    );
    let ty_sampler = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_SAMPLER, &[ty_sampler]);
    let ty_sampled_img = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_SAMPLED_IMAGE,
        &[ty_sampled_img, ty_img2d],
    );

    if uses_srv_tex || uses_sampler || uses_uav_tex {
        SpvBuilder::emit(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER_NON_UNIFORM]);
        SpvBuilder::emit(&mut b.caps, OP_CAPABILITY, &[CAP_RUNTIME_DESCRIPTOR_ARRAY]);
    }
    if uses_srv_tex {
        SpvBuilder::emit(
            &mut b.caps,
            OP_CAPABILITY,
            &[CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM],
        );
    }
    if uses_uav_tex {
        SpvBuilder::emit(
            &mut b.caps,
            OP_CAPABILITY,
            &[CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT],
        );
        SpvBuilder::emit(
            &mut b.caps,
            OP_CAPABILITY,
            &[CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT],
        );
        SpvBuilder::emit(
            &mut b.caps,
            OP_CAPABILITY,
            &[CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM],
        );
    }

    let mut images_arr_var = None;
    let mut ptr_uc_img2d = 0;
    if uses_srv_tex {
        let ty_img_arr = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_RUNTIME_ARRAY,
            &[ty_img_arr, ty_img2d],
        );
        let ptr_uc_img_arr = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[ptr_uc_img_arr, SC_UNIFORM_CONSTANT, ty_img_arr],
        );
        ptr_uc_img2d = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[ptr_uc_img2d, SC_UNIFORM_CONSTANT, ty_img2d],
        );
        let var_t = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_VARIABLE,
            &[ptr_uc_img_arr, var_t, SC_UNIFORM_CONSTANT],
        );
        SpvBuilder::emit(
            &mut b.decorations,
            OP_DECORATE,
            &[var_t, DEC_DESCRIPTOR_SET, 0],
        );
        SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[var_t, DEC_BINDING, 0]);
        iface_vars.push(var_t);
        images_arr_var = Some(var_t);
    }

    let mut samplers_arr_var = None;
    let mut ptr_uc_sampler = 0;
    if uses_sampler {
        let ty_samp_arr = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_RUNTIME_ARRAY,
            &[ty_samp_arr, ty_sampler],
        );
        let ptr_uc_samp_arr = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[ptr_uc_samp_arr, SC_UNIFORM_CONSTANT, ty_samp_arr],
        );
        ptr_uc_sampler = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[ptr_uc_sampler, SC_UNIFORM_CONSTANT, ty_sampler],
        );
        let var_s = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_VARIABLE,
            &[ptr_uc_samp_arr, var_s, SC_UNIFORM_CONSTANT],
        );
        SpvBuilder::emit(
            &mut b.decorations,
            OP_DECORATE,
            &[var_s, DEC_DESCRIPTOR_SET, 0],
        );
        SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[var_s, DEC_BINDING, 1]);
        iface_vars.push(var_s);
        samplers_arr_var = Some(var_s);
    }

    let mut uav_images_arr_var = None;
    let mut ptr_uc_uav_img2d = 0;
    let mut ty_uav_img2d = 0;
    if uses_uav_tex {
        ty_uav_img2d = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_IMAGE,
            &[ty_uav_img2d, ty_f32, 1, 0, 0, 0, 2, 0],
        );
        let ty_uav_img_arr = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_RUNTIME_ARRAY,
            &[ty_uav_img_arr, ty_uav_img2d],
        );
        let ptr_uc_uav_img_arr = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[ptr_uc_uav_img_arr, SC_UNIFORM_CONSTANT, ty_uav_img_arr],
        );
        ptr_uc_uav_img2d = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[ptr_uc_uav_img2d, SC_UNIFORM_CONSTANT, ty_uav_img2d],
        );
        let var_u = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_VARIABLE,
            &[ptr_uc_uav_img_arr, var_u, SC_UNIFORM_CONSTANT],
        );
        SpvBuilder::emit(
            &mut b.decorations,
            OP_DECORATE,
            &[var_u, DEC_DESCRIPTOR_SET, 0],
        );
        SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[var_u, DEC_BINDING, 2]);
        iface_vars.push(var_u);
        uav_images_arr_var = Some(var_u);
    }

    // PushConstant RootBlock layout
    let mut pc_member_types: Vec<u32> = Vec::new();
    let mut pc_member_offsets: Vec<u32> = Vec::new();
    let mut cbv_sources: HashMap<(u32, u32), CbvSource> = HashMap::new();
    let mut srv_sources: HashMap<u32, BufferSource> = HashMap::new();
    let mut uav_sources: HashMap<u32, BufferSource> = HashMap::new();
    let mut sampler_sources: HashMap<u32, SamplerSource> = HashMap::new();
    let mut resource_heap_member: Option<usize> = None;
    let mut sampler_heap_member: Option<usize> = None;

    if let Some(rs) = root_sig {
        let mut at_dwords = 0u32;
        for param in &rs.parameters {
            match param {
                RootParamMeta::Constants {
                    shader_register,
                    register_space,
                    dword_count,
                } => {
                    let base_member_idx = pc_member_types.len();
                    for _ in 0..*dword_count {
                        pc_member_types.push(ty_u32);
                        pc_member_offsets.push(at_dwords * 4);
                        at_dwords += 1;
                    }
                    cbv_sources.insert(
                        (*shader_register, *register_space),
                        CbvSource::Constants {
                            base_member_idx,
                            dword_count: *dword_count,
                        },
                    );
                }
                RootParamMeta::Cbv {
                    shader_register,
                    register_space,
                } => {
                    at_dwords = at_dwords.next_multiple_of(4);
                    let member_idx = pc_member_types.len();
                    pc_member_types.push(ty_v4u32);
                    pc_member_offsets.push(at_dwords * 4);
                    at_dwords += 4;
                    cbv_sources.insert(
                        (*shader_register, *register_space),
                        CbvSource::Buffer(BufferSource::RootDescriptor { member_idx }),
                    );
                }
                RootParamMeta::Srv {
                    shader_register, ..
                } => {
                    at_dwords = at_dwords.next_multiple_of(4);
                    let member_idx = pc_member_types.len();
                    pc_member_types.push(ty_v4u32);
                    pc_member_offsets.push(at_dwords * 4);
                    at_dwords += 4;
                    srv_sources.insert(
                        *shader_register,
                        BufferSource::RootDescriptor { member_idx },
                    );
                }
                RootParamMeta::Uav {
                    shader_register, ..
                } => {
                    at_dwords = at_dwords.next_multiple_of(4);
                    let member_idx = pc_member_types.len();
                    pc_member_types.push(ty_v4u32);
                    pc_member_offsets.push(at_dwords * 4);
                    at_dwords += 4;
                    uav_sources.insert(
                        *shader_register,
                        BufferSource::RootDescriptor { member_idx },
                    );
                }
                RootParamMeta::Table {
                    shader_register,
                    register_space,
                    ranges,
                } => {
                    if !ranges.is_empty() {
                        at_dwords = at_dwords.next_multiple_of(2);
                        let member_idx = pc_member_types.len();
                        pc_member_types.push(ty_v2u32);
                        pc_member_offsets.push(at_dwords * 4);
                        at_dwords += 2;
                        populate_root_table_push_sources(
                            member_idx,
                            *shader_register,
                            *register_space,
                            ranges,
                            &mut cbv_sources,
                            &mut srv_sources,
                            &mut uav_sources,
                            &mut sampler_sources,
                        );
                    }
                }
                RootParamMeta::ResourceHeap => {
                    at_dwords = at_dwords.next_multiple_of(4);
                    let member_idx = pc_member_types.len();
                    pc_member_types.push(ty_v4u32);
                    pc_member_offsets.push(at_dwords * 4);
                    at_dwords += 4;
                    resource_heap_member = Some(member_idx);
                }
                RootParamMeta::SamplerHeap => {
                    at_dwords = at_dwords.next_multiple_of(4);
                    let member_idx = pc_member_types.len();
                    pc_member_types.push(ty_v4u32);
                    pc_member_offsets.push(at_dwords * 4);
                    at_dwords += 4;
                    sampler_heap_member = Some(member_idx);
                }
            }
        }
        if !rs.static_samplers.is_empty() {
            at_dwords = at_dwords.next_multiple_of(2);
            let member_idx = pc_member_types.len();
            pc_member_types.push(ty_v2u32);
            pc_member_offsets.push(at_dwords * 4);
            for (i, ss) in rs.static_samplers.iter().enumerate() {
                sampler_sources.insert(
                    ss.shader_register,
                    SamplerSource::StaticSampler {
                        member_idx,
                        byte_offset: (i as u32) * 16,
                    },
                );
            }
        }
    }
    if pc_member_types.is_empty() {
        pc_member_types.push(ty_u32);
        pc_member_offsets.push(0);
    }

    let ty_pc_struct = b.alloc();
    let mut pc_struct_ops = Vec::with_capacity(1 + pc_member_types.len());
    pc_struct_ops.push(ty_pc_struct);
    pc_struct_ops.extend_from_slice(&pc_member_types);
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_STRUCT, &pc_struct_ops);
    SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[ty_pc_struct, DEC_BLOCK]);
    for (idx, &offset) in pc_member_offsets.iter().enumerate() {
        SpvBuilder::emit(
            &mut b.decorations,
            OP_MEMBER_DECORATE,
            &[ty_pc_struct, idx as u32, DEC_OFFSET, offset],
        );
    }
    let ptr_pc = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_POINTER,
        &[ptr_pc, SC_PUSH_CONSTANT, ty_pc_struct],
    );
    let ptr_pc_v2u32 = b.alloc();
    let ptr_pc_v4u32 = b.alloc();
    if use_psb64 {
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[ptr_pc_v2u32, SC_PUSH_CONSTANT, ty_v2u32],
        );
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[ptr_pc_v4u32, SC_PUSH_CONSTANT, ty_v4u32],
        );
    }
    let mut ptr_pc_u32: Option<u32> = None;
    let mut ensure_ptr_pc_u32 = |b: &mut SpvBuilder| -> u32 {
        *ptr_pc_u32.get_or_insert_with(|| {
            let id = b.alloc();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_TYPE_POINTER,
                &[id, SC_PUSH_CONSTANT, ty_u32],
            );
            id
        })
    };
    let var_pc = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_VARIABLE,
        &[ptr_pc, var_pc, SC_PUSH_CONSTANT],
    );
    iface_vars.push(var_pc);

    let main_fn = b.alloc();
    let exec_model = match module.header.stage {
        ShaderStage::Vertex => EXEC_MODEL_VERTEX,
        ShaderStage::Fragment => EXEC_MODEL_FRAGMENT,
        ShaderStage::Compute => EXEC_MODEL_GLCOMPUTE,
        _ => EXEC_MODEL_VERTEX,
    };

    match module.header.stage {
        ShaderStage::Fragment => {
            SpvBuilder::emit(
                &mut b.exec_modes,
                OP_EXECUTION_MODE,
                &[main_fn, EXEC_MODE_ORIGIN_UPPER_LEFT],
            );
        }
        ShaderStage::Compute => {
            SpvBuilder::emit(
                &mut b.exec_modes,
                OP_EXECUTION_MODE,
                &[
                    main_fn,
                    EXEC_MODE_LOCAL_SIZE,
                    module.thread_group[0],
                    module.thread_group[1],
                    module.thread_group[2],
                ],
            );
        }
        _ => {}
    }

    let block_has_cas: Vec<bool> = func
        .blocks
        .iter()
        .map(|blk| crate::dxil_console_mem::block_may_emit_cas_loop(module, func, blk))
        .collect();
    let cfg = DxilCfg::analyze_with_meta_and_cas(&func.blocks, cfg_meta, &block_has_cas)?;

    SpvBuilder::emit(&mut b.body, OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn_void]);
    let fn_header = std::mem::take(&mut b.body);

    let mut bb_lbls: Vec<u32> = vec![0; func.blocks.len()];
    for &bb in &cfg.rpo {
        bb_lbls[bb] = b.alloc();
    }
    let mut loop_hdr_body_lbl: HashMap<usize, u32> = HashMap::new();
    for &h in &cfg.loop_hdr_split {
        loop_hdr_body_lbl.insert(h, b.alloc());
    }
    let mut synth_lbls: Vec<u32> = Vec::with_capacity(cfg.synth_blocks.len());
    for _ in 0..cfg.synth_blocks.len() {
        synth_lbls.push(b.alloc());
    }
    let node_lbl = |node: NodeId| -> u32 {
        match node {
            NodeId::Real(bb) => bb_lbls[bb],
            NodeId::Synth(si) => synth_lbls[si],
        }
    };
    let mut bb_exit_lbl: HashMap<usize, u32> = HashMap::new();

    let mut u32_consts: HashMap<u32, u32> = HashMap::new();
    u32_consts.insert(0, c_u32_0);
    let mut i32_consts: HashMap<i32, u32> = HashMap::new();
    i32_consts.insert(0, c_i32_0);
    let mut f32_consts: HashMap<u32, u32> = HashMap::new();
    f32_consts.insert(0, c_f32_0);
    f32_consts.insert(1.0f32.to_bits(), c_f32_1);
    let mut u64_consts: HashMap<u64, u32> = HashMap::new();
    u64_consts.insert(0, c_v2u32_0);

    let mut vals: HashMap<usize, DxilVal> = HashMap::new();

    let get_u32_const = |b: &mut SpvBuilder, map: &mut HashMap<u32, u32>, val: u32| -> u32 {
        if let Some(&id) = map.get(&val) {
            id
        } else {
            let id = b.alloc();
            SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_u32, id, val]);
            map.insert(val, id);
            id
        }
    };

    let get_i32_const = |b: &mut SpvBuilder, map: &mut HashMap<i32, u32>, val: i32| -> u32 {
        if let Some(&id) = map.get(&val) {
            id
        } else {
            let id = b.alloc();
            SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_i32, id, val as u32]);
            map.insert(val, id);
            id
        }
    };

    let get_u64_const = |b: &mut SpvBuilder,
                         map: &mut HashMap<u64, u32>,
                         u32_map: &mut HashMap<u32, u32>,
                         bits: u64|
     -> u32 {
        if let Some(&id) = map.get(&bits) {
            id
        } else {
            let lo = get_u32_const(b, u32_map, bits as u32);
            let hi = get_u32_const(b, u32_map, (bits >> 32) as u32);
            let id = b.alloc();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_CONSTANT_COMPOSITE,
                &[ty_v2u32, id, lo, hi],
            );
            map.insert(bits, id);
            id
        }
    };

    let spv_ty_for_scalar = |s: SpirvScalarTy| -> u32 {
        match s {
            SpirvScalarTy::Void => ty_void,
            SpirvScalarTy::Bool => ty_bool,
            SpirvScalarTy::I32 => ty_i32,
            SpirvScalarTy::U32 => ty_u32,
            SpirvScalarTy::F32 => ty_f32,
            SpirvScalarTy::U64 => ty_v2u32,
        }
    };

    let llvm_ty_to_scalar = |ty_id: usize| -> SpirvScalarTy {
        match module.types.get(ty_id) {
            Some(LlvmType::Float) | Some(LlvmType::Half) | Some(LlvmType::Double) => {
                SpirvScalarTy::F32
            }
            Some(LlvmType::Integer(1)) => SpirvScalarTy::Bool,
            Some(LlvmType::Integer(64)) => SpirvScalarTy::U64,
            Some(LlvmType::Integer(_)) => SpirvScalarTy::I32,
            _ => SpirvScalarTy::Void,
        }
    };

    let dxil_op_types = crate::dxil_ops::DxilOpTypes {
        ty_void,
        ty_bool,
        ty_u32,
        ty_i32,
        ty_f32,
        ty_v2u32,
        ty_v2f32,
        ty_v4u32,
        ptr_in_u32,
        glsl_ext,
        c_u32_0,
        c_f32_0,
        c_bool_false,
        c_v2u32_0,
    };
    let console_mem_types = crate::dxil_console_mem::ConsoleMemTypes {
        ty_bool,
        ty_u32,
        ty_i32,
        ty_f32,
        ty_v2u32,
        ty_v2f32,
        ptr_psb_u32,
        ptr_psb_f32,
        glsl_ext,
        c_u32_0,
        c_i32_0,
        c_f32_0,
        c_v2u32_0,
        use_psb64,
    };

    // Materialize constants on demand
    let resolve_val = |vid: usize,
                       vals: &mut HashMap<usize, DxilVal>,
                       b: &mut SpvBuilder,
                       u32_consts: &mut HashMap<u32, u32>,
                       i32_consts: &mut HashMap<i32, u32>,
                       f32_consts: &mut HashMap<u32, u32>,
                       u64_consts: &mut HashMap<u64, u32>|
     -> Result<DxilVal, ShaderBridgeError> {
        resolve_dxil_val(
            module,
            func,
            vid,
            vals,
            b,
            &dxil_op_types,
            u32_consts,
            i32_consts,
            f32_consts,
            u64_consts,
        )
    };

    let mut gep_targets: HashMap<usize, (usize, Vec<usize>)> = HashMap::new();
    let mut global_spv_arrays: HashMap<usize, PrivateGlobalInfo> = HashMap::new();
    let mut c_bool_true: Option<u32> = None;
    let mut null_consts: HashMap<u32, u32> = HashMap::new();
    let mut priv_arr_tys: HashMap<(u32, u32), u32> = HashMap::new();
    let mut workgroup_vars: HashMap<usize, (u32, u32, SpirvScalarTy, Option<u32>)> = HashMap::new();
    let mut fn_allocas: Vec<u32> = Vec::new();
    let mut ptr_sc_scalar_tys: HashMap<(u32, SpirvScalarTy), u32> = HashMap::new();
    let mut fn_array_tys: HashMap<(SpirvScalarTy, u32), (u32, u32)> = HashMap::new();
    let mut subgroup_lane_var: Option<u32> = None;
    let mut subgroup_size_var: Option<u32> = None;
    let mut local_invocation_index_var: Option<u32> = None;
    let add_u64_offset = |b: &mut SpvBuilder, base_uvec2: u32, offset_id: u32| -> u32 {
        let carry_ty = ensure_carry_struct(b);
        let (lo, hi) = split_u64(b, base_uvec2);
        let sum = b.alloc();
        SpvBuilder::emit(&mut b.body, OP_I_ADD_CARRY, &[carry_ty, sum, lo, offset_id]);
        let new_lo = b.alloc();
        SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, new_lo, sum, 0]);
        let carry = b.alloc();
        SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, carry, sum, 1]);
        let new_hi = b.alloc();
        SpvBuilder::emit(&mut b.body, OP_I_ADD, &[ty_u32, new_hi, hi, carry]);
        pack_u64(b, new_lo, new_hi)
    };

    let load_buffer_base_va =
        |b: &mut SpvBuilder, src: BufferSource, u32_consts: &mut HashMap<u32, u32>| -> u32 {
            let vsharp = match src {
                BufferSource::RootDescriptor { member_idx } => {
                    let m_const = get_u32_const(b, u32_consts, member_idx as u32);
                    let ptr = b.alloc();
                    SpvBuilder::emit(
                        &mut b.body,
                        OP_ACCESS_CHAIN,
                        &[ptr_pc_v4u32, ptr, var_pc, m_const],
                    );
                    let v = b.alloc();
                    SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_v4u32, v, ptr]);
                    v
                }
                BufferSource::TableSlot {
                    member_idx,
                    byte_offset,
                } => {
                    let m_const = get_u32_const(b, u32_consts, member_idx as u32);
                    let ptr = b.alloc();
                    SpvBuilder::emit(
                        &mut b.body,
                        OP_ACCESS_CHAIN,
                        &[ptr_pc_v2u32, ptr, var_pc, m_const],
                    );
                    let base = b.alloc();
                    SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_v2u32, base, ptr]);
                    let slot_addr = if byte_offset == 0 {
                        base
                    } else {
                        let off_const = get_u32_const(b, u32_consts, byte_offset);
                        add_u64_offset(b, base, off_const)
                    };
                    let psb_ptr = b.alloc();
                    SpvBuilder::emit(
                        &mut b.body,
                        OP_BITCAST,
                        &[ptr_psb_v4u32, psb_ptr, slot_addr],
                    );
                    let v = b.alloc();
                    SpvBuilder::emit(
                        &mut b.body,
                        OP_LOAD,
                        &[ty_v4u32, v, psb_ptr, MEM_ACCESS_ALIGNED, 16],
                    );
                    v
                }
            };
            let lo = b.alloc();
            SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, lo, vsharp, 0]);
            let hi_raw = b.alloc();
            SpvBuilder::emit(
                &mut b.body,
                OP_COMPOSITE_EXTRACT,
                &[ty_u32, hi_raw, vsharp, 1],
            );
            let mask_const = get_u32_const(b, u32_consts, 0xFFFF);
            let hi = b.alloc();
            SpvBuilder::emit(
                &mut b.body,
                OP_BITWISE_AND,
                &[ty_u32, hi, hi_raw, mask_const],
            );
            let base = b.alloc();
            SpvBuilder::emit(
                &mut b.body,
                OP_COMPOSITE_CONSTRUCT,
                &[ty_v2u32, base, lo, hi],
            );
            base
        };

    let load_heap_vsharp = |b: &mut SpvBuilder,
                            index_id: u32,
                            is_sampler: bool,
                            u32_consts: &mut HashMap<u32, u32>|
     -> Result<u32, ShaderBridgeError> {
        let member_idx = if is_sampler {
            sampler_heap_member
        } else {
            resource_heap_member
        }
        .ok_or(ShaderBridgeError::Unsupported(
            "descriptor heap not mapped in root signature",
        ))?;
        let m_const = get_u32_const(b, u32_consts, member_idx as u32);
        let ptr = b.alloc();
        SpvBuilder::emit(
            &mut b.body,
            OP_ACCESS_CHAIN,
            &[ptr_pc_v4u32, ptr, var_pc, m_const],
        );
        let heap_vsharp = b.alloc();
        SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_v4u32, heap_vsharp, ptr]);
        let h_lo = b.alloc();
        SpvBuilder::emit(
            &mut b.body,
            OP_COMPOSITE_EXTRACT,
            &[ty_u32, h_lo, heap_vsharp, 0],
        );
        let h_hi_raw = b.alloc();
        SpvBuilder::emit(
            &mut b.body,
            OP_COMPOSITE_EXTRACT,
            &[ty_u32, h_hi_raw, heap_vsharp, 1],
        );
        let mask_const = get_u32_const(b, u32_consts, 0xFFFF);
        let h_hi = b.alloc();
        SpvBuilder::emit(
            &mut b.body,
            OP_BITWISE_AND,
            &[ty_u32, h_hi, h_hi_raw, mask_const],
        );
        let heap_base = b.alloc();
        SpvBuilder::emit(
            &mut b.body,
            OP_COMPOSITE_CONSTRUCT,
            &[ty_v2u32, heap_base, h_lo, h_hi],
        );
        let stride = get_u32_const(b, u32_consts, if is_sampler { 16 } else { 32 });
        let byte_off = b.alloc();
        SpvBuilder::emit(&mut b.body, OP_I_MUL, &[ty_u32, byte_off, index_id, stride]);
        let slot_addr = add_u64_offset(b, heap_base, byte_off);
        let psb_ptr = b.alloc();
        SpvBuilder::emit(
            &mut b.body,
            OP_BITCAST,
            &[ptr_psb_v4u32, psb_ptr, slot_addr],
        );
        let vsharp = b.alloc();
        SpvBuilder::emit(
            &mut b.body,
            OP_LOAD,
            &[ty_v4u32, vsharp, psb_ptr, MEM_ACCESS_ALIGNED, 16],
        );
        Ok(vsharp)
    };

    let load_handle_base_va = |b: &mut SpvBuilder,
                               handle: &DxilVal,
                               is_uav: bool,
                               u32_consts: &mut HashMap<u32, u32>|
     -> Result<u32, ShaderBridgeError> {
        match *handle {
            DxilVal::Handle {
                class, register, ..
            } => {
                let src = if is_uav || class == 1 {
                    uav_sources.get(&register).copied()
                } else {
                    srv_sources.get(&register).copied()
                }
                .ok_or(ShaderBridgeError::Unsupported(
                    "SRV/UAV buffer slot not mapped in root signature",
                ))?;
                Ok(load_buffer_base_va(b, src, u32_consts))
            }
            DxilVal::HeapHandle {
                index_id,
                is_sampler,
                ..
            } => {
                let vsharp = load_heap_vsharp(b, index_id, is_sampler, u32_consts)?;
                let lo = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, lo, vsharp, 0]);
                let hi_raw = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_COMPOSITE_EXTRACT,
                    &[ty_u32, hi_raw, vsharp, 1],
                );
                let mask_const = get_u32_const(b, u32_consts, 0xFFFF);
                let hi = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_BITWISE_AND,
                    &[ty_u32, hi, hi_raw, mask_const],
                );
                let base = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[ty_v2u32, base, lo, hi],
                );
                Ok(base)
            }
            _ => Err(ShaderBridgeError::Malformed("expected handle")),
        }
    };

    let load_handle_desc_slot = |b: &mut SpvBuilder,
                                 handle: &DxilVal,
                                 u32_consts: &mut HashMap<u32, u32>|
     -> Result<u32, ShaderBridgeError> {
        match *handle {
            DxilVal::Handle {
                class, register, ..
            } => {
                let src = match class {
                    3 => match sampler_sources.get(&register).copied().ok_or(
                        ShaderBridgeError::Unsupported("sampler slot not mapped in root signature"),
                    )? {
                        SamplerSource::StaticSampler {
                            member_idx,
                            byte_offset,
                        }
                        | SamplerSource::TableSlot {
                            member_idx,
                            byte_offset,
                        } => BufferSource::TableSlot {
                            member_idx,
                            byte_offset,
                        },
                    },
                    1 => uav_sources.get(&register).copied().ok_or(
                        ShaderBridgeError::Unsupported("UAV slot not mapped in root signature"),
                    )?,
                    _ => srv_sources.get(&register).copied().ok_or(
                        ShaderBridgeError::Unsupported("SRV slot not mapped in root signature"),
                    )?,
                };
                let BufferSource::TableSlot {
                    member_idx,
                    byte_offset,
                } = src
                else {
                    return Err(ShaderBridgeError::Unsupported(
                        "texture/sampler requires descriptor table",
                    ));
                };
                let m_const = get_u32_const(b, u32_consts, member_idx as u32);
                let pc_ptr = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_pc_v2u32, pc_ptr, var_pc, m_const],
                );
                let base = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_v2u32, base, pc_ptr]);
                let addr = if byte_offset == 0 {
                    base
                } else {
                    let off_c = get_u32_const(b, u32_consts, byte_offset);
                    add_u64_offset(b, base, off_c)
                };
                let psb_ptr = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ptr_psb_v4u32, psb_ptr, addr]);
                let desc = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_LOAD,
                    &[ty_v4u32, desc, psb_ptr, MEM_ACCESS_ALIGNED, 16],
                );
                let slot = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, slot, desc, 0]);
                SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[slot, DEC_NON_UNIFORM]);
                Ok(slot)
            }
            DxilVal::HeapHandle {
                index_id,
                is_sampler,
                ..
            } => {
                let desc = load_heap_vsharp(b, index_id, is_sampler, u32_consts)?;
                let slot = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, slot, desc, 0]);
                SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[slot, DEC_NON_UNIFORM]);
                Ok(slot)
            }
            _ => Err(ShaderBridgeError::Malformed("expected handle")),
        }
    };

    let coerce_scalar = |b: &mut SpvBuilder,
                         val: u32,
                         from: SpirvScalarTy,
                         to: SpirvScalarTy|
     -> Result<u32, ShaderBridgeError> {
        if from == to {
            return Ok(val);
        }
        let target_ty = spv_ty_for_scalar(to);
        match (from, to) {
            (SpirvScalarTy::I32, SpirvScalarTy::U32)
            | (SpirvScalarTy::U32, SpirvScalarTy::I32)
            | (SpirvScalarTy::F32, SpirvScalarTy::U32)
            | (SpirvScalarTy::F32, SpirvScalarTy::I32)
            | (SpirvScalarTy::U32, SpirvScalarTy::F32)
            | (SpirvScalarTy::I32, SpirvScalarTy::F32) => {
                let out = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_BITCAST, &[target_ty, out, val]);
                Ok(out)
            }
            _ => Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported scalar bitcast in DXIL",
            )),
        }
    };

    let mut bb_phis: Vec<Vec<u32>> = vec![Vec::new(); func.blocks.len()];
    let mut bb_hdr_term: Vec<Vec<u32>> = vec![Vec::new(); func.blocks.len()];
    let mut bb_insts: Vec<Vec<u32>> = vec![Vec::new(); func.blocks.len()];
    let mut bb_term: Vec<Vec<u32>> = vec![Vec::new(); func.blocks.len()];
    let mut pending_phis: Vec<(usize, u32, SpirvScalarTy, &Vec<(usize, usize)>)> = Vec::new();

    let scalar_view_matches = |a: SpirvScalarTy, b: SpirvScalarTy| -> bool {
        a == b
            || matches!(
                (a, b),
                (SpirvScalarTy::I32, SpirvScalarTy::U32) | (SpirvScalarTy::U32, SpirvScalarTy::I32)
            )
    };
    let is_const_zero = |vid: usize| -> bool {
        match module
            .global_consts
            .get(&vid)
            .or_else(|| func.consts.get(&vid))
        {
            Some(LlvmConst::Null(_)) | Some(LlvmConst::Int(_, 0)) => true,
            _ => false,
        }
    };
    let ensure_sc_scalar_ptr = |b: &mut SpvBuilder,
                                map: &mut HashMap<(u32, SpirvScalarTy), u32>,
                                sc: u32,
                                scalar_ty: SpirvScalarTy|
     -> u32 {
        if let Some(&id) = map.get(&(sc, scalar_ty)) {
            id
        } else {
            let spv_ty = spv_ty_for_scalar(scalar_ty);
            let id = b.alloc();
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_POINTER, &[id, sc, spv_ty]);
            map.insert((sc, scalar_ty), id);
            id
        }
    };
    let ensure_fn_array_ty = |b: &mut SpvBuilder,
                              map: &mut HashMap<(SpirvScalarTy, u32), (u32, u32)>,
                              u32_consts: &mut HashMap<u32, u32>,
                              scalar_ty: SpirvScalarTy,
                              len: u32|
     -> (u32, u32) {
        if let Some(&pair) = map.get(&(scalar_ty, len)) {
            pair
        } else {
            let spv_elem_ty = spv_ty_for_scalar(scalar_ty);
            let len_c = get_u32_const(b, u32_consts, len);
            let arr_ty = b.alloc();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_TYPE_ARRAY,
                &[arr_ty, spv_elem_ty, len_c],
            );
            let ptr_arr_ty = b.alloc();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_TYPE_POINTER,
                &[ptr_arr_ty, SC_FUNCTION, arr_ty],
            );
            map.insert((scalar_ty, len), (arr_ty, ptr_arr_ty));
            (arr_ty, ptr_arr_ty)
        }
    };
    let ensure_workgroup_var =
        |gv_id: usize,
         b: &mut SpvBuilder,
         workgroup_vars: &mut HashMap<usize, (u32, u32, SpirvScalarTy, Option<u32>)>,
         ptr_sc_scalar_tys: &mut HashMap<(u32, SpirvScalarTy), u32>,
         u32_consts: &mut HashMap<u32, u32>,
         iface_vars: &mut Vec<u32>|
         -> Result<(u32, u32, SpirvScalarTy, Option<u32>), ShaderBridgeError> {
            if let Some(&cached) = workgroup_vars.get(&gv_id) {
                return Ok(cached);
            }
            let meta = module.global_var_metas[&gv_id];
            let (elem_ty_id, arr_len) = match module.types.get(meta.ty_id) {
                Some(LlvmType::Array(et, len)) => (*et, Some(*len as u32)),
                _ => (meta.ty_id, None),
            };
            let elem_s = llvm_ty_to_scalar(elem_ty_id);
            let spv_elem_ty = match elem_s {
                SpirvScalarTy::F32 => ty_f32,
                SpirvScalarTy::I32 => ty_i32,
                SpirvScalarTy::U32 => ty_u32,
                SpirvScalarTy::Bool => ty_bool,
                SpirvScalarTy::Void => ty_u32,
                SpirvScalarTy::U64 => ty_v2u32,
            };
            let ptr_wg_elem = if elem_s == SpirvScalarTy::Void {
                let p = b.alloc();
                SpvBuilder::emit(
                    &mut b.types_consts,
                    OP_TYPE_POINTER,
                    &[p, SC_WORKGROUP, spv_elem_ty],
                );
                p
            } else {
                ensure_sc_scalar_ptr(b, ptr_sc_scalar_tys, SC_WORKGROUP, elem_s)
            };
            let spv_var = b.alloc();
            if let Some(len) = arr_len {
                let len_c = get_u32_const(b, u32_consts, len);
                let arr_ty = b.alloc();
                SpvBuilder::emit(
                    &mut b.types_consts,
                    OP_TYPE_ARRAY,
                    &[arr_ty, spv_elem_ty, len_c],
                );
                let ptr_wg_arr = b.alloc();
                SpvBuilder::emit(
                    &mut b.types_consts,
                    OP_TYPE_POINTER,
                    &[ptr_wg_arr, SC_WORKGROUP, arr_ty],
                );
                SpvBuilder::emit(
                    &mut b.types_consts,
                    OP_VARIABLE,
                    &[ptr_wg_arr, spv_var, SC_WORKGROUP],
                );
            } else {
                SpvBuilder::emit(
                    &mut b.types_consts,
                    OP_VARIABLE,
                    &[ptr_wg_elem, spv_var, SC_WORKGROUP],
                );
            }
            iface_vars.push(spv_var);
            let entry = (spv_var, ptr_wg_elem, elem_s, arr_len);
            workgroup_vars.insert(gv_id, entry);
            Ok(entry)
        };
    let ensure_private_var = |gv_id: usize,
                              b: &mut SpvBuilder,
                              global_spv_arrays: &mut HashMap<usize, PrivateGlobalInfo>,
                              ptr_sc_scalar_tys: &mut HashMap<(u32, SpirvScalarTy), u32>,
                              u32_consts: &mut HashMap<u32, u32>,
                              i32_consts: &mut HashMap<i32, u32>,
                              f32_consts: &mut HashMap<u32, u32>,
                              u64_consts: &mut HashMap<u64, u32>,
                              c_bool_true: &mut Option<u32>,
                              null_consts: &mut HashMap<u32, u32>,
                              priv_arr_tys: &mut HashMap<(u32, u32), u32>,
                              iface_vars: &mut Vec<u32>|
     -> Result<PrivateGlobalInfo, ShaderBridgeError> {
        if let Some(cached) = global_spv_arrays.get(&gv_id) {
            return Ok(cached.clone());
        }
        let meta = module.global_var_metas.get(&gv_id).copied().ok_or(
            ShaderBridgeError::UnsupportedDxil("missing global variable metadata"),
        )?;
        let (_, backing_s, dims) = unwrap_private_global_type(&module.types, meta.ty_id).ok_or(
            ShaderBridgeError::UnsupportedDxil("unsupported private global type in DXIL"),
        )?;
        let init_c =
            if let Some(&init_id) = module.global_vars.get(&gv_id) {
                Some(module.global_consts.get(&init_id).ok_or(
                    ShaderBridgeError::UnsupportedDxil("missing global initializer constant"),
                )?)
            } else if meta.is_constant {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "load from uninitialized global in DXIL",
                ));
            } else {
                None
            };
        let spv_elem_ty = spv_ty_for_scalar(backing_s);
        let mut level_spv_tys = Vec::with_capacity(dims.len() + 1);
        let mut cur_spv_ty = spv_elem_ty;
        level_spv_tys.push(cur_spv_ty);
        for &dim in dims.iter().rev() {
            if let Some(&cached) = priv_arr_tys.get(&(cur_spv_ty, dim)) {
                cur_spv_ty = cached;
            } else {
                let len_c = get_u32_const(b, u32_consts, dim);
                let arr_ty = b.alloc();
                SpvBuilder::emit(
                    &mut b.types_consts,
                    OP_TYPE_ARRAY,
                    &[arr_ty, cur_spv_ty, len_c],
                );
                priv_arr_tys.insert((cur_spv_ty, dim), arr_ty);
                cur_spv_ty = arr_ty;
            }
            level_spv_tys.push(cur_spv_ty);
        }
        level_spv_tys.reverse();
        let init_spv_id = build_private_global_init_const(
            module,
            b,
            meta.ty_id,
            &level_spv_tys,
            init_c,
            ty_bool,
            ty_u32,
            ty_i32,
            ty_f32,
            ty_v2u32,
            u32_consts,
            i32_consts,
            f32_consts,
            u64_consts,
            c_bool_true,
            c_bool_false,
            null_consts,
        )?;
        let ptr_priv_elem = ensure_sc_scalar_ptr(b, ptr_sc_scalar_tys, SC_PRIVATE, backing_s);
        let ptr_priv_var = if dims.is_empty() {
            ptr_priv_elem
        } else {
            let pv = b.alloc();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_TYPE_POINTER,
                &[pv, SC_PRIVATE, level_spv_tys[0]],
            );
            pv
        };
        let var_id = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_VARIABLE,
            &[ptr_priv_var, var_id, SC_PRIVATE, init_spv_id],
        );
        iface_vars.push(var_id);
        let info = PrivateGlobalInfo {
            spv_var_id: var_id,
            ptr_priv_elem,
            backing_s,
            dims,
            is_constant: meta.is_constant,
        };
        global_spv_arrays.insert(gv_id, info.clone());
        Ok(info)
    };

    // Verify SSA dominance for reachable non-phi instruction uses so a forward-referenced
    // value defined in a sibling block cannot pass emission simply because DFS RPO happened
    // to visit the sibling first.
    {
        let mut def_loc: HashMap<usize, (usize, usize)> = HashMap::new();
        for &bb in &cfg.rpo {
            for (inst_idx, inst) in func.blocks[bb].iter().enumerate() {
                if let Some(res_id) = instruction_result_id(inst) {
                    def_loc.insert(res_id, (bb, inst_idx));
                }
            }
        }
        let check_use =
            |vid: usize, use_bb: usize, use_idx: usize| -> Result<(), ShaderBridgeError> {
                if let Some(&(def_bb, def_idx)) = def_loc.get(&vid) {
                    let ok = if def_bb == use_bb {
                        def_idx < use_idx
                    } else {
                        cfg.dominates(def_bb, use_bb)
                    };
                    if !ok {
                        return Err(ShaderBridgeError::Malformed("unresolved DXIL SSA value"));
                    }
                }
                Ok(())
            };
        for &bb in &cfg.rpo {
            for (inst_idx, inst) in func.blocks[bb].iter().enumerate() {
                match inst {
                    LlvmInst::BinOp { lhs, rhs, .. } | LlvmInst::Cmp { lhs, rhs, .. } => {
                        check_use(*lhs, bb, inst_idx)?;
                        check_use(*rhs, bb, inst_idx)?;
                    }
                    LlvmInst::Cast { val, .. } => check_use(*val, bb, inst_idx)?,
                    LlvmInst::Select {
                        cond, t_val, f_val, ..
                    } => {
                        check_use(*cond, bb, inst_idx)?;
                        check_use(*t_val, bb, inst_idx)?;
                        check_use(*f_val, bb, inst_idx)?;
                    }
                    LlvmInst::ExtractVal { agg, .. } => check_use(*agg, bb, inst_idx)?,
                    LlvmInst::InsertVal { agg, val, .. } => {
                        check_use(*agg, bb, inst_idx)?;
                        check_use(*val, bb, inst_idx)?;
                    }
                    LlvmInst::Gep { ptr, indices, .. } => {
                        check_use(*ptr, bb, inst_idx)?;
                        for &idx in indices {
                            check_use(idx, bb, inst_idx)?;
                        }
                    }
                    LlvmInst::Load { ptr, .. } => check_use(*ptr, bb, inst_idx)?,
                    LlvmInst::Store { ptr, val } | LlvmInst::AtomicRmw { ptr, val, .. } => {
                        check_use(*ptr, bb, inst_idx)?;
                        check_use(*val, bb, inst_idx)?;
                    }
                    LlvmInst::Call { args, .. } => {
                        for &arg in args {
                            check_use(arg, bb, inst_idx)?;
                        }
                    }
                    LlvmInst::BrCond { cond, .. } | LlvmInst::Switch { cond, .. } => {
                        check_use(*cond, bb, inst_idx)?;
                    }
                    LlvmInst::Ret(Some(val)) => check_use(*val, bb, inst_idx)?,
                    LlvmInst::Alloca { .. }
                    | LlvmInst::Phi { .. }
                    | LlvmInst::Br { .. }
                    | LlvmInst::Ret(None)
                    | LlvmInst::Unreachable
                    | LlvmInst::UnsupportedTerminator(_)
                    | LlvmInst::AuditPlaceholder { .. } => {}
                }
            }
        }
    }

    // Pre-allocate SPIR-V IDs for all reachable OpPhi instructions so forward/back-edge
    // references inside loop bodies resolve to the right ID.
    for &bb in &cfg.rpo {
        for inst in &func.blocks[bb] {
            if let LlvmInst::Phi {
                res_id,
                ty,
                incoming,
            } = inst
            {
                let dst_s = llvm_ty_to_scalar(*ty);
                let phi_id = b.alloc();
                vals.insert(*res_id, DxilVal::Scalar(phi_id, dst_s));
                pending_phis.push((bb, phi_id, dst_s, incoming));
            }
        }
    }

    for &bb in &cfg.rpo {
        b.body.clear();
        let initial_block_lbl = loop_hdr_body_lbl.get(&bb).copied().unwrap_or(bb_lbls[bb]);
        let mut cur_block_lbl = initial_block_lbl;
        let mut terminated = false;
        for inst in &func.blocks[bb] {
            match inst {
                LlvmInst::BinOp {
                    res_id,
                    ty,
                    lhs,
                    rhs,
                    opcode,
                } => {
                    let lv = resolve_val(
                        *lhs,
                        &mut vals,
                        &mut b,
                        &mut u32_consts,
                        &mut i32_consts,
                        &mut f32_consts,
                        &mut u64_consts,
                    )?;
                    let rv = resolve_val(
                        *rhs,
                        &mut vals,
                        &mut b,
                        &mut u32_consts,
                        &mut i32_consts,
                        &mut f32_consts,
                        &mut u64_consts,
                    )?;
                    let (DxilVal::Scalar(l_id, l_ty), DxilVal::Scalar(r_id, r_ty)) = (lv, rv)
                    else {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "non-scalar BINOP in DXIL",
                        ));
                    };
                    if l_ty == SpirvScalarTy::U64
                        || r_ty == SpirvScalarTy::U64
                        || llvm_ty_to_scalar(*ty) == SpirvScalarTy::U64
                    {
                        if l_ty != SpirvScalarTy::U64
                            || r_ty != SpirvScalarTy::U64
                            || llvm_ty_to_scalar(*ty) != SpirvScalarTy::U64
                        {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported 64-bit integer operation in DXIL",
                            ));
                        }
                        let out = match *opcode {
                            0 => {
                                let carry_ty = ensure_carry_struct(&mut b);
                                let (lo_a, hi_a) = split_u64(&mut b, l_id);
                                let (lo_b, hi_b) = split_u64(&mut b, r_id);
                                let sum = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_I_ADD_CARRY,
                                    &[carry_ty, sum, lo_a, lo_b],
                                );
                                let lo = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[ty_u32, lo, sum, 0],
                                );
                                let carry = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[ty_u32, carry, sum, 1],
                                );
                                let hi_ab = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_I_ADD,
                                    &[ty_u32, hi_ab, hi_a, hi_b],
                                );
                                let hi = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_I_ADD,
                                    &[ty_u32, hi, hi_ab, carry],
                                );
                                pack_u64(&mut b, lo, hi)
                            }
                            1 => {
                                let carry_ty = ensure_carry_struct(&mut b);
                                let (lo_a, hi_a) = split_u64(&mut b, l_id);
                                let (lo_b, hi_b) = split_u64(&mut b, r_id);
                                let diff = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_I_SUB_BORROW,
                                    &[carry_ty, diff, lo_a, lo_b],
                                );
                                let lo = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[ty_u32, lo, diff, 0],
                                );
                                let borrow = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[ty_u32, borrow, diff, 1],
                                );
                                let hi_ab = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_I_SUB,
                                    &[ty_u32, hi_ab, hi_a, hi_b],
                                );
                                let hi = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_I_SUB,
                                    &[ty_u32, hi, hi_ab, borrow],
                                );
                                pack_u64(&mut b, lo, hi)
                            }
                            2 => {
                                let carry_ty = ensure_carry_struct(&mut b);
                                crate::dxil_i64::emit_mul_u64(
                                    &mut b, ty_u32, ty_v2u32, carry_ty, l_id, r_id,
                                )
                            }
                            7 | 8 | 9 => {
                                let (lo_a, hi_a) = split_u64(&mut b, l_id);
                                let rhs_lo = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[ty_u32, rhs_lo, r_id, 0],
                                );
                                let c0 = c_u32_0;
                                let c31 = get_u32_const(&mut b, &mut u32_consts, 31);
                                let c32 = get_u32_const(&mut b, &mut u32_consts, 32);
                                let c63 = get_u32_const(&mut b, &mut u32_consts, 63);

                                // Every shift operand is strictly in [0, 31] (no eager-arm OpSelect UB).
                                let s = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_BITWISE_AND,
                                    &[ty_u32, s, rhs_lo, c63],
                                );
                                let s_lo = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_BITWISE_AND,
                                    &[ty_u32, s_lo, s, c31],
                                );
                                let neg_s = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_I_SUB,
                                    &[ty_u32, neg_s, c32, s_lo],
                                );
                                let inv = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_BITWISE_AND,
                                    &[ty_u32, inv, neg_s, c31],
                                );
                                let is_zero_lo = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_I_EQUAL,
                                    &[ty_bool, is_zero_lo, s_lo, c0],
                                );
                                let ge32 = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_U_GREATER_THAN_EQUAL,
                                    &[ty_bool, ge32, s, c32],
                                );

                                match *opcode {
                                    7 => {
                                        let lo_small = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_SHIFT_LEFT_LOGICAL,
                                            &[ty_u32, lo_small, lo_a, s_lo],
                                        );
                                        let hi_shift = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_SHIFT_LEFT_LOGICAL,
                                            &[ty_u32, hi_shift, hi_a, s_lo],
                                        );
                                        let carry_raw = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_SHIFT_RIGHT_LOGICAL,
                                            &[ty_u32, carry_raw, lo_a, inv],
                                        );
                                        let carry = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_SELECT,
                                            &[ty_u32, carry, is_zero_lo, c0, carry_raw],
                                        );
                                        let hi_small = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_BITWISE_OR,
                                            &[ty_u32, hi_small, hi_shift, carry],
                                        );
                                        let out_lo = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_SELECT,
                                            &[ty_u32, out_lo, ge32, c0, lo_small],
                                        );
                                        let out_hi = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_SELECT,
                                            &[ty_u32, out_hi, ge32, lo_small, hi_small],
                                        );
                                        pack_u64(&mut b, out_lo, out_hi)
                                    }
                                    8 => {
                                        let hi_small = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_SHIFT_RIGHT_LOGICAL,
                                            &[ty_u32, hi_small, hi_a, s_lo],
                                        );
                                        let lo_shift = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_SHIFT_RIGHT_LOGICAL,
                                            &[ty_u32, lo_shift, lo_a, s_lo],
                                        );
                                        let borrow_raw = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_SHIFT_LEFT_LOGICAL,
                                            &[ty_u32, borrow_raw, hi_a, inv],
                                        );
                                        let borrow = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_SELECT,
                                            &[ty_u32, borrow, is_zero_lo, c0, borrow_raw],
                                        );
                                        let lo_small = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_BITWISE_OR,
                                            &[ty_u32, lo_small, lo_shift, borrow],
                                        );
                                        let out_lo = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_SELECT,
                                            &[ty_u32, out_lo, ge32, hi_small, lo_small],
                                        );
                                        let out_hi = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_SELECT,
                                            &[ty_u32, out_hi, ge32, c0, hi_small],
                                        );
                                        pack_u64(&mut b, out_lo, out_hi)
                                    }
                                    _ => {
                                        let hi_i = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_BITCAST,
                                            &[ty_i32, hi_i, hi_a],
                                        );
                                        let hi_small_i = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_SHIFT_RIGHT_ARITHMETIC,
                                            &[ty_i32, hi_small_i, hi_i, s_lo],
                                        );
                                        let hi_small = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_BITCAST,
                                            &[ty_u32, hi_small, hi_small_i],
                                        );
                                        let sign_fill_i = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_SHIFT_RIGHT_ARITHMETIC,
                                            &[ty_i32, sign_fill_i, hi_i, c31],
                                        );
                                        let sign_fill = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_BITCAST,
                                            &[ty_u32, sign_fill, sign_fill_i],
                                        );
                                        let lo_shift = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_SHIFT_RIGHT_LOGICAL,
                                            &[ty_u32, lo_shift, lo_a, s_lo],
                                        );
                                        let borrow_raw = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_SHIFT_LEFT_LOGICAL,
                                            &[ty_u32, borrow_raw, hi_a, inv],
                                        );
                                        let borrow = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_SELECT,
                                            &[ty_u32, borrow, is_zero_lo, c0, borrow_raw],
                                        );
                                        let lo_small = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_BITWISE_OR,
                                            &[ty_u32, lo_small, lo_shift, borrow],
                                        );
                                        let out_lo = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_SELECT,
                                            &[ty_u32, out_lo, ge32, hi_small, lo_small],
                                        );
                                        let out_hi = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_SELECT,
                                            &[ty_u32, out_hi, ge32, sign_fill, hi_small],
                                        );
                                        pack_u64(&mut b, out_lo, out_hi)
                                    }
                                }
                            }
                            10 | 11 | 12 => {
                                let spv_op = match *opcode {
                                    10 => OP_BITWISE_AND,
                                    11 => OP_BITWISE_OR,
                                    _ => OP_BITWISE_XOR,
                                };
                                let o = b.alloc();
                                SpvBuilder::emit(&mut b.body, spv_op, &[ty_v2u32, o, l_id, r_id]);
                                o
                            }
                            _ => {
                                return Err(ShaderBridgeError::UnsupportedDxil(
                                    "unsupported 64-bit integer operation in DXIL",
                                ));
                            }
                        };
                        vals.insert(*res_id, DxilVal::Scalar(out, SpirvScalarTy::U64));
                        continue;
                    }
                    let is_float =
                        llvm_ty_to_scalar(*ty) == SpirvScalarTy::F32 || l_ty == SpirvScalarTy::F32;
                    let target_s = if is_float {
                        SpirvScalarTy::F32
                    } else if matches!(*opcode, 3 | 5) {
                        SpirvScalarTy::U32
                    } else if matches!(*opcode, 4 | 6) {
                        SpirvScalarTy::I32
                    } else {
                        l_ty
                    };
                    let l_c = coerce_scalar(&mut b, l_id, l_ty, target_s)?;
                    let r_c = coerce_scalar(&mut b, r_id, r_ty, target_s)?;
                    let spv_ty = spv_ty_for_scalar(target_s);
                    let spv_op = match (*opcode, is_float) {
                        (0, true) => OP_F_ADD,
                        (1, true) => OP_F_SUB,
                        (2, true) => OP_F_MUL,
                        (4, true) => OP_F_DIV,
                        (6, true) => OP_F_REM,
                        (0, false) => OP_I_ADD,
                        (1, false) => OP_I_SUB,
                        (2, false) => OP_I_MUL,
                        (3, false) => OP_U_DIV,
                        (4, false) => OP_S_DIV,
                        (5, false) => OP_U_MOD,
                        (6, false) => OP_S_REM,
                        (7, false) => OP_SHIFT_LEFT_LOGICAL,
                        (8, false) => OP_SHIFT_RIGHT_LOGICAL,
                        (9, false) => OP_SHIFT_RIGHT_ARITHMETIC,
                        (10, false) if target_s == SpirvScalarTy::Bool => OP_LOGICAL_AND,
                        (11, false) if target_s == SpirvScalarTy::Bool => OP_LOGICAL_OR,
                        (12, false) if target_s == SpirvScalarTy::Bool => OP_LOGICAL_NOT_EQUAL,
                        (10, false) => OP_BITWISE_AND,
                        (11, false) => OP_BITWISE_OR,
                        (12, false) => OP_BITWISE_XOR,
                        _ => {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported LLVM BINOP opcode in DXIL",
                            ));
                        }
                    };
                    let out = b.alloc();
                    SpvBuilder::emit(&mut b.body, spv_op, &[spv_ty, out, l_c, r_c]);
                    vals.insert(*res_id, DxilVal::Scalar(out, target_s));
                }
                LlvmInst::Cast {
                    res_id,
                    ty,
                    val,
                    opcode,
                } => {
                    let src_llvm = func.val_types.get(*val).and_then(|&t| module.types.get(t));
                    let dst_llvm = module.types.get(*ty);
                    let val_is_ptr = matches!(vals.get(val), Some(DxilVal::Ptr { .. }));
                    let src_is_ptr_ty =
                        val_is_ptr || matches!(src_llvm, Some(LlvmType::Pointer(_)));
                    let dst_is_ptr_ty = matches!(dst_llvm, Some(LlvmType::Pointer(_)));
                    let is_known_global_ptr = gep_targets.contains_key(val)
                        || module.global_var_metas.contains_key(val)
                        || module.global_vars.contains_key(val)
                        || matches!(
                            func.consts
                                .get(val)
                                .or_else(|| module.global_consts.get(val)),
                            Some(LlvmConst::CeGep { .. })
                        );
                    if *opcode == 9 && (src_is_ptr_ty || is_known_global_ptr) {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported pointer cast in DXIL",
                        ));
                    }
                    if *opcode == 10 && (src_is_ptr_ty || dst_is_ptr_ty) {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported pointer cast in DXIL",
                        ));
                    }
                    if *opcode == 11 && (val_is_ptr || src_is_ptr_ty || dst_is_ptr_ty) {
                        let (
                            Some(LlvmType::Pointer(src_inner)),
                            Some(LlvmType::Pointer(dst_inner)),
                        ) = (src_llvm, dst_llvm)
                        else {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported pointer bitcast in DXIL",
                            ));
                        };
                        let src_ptr = if let Some(&DxilVal::Ptr {
                            spv_ptr_id,
                            backing_scalar_ty,
                            view_scalar_ty,
                            is_array_root,
                            array_len,
                            kind,
                            is_readonly,
                        }) = vals.get(val)
                        {
                            (
                                spv_ptr_id,
                                backing_scalar_ty,
                                view_scalar_ty,
                                is_array_root,
                                array_len,
                                kind,
                                is_readonly,
                            )
                        } else {
                            let resolved_gep = resolve_gep_chain(module, func, &gep_targets, *val);
                            let gv_id = resolved_gep
                                .as_ref()
                                .map(|(gv, _)| *gv)
                                .or_else(|| {
                                    (module.global_var_metas.contains_key(val)
                                        || module.global_vars.contains_key(val))
                                    .then_some(*val)
                                })
                                .ok_or(ShaderBridgeError::UnsupportedDxil(
                                    "unsupported pointer bitcast in DXIL",
                                ))?;
                            let is_tgsm = module
                                .global_var_metas
                                .get(&gv_id)
                                .is_some_and(|m| m.addrspace == 3);
                            let is_priv = module
                                .global_var_metas
                                .get(&gv_id)
                                .is_some_and(|m| m.addrspace == 0);
                            let (spv_var, ptr_elem, backing_s, arr_len, kind, is_readonly) =
                                if is_tgsm {
                                    let (sv, pe, bs, al) = ensure_workgroup_var(
                                        gv_id,
                                        &mut b,
                                        &mut workgroup_vars,
                                        &mut ptr_sc_scalar_tys,
                                        &mut u32_consts,
                                        &mut iface_vars,
                                    )?;
                                    (sv, pe, bs, al, DxilPtrKind::Workgroup, false)
                                } else if is_priv {
                                    let info = ensure_private_var(
                                        gv_id,
                                        &mut b,
                                        &mut global_spv_arrays,
                                        &mut ptr_sc_scalar_tys,
                                        &mut u32_consts,
                                        &mut i32_consts,
                                        &mut f32_consts,
                                        &mut u64_consts,
                                        &mut c_bool_true,
                                        &mut null_consts,
                                        &mut priv_arr_tys,
                                        &mut iface_vars,
                                    )?;
                                    if info.dims.len() > 1 {
                                        return Err(ShaderBridgeError::UnsupportedDxil(
                                            "unsupported pointer bitcast in DXIL",
                                        ));
                                    }
                                    (
                                        info.spv_var_id,
                                        info.ptr_priv_elem,
                                        info.backing_s,
                                        info.dims.first().copied(),
                                        DxilPtrKind::Private,
                                        info.is_constant,
                                    )
                                } else {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported pointer bitcast in DXIL",
                                    ));
                                };
                            if !matches!(
                                backing_s,
                                SpirvScalarTy::F32 | SpirvScalarTy::I32 | SpirvScalarTy::U32
                            ) {
                                return Err(ShaderBridgeError::UnsupportedDxil(
                                    "unsupported pointer bitcast in DXIL",
                                ));
                            }
                            if let Some((_, idx_vids)) = resolved_gep.as_ref()
                                && !idx_vids.is_empty()
                            {
                                if idx_vids.len() != 1 || arr_len.is_none() {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported pointer bitcast in DXIL",
                                    ));
                                }
                                let idx_vid = idx_vids[0];
                                if let Some(LlvmConst::Int(_, c)) = func
                                    .consts
                                    .get(&idx_vid)
                                    .or_else(|| module.global_consts.get(&idx_vid))
                                {
                                    if *c < 0
                                        || arr_len.is_some_and(|l| (*c as u64) >= u64::from(l))
                                    {
                                        return Err(ShaderBridgeError::Malformed(
                                            "DXIL GEP index out of range",
                                        ));
                                    }
                                }
                                let DxilVal::Scalar(idx_id, idx_s) = resolve_val(
                                    idx_vid,
                                    &mut vals,
                                    &mut b,
                                    &mut u32_consts,
                                    &mut i32_consts,
                                    &mut f32_consts,
                                    &mut u64_consts,
                                )?
                                else {
                                    return Err(ShaderBridgeError::Malformed(
                                        "non-scalar GEP index",
                                    ));
                                };
                                if !matches!(idx_s, SpirvScalarTy::I32 | SpirvScalarTy::U32) {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported GEP index type in DXIL",
                                    ));
                                }
                                let idx_u32 =
                                    coerce_scalar(&mut b, idx_id, idx_s, SpirvScalarTy::U32)?;
                                let ep = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_ACCESS_CHAIN,
                                    &[ptr_elem, ep, spv_var, idx_u32],
                                );
                                (ep, backing_s, backing_s, false, None, kind, is_readonly)
                            } else {
                                (
                                    spv_var,
                                    backing_s,
                                    backing_s,
                                    arr_len.is_some(),
                                    arr_len,
                                    kind,
                                    is_readonly,
                                )
                            }
                        };
                        let (
                            spv_ptr_id,
                            backing_scalar_ty,
                            _old_view,
                            src_is_arr,
                            _src_len,
                            kind,
                            is_readonly,
                        ) = src_ptr;
                        let scalar_32 = |tid: usize| -> Option<SpirvScalarTy> {
                            match module.types.get(tid) {
                                Some(LlvmType::Float) => Some(SpirvScalarTy::F32),
                                Some(LlvmType::Integer(32)) => Some(SpirvScalarTy::I32),
                                _ => None,
                            }
                        };
                        let dst_ptr =
                            match (module.types.get(*src_inner), module.types.get(*dst_inner)) {
                                (
                                    Some(LlvmType::Float | LlvmType::Integer(32)),
                                    Some(LlvmType::Float | LlvmType::Integer(32)),
                                ) if !src_is_arr => {
                                    let dst_view = scalar_32(*dst_inner).ok_or(
                                        ShaderBridgeError::UnsupportedDxil(
                                            "unsupported pointer bitcast in DXIL",
                                        ),
                                    )?;
                                    DxilVal::Ptr {
                                        spv_ptr_id,
                                        backing_scalar_ty,
                                        view_scalar_ty: dst_view,
                                        is_array_root: false,
                                        array_len: None,
                                        kind,
                                        is_readonly,
                                    }
                                }
                                (Some(LlvmType::Array(s1, n1)), Some(LlvmType::Array(s2, n2)))
                                    if src_is_arr && n1 == n2 && scalar_32(*s1).is_some() =>
                                {
                                    let dst_view = scalar_32(*s2).ok_or(
                                        ShaderBridgeError::UnsupportedDxil(
                                            "unsupported pointer bitcast in DXIL",
                                        ),
                                    )?;
                                    DxilVal::Ptr {
                                        spv_ptr_id,
                                        backing_scalar_ty,
                                        view_scalar_ty: dst_view,
                                        is_array_root: true,
                                        array_len: Some(*n2 as u32),
                                        kind,
                                        is_readonly,
                                    }
                                }
                                (
                                    Some(LlvmType::Array(s1, _)),
                                    Some(LlvmType::Float | LlvmType::Integer(32)),
                                ) if src_is_arr && scalar_32(*s1).is_some() => {
                                    let dst_view = scalar_32(*dst_inner).ok_or(
                                        ShaderBridgeError::UnsupportedDxil(
                                            "unsupported pointer bitcast in DXIL",
                                        ),
                                    )?;
                                    let ptr_sc_backing = ensure_sc_scalar_ptr(
                                        &mut b,
                                        &mut ptr_sc_scalar_tys,
                                        kind.storage_class(),
                                        backing_scalar_ty,
                                    );
                                    let ep = b.alloc();
                                    SpvBuilder::emit(
                                        &mut b.body,
                                        OP_ACCESS_CHAIN,
                                        &[ptr_sc_backing, ep, spv_ptr_id, c_u32_0],
                                    );
                                    DxilVal::Ptr {
                                        spv_ptr_id: ep,
                                        backing_scalar_ty,
                                        view_scalar_ty: dst_view,
                                        is_array_root: false,
                                        array_len: None,
                                        kind,
                                        is_readonly,
                                    }
                                }
                                _ => {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported pointer bitcast in DXIL",
                                    ));
                                }
                            };
                        vals.insert(*res_id, dst_ptr);
                        continue;
                    }
                    let sv = resolve_val(
                        *val,
                        &mut vals,
                        &mut b,
                        &mut u32_consts,
                        &mut i32_consts,
                        &mut f32_consts,
                        &mut u64_consts,
                    )?;
                    let DxilVal::Scalar(v_id, v_ty) = sv else {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "non-scalar CAST in DXIL",
                        ));
                    };
                    let dst_s = llvm_ty_to_scalar(*ty);
                    if v_ty == SpirvScalarTy::U64 || dst_s == SpirvScalarTy::U64 {
                        let src_llvm = func.val_types.get(*val).and_then(|&t| module.types.get(t));
                        let dst_llvm = module.types.get(*ty);
                        let (out, out_s) = match (*opcode, src_llvm, dst_llvm) {
                            (1, src, Some(LlvmType::Integer(64)))
                                if matches!(src, Some(LlvmType::Integer(1)))
                                    || v_ty == SpirvScalarTy::Bool =>
                            {
                                let c1 = get_u64_const(&mut b, &mut u64_consts, &mut u32_consts, 1);
                                let o = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_SELECT,
                                    &[ty_v2u32, o, v_id, c1, c_v2u32_0],
                                );
                                (o, SpirvScalarTy::U64)
                            }
                            (1, Some(LlvmType::Integer(32)), Some(LlvmType::Integer(64))) => {
                                let lo = coerce_scalar(&mut b, v_id, v_ty, SpirvScalarTy::U32)?;
                                (pack_u64(&mut b, lo, c_u32_0), SpirvScalarTy::U64)
                            }
                            (2, src, Some(LlvmType::Integer(64)))
                                if matches!(src, Some(LlvmType::Integer(1)))
                                    || v_ty == SpirvScalarTy::Bool =>
                            {
                                let c_all1 = get_u64_const(
                                    &mut b,
                                    &mut u64_consts,
                                    &mut u32_consts,
                                    u64::MAX,
                                );
                                let o = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_SELECT,
                                    &[ty_v2u32, o, v_id, c_all1, c_v2u32_0],
                                );
                                (o, SpirvScalarTy::U64)
                            }
                            (2, Some(LlvmType::Integer(32)), Some(LlvmType::Integer(64))) => {
                                let v_i = coerce_scalar(&mut b, v_id, v_ty, SpirvScalarTy::I32)?;
                                let c31 = get_u32_const(&mut b, &mut u32_consts, 31);
                                let hi_i = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_SHIFT_RIGHT_ARITHMETIC,
                                    &[ty_i32, hi_i, v_i, c31],
                                );
                                let lo = b.alloc();
                                SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ty_u32, lo, v_i]);
                                let hi = b.alloc();
                                SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ty_u32, hi, hi_i]);
                                (pack_u64(&mut b, lo, hi), SpirvScalarTy::U64)
                            }
                            (0, Some(LlvmType::Integer(64)), Some(LlvmType::Integer(32))) => {
                                let lo = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[ty_u32, lo, v_id, 0],
                                );
                                let o = b.alloc();
                                SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ty_i32, o, lo]);
                                (o, SpirvScalarTy::I32)
                            }
                            (0, Some(LlvmType::Integer(64)), Some(LlvmType::Integer(1))) => {
                                let lo = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[ty_u32, lo, v_id, 0],
                                );
                                let c1 = get_u32_const(&mut b, &mut u32_consts, 1);
                                let m = b.alloc();
                                SpvBuilder::emit(&mut b.body, OP_BITWISE_AND, &[ty_u32, m, lo, c1]);
                                let o = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_I_NOT_EQUAL,
                                    &[ty_bool, o, m, c_u32_0],
                                );
                                (o, SpirvScalarTy::Bool)
                            }
                            (11, Some(LlvmType::Integer(64)), Some(LlvmType::Integer(64))) => {
                                (v_id, SpirvScalarTy::U64)
                            }
                            _ => {
                                return Err(ShaderBridgeError::UnsupportedDxil(
                                    "unsupported 64-bit integer cast in DXIL",
                                ));
                            }
                        };
                        vals.insert(*res_id, DxilVal::Scalar(out, out_s));
                        continue;
                    }
                    let spv_ty = spv_ty_for_scalar(dst_s);
                    let out = match *opcode {
                        3 => {
                            let c = coerce_scalar(&mut b, v_id, v_ty, SpirvScalarTy::F32)?;
                            let o = b.alloc();
                            SpvBuilder::emit(&mut b.body, OP_CONVERT_F_TO_U, &[ty_u32, o, c]);
                            o
                        }
                        4 => {
                            let c = coerce_scalar(&mut b, v_id, v_ty, SpirvScalarTy::F32)?;
                            let o = b.alloc();
                            SpvBuilder::emit(&mut b.body, OP_CONVERT_F_TO_S, &[ty_i32, o, c]);
                            o
                        }
                        5 => {
                            let c = coerce_scalar(&mut b, v_id, v_ty, SpirvScalarTy::U32)?;
                            let o = b.alloc();
                            SpvBuilder::emit(&mut b.body, OP_CONVERT_U_TO_F, &[ty_f32, o, c]);
                            o
                        }
                        6 => {
                            let c = coerce_scalar(&mut b, v_id, v_ty, SpirvScalarTy::I32)?;
                            let o = b.alloc();
                            SpvBuilder::emit(&mut b.body, OP_CONVERT_S_TO_F, &[ty_f32, o, c]);
                            o
                        }
                        11 => {
                            if v_ty == dst_s {
                                v_id
                            } else {
                                let o = b.alloc();
                                SpvBuilder::emit(&mut b.body, OP_BITCAST, &[spv_ty, o, v_id]);
                                o
                            }
                        }
                        0 if dst_s == SpirvScalarTy::Bool && v_ty != SpirvScalarTy::Bool => {
                            let one = get_i32_const(&mut b, &mut i32_consts, 1);
                            let v_i = coerce_scalar(&mut b, v_id, v_ty, SpirvScalarTy::I32)?;
                            let masked = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_BITWISE_AND,
                                &[ty_i32, masked, v_i, one],
                            );
                            let o = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_I_NOT_EQUAL,
                                &[ty_bool, o, masked, c_i32_0],
                            );
                            o
                        }
                        1 | 2 if v_ty == SpirvScalarTy::Bool && dst_s != SpirvScalarTy::Bool => {
                            let true_val = if *opcode == 1 { 1 } else { -1 };
                            let tv = get_i32_const(&mut b, &mut i32_consts, true_val);
                            let fv = c_i32_0;
                            let sel = b.alloc();
                            SpvBuilder::emit(&mut b.body, OP_SELECT, &[ty_i32, sel, v_id, tv, fv]);
                            coerce_scalar(&mut b, sel, SpirvScalarTy::I32, dst_s)?
                        }
                        0 | 1 | 2 | 7 | 8 => v_id,
                        _ => {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported LLVM CAST opcode in DXIL",
                            ));
                        }
                    };
                    vals.insert(*res_id, DxilVal::Scalar(out, dst_s));
                }
                LlvmInst::Cmp {
                    res_id,
                    lhs,
                    rhs,
                    pred,
                } => {
                    let lv = resolve_val(
                        *lhs,
                        &mut vals,
                        &mut b,
                        &mut u32_consts,
                        &mut i32_consts,
                        &mut f32_consts,
                        &mut u64_consts,
                    )?;
                    let rv = resolve_val(
                        *rhs,
                        &mut vals,
                        &mut b,
                        &mut u32_consts,
                        &mut i32_consts,
                        &mut f32_consts,
                        &mut u64_consts,
                    )?;
                    let (DxilVal::Scalar(l_id, l_ty), DxilVal::Scalar(r_id, r_ty)) = (lv, rv)
                    else {
                        return Err(ShaderBridgeError::UnsupportedDxil("non-scalar CMP in DXIL"));
                    };
                    if l_ty == SpirvScalarTy::U64 || r_ty == SpirvScalarTy::U64 {
                        if l_ty != SpirvScalarTy::U64 || r_ty != SpirvScalarTy::U64 {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported 64-bit integer comparison in DXIL",
                            ));
                        }
                        let (lo_a, hi_a) = split_u64(&mut b, l_id);
                        let (lo_b, hi_b) = split_u64(&mut b, r_id);
                        let out = match *pred {
                            32 => {
                                let hi_eq = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_I_EQUAL,
                                    &[ty_bool, hi_eq, hi_a, hi_b],
                                );
                                let lo_eq = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_I_EQUAL,
                                    &[ty_bool, lo_eq, lo_a, lo_b],
                                );
                                let res = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_LOGICAL_AND,
                                    &[ty_bool, res, hi_eq, lo_eq],
                                );
                                res
                            }
                            33 => {
                                let hi_ne = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_I_NOT_EQUAL,
                                    &[ty_bool, hi_ne, hi_a, hi_b],
                                );
                                let lo_ne = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_I_NOT_EQUAL,
                                    &[ty_bool, lo_ne, lo_a, lo_b],
                                );
                                let res = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_LOGICAL_OR,
                                    &[ty_bool, res, hi_ne, lo_ne],
                                );
                                res
                            }
                            34..=41 => {
                                let (is_signed, hi_op, lo_op) = match *pred {
                                    34 => (false, OP_U_GREATER_THAN, OP_U_GREATER_THAN),
                                    35 => (false, OP_U_GREATER_THAN, OP_U_GREATER_THAN_EQUAL),
                                    36 => (false, OP_U_LESS_THAN, OP_U_LESS_THAN),
                                    37 => (false, OP_U_LESS_THAN, OP_U_LESS_THAN_EQUAL),
                                    38 => (true, OP_S_GREATER_THAN, OP_U_GREATER_THAN),
                                    39 => (true, OP_S_GREATER_THAN, OP_U_GREATER_THAN_EQUAL),
                                    40 => (true, OP_S_LESS_THAN, OP_U_LESS_THAN),
                                    _ => (true, OP_S_LESS_THAN, OP_U_LESS_THAN_EQUAL),
                                };
                                let (cmp_hi_a, cmp_hi_b) = if is_signed {
                                    let a = b.alloc();
                                    SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ty_i32, a, hi_a]);
                                    let c = b.alloc();
                                    SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ty_i32, c, hi_b]);
                                    (a, c)
                                } else {
                                    (hi_a, hi_b)
                                };
                                let hi_cmp = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    hi_op,
                                    &[ty_bool, hi_cmp, cmp_hi_a, cmp_hi_b],
                                );
                                let hi_eq = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_I_EQUAL,
                                    &[ty_bool, hi_eq, hi_a, hi_b],
                                );
                                // Low-word ordering is always unsigned, even for signed 64-bit predicates.
                                let lo_cmp = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    lo_op,
                                    &[ty_bool, lo_cmp, lo_a, lo_b],
                                );
                                let eq_and_lo = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_LOGICAL_AND,
                                    &[ty_bool, eq_and_lo, hi_eq, lo_cmp],
                                );
                                let res = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_LOGICAL_OR,
                                    &[ty_bool, res, hi_cmp, eq_and_lo],
                                );
                                res
                            }
                            _ => {
                                return Err(ShaderBridgeError::UnsupportedDxil(
                                    "unsupported 64-bit integer comparison in DXIL",
                                ));
                            }
                        };
                        vals.insert(*res_id, DxilVal::Scalar(out, SpirvScalarTy::Bool));
                        continue;
                    }
                    let (op, target_s) = match *pred {
                        1 => (OP_F_ORD_EQUAL, SpirvScalarTy::F32),
                        2 => (OP_F_ORD_GREATER_THAN, SpirvScalarTy::F32),
                        3 => (OP_F_ORD_GREATER_THAN_EQUAL, SpirvScalarTy::F32),
                        4 => (OP_F_ORD_LESS_THAN, SpirvScalarTy::F32),
                        5 => (OP_F_ORD_LESS_THAN_EQUAL, SpirvScalarTy::F32),
                        6 => (OP_F_ORD_NOT_EQUAL, SpirvScalarTy::F32),
                        9 => (OP_F_UNORD_EQUAL, SpirvScalarTy::F32),
                        10 => (OP_F_UNORD_GREATER_THAN, SpirvScalarTy::F32),
                        11 => (OP_F_UNORD_GREATER_THAN_EQUAL, SpirvScalarTy::F32),
                        12 => (OP_F_UNORD_LESS_THAN, SpirvScalarTy::F32),
                        13 => (OP_F_UNORD_LESS_THAN_EQUAL, SpirvScalarTy::F32),
                        14 => (OP_F_UNORD_NOT_EQUAL, SpirvScalarTy::F32),
                        32 => (OP_I_EQUAL, SpirvScalarTy::U32),
                        33 => (OP_I_NOT_EQUAL, SpirvScalarTy::U32),
                        34 => (OP_U_GREATER_THAN, SpirvScalarTy::U32),
                        35 => (OP_U_GREATER_THAN_EQUAL, SpirvScalarTy::U32),
                        36 => (OP_U_LESS_THAN, SpirvScalarTy::U32),
                        37 => (OP_U_LESS_THAN_EQUAL, SpirvScalarTy::U32),
                        38 => (OP_S_GREATER_THAN, SpirvScalarTy::I32),
                        39 => (OP_S_GREATER_THAN_EQUAL, SpirvScalarTy::I32),
                        40 => (OP_S_LESS_THAN, SpirvScalarTy::I32),
                        41 => (OP_S_LESS_THAN_EQUAL, SpirvScalarTy::I32),
                        _ => {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported CMP predicate in DXIL",
                            ));
                        }
                    };
                    let l_c = coerce_scalar(&mut b, l_id, l_ty, target_s)?;
                    let r_c = coerce_scalar(&mut b, r_id, r_ty, target_s)?;
                    let out = b.alloc();
                    SpvBuilder::emit(&mut b.body, op, &[ty_bool, out, l_c, r_c]);
                    vals.insert(*res_id, DxilVal::Scalar(out, SpirvScalarTy::Bool));
                }
                LlvmInst::Select {
                    res_id,
                    ty,
                    cond,
                    t_val,
                    f_val,
                } => {
                    let cv = resolve_val(
                        *cond,
                        &mut vals,
                        &mut b,
                        &mut u32_consts,
                        &mut i32_consts,
                        &mut f32_consts,
                        &mut u64_consts,
                    )?;
                    let tv = resolve_val(
                        *t_val,
                        &mut vals,
                        &mut b,
                        &mut u32_consts,
                        &mut i32_consts,
                        &mut f32_consts,
                        &mut u64_consts,
                    )?;
                    let fv = resolve_val(
                        *f_val,
                        &mut vals,
                        &mut b,
                        &mut u32_consts,
                        &mut i32_consts,
                        &mut f32_consts,
                        &mut u64_consts,
                    )?;
                    let (
                        DxilVal::Scalar(c_id, SpirvScalarTy::Bool),
                        DxilVal::Scalar(t_id, t_s),
                        DxilVal::Scalar(f_id, f_s),
                    ) = (cv, tv, fv)
                    else {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "non-scalar SELECT in DXIL",
                        ));
                    };
                    let dst_s = llvm_ty_to_scalar(*ty);
                    let t_c = coerce_scalar(&mut b, t_id, t_s, dst_s)?;
                    let f_c = coerce_scalar(&mut b, f_id, f_s, dst_s)?;
                    let out = if dst_s == SpirvScalarTy::U64 {
                        crate::dxil_i64::emit_select_u64(&mut b, ty_u32, ty_v2u32, c_id, t_c, f_c)
                    } else {
                        let spv_ty = spv_ty_for_scalar(dst_s);
                        let sel = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_SELECT, &[spv_ty, sel, c_id, t_c, f_c]);
                        sel
                    };
                    vals.insert(*res_id, DxilVal::Scalar(out, dst_s));
                }
                LlvmInst::ExtractVal {
                    res_id,
                    agg,
                    indices,
                } => {
                    let av = resolve_val(
                        *agg,
                        &mut vals,
                        &mut b,
                        &mut u32_consts,
                        &mut i32_consts,
                        &mut f32_consts,
                        &mut u64_consts,
                    )?;
                    let DxilVal::Aggregate(fields) = av else {
                        return Err(ShaderBridgeError::Malformed(
                            "extractvalue on non-aggregate",
                        ));
                    };
                    if indices.is_empty() {
                        return Err(ShaderBridgeError::Malformed(
                            "extractvalue index out of range",
                        ));
                    }
                    let mut cur_slice: &[DxilAggElem] = &fields;
                    let mut extracted: Option<DxilVal> = None;
                    for (pos, &idx) in indices.iter().enumerate() {
                        let elem = cur_slice.get(idx).ok_or(ShaderBridgeError::Malformed(
                            "extractvalue index out of range",
                        ))?;
                        if pos + 1 == indices.len() {
                            extracted = Some(match elem {
                                DxilAggElem::Scalar(id, s) => DxilVal::Scalar(*id, *s),
                                DxilAggElem::Aggregate(sub) => DxilVal::Aggregate(sub.clone()),
                            });
                        } else {
                            match elem {
                                DxilAggElem::Aggregate(sub) => cur_slice = sub,
                                DxilAggElem::Scalar(_, _) => {
                                    return Err(ShaderBridgeError::Malformed(
                                        "extractvalue on non-aggregate",
                                    ));
                                }
                            }
                        }
                    }
                    vals.insert(
                        *res_id,
                        extracted.ok_or(ShaderBridgeError::Malformed(
                            "extractvalue index out of range",
                        ))?,
                    );
                }
                LlvmInst::InsertVal {
                    res_id,
                    agg_ty: _,
                    agg,
                    val,
                    indices,
                } => {
                    let av = resolve_val(
                        *agg,
                        &mut vals,
                        &mut b,
                        &mut u32_consts,
                        &mut i32_consts,
                        &mut f32_consts,
                        &mut u64_consts,
                    )?;
                    let DxilVal::Aggregate(mut updated_fields) = av else {
                        return Err(ShaderBridgeError::Malformed("insertvalue on non-aggregate"));
                    };
                    let iv = resolve_val(
                        *val,
                        &mut vals,
                        &mut b,
                        &mut u32_consts,
                        &mut i32_consts,
                        &mut f32_consts,
                        &mut u64_consts,
                    )?;
                    let new_elem = match iv {
                        DxilVal::Scalar(id, s) => DxilAggElem::Scalar(id, s),
                        DxilVal::Aggregate(elems) => DxilAggElem::Aggregate(elems),
                        DxilVal::Handle { .. }
                        | DxilVal::HeapHandle { .. }
                        | DxilVal::Ptr { .. } => {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported INSERTVAL element value in DXIL",
                            ));
                        }
                    };
                    if indices.is_empty() {
                        return Err(ShaderBridgeError::Malformed(
                            "insertvalue index out of range",
                        ));
                    }
                    let mut cur_slice: &mut [DxilAggElem] = &mut updated_fields;
                    for (pos, &idx) in indices.iter().enumerate() {
                        let slot = cur_slice.get_mut(idx).ok_or(ShaderBridgeError::Malformed(
                            "insertvalue index out of range",
                        ))?;
                        if pos + 1 == indices.len() {
                            if !agg_elem_shape_compatible(slot, &new_elem) {
                                return Err(ShaderBridgeError::Malformed(
                                    "DXIL INSERTVAL value type mismatch",
                                ));
                            }
                            *slot = new_elem;
                            break;
                        } else {
                            match slot {
                                DxilAggElem::Aggregate(sub) => cur_slice = sub,
                                DxilAggElem::Scalar(_, _) => {
                                    return Err(ShaderBridgeError::Malformed(
                                        "insertvalue on non-aggregate",
                                    ));
                                }
                            }
                        }
                    }
                    vals.insert(*res_id, DxilVal::Aggregate(updated_fields));
                }
                LlvmInst::Alloca { res_id, elem_ty } => {
                    let ptr_val = match module.types.get(*elem_ty) {
                        Some(LlvmType::Float) => {
                            let ptr_ty = ensure_sc_scalar_ptr(
                                &mut b,
                                &mut ptr_sc_scalar_tys,
                                SC_FUNCTION,
                                SpirvScalarTy::F32,
                            );
                            let var_id = b.alloc();
                            SpvBuilder::emit(
                                &mut fn_allocas,
                                OP_VARIABLE,
                                &[ptr_ty, var_id, SC_FUNCTION],
                            );
                            DxilVal::Ptr {
                                spv_ptr_id: var_id,
                                backing_scalar_ty: SpirvScalarTy::F32,
                                view_scalar_ty: SpirvScalarTy::F32,
                                is_array_root: false,
                                array_len: None,
                                kind: DxilPtrKind::Function,
                                is_readonly: false,
                            }
                        }
                        Some(LlvmType::Integer(32)) => {
                            let ptr_ty = ensure_sc_scalar_ptr(
                                &mut b,
                                &mut ptr_sc_scalar_tys,
                                SC_FUNCTION,
                                SpirvScalarTy::I32,
                            );
                            let var_id = b.alloc();
                            SpvBuilder::emit(
                                &mut fn_allocas,
                                OP_VARIABLE,
                                &[ptr_ty, var_id, SC_FUNCTION],
                            );
                            DxilVal::Ptr {
                                spv_ptr_id: var_id,
                                backing_scalar_ty: SpirvScalarTy::I32,
                                view_scalar_ty: SpirvScalarTy::I32,
                                is_array_root: false,
                                array_len: None,
                                kind: DxilPtrKind::Function,
                                is_readonly: false,
                            }
                        }
                        Some(LlvmType::Integer(64)) => {
                            let ptr_ty = ensure_sc_scalar_ptr(
                                &mut b,
                                &mut ptr_sc_scalar_tys,
                                SC_FUNCTION,
                                SpirvScalarTy::U64,
                            );
                            let var_id = b.alloc();
                            SpvBuilder::emit(
                                &mut fn_allocas,
                                OP_VARIABLE,
                                &[ptr_ty, var_id, SC_FUNCTION],
                            );
                            DxilVal::Ptr {
                                spv_ptr_id: var_id,
                                backing_scalar_ty: SpirvScalarTy::U64,
                                view_scalar_ty: SpirvScalarTy::U64,
                                is_array_root: false,
                                array_len: None,
                                kind: DxilPtrKind::Function,
                                is_readonly: false,
                            }
                        }
                        Some(LlvmType::Array(inner_ty, count))
                            if 1 <= *count && *count <= MAX_ALLOCA_ELEMS =>
                        {
                            let backing = match module.types.get(*inner_ty) {
                                Some(LlvmType::Float) => SpirvScalarTy::F32,
                                Some(LlvmType::Integer(32)) => SpirvScalarTy::I32,
                                Some(LlvmType::Integer(64)) => SpirvScalarTy::U64,
                                _ => {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported ALLOCA type in DXIL",
                                    ));
                                }
                            };
                            let arr_len = *count as u32;
                            let (_arr_ty, ptr_arr_ty) = ensure_fn_array_ty(
                                &mut b,
                                &mut fn_array_tys,
                                &mut u32_consts,
                                backing,
                                arr_len,
                            );
                            let var_id = b.alloc();
                            SpvBuilder::emit(
                                &mut fn_allocas,
                                OP_VARIABLE,
                                &[ptr_arr_ty, var_id, SC_FUNCTION],
                            );
                            DxilVal::Ptr {
                                spv_ptr_id: var_id,
                                backing_scalar_ty: backing,
                                view_scalar_ty: backing,
                                is_array_root: true,
                                array_len: Some(arr_len),
                                kind: DxilPtrKind::Function,
                                is_readonly: false,
                            }
                        }
                        _ => {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported ALLOCA type in DXIL",
                            ));
                        }
                    };
                    vals.insert(*res_id, ptr_val);
                }
                LlvmInst::Gep {
                    res_id,
                    ptr,
                    indices,
                } => {
                    if let Some(&DxilVal::Ptr {
                        spv_ptr_id,
                        backing_scalar_ty,
                        view_scalar_ty,
                        is_array_root,
                        array_len,
                        kind,
                        is_readonly,
                    }) = vals.get(ptr)
                    {
                        if is_array_root {
                            if indices.len() != 2 {
                                return Err(ShaderBridgeError::UnsupportedDxil(
                                    "only 2-index GEP [0, i] into global arrays is supported in DXIL",
                                ));
                            }
                            if !is_const_zero(indices[0]) {
                                return Err(ShaderBridgeError::UnsupportedDxil(
                                    "non-zero base GEP index is not supported in DXIL",
                                ));
                            }
                            if let Some(LlvmConst::Int(_, idx_c)) = func
                                .consts
                                .get(&indices[1])
                                .or_else(|| module.global_consts.get(&indices[1]))
                            {
                                if *idx_c < 0
                                    || array_len.is_some_and(|l| (*idx_c as u64) >= u64::from(l))
                                {
                                    return Err(ShaderBridgeError::Malformed(
                                        "DXIL GEP index out of range",
                                    ));
                                }
                            }
                            let DxilVal::Scalar(idx_id, idx_s) = resolve_val(
                                indices[1],
                                &mut vals,
                                &mut b,
                                &mut u32_consts,
                                &mut i32_consts,
                                &mut f32_consts,
                                &mut u64_consts,
                            )?
                            else {
                                return Err(ShaderBridgeError::Malformed("non-scalar GEP index"));
                            };
                            if !matches!(idx_s, SpirvScalarTy::I32 | SpirvScalarTy::U32) {
                                return Err(ShaderBridgeError::UnsupportedDxil(
                                    "unsupported GEP index type in DXIL",
                                ));
                            }
                            let idx_u32 = coerce_scalar(&mut b, idx_id, idx_s, SpirvScalarTy::U32)?;
                            let ptr_sc_backing = ensure_sc_scalar_ptr(
                                &mut b,
                                &mut ptr_sc_scalar_tys,
                                kind.storage_class(),
                                backing_scalar_ty,
                            );
                            let ep = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_sc_backing, ep, spv_ptr_id, idx_u32],
                            );
                            vals.insert(
                                *res_id,
                                DxilVal::Ptr {
                                    spv_ptr_id: ep,
                                    backing_scalar_ty,
                                    view_scalar_ty,
                                    is_array_root: false,
                                    array_len: None,
                                    kind,
                                    is_readonly,
                                },
                            );
                        } else if indices.len() == 1 && is_const_zero(indices[0]) {
                            vals.insert(
                                *res_id,
                                DxilVal::Ptr {
                                    spv_ptr_id,
                                    backing_scalar_ty,
                                    view_scalar_ty,
                                    is_array_root: false,
                                    array_len: None,
                                    kind,
                                    is_readonly,
                                },
                            );
                        } else {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported GEP on scalar pointer in DXIL",
                            ));
                        }
                        continue;
                    }
                    let array_depth = func
                        .val_types
                        .get(*ptr)
                        .and_then(|&pt| module.types.get(pt))
                        .map_or(0, |t| match t {
                            LlvmType::Pointer(inner) => {
                                count_llvm_array_depth(&module.types, *inner)
                            }
                            _ => 0,
                        });
                    if array_depth == 0 {
                        if indices.len() == 1 && is_const_zero(indices[0]) {
                            gep_targets.insert(*res_id, (*ptr, Vec::new()));
                            continue;
                        }
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported GEP on scalar pointer in DXIL",
                        ));
                    }
                    let root_for_gep = resolve_gep_chain(module, func, &gep_targets, *ptr)
                        .map(|(r, _)| r)
                        .unwrap_or(*ptr);
                    let is_priv_root = module
                        .global_var_metas
                        .get(&root_for_gep)
                        .is_some_and(|m| m.addrspace == 0);
                    let max_indices = if is_priv_root { 1 + array_depth } else { 2 };
                    if indices.len() < 2 || indices.len() > max_indices {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "only 2-index GEP [0, i] into global arrays is supported in DXIL",
                        ));
                    }
                    if !is_const_zero(indices[0]) {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "non-zero base GEP index is not supported in DXIL",
                        ));
                    }
                    gep_targets.insert(*res_id, (*ptr, indices[1..].to_vec()));
                }
                LlvmInst::Load { res_id, ty, ptr } => {
                    if let Some(&DxilVal::Ptr {
                        spv_ptr_id,
                        backing_scalar_ty,
                        view_scalar_ty,
                        is_array_root,
                        ..
                    }) = vals.get(ptr)
                    {
                        if is_array_root {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported aggregate load from alloca in DXIL",
                            ));
                        }
                        if !matches!(
                            module.types.get(*ty),
                            Some(LlvmType::Float | LlvmType::Integer(32) | LlvmType::Integer(64))
                        ) {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported pointer load type in DXIL",
                            ));
                        }
                        let dst_s = llvm_ty_to_scalar(*ty);
                        if !scalar_view_matches(dst_s, view_scalar_ty) {
                            return Err(ShaderBridgeError::Malformed(
                                "mismatched pointer load type in DXIL",
                            ));
                        }
                        let backing_spv_ty = spv_ty_for_scalar(backing_scalar_ty);
                        let loaded = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_LOAD,
                            &[backing_spv_ty, loaded, spv_ptr_id],
                        );
                        let final_id = coerce_scalar(&mut b, loaded, backing_scalar_ty, dst_s)?;
                        vals.insert(*res_id, DxilVal::Scalar(final_id, dst_s));
                        continue;
                    }
                    // Check if `ptr` targets a global variable (`addrspace(3)` TGSM or `addrspace(0)` private)
                    let resolved_gep = resolve_gep_chain(module, func, &gep_targets, *ptr);
                    let gv_id = resolved_gep
                        .as_ref()
                        .map(|(gv, _)| *gv)
                        .or_else(|| module.global_var_metas.contains_key(ptr).then_some(*ptr))
                        .ok_or(ShaderBridgeError::UnsupportedDxil(
                            "unsupported load pointer in DXIL",
                        ))?;
                    let meta = module.global_var_metas.get(&gv_id).copied().ok_or(
                        ShaderBridgeError::UnsupportedDxil("unsupported load pointer in DXIL"),
                    )?;
                    let idx_vids: &[usize] = resolved_gep
                        .as_ref()
                        .map_or(&[], |(_, idxs)| idxs.as_slice());
                    if meta.addrspace == 3 {
                        let (spv_var, ptr_wg_elem, elem_s, arr_len) = ensure_workgroup_var(
                            gv_id,
                            &mut b,
                            &mut workgroup_vars,
                            &mut ptr_sc_scalar_tys,
                            &mut u32_consts,
                            &mut iface_vars,
                        )?;
                        if arr_len.is_some() && idx_vids.is_empty() {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported aggregate load from TGSM array in DXIL",
                            ));
                        }
                        if idx_vids.len() > 1 {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported GEP depth for TGSM in DXIL",
                            ));
                        }
                        let elem_spv_ty = match elem_s {
                            SpirvScalarTy::F32 => ty_f32,
                            SpirvScalarTy::I32 => ty_i32,
                            SpirvScalarTy::U32 => ty_u32,
                            SpirvScalarTy::Bool => ty_bool,
                            SpirvScalarTy::Void => ty_u32,
                            SpirvScalarTy::U64 => ty_v2u32,
                        };
                        let access_ptr = if let Some(&idx_vid) = idx_vids.first() {
                            let DxilVal::Scalar(idx_id, idx_s) = resolve_val(
                                idx_vid,
                                &mut vals,
                                &mut b,
                                &mut u32_consts,
                                &mut i32_consts,
                                &mut f32_consts,
                                &mut u64_consts,
                            )?
                            else {
                                return Err(ShaderBridgeError::Malformed("non-scalar GEP index"));
                            };
                            let idx_u32 = coerce_scalar(&mut b, idx_id, idx_s, SpirvScalarTy::U32)?;
                            let ep = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_wg_elem, ep, spv_var, idx_u32],
                            );
                            ep
                        } else {
                            spv_var
                        };
                        let dst_s = llvm_ty_to_scalar(*ty);
                        let loaded = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_LOAD, &[elem_spv_ty, loaded, access_ptr]);
                        let final_id = coerce_scalar(&mut b, loaded, elem_s, dst_s)?;
                        vals.insert(*res_id, DxilVal::Scalar(final_id, dst_s));
                        continue;
                    }
                    if meta.addrspace != 0 {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported global address space in DXIL",
                        ));
                    }
                    if private_global_scalar_ty(&module.types, *ty).is_none() {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported private global load type in DXIL",
                        ));
                    }
                    let info = ensure_private_var(
                        gv_id,
                        &mut b,
                        &mut global_spv_arrays,
                        &mut ptr_sc_scalar_tys,
                        &mut u32_consts,
                        &mut i32_consts,
                        &mut f32_consts,
                        &mut u64_consts,
                        &mut c_bool_true,
                        &mut null_consts,
                        &mut priv_arr_tys,
                        &mut iface_vars,
                    )?;
                    if idx_vids.len() < info.dims.len() {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported aggregate load from global array in DXIL",
                        ));
                    }
                    if idx_vids.len() > info.dims.len() {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported GEP depth for private global in DXIL",
                        ));
                    }
                    let access_ptr = if idx_vids.is_empty() {
                        info.spv_var_id
                    } else {
                        let mut ac_ops = Vec::with_capacity(3 + idx_vids.len());
                        let elem_ptr = b.alloc();
                        ac_ops.push(info.ptr_priv_elem);
                        ac_ops.push(elem_ptr);
                        ac_ops.push(info.spv_var_id);
                        for (&dim_len, &idx_vid) in info.dims.iter().zip(idx_vids.iter()) {
                            if let Some(LlvmConst::Int(_, idx_c)) = func
                                .consts
                                .get(&idx_vid)
                                .or_else(|| module.global_consts.get(&idx_vid))
                            {
                                if *idx_c < 0 || (*idx_c as u64) >= u64::from(dim_len) {
                                    return Err(ShaderBridgeError::Malformed(
                                        "DXIL GEP index out of range",
                                    ));
                                }
                            }
                            let DxilVal::Scalar(idx_id, idx_s) = resolve_val(
                                idx_vid,
                                &mut vals,
                                &mut b,
                                &mut u32_consts,
                                &mut i32_consts,
                                &mut f32_consts,
                                &mut u64_consts,
                            )?
                            else {
                                return Err(ShaderBridgeError::Malformed("non-scalar GEP index"));
                            };
                            if !matches!(idx_s, SpirvScalarTy::I32 | SpirvScalarTy::U32) {
                                return Err(ShaderBridgeError::UnsupportedDxil(
                                    "unsupported GEP index type in DXIL",
                                ));
                            }
                            let idx_u32 = coerce_scalar(&mut b, idx_id, idx_s, SpirvScalarTy::U32)?;
                            ac_ops.push(idx_u32);
                        }
                        SpvBuilder::emit(&mut b.body, OP_ACCESS_CHAIN, &ac_ops);
                        elem_ptr
                    };
                    let backing_spv_ty = spv_ty_for_scalar(info.backing_s);
                    let loaded = b.alloc();
                    SpvBuilder::emit(&mut b.body, OP_LOAD, &[backing_spv_ty, loaded, access_ptr]);
                    let dst_s = llvm_ty_to_scalar(*ty);
                    let final_id = coerce_scalar(&mut b, loaded, info.backing_s, dst_s)?;
                    vals.insert(*res_id, DxilVal::Scalar(final_id, dst_s));
                }
                LlvmInst::Store { ptr, val } => {
                    if let Some(&DxilVal::Ptr {
                        spv_ptr_id,
                        backing_scalar_ty,
                        view_scalar_ty,
                        is_array_root,
                        kind,
                        is_readonly,
                        ..
                    }) = vals.get(ptr)
                    {
                        if is_array_root {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported aggregate store to alloca in DXIL",
                            ));
                        }
                        if kind == DxilPtrKind::Private && is_readonly {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "store to read-only global pointer in DXIL",
                            ));
                        }
                        let DxilVal::Scalar(v_id, v_s) = resolve_val(
                            *val,
                            &mut vals,
                            &mut b,
                            &mut u32_consts,
                            &mut i32_consts,
                            &mut f32_consts,
                            &mut u64_consts,
                        )?
                        else {
                            return Err(ShaderBridgeError::Malformed(
                                "non-scalar pointer store value",
                            ));
                        };
                        if !matches!(
                            v_s,
                            SpirvScalarTy::F32
                                | SpirvScalarTy::I32
                                | SpirvScalarTy::U32
                                | SpirvScalarTy::U64
                        ) {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported pointer store value type in DXIL",
                            ));
                        }
                        if let Some(vt) =
                            func.val_types.get(*val).and_then(|&t| module.types.get(t))
                        {
                            if !matches!(
                                vt,
                                LlvmType::Float | LlvmType::Integer(32) | LlvmType::Integer(64)
                            ) {
                                return Err(ShaderBridgeError::UnsupportedDxil(
                                    "unsupported pointer store value type in DXIL",
                                ));
                            }
                        }
                        if !scalar_view_matches(v_s, view_scalar_ty) {
                            return Err(ShaderBridgeError::Malformed(
                                "mismatched pointer store type in DXIL",
                            ));
                        }
                        let v_coerced = coerce_scalar(&mut b, v_id, v_s, backing_scalar_ty)?;
                        SpvBuilder::emit(&mut b.body, OP_STORE, &[spv_ptr_id, v_coerced]);
                        continue;
                    }
                    let resolved_gep = resolve_gep_chain(module, func, &gep_targets, *ptr);
                    let gv_id = resolved_gep
                        .as_ref()
                        .map(|(gv, _)| *gv)
                        .or_else(|| module.global_var_metas.contains_key(ptr).then_some(*ptr))
                        .ok_or(ShaderBridgeError::UnsupportedDxil(
                            "unsupported store pointer in DXIL",
                        ))?;
                    let meta = module.global_var_metas.get(&gv_id).copied().ok_or(
                        ShaderBridgeError::UnsupportedDxil("store to non-global pointer in DXIL"),
                    )?;
                    let idx_vids: &[usize] = resolved_gep
                        .as_ref()
                        .map_or(&[], |(_, idxs)| idxs.as_slice());
                    if meta.addrspace == 3 {
                        let (spv_var, ptr_wg_elem, elem_s, arr_len) = ensure_workgroup_var(
                            gv_id,
                            &mut b,
                            &mut workgroup_vars,
                            &mut ptr_sc_scalar_tys,
                            &mut u32_consts,
                            &mut iface_vars,
                        )?;
                        if arr_len.is_some() && idx_vids.is_empty() {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported aggregate store to TGSM array in DXIL",
                            ));
                        }
                        if idx_vids.len() > 1 {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported GEP depth for TGSM in DXIL",
                            ));
                        }
                        let DxilVal::Scalar(v_id, v_s) = resolve_val(
                            *val,
                            &mut vals,
                            &mut b,
                            &mut u32_consts,
                            &mut i32_consts,
                            &mut f32_consts,
                            &mut u64_consts,
                        )?
                        else {
                            return Err(ShaderBridgeError::Malformed(
                                "non-scalar TGSM store value",
                            ));
                        };
                        let v_coerced = coerce_scalar(&mut b, v_id, v_s, elem_s)?;
                        let access_ptr = if let Some(&idx_vid) = idx_vids.first() {
                            let DxilVal::Scalar(idx_id, idx_s) = resolve_val(
                                idx_vid,
                                &mut vals,
                                &mut b,
                                &mut u32_consts,
                                &mut i32_consts,
                                &mut f32_consts,
                                &mut u64_consts,
                            )?
                            else {
                                return Err(ShaderBridgeError::Malformed("non-scalar GEP index"));
                            };
                            let idx_u32 = coerce_scalar(&mut b, idx_id, idx_s, SpirvScalarTy::U32)?;
                            let ep = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_wg_elem, ep, spv_var, idx_u32],
                            );
                            ep
                        } else {
                            spv_var
                        };
                        SpvBuilder::emit(&mut b.body, OP_STORE, &[access_ptr, v_coerced]);
                        continue;
                    }
                    if meta.addrspace != 0 {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "only addrspace(0) private and addrspace(3) TGSM stores are supported in DXIL",
                        ));
                    }
                    if meta.is_constant {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "store to read-only global pointer in DXIL",
                        ));
                    }
                    if let Some(&vt) = func.val_types.get(*val)
                        && private_global_scalar_ty(&module.types, vt).is_none()
                    {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported private global store value type in DXIL",
                        ));
                    }
                    let info = ensure_private_var(
                        gv_id,
                        &mut b,
                        &mut global_spv_arrays,
                        &mut ptr_sc_scalar_tys,
                        &mut u32_consts,
                        &mut i32_consts,
                        &mut f32_consts,
                        &mut u64_consts,
                        &mut c_bool_true,
                        &mut null_consts,
                        &mut priv_arr_tys,
                        &mut iface_vars,
                    )?;
                    if idx_vids.len() < info.dims.len() {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported aggregate store to global array in DXIL",
                        ));
                    }
                    if idx_vids.len() > info.dims.len() {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported GEP depth for private global in DXIL",
                        ));
                    }
                    let DxilVal::Scalar(v_id, v_s) = resolve_val(
                        *val,
                        &mut vals,
                        &mut b,
                        &mut u32_consts,
                        &mut i32_consts,
                        &mut f32_consts,
                        &mut u64_consts,
                    )?
                    else {
                        return Err(ShaderBridgeError::Malformed(
                            "non-scalar private global store value",
                        ));
                    };
                    let v_coerced = coerce_scalar(&mut b, v_id, v_s, info.backing_s)?;
                    let access_ptr = if idx_vids.is_empty() {
                        info.spv_var_id
                    } else {
                        let mut ac_ops = Vec::with_capacity(3 + idx_vids.len());
                        let elem_ptr = b.alloc();
                        ac_ops.push(info.ptr_priv_elem);
                        ac_ops.push(elem_ptr);
                        ac_ops.push(info.spv_var_id);
                        for (&dim_len, &idx_vid) in info.dims.iter().zip(idx_vids.iter()) {
                            if let Some(LlvmConst::Int(_, idx_c)) = func
                                .consts
                                .get(&idx_vid)
                                .or_else(|| module.global_consts.get(&idx_vid))
                            {
                                if *idx_c < 0 || (*idx_c as u64) >= u64::from(dim_len) {
                                    return Err(ShaderBridgeError::Malformed(
                                        "DXIL GEP index out of range",
                                    ));
                                }
                            }
                            let DxilVal::Scalar(idx_id, idx_s) = resolve_val(
                                idx_vid,
                                &mut vals,
                                &mut b,
                                &mut u32_consts,
                                &mut i32_consts,
                                &mut f32_consts,
                                &mut u64_consts,
                            )?
                            else {
                                return Err(ShaderBridgeError::Malformed("non-scalar GEP index"));
                            };
                            if !matches!(idx_s, SpirvScalarTy::I32 | SpirvScalarTy::U32) {
                                return Err(ShaderBridgeError::UnsupportedDxil(
                                    "unsupported GEP index type in DXIL",
                                ));
                            }
                            let idx_u32 = coerce_scalar(&mut b, idx_id, idx_s, SpirvScalarTy::U32)?;
                            ac_ops.push(idx_u32);
                        }
                        SpvBuilder::emit(&mut b.body, OP_ACCESS_CHAIN, &ac_ops);
                        elem_ptr
                    };
                    SpvBuilder::emit(&mut b.body, OP_STORE, &[access_ptr, v_coerced]);
                }
                LlvmInst::AtomicRmw {
                    res_id,
                    ty,
                    ptr,
                    val,
                    op_code,
                    ordering,
                    ..
                } => {
                    if !matches!(module.types.get(*ty), Some(LlvmType::Integer(32))) {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported atomicrmw type in DXIL",
                        ));
                    }
                    let resolved_gep = resolve_gep_chain(module, func, &gep_targets, *ptr);
                    let tgsm_idx_vids: &[usize] = resolved_gep
                        .as_ref()
                        .map_or(&[], |(_, idxs)| idxs.as_slice());
                    let tgsm_gv_id = resolved_gep
                        .as_ref()
                        .map(|(gv, _)| *gv)
                        .or_else(|| module.global_var_metas.contains_key(ptr).then_some(*ptr))
                        .filter(|gv| {
                            module
                                .global_var_metas
                                .get(gv)
                                .is_some_and(|m| m.addrspace == 3)
                        });
                    let (spv_ptr, ptr_elem_scalar, is_workgroup) = if let Some(gv_id) = tgsm_gv_id {
                        let (spv_var, ptr_wg_elem, elem_s, _) = ensure_workgroup_var(
                            gv_id,
                            &mut b,
                            &mut workgroup_vars,
                            &mut ptr_sc_scalar_tys,
                            &mut u32_consts,
                            &mut iface_vars,
                        )?;
                        if !matches!(elem_s, SpirvScalarTy::I32 | SpirvScalarTy::U32) {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported atomicrmw type in DXIL",
                            ));
                        }
                        if tgsm_idx_vids.len() > 1 {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported atomicrmw pointer in DXIL",
                            ));
                        }
                        let access_ptr = if let Some(&idx_vid) = tgsm_idx_vids.first() {
                            let DxilVal::Scalar(idx_id, idx_s) = resolve_val(
                                idx_vid,
                                &mut vals,
                                &mut b,
                                &mut u32_consts,
                                &mut i32_consts,
                                &mut f32_consts,
                                &mut u64_consts,
                            )?
                            else {
                                return Err(ShaderBridgeError::Malformed("non-scalar GEP index"));
                            };
                            let idx_u32 = coerce_scalar(&mut b, idx_id, idx_s, SpirvScalarTy::U32)?;
                            let ep = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_wg_elem, ep, spv_var, idx_u32],
                            );
                            ep
                        } else {
                            spv_var
                        };
                        (access_ptr, elem_s, true)
                    } else if use_psb64
                        && let Some(&DxilVal::Scalar(addr_uvec2, SpirvScalarTy::U64)) =
                            vals.get(ptr)
                    {
                        let psb_ptr = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_BITCAST,
                            &[ptr_psb_u32, psb_ptr, addr_uvec2],
                        );
                        (psb_ptr, SpirvScalarTy::U32, false)
                    } else {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported atomicrmw pointer in DXIL",
                        ));
                    };
                    let mut ctx = crate::dxil_console_mem::ConsoleMemCtx {
                        b: &mut b,
                        vals: &mut vals,
                        u32_consts: &mut u32_consts,
                        i32_consts: &mut i32_consts,
                        f32_consts: &mut f32_consts,
                        u64_consts: &mut u64_consts,
                        ty_carry_struct: &ty_carry_struct,
                        cur_block_lbl: &mut cur_block_lbl,
                        module,
                        func,
                        types: console_mem_types,
                        op_types: &dxil_op_types,
                    };
                    crate::dxil_console_mem::emit_atomic_rmw(
                        &mut ctx,
                        *res_id,
                        *ty,
                        spv_ptr,
                        ptr_elem_scalar,
                        is_workgroup,
                        *val,
                        *op_code,
                        *ordering,
                    )?;
                }
                LlvmInst::Call {
                    res_id,
                    ty,
                    callee,
                    args,
                    ..
                } => {
                    let cname = module.function_name(*callee).unwrap_or("");
                    if let Some(kind) = console_global_store_kind(cname) {
                        if *res_id != usize::MAX || args.len() != 5 {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported console intrinsic signature in DXIL",
                            ));
                        }
                        if !use_psb64 {
                            return Err(ShaderBridgeError::Malformed(
                                "PSB64 not enabled for console global store",
                            ));
                        }
                        // args[0], args[3], args[4] are opaque selector/cache hints: validated as
                        // i32 by validate_console_global_store_call and NEVER dereferenced here.
                        // Host Vulkan PhysicalStorageBuffer stores use coherent device-visible
                        // memory ordering per pipeline synchronization without per-store cache
                        // policy operands.
                        let addr_val = resolve_val(
                            args[1],
                            &mut vals,
                            &mut b,
                            &mut u32_consts,
                            &mut i32_consts,
                            &mut f32_consts,
                            &mut u64_consts,
                        )?;
                        let DxilVal::Scalar(addr_uvec2, SpirvScalarTy::U64) = addr_val else {
                            return Err(ShaderBridgeError::Malformed(
                                "console global store address must be i64",
                            ));
                        };
                        let data_val = resolve_val(
                            args[2],
                            &mut vals,
                            &mut b,
                            &mut u32_consts,
                            &mut i32_consts,
                            &mut f32_consts,
                            &mut u64_consts,
                        )?;
                        match kind {
                            ConsoleGlobalStoreKind::Dword => {
                                let DxilVal::Scalar(val_id, val_s) = data_val else {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported console intrinsic signature in DXIL",
                                    ));
                                };
                                if !matches!(val_s, SpirvScalarTy::I32 | SpirvScalarTy::U32) {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported console intrinsic signature in DXIL",
                                    ));
                                }
                                let v_u = coerce_scalar(&mut b, val_id, val_s, SpirvScalarTy::U32)?;
                                let ptr = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_BITCAST,
                                    &[ptr_psb_u32, ptr, addr_uvec2],
                                );
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_STORE,
                                    &[ptr, v_u, MEM_ACCESS_ALIGNED, 4],
                                );
                            }
                            ConsoleGlobalStoreKind::DwordX4 => {
                                let DxilVal::Aggregate(fields) = data_val else {
                                    return Err(ShaderBridgeError::Malformed(
                                        "console global store dwordx4 requires 4-field aggregate",
                                    ));
                                };
                                if fields.len() != 4 {
                                    return Err(ShaderBridgeError::Malformed(
                                        "console global store dwordx4 requires 4-field aggregate",
                                    ));
                                }
                                for (i, field) in fields.iter().enumerate() {
                                    let DxilAggElem::Scalar(c_id, c_s) = *field else {
                                        return Err(ShaderBridgeError::UnsupportedDxil(
                                            "unsupported console intrinsic signature in DXIL",
                                        ));
                                    };
                                    if !matches!(c_s, SpirvScalarTy::I32 | SpirvScalarTy::U32) {
                                        return Err(ShaderBridgeError::UnsupportedDxil(
                                            "unsupported console intrinsic signature in DXIL",
                                        ));
                                    }
                                    let v_u = coerce_scalar(&mut b, c_id, c_s, SpirvScalarTy::U32)?;
                                    let elem_addr = if i == 0 {
                                        addr_uvec2
                                    } else {
                                        let off =
                                            get_u32_const(&mut b, &mut u32_consts, (i * 4) as u32);
                                        add_u64_offset(&mut b, addr_uvec2, off)
                                    };
                                    let ptr = b.alloc();
                                    SpvBuilder::emit(
                                        &mut b.body,
                                        OP_BITCAST,
                                        &[ptr_psb_u32, ptr, elem_addr],
                                    );
                                    SpvBuilder::emit(
                                        &mut b.body,
                                        OP_STORE,
                                        &[ptr, v_u, MEM_ACCESS_ALIGNED, 4],
                                    );
                                }
                            }
                        }
                        continue;
                    }
                    if let Some(kind) = console_global_load_kind(cname) {
                        if *res_id == usize::MAX || args.len() != 4 {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported console intrinsic signature in DXIL",
                            ));
                        }
                        if !use_psb64 {
                            return Err(ShaderBridgeError::Malformed(
                                "PSB64 not enabled for console global load",
                            ));
                        }
                        // args[0], args[2], args[3] are opaque selector/cache hints: validated as
                        // i32 by validate_console_global_load_call and NEVER dereferenced here.
                        let addr_val = resolve_val(
                            args[1],
                            &mut vals,
                            &mut b,
                            &mut u32_consts,
                            &mut i32_consts,
                            &mut f32_consts,
                            &mut u64_consts,
                        )?;
                        let DxilVal::Scalar(addr_uvec2, SpirvScalarTy::U64) = addr_val else {
                            return Err(ShaderBridgeError::Malformed(
                                "console global load address must be i64",
                            ));
                        };
                        let count = kind.dword_count();
                        let mut words = Vec::with_capacity(count);
                        for k in 0..count {
                            let elem_addr = if k == 0 {
                                addr_uvec2
                            } else {
                                let off = get_u32_const(&mut b, &mut u32_consts, (k * 4) as u32);
                                add_u64_offset(&mut b, addr_uvec2, off)
                            };
                            let ptr = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_BITCAST,
                                &[ptr_psb_u32, ptr, elem_addr],
                            );
                            let w_u32 = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_LOAD,
                                &[ty_u32, w_u32, ptr, MEM_ACCESS_ALIGNED, 4],
                            );
                            let w_i32 = b.alloc();
                            SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ty_i32, w_i32, w_u32]);
                            words.push(w_i32);
                        }
                        let result = if count == 1 {
                            DxilVal::Scalar(words[0], SpirvScalarTy::I32)
                        } else {
                            DxilVal::scalar_aggregate(
                                words
                                    .into_iter()
                                    .map(|id| (id, SpirvScalarTy::I32))
                                    .collect(),
                            )
                        };
                        vals.insert(*res_id, result);
                        continue;
                    }
                    if let Some(kind) = crate::dxil_console_alu::console_alu_kind(cname) {
                        let mut ctx = crate::dxil_ops::DxilOpCtx {
                            b: &mut b,
                            emitted_caps: &mut emitted_caps,
                            vals: &mut vals,
                            u32_consts: &mut u32_consts,
                            i32_consts: &mut i32_consts,
                            f32_consts: &mut f32_consts,
                            u64_consts: &mut u64_consts,
                            iface_vars: &mut iface_vars,
                            local_invocation_index_var: &mut local_invocation_index_var,
                            subgroup_lane_var: &mut subgroup_lane_var,
                            module,
                            func,
                            stage: module.header.stage,
                            types: dxil_op_types,
                        };
                        crate::dxil_console_alu::emit_console_alu(
                            &mut ctx, kind, *res_id, *ty, args,
                        )?;
                        continue;
                    }
                    if let Some(kind) = crate::dxil_console_mem::console_mem_kind(cname) {
                        if matches!(
                            kind,
                            crate::dxil_console_mem::ConsoleMemIntrinsic::TypedLoadI32
                        ) {
                            let h_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
                                "TypedLoad.i32 missing handle",
                            ))?;
                            let h = vals
                                .get(&h_vid)
                                .cloned()
                                .ok_or(ShaderBridgeError::Malformed("TypedLoad.i32 bad handle"))?;
                            let base_va = load_handle_base_va(&mut b, &h, false, &mut u32_consts)?;
                            let (handle_kind, handle_stride) = match h {
                                DxilVal::Handle { kind, stride, .. }
                                | DxilVal::HeapHandle { kind, stride, .. } => (kind, stride),
                                _ => (0, 0),
                            };
                            let mut ctx = crate::dxil_console_mem::ConsoleMemCtx {
                                b: &mut b,
                                vals: &mut vals,
                                u32_consts: &mut u32_consts,
                                i32_consts: &mut i32_consts,
                                f32_consts: &mut f32_consts,
                                u64_consts: &mut u64_consts,
                                ty_carry_struct: &ty_carry_struct,
                                cur_block_lbl: &mut cur_block_lbl,
                                module,
                                func,
                                types: console_mem_types,
                                op_types: &dxil_op_types,
                            };
                            crate::dxil_console_mem::emit_typed_load_i32(
                                &mut ctx,
                                *res_id,
                                args,
                                base_va,
                                handle_kind,
                                handle_stride,
                            )?;
                        } else {
                            let mut ctx = crate::dxil_console_mem::ConsoleMemCtx {
                                b: &mut b,
                                vals: &mut vals,
                                u32_consts: &mut u32_consts,
                                i32_consts: &mut i32_consts,
                                f32_consts: &mut f32_consts,
                                u64_consts: &mut u64_consts,
                                ty_carry_struct: &ty_carry_struct,
                                cur_block_lbl: &mut cur_block_lbl,
                                module,
                                func,
                                types: console_mem_types,
                                op_types: &dxil_op_types,
                            };
                            crate::dxil_console_mem::emit_console_mem_intrinsic(
                                &mut ctx, kind, *res_id, args,
                            )?;
                        }
                        continue;
                    }
                    if let Some(kind) = crate::dxil_ops::llvm_intrinsic_kind(cname) {
                        let mut ctx = crate::dxil_ops::DxilOpCtx {
                            b: &mut b,
                            emitted_caps: &mut emitted_caps,
                            vals: &mut vals,
                            u32_consts: &mut u32_consts,
                            i32_consts: &mut i32_consts,
                            f32_consts: &mut f32_consts,
                            u64_consts: &mut u64_consts,
                            iface_vars: &mut iface_vars,
                            local_invocation_index_var: &mut local_invocation_index_var,
                            subgroup_lane_var: &mut subgroup_lane_var,
                            module,
                            func,
                            stage: module.header.stage,
                            types: dxil_op_types,
                        };
                        crate::dxil_ops::emit_llvm_intrinsic(&mut ctx, kind, *res_id, *ty, args)?;
                        continue;
                    }
                    if !cname.starts_with("dx.op.") {
                        return Err(ShaderBridgeError::Malformed(
                            "unresolved non-dx.op call after inlining",
                        ));
                    }
                    let dxop = args
                        .first()
                        .and_then(|&a| get_const_u32(a))
                        .ok_or(ShaderBridgeError::Malformed("dx.op call missing opcode"))?;
                    match dxop {
                        DXOP_LOAD_INPUT => {
                            let sig_id = args.get(1).and_then(|&a| get_const_u32(a)).unwrap_or(0);
                            let col = args.get(3).and_then(|&a| get_const_u32(a)).unwrap_or(0);
                            let reg = container
                                .inputs
                                .get(sig_id as usize)
                                .map_or(sig_id, |e| e.register);
                            let iv = *input_vars
                                .get(&reg)
                                .ok_or(ShaderBridgeError::Malformed("undeclared DXIL input"))?;
                            let dst_s = llvm_ty_to_scalar(*ty);
                            reject_u64_dxop(dst_s)?;
                            if scalar_input_regs.contains(&reg) {
                                let raw_u32 = b.alloc();
                                SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_u32, raw_u32, iv]);
                                let final_id =
                                    coerce_scalar(&mut b, raw_u32, SpirvScalarTy::U32, dst_s)?;
                                vals.insert(*res_id, DxilVal::Scalar(final_id, dst_s));
                            } else {
                                let vec = b.alloc();
                                SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_v4f32, vec, iv]);
                                let comp = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[ty_f32, comp, vec, col],
                                );
                                let final_id =
                                    coerce_scalar(&mut b, comp, SpirvScalarTy::F32, dst_s)?;
                                vals.insert(*res_id, DxilVal::Scalar(final_id, dst_s));
                            }
                        }
                        DXOP_STORE_OUTPUT => {
                            let sig_id = args.get(1).and_then(|&a| get_const_u32(a)).unwrap_or(0);
                            let col = args.get(3).and_then(|&a| get_const_u32(a)).unwrap_or(0);
                            let val_vid = *args
                                .get(4)
                                .ok_or(ShaderBridgeError::Malformed("storeOutput missing value"))?;
                            let sv = resolve_val(
                                val_vid,
                                &mut vals,
                                &mut b,
                                &mut u32_consts,
                                &mut i32_consts,
                                &mut f32_consts,
                                &mut u64_consts,
                            )?;
                            let DxilVal::Scalar(v_id, v_s) = sv else {
                                return Err(ShaderBridgeError::Malformed("storeOutput non-scalar"));
                            };
                            reject_u64_dxop(v_s)?;
                            let f_val = coerce_scalar(&mut b, v_id, v_s, SpirvScalarTy::F32)?;
                            let reg = container
                                .outputs
                                .get(sig_id as usize)
                                .map_or(sig_id, |e| e.register);
                            let ov = *output_vars
                                .get(&reg)
                                .ok_or(ShaderBridgeError::Malformed("undeclared DXIL output"))?;
                            let col_const = get_u32_const(&mut b, &mut u32_consts, col);
                            let ptr = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_out_f32, ptr, ov, col_const],
                            );
                            SpvBuilder::emit(&mut b.body, OP_STORE, &[ptr, f_val]);
                        }
                        DXOP_CREATE_HANDLE => {
                            let class =
                                args.get(1).and_then(|&a| get_const_u32(a)).unwrap_or(0) as u8;
                            let range_id = args.get(2).and_then(|&a| get_const_u32(a)).unwrap_or(0);
                            let (reg, space, stride, kind) = module
                                .resources
                                .iter()
                                .find(|r| r.class == class && r.range_id == range_id)
                                .map_or((range_id, 0, 0, 0), |r| {
                                    (r.register, r.space, r.stride, r.kind)
                                });
                            vals.insert(
                                *res_id,
                                DxilVal::Handle {
                                    class,
                                    register: reg,
                                    space,
                                    stride,
                                    kind,
                                },
                            );
                        }
                        DXOP_CREATE_HANDLE_FROM_BINDING => {
                            let bind_vid = args.get(1).copied().unwrap_or(0);
                            let idx_vid = *args.get(2).ok_or(ShaderBridgeError::Malformed(
                                "createHandleFromBinding missing index",
                            ))?;
                            let idx = get_const_u32(idx_vid).ok_or(
                                ShaderBridgeError::UnsupportedDxil(
                                    "dynamic index in createHandleFromBinding",
                                ),
                            )?;
                            let (mut lower_bound, mut upper_bound, mut space, mut class) =
                                (0u32, u32::MAX, 0u32, 0u8);
                            if let Some(LlvmConst::Aggregate(elems)) = func
                                .consts
                                .get(&bind_vid)
                                .or_else(|| module.global_consts.get(&bind_vid))
                            {
                                lower_bound =
                                    elems.first().and_then(|&a| get_const_u32(a)).unwrap_or(0);
                                upper_bound = elems
                                    .get(1)
                                    .and_then(|&a| get_const_u32(a))
                                    .unwrap_or(u32::MAX);
                                space = elems.get(2).and_then(|&a| get_const_u32(a)).unwrap_or(0);
                                class =
                                    elems.get(3).and_then(|&a| get_const_u32(a)).unwrap_or(0) as u8;
                            }
                            let register = idx;
                            if register < lower_bound
                                || (upper_bound != u32::MAX && register > upper_bound)
                            {
                                return Err(ShaderBridgeError::Malformed(
                                    "createHandleFromBinding index out of range",
                                ));
                            }
                            let (stride, kind) = module
                                .resources
                                .iter()
                                .find(|r| {
                                    r.class == class
                                        && r.space == space
                                        && register >= r.register
                                        && register < r.register.saturating_add(r.count)
                                })
                                .map_or((0, 0), |r| (r.stride, r.kind));
                            vals.insert(
                                *res_id,
                                DxilVal::Handle {
                                    class,
                                    register,
                                    space,
                                    stride,
                                    kind,
                                },
                            );
                        }
                        DXOP_CREATE_HANDLE_FROM_HEAP => {
                            let idx_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
                                "createHandleFromHeap missing index",
                            ))?;
                            let DxilVal::Scalar(idx_id, idx_s) = resolve_val(
                                idx_vid,
                                &mut vals,
                                &mut b,
                                &mut u32_consts,
                                &mut i32_consts,
                                &mut f32_consts,
                                &mut u64_consts,
                            )?
                            else {
                                return Err(ShaderBridgeError::Malformed(
                                    "createHandleFromHeap non-scalar index",
                                ));
                            };
                            reject_u64_dxop(idx_s)?;
                            let index_id =
                                coerce_scalar(&mut b, idx_id, idx_s, SpirvScalarTy::U32)?;
                            let is_sampler =
                                args.get(2).and_then(|&a| get_const_u32(a)).unwrap_or(0) != 0;
                            vals.insert(
                                *res_id,
                                DxilVal::HeapHandle {
                                    index_id,
                                    is_sampler,
                                    class: if is_sampler { 3 } else { 0 },
                                    stride: 0,
                                    kind: 0,
                                },
                            );
                        }
                        DXOP_ANNOTATE_HANDLE => {
                            let h_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
                                "annotateHandle missing handle",
                            ))?;
                            let mut h = vals
                                .get(&h_vid)
                                .cloned()
                                .ok_or(ShaderBridgeError::Malformed("annotateHandle bad handle"))?;
                            if let Some(&props_vid) = args.get(2) {
                                if let Some(LlvmConst::Aggregate(elems)) = func
                                    .consts
                                    .get(&props_vid)
                                    .or_else(|| module.global_consts.get(&props_vid))
                                {
                                    let word0 =
                                        elems.first().and_then(|&a| get_const_u32(a)).unwrap_or(0);
                                    let word1 =
                                        elems.get(1).and_then(|&a| get_const_u32(a)).unwrap_or(0);
                                    let res_kind = word0 & 0xFF;
                                    match h {
                                        DxilVal::HeapHandle {
                                            ref mut class,
                                            ref mut stride,
                                            ref mut kind,
                                            ..
                                        } => {
                                            if (word0 & 0x1000) != 0 {
                                                *class = 1;
                                            }
                                            *kind = res_kind;
                                            if res_kind == 12 && word1 > 0 {
                                                *stride = word1;
                                            }
                                        }
                                        DxilVal::Handle {
                                            ref mut stride,
                                            ref mut kind,
                                            ..
                                        } => {
                                            *kind = res_kind;
                                            if res_kind == 12 && word1 > 0 {
                                                *stride = word1;
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            vals.insert(*res_id, h);
                        }
                        DXOP_CREATE_HANDLE_FOR_LIB => {
                            let h_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
                                "createHandleForLib missing resource",
                            ))?;
                            if let Some(existing) = vals.get(&h_vid).cloned() {
                                vals.insert(*res_id, existing);
                            } else {
                                return Err(ShaderBridgeError::UnsupportedDxil(
                                    "createHandleForLib requires library linking",
                                ));
                            }
                        }
                        DXOP_CBUFFER_LOAD_LEGACY => {
                            let h_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
                                "cbufferLoadLegacy missing handle",
                            ))?;
                            let DxilVal::Handle {
                                register, space, ..
                            } = vals
                                .get(&h_vid)
                                .cloned()
                                .ok_or(ShaderBridgeError::Malformed(
                                    "cbufferLoadLegacy bad handle",
                                ))?
                            else {
                                return Err(ShaderBridgeError::Malformed("expected handle"));
                            };
                            let cb_src = cbv_sources.get(&(register, space)).copied().ok_or(
                                ShaderBridgeError::Unsupported(
                                    "CBV slot not mapped in root signature",
                                ),
                            )?;
                            enum CbvElemTy {
                                F32,
                                U32,
                                I64,
                            }
                            let elem_kind = if cname.ends_with(".f32") {
                                CbvElemTy::F32
                            } else if cname.ends_with(".i32") || cname.ends_with(".u32") {
                                CbvElemTy::U32
                            } else if cname.ends_with(".i64") {
                                match module.types.get(*ty) {
                                    Some(LlvmType::Struct(fields))
                                        if fields.len() == 2
                                            && fields.iter().all(|&ft| {
                                                matches!(
                                                    module.types.get(ft),
                                                    Some(LlvmType::Integer(64))
                                                )
                                            }) => {}
                                    _ => {
                                        return Err(ShaderBridgeError::Malformed(
                                            "cbufferLoadLegacy.i64 result type mismatch",
                                        ));
                                    }
                                }
                                CbvElemTy::I64
                            } else {
                                return Err(ShaderBridgeError::UnsupportedDxil(
                                    "unsupported cbufferLoadLegacy element type in DXIL",
                                ));
                            };
                            let reg_idx_vid = *args.get(2).ok_or(ShaderBridgeError::Malformed(
                                "cbufferLoadLegacy missing regIndex",
                            ))?;
                            match cb_src {
                                CbvSource::Buffer(buf_src) => {
                                    let cb_base =
                                        load_buffer_base_va(&mut b, buf_src, &mut u32_consts);
                                    let elem_addr =
                                        if let Some(reg_idx) = get_const_u32(reg_idx_vid) {
                                            if reg_idx == 0 {
                                                cb_base
                                            } else {
                                                let byte_off = u64::from(reg_idx) << 4;
                                                let off_lo = get_u32_const(
                                                    &mut b,
                                                    &mut u32_consts,
                                                    byte_off as u32,
                                                );
                                                let off_hi = get_u32_const(
                                                    &mut b,
                                                    &mut u32_consts,
                                                    (byte_off >> 32) as u32,
                                                );
                                                let carry_ty = ensure_carry_struct(&mut b);
                                                crate::dxil_i64::emit_add_u64_lohi(
                                                    &mut b, ty_u32, ty_v2u32, carry_ty, cb_base,
                                                    off_lo, off_hi,
                                                )
                                            }
                                        } else {
                                            let DxilVal::Scalar(reg_raw, reg_s) = resolve_val(
                                                reg_idx_vid,
                                                &mut vals,
                                                &mut b,
                                                &mut u32_consts,
                                                &mut i32_consts,
                                                &mut f32_consts,
                                                &mut u64_consts,
                                            )?
                                            else {
                                                return Err(ShaderBridgeError::Malformed(
                                                    "cbufferLoadLegacy non-scalar regIndex",
                                                ));
                                            };
                                            reject_u64_dxop(reg_s)?;
                                            let reg_u = coerce_scalar(
                                                &mut b,
                                                reg_raw,
                                                reg_s,
                                                SpirvScalarTy::U32,
                                            )?;
                                            let c_4 = get_u32_const(&mut b, &mut u32_consts, 4);
                                            let c_28 = get_u32_const(&mut b, &mut u32_consts, 28);
                                            let carry_ty = ensure_carry_struct(&mut b);
                                            crate::dxil_i64::emit_add_u64_dynamic_row_offset(
                                                &mut b, ty_u32, ty_v2u32, carry_ty, cb_base, reg_u,
                                                c_4, c_28,
                                            )
                                        };
                                    let (ptr_ty, vec_ty, elem_ty) = match elem_kind {
                                        CbvElemTy::F32 => (ptr_psb_v4f32, ty_v4f32, ty_f32),
                                        CbvElemTy::U32 | CbvElemTy::I64 => {
                                            (ptr_psb_v4u32, ty_v4u32, ty_u32)
                                        }
                                    };
                                    let elem_ptr = b.alloc();
                                    SpvBuilder::emit(
                                        &mut b.body,
                                        OP_BITCAST,
                                        &[ptr_ty, elem_ptr, elem_addr],
                                    );
                                    let vec = b.alloc();
                                    SpvBuilder::emit(
                                        &mut b.body,
                                        OP_LOAD,
                                        &[vec_ty, vec, elem_ptr, MEM_ACCESS_ALIGNED, 16],
                                    );
                                    let mut raw = [0u32; 4];
                                    for (ch, slot) in raw.iter_mut().enumerate() {
                                        let c = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_COMPOSITE_EXTRACT,
                                            &[elem_ty, c, vec, ch as u32],
                                        );
                                        *slot = c;
                                    }
                                    let fields = match elem_kind {
                                        CbvElemTy::F32 => raw
                                            .into_iter()
                                            .map(|c| (c, SpirvScalarTy::F32))
                                            .collect(),
                                        CbvElemTy::U32 => raw
                                            .into_iter()
                                            .map(|c| (c, SpirvScalarTy::U32))
                                            .collect(),
                                        CbvElemTy::I64 => vec![
                                            (pack_u64(&mut b, raw[0], raw[1]), SpirvScalarTy::U64),
                                            (pack_u64(&mut b, raw[2], raw[3]), SpirvScalarTy::U64),
                                        ],
                                    };
                                    vals.insert(*res_id, DxilVal::scalar_aggregate(fields));
                                }
                                CbvSource::Constants {
                                    base_member_idx,
                                    dword_count,
                                } => {
                                    let mut dwords = [c_u32_0; 4];
                                    if let Some(reg_idx) = get_const_u32(reg_idx_vid) {
                                        let row_base = reg_idx.checked_mul(4);
                                        for (d_off, slot) in dwords.iter_mut().enumerate() {
                                            let dword_idx = row_base
                                                .and_then(|rb| rb.checked_add(d_off as u32));
                                            if let Some(d) = dword_idx.filter(|&d| d < dword_count)
                                            {
                                                let p_ty = ensure_ptr_pc_u32(&mut b);
                                                let m_c = get_u32_const(
                                                    &mut b,
                                                    &mut u32_consts,
                                                    (base_member_idx + d as usize) as u32,
                                                );
                                                let ptr = b.alloc();
                                                SpvBuilder::emit(
                                                    &mut b.body,
                                                    OP_ACCESS_CHAIN,
                                                    &[p_ty, ptr, var_pc, m_c],
                                                );
                                                let val = b.alloc();
                                                SpvBuilder::emit(
                                                    &mut b.body,
                                                    OP_LOAD,
                                                    &[ty_u32, val, ptr],
                                                );
                                                *slot = val;
                                            }
                                        }
                                    } else {
                                        let DxilVal::Scalar(reg_raw, reg_s) = resolve_val(
                                            reg_idx_vid,
                                            &mut vals,
                                            &mut b,
                                            &mut u32_consts,
                                            &mut i32_consts,
                                            &mut f32_consts,
                                            &mut u64_consts,
                                        )?
                                        else {
                                            return Err(ShaderBridgeError::Malformed(
                                                "cbufferLoadLegacy non-scalar regIndex",
                                            ));
                                        };
                                        reject_u64_dxop(reg_s)?;
                                        let reg_u = coerce_scalar(
                                            &mut b,
                                            reg_raw,
                                            reg_s,
                                            SpirvScalarTy::U32,
                                        )?;
                                        let row_count = dword_count.div_ceil(4);
                                        if row_count > 0 {
                                            let mut row_eq = Vec::with_capacity(row_count as usize);
                                            for row in 0..row_count {
                                                let r_c =
                                                    get_u32_const(&mut b, &mut u32_consts, row);
                                                let eq = b.alloc();
                                                SpvBuilder::emit(
                                                    &mut b.body,
                                                    OP_I_EQUAL,
                                                    &[ty_bool, eq, reg_u, r_c],
                                                );
                                                row_eq.push(eq);
                                            }
                                            for (d_off, slot) in dwords.iter_mut().enumerate() {
                                                let mut acc = c_u32_0;
                                                for (row, &eq) in row_eq.iter().enumerate() {
                                                    let d = (row as u32) * 4 + d_off as u32;
                                                    if d >= dword_count {
                                                        continue;
                                                    }
                                                    let p_ty = ensure_ptr_pc_u32(&mut b);
                                                    let m_c = get_u32_const(
                                                        &mut b,
                                                        &mut u32_consts,
                                                        (base_member_idx + d as usize) as u32,
                                                    );
                                                    let ptr = b.alloc();
                                                    SpvBuilder::emit(
                                                        &mut b.body,
                                                        OP_ACCESS_CHAIN,
                                                        &[p_ty, ptr, var_pc, m_c],
                                                    );
                                                    let val = b.alloc();
                                                    SpvBuilder::emit(
                                                        &mut b.body,
                                                        OP_LOAD,
                                                        &[ty_u32, val, ptr],
                                                    );
                                                    let sel = b.alloc();
                                                    SpvBuilder::emit(
                                                        &mut b.body,
                                                        OP_SELECT,
                                                        &[ty_u32, sel, eq, val, acc],
                                                    );
                                                    acc = sel;
                                                }
                                                *slot = acc;
                                            }
                                        }
                                    }
                                    let fields = match elem_kind {
                                        CbvElemTy::F32 => {
                                            let mut f = Vec::with_capacity(4);
                                            for w in dwords {
                                                if w == c_u32_0 {
                                                    f.push((c_f32_0, SpirvScalarTy::F32));
                                                } else {
                                                    let fv = b.alloc();
                                                    SpvBuilder::emit(
                                                        &mut b.body,
                                                        OP_BITCAST,
                                                        &[ty_f32, fv, w],
                                                    );
                                                    f.push((fv, SpirvScalarTy::F32));
                                                }
                                            }
                                            f
                                        }
                                        CbvElemTy::U32 => dwords
                                            .into_iter()
                                            .map(|w| (w, SpirvScalarTy::U32))
                                            .collect(),
                                        CbvElemTy::I64 => {
                                            let mut f = Vec::with_capacity(2);
                                            for lane in 0..2 {
                                                let lo = dwords[lane * 2];
                                                let hi = dwords[lane * 2 + 1];
                                                let packed = if lo == c_u32_0 && hi == c_u32_0 {
                                                    c_v2u32_0
                                                } else {
                                                    pack_u64(&mut b, lo, hi)
                                                };
                                                f.push((packed, SpirvScalarTy::U64));
                                            }
                                            f
                                        }
                                    };
                                    vals.insert(*res_id, DxilVal::scalar_aggregate(fields));
                                }
                            }
                        }
                        DXOP_SAMPLE | DXOP_SAMPLE_LEVEL => {
                            let srv_vid = *args
                                .get(1)
                                .ok_or(ShaderBridgeError::Malformed("sample missing SRV"))?;
                            let samp_vid = *args
                                .get(2)
                                .ok_or(ShaderBridgeError::Malformed("sample missing sampler"))?;
                            let srv_h = vals
                                .get(&srv_vid)
                                .cloned()
                                .ok_or(ShaderBridgeError::Malformed("sample bad SRV"))?;
                            let samp_h = vals
                                .get(&samp_vid)
                                .cloned()
                                .ok_or(ShaderBridgeError::Malformed("sample bad sampler"))?;
                            let u_vid = *args
                                .get(3)
                                .ok_or(ShaderBridgeError::Malformed("sample missing u"))?;
                            let v_vid = *args
                                .get(4)
                                .ok_or(ShaderBridgeError::Malformed("sample missing v"))?;
                            let (DxilVal::Scalar(u_id, u_s), DxilVal::Scalar(v_id, v_s)) = (
                                resolve_val(
                                    u_vid,
                                    &mut vals,
                                    &mut b,
                                    &mut u32_consts,
                                    &mut i32_consts,
                                    &mut f32_consts,
                                    &mut u64_consts,
                                )?,
                                resolve_val(
                                    v_vid,
                                    &mut vals,
                                    &mut b,
                                    &mut u32_consts,
                                    &mut i32_consts,
                                    &mut f32_consts,
                                    &mut u64_consts,
                                )?,
                            ) else {
                                return Err(ShaderBridgeError::Malformed(
                                    "sample non-scalar coord",
                                ));
                            };
                            reject_u64_dxop(u_s)?;
                            reject_u64_dxop(v_s)?;
                            let u_f = coerce_scalar(&mut b, u_id, u_s, SpirvScalarTy::F32)?;
                            let v_f = coerce_scalar(&mut b, v_id, v_s, SpirvScalarTy::F32)?;
                            let uv = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_COMPOSITE_CONSTRUCT,
                                &[ty_v2f32, uv, u_f, v_f],
                            );

                            let images_var = images_arr_var
                                .ok_or(ShaderBridgeError::Malformed("missing images array"))?;
                            let samplers_var = samplers_arr_var
                                .ok_or(ShaderBridgeError::Malformed("missing samplers array"))?;

                            let t_slot = load_handle_desc_slot(&mut b, &srv_h, &mut u32_consts)?;
                            let s_slot = load_handle_desc_slot(&mut b, &samp_h, &mut u32_consts)?;

                            let img_ptr = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_uc_img2d, img_ptr, images_var, t_slot],
                            );
                            let img = b.alloc();
                            SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_img2d, img, img_ptr]);
                            let samp_ptr = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_uc_sampler, samp_ptr, samplers_var, s_slot],
                            );
                            let samp = b.alloc();
                            SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_sampler, samp, samp_ptr]);
                            let sampled = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_SAMPLED_IMAGE,
                                &[ty_sampled_img, sampled, img, samp],
                            );
                            let texel = b.alloc();
                            if dxop == DXOP_SAMPLE_LEVEL {
                                let lod_vid = *args.get(10).ok_or(ShaderBridgeError::Malformed(
                                    "sampleLevel missing LOD",
                                ))?;
                                let DxilVal::Scalar(l_id, l_s) = resolve_val(
                                    lod_vid,
                                    &mut vals,
                                    &mut b,
                                    &mut u32_consts,
                                    &mut i32_consts,
                                    &mut f32_consts,
                                    &mut u64_consts,
                                )?
                                else {
                                    return Err(ShaderBridgeError::Malformed(
                                        "sampleLevel non-scalar LOD",
                                    ));
                                };
                                reject_u64_dxop(l_s)?;
                                let lod_f = coerce_scalar(&mut b, l_id, l_s, SpirvScalarTy::F32)?;
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                                    &[ty_v4f32, texel, sampled, uv, IMG_OPERAND_LOD, lod_f],
                                );
                            } else {
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                                    &[ty_v4f32, texel, sampled, uv],
                                );
                            }
                            let mut fields = Vec::with_capacity(5);
                            for ch in 0..4 {
                                let c = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[ty_f32, c, texel, ch],
                                );
                                fields.push((c, SpirvScalarTy::F32));
                            }
                            fields.push((c_i32_0, SpirvScalarTy::I32));
                            vals.insert(*res_id, DxilVal::scalar_aggregate(fields));
                        }
                        DXOP_TEXTURE_LOAD => {
                            let h_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
                                "textureLoad missing handle",
                            ))?;
                            let h = vals
                                .get(&h_vid)
                                .cloned()
                                .ok_or(ShaderBridgeError::Malformed("textureLoad bad handle"))?;
                            let is_uav = matches!(
                                h,
                                DxilVal::Handle { class: 1, .. }
                                    | DxilVal::HeapHandle { class: 1, .. }
                            );
                            let mip_vid = *args
                                .get(2)
                                .ok_or(ShaderBridgeError::Malformed("textureLoad missing mip"))?;
                            let x_vid = *args
                                .get(3)
                                .ok_or(ShaderBridgeError::Malformed("textureLoad missing x"))?;
                            let y_vid = *args
                                .get(4)
                                .ok_or(ShaderBridgeError::Malformed("textureLoad missing y"))?;
                            let (
                                DxilVal::Scalar(m_id, m_s),
                                DxilVal::Scalar(x_id, x_s),
                                DxilVal::Scalar(y_id, y_s),
                            ) = (
                                resolve_val(
                                    mip_vid,
                                    &mut vals,
                                    &mut b,
                                    &mut u32_consts,
                                    &mut i32_consts,
                                    &mut f32_consts,
                                    &mut u64_consts,
                                )?,
                                resolve_val(
                                    x_vid,
                                    &mut vals,
                                    &mut b,
                                    &mut u32_consts,
                                    &mut i32_consts,
                                    &mut f32_consts,
                                    &mut u64_consts,
                                )?,
                                resolve_val(
                                    y_vid,
                                    &mut vals,
                                    &mut b,
                                    &mut u32_consts,
                                    &mut i32_consts,
                                    &mut f32_consts,
                                    &mut u64_consts,
                                )?,
                            )
                            else {
                                return Err(ShaderBridgeError::Malformed(
                                    "textureLoad non-scalar coord",
                                ));
                            };
                            reject_u64_dxop(m_s)?;
                            reject_u64_dxop(x_s)?;
                            reject_u64_dxop(y_s)?;
                            let mip_i = coerce_scalar(&mut b, m_id, m_s, SpirvScalarTy::I32)?;
                            let x_i = coerce_scalar(&mut b, x_id, x_s, SpirvScalarTy::I32)?;
                            let y_i = coerce_scalar(&mut b, y_id, y_s, SpirvScalarTy::I32)?;
                            let coord = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_COMPOSITE_CONSTRUCT,
                                &[ty_v2i32, coord, x_i, y_i],
                            );
                            let slot = load_handle_desc_slot(&mut b, &h, &mut u32_consts)?;
                            let texel = b.alloc();
                            if is_uav {
                                let uav_var = uav_images_arr_var.ok_or(
                                    ShaderBridgeError::Malformed("missing UAV images array"),
                                )?;
                                let img_ptr = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_ACCESS_CHAIN,
                                    &[ptr_uc_uav_img2d, img_ptr, uav_var, slot],
                                );
                                let img = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_LOAD,
                                    &[ty_uav_img2d, img, img_ptr],
                                );
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_IMAGE_READ,
                                    &[ty_v4f32, texel, img, coord],
                                );
                            } else {
                                let images_var = images_arr_var
                                    .ok_or(ShaderBridgeError::Malformed("missing images array"))?;
                                let img_ptr = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_ACCESS_CHAIN,
                                    &[ptr_uc_img2d, img_ptr, images_var, slot],
                                );
                                let img = b.alloc();
                                SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_img2d, img, img_ptr]);
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_IMAGE_FETCH,
                                    &[ty_v4f32, texel, img, coord, IMG_OPERAND_LOD, mip_i],
                                );
                            }
                            let mut fields = Vec::with_capacity(5);
                            for ch in 0..4 {
                                let c = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[ty_f32, c, texel, ch],
                                );
                                fields.push((c, SpirvScalarTy::F32));
                            }
                            fields.push((c_i32_0, SpirvScalarTy::I32));
                            vals.insert(*res_id, DxilVal::scalar_aggregate(fields));
                        }
                        DXOP_TEXTURE_STORE => {
                            let h_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
                                "textureStore missing handle",
                            ))?;
                            let h = vals
                                .get(&h_vid)
                                .cloned()
                                .ok_or(ShaderBridgeError::Malformed("textureStore bad handle"))?;
                            let x_vid = *args
                                .get(2)
                                .ok_or(ShaderBridgeError::Malformed("textureStore missing x"))?;
                            let y_vid = *args
                                .get(3)
                                .ok_or(ShaderBridgeError::Malformed("textureStore missing y"))?;
                            let (DxilVal::Scalar(x_id, x_s), DxilVal::Scalar(y_id, y_s)) = (
                                resolve_val(
                                    x_vid,
                                    &mut vals,
                                    &mut b,
                                    &mut u32_consts,
                                    &mut i32_consts,
                                    &mut f32_consts,
                                    &mut u64_consts,
                                )?,
                                resolve_val(
                                    y_vid,
                                    &mut vals,
                                    &mut b,
                                    &mut u32_consts,
                                    &mut i32_consts,
                                    &mut f32_consts,
                                    &mut u64_consts,
                                )?,
                            ) else {
                                return Err(ShaderBridgeError::Malformed(
                                    "textureStore non-scalar coord",
                                ));
                            };
                            reject_u64_dxop(x_s)?;
                            reject_u64_dxop(y_s)?;
                            let x_i = coerce_scalar(&mut b, x_id, x_s, SpirvScalarTy::I32)?;
                            let y_i = coerce_scalar(&mut b, y_id, y_s, SpirvScalarTy::I32)?;
                            let coord = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_COMPOSITE_CONSTRUCT,
                                &[ty_v2i32, coord, x_i, y_i],
                            );
                            let mut val_ids = [c_f32_0; 4];
                            for ch in 0..4 {
                                let v_vid = *args.get(5 + ch).ok_or(
                                    ShaderBridgeError::Malformed("textureStore missing value"),
                                )?;
                                let DxilVal::Scalar(v_id, v_s) = resolve_val(
                                    v_vid,
                                    &mut vals,
                                    &mut b,
                                    &mut u32_consts,
                                    &mut i32_consts,
                                    &mut f32_consts,
                                    &mut u64_consts,
                                )?
                                else {
                                    return Err(ShaderBridgeError::Malformed(
                                        "textureStore non-scalar value",
                                    ));
                                };
                                reject_u64_dxop(v_s)?;
                                val_ids[ch] = coerce_scalar(&mut b, v_id, v_s, SpirvScalarTy::F32)?;
                            }
                            let val_vec = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_COMPOSITE_CONSTRUCT,
                                &[
                                    ty_v4f32, val_vec, val_ids[0], val_ids[1], val_ids[2],
                                    val_ids[3],
                                ],
                            );
                            let uav_var = uav_images_arr_var
                                .ok_or(ShaderBridgeError::Malformed("missing UAV images array"))?;
                            let slot = load_handle_desc_slot(&mut b, &h, &mut u32_consts)?;
                            let img_ptr = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_uc_uav_img2d, img_ptr, uav_var, slot],
                            );
                            let img = b.alloc();
                            SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_uav_img2d, img, img_ptr]);
                            SpvBuilder::emit(&mut b.body, OP_IMAGE_WRITE, &[img, coord, val_vec]);
                        }
                        DXOP_RAW_BUFFER_LOAD | DXOP_BUFFER_LOAD => {
                            let raw_elem = if dxop == DXOP_RAW_BUFFER_LOAD {
                                Some(
                                    crate::dxil_console_mem::RawBufferElemTy::from_symbol(cname)
                                        .ok_or(ShaderBridgeError::UnsupportedDxil(
                                            "unsupported rawBufferLoad element type in DXIL",
                                        ))?,
                                )
                            } else {
                                if cname.ends_with(".i64")
                                    || cname.ends_with(".f64")
                                    || cname.ends_with(".i16")
                                    || cname.ends_with(".f16")
                                {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported bufferLoad element type in DXIL",
                                    ));
                                }
                                None
                            };
                            let h_vid = *args
                                .get(1)
                                .ok_or(ShaderBridgeError::Malformed("bufferLoad missing handle"))?;
                            let h = vals
                                .get(&h_vid)
                                .cloned()
                                .ok_or(ShaderBridgeError::Malformed("bufferLoad bad handle"))?;
                            let base_va = load_handle_base_va(&mut b, &h, false, &mut u32_consts)?;
                            let idx_vid = *args
                                .get(2)
                                .ok_or(ShaderBridgeError::Malformed("bufferLoad missing index"))?;
                            let DxilVal::Scalar(idx_id, idx_s) = resolve_val(
                                idx_vid,
                                &mut vals,
                                &mut b,
                                &mut u32_consts,
                                &mut i32_consts,
                                &mut f32_consts,
                                &mut u64_consts,
                            )?
                            else {
                                return Err(ShaderBridgeError::Malformed(
                                    "bufferLoad non-scalar index",
                                ));
                            };
                            reject_u64_dxop(idx_s)?;
                            let idx_u = coerce_scalar(&mut b, idx_id, idx_s, SpirvScalarTy::U32)?;
                            let (handle_kind, handle_stride) = match h {
                                DxilVal::Handle { kind, stride, .. }
                                | DxilVal::HeapHandle { kind, stride, .. } => (kind, stride),
                                _ => (0, 0),
                            };
                            let byte_off = if dxop == DXOP_RAW_BUFFER_LOAD
                                || handle_kind == 11
                                || handle_stride > 0
                            {
                                let elem_off_vid = args.get(3).copied();
                                let elem_is_undef = elem_off_vid.is_none_or(|ev| {
                                    matches!(
                                        func.consts
                                            .get(&ev)
                                            .or_else(|| module.global_consts.get(&ev)),
                                        Some(LlvmConst::Undef(_))
                                    )
                                });
                                let scaled = if handle_kind != 11 && handle_stride > 0 {
                                    let sc = get_u32_const(&mut b, &mut u32_consts, handle_stride);
                                    let o = b.alloc();
                                    SpvBuilder::emit(
                                        &mut b.body,
                                        OP_I_MUL,
                                        &[ty_u32, o, idx_u, sc],
                                    );
                                    o
                                } else {
                                    idx_u
                                };
                                if elem_is_undef {
                                    scaled
                                } else {
                                    let DxilVal::Scalar(e_id, e_s) = resolve_val(
                                        elem_off_vid.unwrap(),
                                        &mut vals,
                                        &mut b,
                                        &mut u32_consts,
                                        &mut i32_consts,
                                        &mut f32_consts,
                                        &mut u64_consts,
                                    )?
                                    else {
                                        return Err(ShaderBridgeError::Malformed(
                                            "rawBufferLoad non-scalar elementOffset",
                                        ));
                                    };
                                    reject_u64_dxop(e_s)?;
                                    let e_u = coerce_scalar(&mut b, e_id, e_s, SpirvScalarTy::U32)?;
                                    let total = b.alloc();
                                    SpvBuilder::emit(
                                        &mut b.body,
                                        OP_I_ADD,
                                        &[ty_u32, total, scaled, e_u],
                                    );
                                    total
                                }
                            } else {
                                return Err(ShaderBridgeError::UnsupportedDxil(
                                    "typed bufferLoad requires known element stride",
                                ));
                            };
                            if let Some(elem_kind) = raw_elem {
                                let mut ctx = crate::dxil_console_mem::ConsoleMemCtx {
                                    b: &mut b,
                                    vals: &mut vals,
                                    u32_consts: &mut u32_consts,
                                    i32_consts: &mut i32_consts,
                                    f32_consts: &mut f32_consts,
                                    u64_consts: &mut u64_consts,
                                    ty_carry_struct: &ty_carry_struct,
                                    cur_block_lbl: &mut cur_block_lbl,
                                    module,
                                    func,
                                    types: console_mem_types,
                                    op_types: &dxil_op_types,
                                };
                                let loaded = crate::dxil_console_mem::emit_raw_buffer_load(
                                    &mut ctx, elem_kind, *ty, args, base_va, byte_off,
                                )?;
                                vals.insert(*res_id, loaded);
                            } else {
                                let is_f32 = cname.ends_with(".f32");
                                let (ptr_ty, elem_ty, scalar_ty, zero_id) = if is_f32 {
                                    (ptr_psb_f32, ty_f32, SpirvScalarTy::F32, c_f32_0)
                                } else {
                                    (ptr_psb_u32, ty_u32, SpirvScalarTy::U32, c_u32_0)
                                };
                                let mut fields = Vec::with_capacity(5);
                                for ch in 0..4u32 {
                                    let addr = if ch == 0 {
                                        add_u64_offset(&mut b, base_va, byte_off)
                                    } else {
                                        let ch_off = get_u32_const(&mut b, &mut u32_consts, ch * 4);
                                        let total_off = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_I_ADD,
                                            &[ty_u32, total_off, byte_off, ch_off],
                                        );
                                        add_u64_offset(&mut b, base_va, total_off)
                                    };
                                    let elem_ptr = b.alloc();
                                    SpvBuilder::emit(
                                        &mut b.body,
                                        OP_BITCAST,
                                        &[ptr_ty, elem_ptr, addr],
                                    );
                                    let loaded = b.alloc();
                                    SpvBuilder::emit(
                                        &mut b.body,
                                        OP_LOAD,
                                        &[elem_ty, loaded, elem_ptr, MEM_ACCESS_ALIGNED, 4],
                                    );
                                    fields.push((loaded, scalar_ty));
                                }
                                let _ = zero_id;
                                fields.push((c_i32_0, SpirvScalarTy::I32));
                                vals.insert(*res_id, DxilVal::scalar_aggregate(fields));
                            }
                        }
                        DXOP_RAW_BUFFER_STORE | DXOP_BUFFER_STORE => {
                            let raw_elem = if dxop == DXOP_RAW_BUFFER_STORE {
                                Some(
                                    crate::dxil_console_mem::RawBufferElemTy::from_symbol(cname)
                                        .ok_or(ShaderBridgeError::UnsupportedDxil(
                                            "unsupported rawBufferStore element type in DXIL",
                                        ))?,
                                )
                            } else {
                                None
                            };
                            let h_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
                                "bufferStore missing handle",
                            ))?;
                            let h = vals
                                .get(&h_vid)
                                .cloned()
                                .ok_or(ShaderBridgeError::Malformed("bufferStore bad handle"))?;
                            let base_va = load_handle_base_va(&mut b, &h, true, &mut u32_consts)?;
                            let idx_vid = *args
                                .get(2)
                                .ok_or(ShaderBridgeError::Malformed("bufferStore missing index"))?;
                            let DxilVal::Scalar(idx_id, idx_s) = resolve_val(
                                idx_vid,
                                &mut vals,
                                &mut b,
                                &mut u32_consts,
                                &mut i32_consts,
                                &mut f32_consts,
                                &mut u64_consts,
                            )?
                            else {
                                return Err(ShaderBridgeError::Malformed(
                                    "bufferStore non-scalar index",
                                ));
                            };
                            reject_u64_dxop(idx_s)?;
                            let idx_u = coerce_scalar(&mut b, idx_id, idx_s, SpirvScalarTy::U32)?;
                            let (handle_kind, handle_stride) = match h {
                                DxilVal::Handle { kind, stride, .. }
                                | DxilVal::HeapHandle { kind, stride, .. } => (kind, stride),
                                _ => (0, 0),
                            };
                            let base_byte_off = if dxop == DXOP_RAW_BUFFER_STORE
                                || handle_kind == 11
                                || handle_stride > 0
                            {
                                let elem_off_vid = args.get(3).copied();
                                let elem_is_undef = elem_off_vid.is_none_or(|ev| {
                                    matches!(
                                        func.consts
                                            .get(&ev)
                                            .or_else(|| module.global_consts.get(&ev)),
                                        Some(LlvmConst::Undef(_))
                                    )
                                });
                                let scaled = if handle_kind != 11 && handle_stride > 0 {
                                    let sc = get_u32_const(&mut b, &mut u32_consts, handle_stride);
                                    let o = b.alloc();
                                    SpvBuilder::emit(
                                        &mut b.body,
                                        OP_I_MUL,
                                        &[ty_u32, o, idx_u, sc],
                                    );
                                    o
                                } else {
                                    idx_u
                                };
                                if elem_is_undef {
                                    scaled
                                } else {
                                    let DxilVal::Scalar(e_id, e_s) = resolve_val(
                                        elem_off_vid.unwrap(),
                                        &mut vals,
                                        &mut b,
                                        &mut u32_consts,
                                        &mut i32_consts,
                                        &mut f32_consts,
                                        &mut u64_consts,
                                    )?
                                    else {
                                        return Err(ShaderBridgeError::Malformed(
                                            "rawBufferStore non-scalar elementOffset",
                                        ));
                                    };
                                    reject_u64_dxop(e_s)?;
                                    let e_u = coerce_scalar(&mut b, e_id, e_s, SpirvScalarTy::U32)?;
                                    let total = b.alloc();
                                    SpvBuilder::emit(
                                        &mut b.body,
                                        OP_I_ADD,
                                        &[ty_u32, total, scaled, e_u],
                                    );
                                    total
                                }
                            } else {
                                return Err(ShaderBridgeError::UnsupportedDxil(
                                    "typed bufferStore requires known element stride",
                                ));
                            };
                            if let Some(elem_kind) = raw_elem {
                                let mut ctx = crate::dxil_console_mem::ConsoleMemCtx {
                                    b: &mut b,
                                    vals: &mut vals,
                                    u32_consts: &mut u32_consts,
                                    i32_consts: &mut i32_consts,
                                    f32_consts: &mut f32_consts,
                                    u64_consts: &mut u64_consts,
                                    ty_carry_struct: &ty_carry_struct,
                                    cur_block_lbl: &mut cur_block_lbl,
                                    module,
                                    func,
                                    types: console_mem_types,
                                    op_types: &dxil_op_types,
                                };
                                crate::dxil_console_mem::emit_raw_buffer_store(
                                    &mut ctx,
                                    elem_kind,
                                    args,
                                    base_va,
                                    base_byte_off,
                                )?;
                            } else {
                                let mask = args.get(8).and_then(|&a| get_const_u32(a)).unwrap_or(1);
                                for ch in 0..4u32 {
                                    if (mask & (1 << ch)) == 0 {
                                        continue;
                                    }
                                    let val_vid = *args.get(4 + ch as usize).ok_or(
                                        ShaderBridgeError::Malformed("bufferStore missing value"),
                                    )?;
                                    let DxilVal::Scalar(v_id, v_s) = resolve_val(
                                        val_vid,
                                        &mut vals,
                                        &mut b,
                                        &mut u32_consts,
                                        &mut i32_consts,
                                        &mut f32_consts,
                                        &mut u64_consts,
                                    )?
                                    else {
                                        return Err(ShaderBridgeError::Malformed(
                                            "bufferStore non-scalar value",
                                        ));
                                    };
                                    reject_u64_dxop(v_s)?;
                                    let v_u = coerce_scalar(&mut b, v_id, v_s, SpirvScalarTy::U32)?;
                                    let addr = if ch == 0 {
                                        add_u64_offset(&mut b, base_va, base_byte_off)
                                    } else {
                                        let ch_off = get_u32_const(&mut b, &mut u32_consts, ch * 4);
                                        let total_off = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_I_ADD,
                                            &[ty_u32, total_off, base_byte_off, ch_off],
                                        );
                                        add_u64_offset(&mut b, base_va, total_off)
                                    };
                                    let ptr = b.alloc();
                                    SpvBuilder::emit(
                                        &mut b.body,
                                        OP_BITCAST,
                                        &[ptr_psb_u32, ptr, addr],
                                    );
                                    SpvBuilder::emit(
                                        &mut b.body,
                                        OP_STORE,
                                        &[ptr, v_u, MEM_ACCESS_ALIGNED, 4],
                                    );
                                }
                            }
                        }
                        DXOP_THREAD_ID | DXOP_GROUP_ID | DXOP_THREAD_ID_IN_GROUP => {
                            let comp = args.get(1).and_then(|&a| get_const_u32(a)).unwrap_or(0);
                            let var = match dxop {
                                DXOP_THREAD_ID => tid_var,
                                DXOP_GROUP_ID => gid_var,
                                _ => gtid_var,
                            }
                            .ok_or(ShaderBridgeError::Malformed("missing compute builtin var"))?;
                            let v3 = b.alloc();
                            SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_v3u32, v3, var]);
                            let c = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_COMPOSITE_EXTRACT,
                                &[ty_u32, c, v3, comp.min(2)],
                            );
                            vals.insert(*res_id, DxilVal::Scalar(c, SpirvScalarTy::U32));
                        }
                        DXOP_BARRIER => {
                            let mode = args.get(1).and_then(|&a| get_const_u32(a)).unwrap_or(9);
                            let exec_scope = get_u32_const(&mut b, &mut u32_consts, 2); // Scope::Workgroup
                            let mem_scope = if (mode & 0x2) != 0 {
                                get_u32_const(&mut b, &mut u32_consts, 1) // Scope::Device
                            } else {
                                get_u32_const(&mut b, &mut u32_consts, 2) // Scope::Workgroup
                            };
                            let mut sem = 0x8u32; // AcquireRelease
                            if (mode & 0x8) != 0 {
                                sem |= 0x100; // WorkgroupMemory
                            }
                            if (mode & 0x6) != 0 {
                                sem |= 0x40; // UniformMemory
                            }
                            if sem == 0x8 {
                                sem |= 0x100;
                            }
                            let sem_id = get_u32_const(&mut b, &mut u32_consts, sem);
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_CONTROL_BARRIER,
                                &[exec_scope, mem_scope, sem_id],
                            );
                        }
                        DXOP_WAVE_GET_LANE_INDEX => {
                            ensure_cap(&mut b, &mut emitted_caps, CAP_GROUP_NON_UNIFORM);
                            let var = if let Some(v) = subgroup_lane_var {
                                v
                            } else {
                                let v = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.types_consts,
                                    OP_VARIABLE,
                                    &[ptr_in_u32, v, SC_INPUT],
                                );
                                SpvBuilder::emit(
                                    &mut b.decorations,
                                    OP_DECORATE,
                                    &[v, DEC_BUILTIN, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID],
                                );
                                iface_vars.push(v);
                                subgroup_lane_var = Some(v);
                                v
                            };
                            let res = b.alloc();
                            SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_u32, res, var]);
                            vals.insert(*res_id, DxilVal::Scalar(res, SpirvScalarTy::U32));
                        }
                        DXOP_WAVE_GET_LANE_COUNT => {
                            ensure_cap(&mut b, &mut emitted_caps, CAP_GROUP_NON_UNIFORM);
                            let var = if let Some(v) = subgroup_size_var {
                                v
                            } else {
                                let v = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.types_consts,
                                    OP_VARIABLE,
                                    &[ptr_in_u32, v, SC_INPUT],
                                );
                                SpvBuilder::emit(
                                    &mut b.decorations,
                                    OP_DECORATE,
                                    &[v, DEC_BUILTIN, BUILTIN_SUBGROUP_SIZE],
                                );
                                iface_vars.push(v);
                                subgroup_size_var = Some(v);
                                v
                            };
                            let res = b.alloc();
                            SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_u32, res, var]);
                            vals.insert(*res_id, DxilVal::Scalar(res, SpirvScalarTy::U32));
                        }
                        DXOP_WAVE_ACTIVE_ANY_TRUE | DXOP_WAVE_ACTIVE_ALL_TRUE => {
                            ensure_cap(&mut b, &mut emitted_caps, CAP_GROUP_NON_UNIFORM_VOTE);
                            let cond_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
                                "waveActiveVote missing cond",
                            ))?;
                            let DxilVal::Scalar(c_id, c_s) = resolve_val(
                                cond_vid,
                                &mut vals,
                                &mut b,
                                &mut u32_consts,
                                &mut i32_consts,
                                &mut f32_consts,
                                &mut u64_consts,
                            )?
                            else {
                                return Err(ShaderBridgeError::Malformed(
                                    "waveActiveVote non-scalar cond",
                                ));
                            };
                            reject_u64_dxop(c_s)?;
                            let c_bool = coerce_scalar(&mut b, c_id, c_s, SpirvScalarTy::Bool)?;
                            let sg_scope = get_u32_const(&mut b, &mut u32_consts, 3);
                            let spv_op = if dxop == DXOP_WAVE_ACTIVE_ANY_TRUE {
                                OP_GROUP_NON_UNIFORM_ANY
                            } else {
                                OP_GROUP_NON_UNIFORM_ALL
                            };
                            let res = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                spv_op,
                                &[ty_bool, res, sg_scope, c_bool],
                            );
                            vals.insert(*res_id, DxilVal::Scalar(res, SpirvScalarTy::Bool));
                        }
                        DXOP_WAVE_READ_LANE_AT => {
                            ensure_cap(&mut b, &mut emitted_caps, CAP_GROUP_NON_UNIFORM_SHUFFLE);
                            let val_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
                                "waveReadLaneAt missing value",
                            ))?;
                            let lane_vid = *args.get(2).ok_or(ShaderBridgeError::Malformed(
                                "waveReadLaneAt missing lane",
                            ))?;
                            let DxilVal::Scalar(v_id, v_s) = resolve_val(
                                val_vid,
                                &mut vals,
                                &mut b,
                                &mut u32_consts,
                                &mut i32_consts,
                                &mut f32_consts,
                                &mut u64_consts,
                            )?
                            else {
                                return Err(ShaderBridgeError::Malformed(
                                    "waveReadLaneAt non-scalar value",
                                ));
                            };
                            let DxilVal::Scalar(l_id, l_s) = resolve_val(
                                lane_vid,
                                &mut vals,
                                &mut b,
                                &mut u32_consts,
                                &mut i32_consts,
                                &mut f32_consts,
                                &mut u64_consts,
                            )?
                            else {
                                return Err(ShaderBridgeError::Malformed(
                                    "waveReadLaneAt non-scalar lane",
                                ));
                            };
                            reject_u64_dxop(v_s)?;
                            reject_u64_dxop(l_s)?;
                            let l_u32 = coerce_scalar(&mut b, l_id, l_s, SpirvScalarTy::U32)?;
                            let dst_s = llvm_ty_to_scalar(*ty);
                            reject_u64_dxop(dst_s)?;
                            let v_coerced = coerce_scalar(&mut b, v_id, v_s, dst_s)?;
                            let spv_ty = match dst_s {
                                SpirvScalarTy::F32 => ty_f32,
                                SpirvScalarTy::I32 => ty_i32,
                                SpirvScalarTy::U32 => ty_u32,
                                SpirvScalarTy::Bool => ty_bool,
                                SpirvScalarTy::Void => ty_u32,
                                SpirvScalarTy::U64 => {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported 64-bit integer dx.op operand in DXIL",
                                    ));
                                }
                            };
                            let sg_scope = get_u32_const(&mut b, &mut u32_consts, 3);
                            let res = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_GROUP_NON_UNIFORM_SHUFFLE,
                                &[spv_ty, res, sg_scope, v_coerced, l_u32],
                            );
                            vals.insert(*res_id, DxilVal::Scalar(res, dst_s));
                        }
                        DXOP_WAVE_READ_LANE_FIRST => {
                            ensure_cap(&mut b, &mut emitted_caps, CAP_GROUP_NON_UNIFORM_BALLOT);
                            let val_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
                                "waveReadLaneFirst missing value",
                            ))?;
                            let DxilVal::Scalar(v_id, v_s) = resolve_val(
                                val_vid,
                                &mut vals,
                                &mut b,
                                &mut u32_consts,
                                &mut i32_consts,
                                &mut f32_consts,
                                &mut u64_consts,
                            )?
                            else {
                                return Err(ShaderBridgeError::Malformed(
                                    "waveReadLaneFirst non-scalar value",
                                ));
                            };
                            reject_u64_dxop(v_s)?;
                            let dst_s = llvm_ty_to_scalar(*ty);
                            reject_u64_dxop(dst_s)?;
                            let v_coerced = coerce_scalar(&mut b, v_id, v_s, dst_s)?;
                            let spv_ty = match dst_s {
                                SpirvScalarTy::F32 => ty_f32,
                                SpirvScalarTy::I32 => ty_i32,
                                SpirvScalarTy::U32 => ty_u32,
                                SpirvScalarTy::Bool => ty_bool,
                                SpirvScalarTy::Void => ty_u32,
                                SpirvScalarTy::U64 => {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported 64-bit integer dx.op operand in DXIL",
                                    ));
                                }
                            };
                            let sg_scope = get_u32_const(&mut b, &mut u32_consts, 3);
                            let res = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                                &[spv_ty, res, sg_scope, v_coerced],
                            );
                            vals.insert(*res_id, DxilVal::Scalar(res, dst_s));
                        }
                        DXOP_WAVE_ACTIVE_OP => {
                            let val_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
                                "waveActiveOp missing value",
                            ))?;
                            let DxilVal::Scalar(v_id, v_s) = resolve_val(
                                val_vid,
                                &mut vals,
                                &mut b,
                                &mut u32_consts,
                                &mut i32_consts,
                                &mut f32_consts,
                                &mut u64_consts,
                            )?
                            else {
                                return Err(ShaderBridgeError::Malformed(
                                    "waveActiveOp non-scalar value",
                                ));
                            };
                            let ret_s = llvm_ty_to_scalar(*ty);
                            if v_s == SpirvScalarTy::U64 || ret_s == SpirvScalarTy::U64 {
                                if v_s != SpirvScalarTy::U64 || ret_s != SpirvScalarTy::U64 {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported 64-bit integer dx.op operand in DXIL",
                                    ));
                                }
                                let op_kind = args.get(2).and_then(|&a| get_const_u32(a)).ok_or(
                                    ShaderBridgeError::UnsupportedDxil(
                                        "unsupported dx.op.waveActiveOp kind",
                                    ),
                                )?;
                                let sop_kind =
                                    args.get(3).and_then(|&a| get_const_u32(a)).unwrap_or(0);
                                ensure_cap(&mut b, &mut emitted_caps, CAP_GROUP_NON_UNIFORM);
                                ensure_cap(&mut b, &mut emitted_caps, CAP_GROUP_NON_UNIFORM_BALLOT);
                                ensure_cap(
                                    &mut b,
                                    &mut emitted_caps,
                                    CAP_GROUP_NON_UNIFORM_SHUFFLE,
                                );
                                let carry_ty = ensure_carry_struct(&mut b);
                                let sg_scope = get_u32_const(&mut b, &mut u32_consts, 3);
                                let c_1 = get_u32_const(&mut b, &mut u32_consts, 1);
                                let c_32 = get_u32_const(&mut b, &mut u32_consts, 32);
                                let c_64 = get_u32_const(&mut b, &mut u32_consts, 64);
                                let c_96 = get_u32_const(&mut b, &mut u32_consts, 96);
                                let res = crate::dxil_i64::emit_wave_active_op_u64(
                                    &mut b,
                                    ty_bool,
                                    ty_u32,
                                    ty_i32,
                                    ty_v2u32,
                                    ty_v4u32,
                                    glsl_ext,
                                    carry_ty,
                                    sg_scope,
                                    v_id,
                                    op_kind,
                                    sop_kind,
                                    c_u32_0,
                                    c_1,
                                    c_32,
                                    c_64,
                                    c_96,
                                    &mut cur_block_lbl,
                                )?;
                                vals.insert(*res_id, DxilVal::Scalar(res, SpirvScalarTy::U64));
                                continue;
                            }
                            ensure_cap(&mut b, &mut emitted_caps, CAP_GROUP_NON_UNIFORM_ARITHMETIC);
                            let op_kind = args.get(2).and_then(|&a| get_const_u32(a)).unwrap_or(0);
                            let sop_kind = args.get(3).and_then(|&a| get_const_u32(a)).unwrap_or(0);
                            let is_float = ret_s == SpirvScalarTy::F32;
                            let is_unsigned = !is_float && sop_kind == 1;
                            let (spv_op, target_s, spv_ty) = match (op_kind, is_float, is_unsigned)
                            {
                                (0, true, _) => {
                                    (OP_GROUP_NON_UNIFORM_F_ADD, SpirvScalarTy::F32, ty_f32)
                                }
                                (0, false, _) => {
                                    (OP_GROUP_NON_UNIFORM_I_ADD, SpirvScalarTy::U32, ty_u32)
                                }
                                (1, true, _) => {
                                    (OP_GROUP_NON_UNIFORM_F_MUL, SpirvScalarTy::F32, ty_f32)
                                }
                                (1, false, _) => {
                                    (OP_GROUP_NON_UNIFORM_I_MUL, SpirvScalarTy::U32, ty_u32)
                                }
                                (2, true, _) => {
                                    (OP_GROUP_NON_UNIFORM_F_MIN, SpirvScalarTy::F32, ty_f32)
                                }
                                (2, false, true) => {
                                    (OP_GROUP_NON_UNIFORM_U_MIN, SpirvScalarTy::U32, ty_u32)
                                }
                                (2, false, false) => {
                                    (OP_GROUP_NON_UNIFORM_S_MIN, SpirvScalarTy::I32, ty_i32)
                                }
                                (3, true, _) => {
                                    (OP_GROUP_NON_UNIFORM_F_MAX, SpirvScalarTy::F32, ty_f32)
                                }
                                (3, false, true) => {
                                    (OP_GROUP_NON_UNIFORM_U_MAX, SpirvScalarTy::U32, ty_u32)
                                }
                                (3, false, false) => {
                                    (OP_GROUP_NON_UNIFORM_S_MAX, SpirvScalarTy::I32, ty_i32)
                                }
                                _ => {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported dx.op.waveActiveOp kind",
                                    ));
                                }
                            };
                            let v_coerced = coerce_scalar(&mut b, v_id, v_s, target_s)?;
                            let sg_scope = get_u32_const(&mut b, &mut u32_consts, 3);
                            let res = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                spv_op,
                                &[spv_ty, res, sg_scope, 0, v_coerced],
                            );
                            let final_id = coerce_scalar(&mut b, res, target_s, ret_s)?;
                            vals.insert(*res_id, DxilVal::Scalar(final_id, ret_s));
                        }
                        DXOP_WAVE_ACTIVE_BIT => {
                            ensure_cap(&mut b, &mut emitted_caps, CAP_GROUP_NON_UNIFORM_ARITHMETIC);
                            let val_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
                                "waveActiveBit missing value",
                            ))?;
                            let DxilVal::Scalar(v_id, v_s) = resolve_val(
                                val_vid,
                                &mut vals,
                                &mut b,
                                &mut u32_consts,
                                &mut i32_consts,
                                &mut f32_consts,
                                &mut u64_consts,
                            )?
                            else {
                                return Err(ShaderBridgeError::Malformed(
                                    "waveActiveBit non-scalar value",
                                ));
                            };
                            let ret_s = llvm_ty_to_scalar(*ty);
                            if v_s == SpirvScalarTy::U64 || ret_s == SpirvScalarTy::U64 {
                                if v_s != SpirvScalarTy::U64 || ret_s != SpirvScalarTy::U64 {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported 64-bit integer dx.op operand in DXIL",
                                    ));
                                }
                                let op_kind = args.get(2).and_then(|&a| get_const_u32(a)).ok_or(
                                    ShaderBridgeError::UnsupportedDxil(
                                        "unsupported dx.op.waveActiveBit kind",
                                    ),
                                )?;
                                let sg_scope = get_u32_const(&mut b, &mut u32_consts, 3);
                                let res = crate::dxil_i64::emit_wave_active_bit_u64(
                                    &mut b, ty_u32, ty_v2u32, sg_scope, v_id, op_kind,
                                )?;
                                vals.insert(*res_id, DxilVal::Scalar(res, SpirvScalarTy::U64));
                                continue;
                            }
                            let op_kind = args.get(2).and_then(|&a| get_const_u32(a)).unwrap_or(0);
                            let spv_op = match op_kind {
                                0 => OP_GROUP_NON_UNIFORM_BITWISE_AND,
                                1 => OP_GROUP_NON_UNIFORM_BITWISE_OR,
                                2 => OP_GROUP_NON_UNIFORM_BITWISE_XOR,
                                _ => {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported dx.op.waveActiveBit kind",
                                    ));
                                }
                            };
                            let v_u32 = coerce_scalar(&mut b, v_id, v_s, SpirvScalarTy::U32)?;
                            let sg_scope = get_u32_const(&mut b, &mut u32_consts, 3);
                            let res = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                spv_op,
                                &[ty_u32, res, sg_scope, 0, v_u32],
                            );
                            let final_id = coerce_scalar(&mut b, res, SpirvScalarTy::U32, ret_s)?;
                            vals.insert(*res_id, DxilVal::Scalar(final_id, ret_s));
                        }
                        DXOP_ATOMIC_BIN_OP | DXOP_ATOMIC_COMPARE_EXCHANGE => {
                            let h_vid = *args
                                .get(1)
                                .ok_or(ShaderBridgeError::Malformed("atomicOp missing handle"))?;
                            let h = vals
                                .get(&h_vid)
                                .cloned()
                                .ok_or(ShaderBridgeError::Malformed("atomicOp bad handle"))?;
                            let base_va = load_handle_base_va(&mut b, &h, true, &mut u32_consts)?;
                            let (handle_kind, handle_stride) = match h {
                                DxilVal::Handle { kind, stride, .. }
                                | DxilVal::HeapHandle { kind, stride, .. } => (kind, stride),
                                _ => (0, 0),
                            };
                            let coord0_idx = if dxop == DXOP_ATOMIC_BIN_OP { 3 } else { 2 };
                            let coord0_vid = *args
                                .get(coord0_idx)
                                .ok_or(ShaderBridgeError::Malformed("atomicOp missing coord0"))?;
                            let DxilVal::Scalar(c0_id, c0_s) = resolve_val(
                                coord0_vid,
                                &mut vals,
                                &mut b,
                                &mut u32_consts,
                                &mut i32_consts,
                                &mut f32_consts,
                                &mut u64_consts,
                            )?
                            else {
                                return Err(ShaderBridgeError::Malformed(
                                    "atomicOp non-scalar coord0",
                                ));
                            };
                            reject_u64_dxop(c0_s)?;
                            let c0_u = coerce_scalar(&mut b, c0_id, c0_s, SpirvScalarTy::U32)?;
                            let byte_off = if handle_kind == 11 {
                                // RawBuffer (RWByteAddressBuffer): coord0 is already byte offset
                                c0_u
                            } else if handle_stride > 0 {
                                // StructuredBuffer: coord0 * stride + coord1
                                let sc = get_u32_const(&mut b, &mut u32_consts, handle_stride);
                                let scaled = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_I_MUL,
                                    &[ty_u32, scaled, c0_u, sc],
                                );
                                let coord1_vid = args.get(coord0_idx + 1).copied();
                                let c1_undef = coord1_vid.is_none_or(|cv| {
                                    matches!(
                                        func.consts
                                            .get(&cv)
                                            .or_else(|| module.global_consts.get(&cv)),
                                        Some(LlvmConst::Undef(_))
                                    )
                                });
                                if c1_undef {
                                    scaled
                                } else {
                                    let DxilVal::Scalar(c1_id, c1_s) = resolve_val(
                                        coord1_vid.unwrap(),
                                        &mut vals,
                                        &mut b,
                                        &mut u32_consts,
                                        &mut i32_consts,
                                        &mut f32_consts,
                                        &mut u64_consts,
                                    )?
                                    else {
                                        return Err(ShaderBridgeError::Malformed(
                                            "atomicOp non-scalar coord1",
                                        ));
                                    };
                                    reject_u64_dxop(c1_s)?;
                                    let c1_u =
                                        coerce_scalar(&mut b, c1_id, c1_s, SpirvScalarTy::U32)?;
                                    let total = b.alloc();
                                    SpvBuilder::emit(
                                        &mut b.body,
                                        OP_I_ADD,
                                        &[ty_u32, total, scaled, c1_u],
                                    );
                                    total
                                }
                            } else {
                                // TypedBuffer (RWBuffer<uint>): element index * 4
                                let c4 = get_u32_const(&mut b, &mut u32_consts, 4);
                                let off = b.alloc();
                                SpvBuilder::emit(&mut b.body, OP_I_MUL, &[ty_u32, off, c0_u, c4]);
                                off
                            };
                            let addr = add_u64_offset(&mut b, base_va, byte_off);
                            let ptr = b.alloc();
                            SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ptr_psb_u32, ptr, addr]);
                            let dev_scope = get_u32_const(&mut b, &mut u32_consts, 1); // Scope::Device
                            let sem_none = get_u32_const(&mut b, &mut u32_consts, 0); // Relaxed/None
                            let res = b.alloc();
                            if dxop == DXOP_ATOMIC_BIN_OP {
                                let bin_op =
                                    args.get(2).and_then(|&a| get_const_u32(a)).unwrap_or(0);
                                let new_vid = *args.get(6).ok_or(ShaderBridgeError::Malformed(
                                    "atomicBinOp missing newValue",
                                ))?;
                                let DxilVal::Scalar(nv_id, nv_s) = resolve_val(
                                    new_vid,
                                    &mut vals,
                                    &mut b,
                                    &mut u32_consts,
                                    &mut i32_consts,
                                    &mut f32_consts,
                                    &mut u64_consts,
                                )?
                                else {
                                    return Err(ShaderBridgeError::Malformed(
                                        "atomicBinOp non-scalar newValue",
                                    ));
                                };
                                reject_u64_dxop(nv_s)?;
                                let nv_u = coerce_scalar(&mut b, nv_id, nv_s, SpirvScalarTy::U32)?;
                                let spv_op = match bin_op {
                                    0 => OP_ATOMIC_I_ADD,
                                    1 => OP_ATOMIC_AND,
                                    2 => OP_ATOMIC_OR,
                                    3 => OP_ATOMIC_XOR,
                                    4 => OP_ATOMIC_S_MIN,
                                    5 => OP_ATOMIC_S_MAX,
                                    6 => OP_ATOMIC_U_MIN,
                                    7 => OP_ATOMIC_U_MAX,
                                    8 => OP_ATOMIC_EXCHANGE,
                                    _ => {
                                        return Err(ShaderBridgeError::UnsupportedDxil(
                                            "unsupported dx.op.atomicBinOp operation",
                                        ));
                                    }
                                };
                                SpvBuilder::emit(
                                    &mut b.body,
                                    spv_op,
                                    &[ty_u32, res, ptr, dev_scope, sem_none, nv_u],
                                );
                            } else {
                                let cmp_vid = *args.get(5).ok_or(ShaderBridgeError::Malformed(
                                    "atomicCompareExchange missing compareValue",
                                ))?;
                                let new_vid = *args.get(6).ok_or(ShaderBridgeError::Malformed(
                                    "atomicCompareExchange missing newValue",
                                ))?;
                                let DxilVal::Scalar(cv_id, cv_s) = resolve_val(
                                    cmp_vid,
                                    &mut vals,
                                    &mut b,
                                    &mut u32_consts,
                                    &mut i32_consts,
                                    &mut f32_consts,
                                    &mut u64_consts,
                                )?
                                else {
                                    return Err(ShaderBridgeError::Malformed(
                                        "atomicCompareExchange non-scalar compareValue",
                                    ));
                                };
                                let DxilVal::Scalar(nv_id, nv_s) = resolve_val(
                                    new_vid,
                                    &mut vals,
                                    &mut b,
                                    &mut u32_consts,
                                    &mut i32_consts,
                                    &mut f32_consts,
                                    &mut u64_consts,
                                )?
                                else {
                                    return Err(ShaderBridgeError::Malformed(
                                        "atomicCompareExchange non-scalar newValue",
                                    ));
                                };
                                reject_u64_dxop(cv_s)?;
                                reject_u64_dxop(nv_s)?;
                                let cv_u = coerce_scalar(&mut b, cv_id, cv_s, SpirvScalarTy::U32)?;
                                let nv_u = coerce_scalar(&mut b, nv_id, nv_s, SpirvScalarTy::U32)?;
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_ATOMIC_COMPARE_EXCHANGE,
                                    &[ty_u32, res, ptr, dev_scope, sem_none, sem_none, nv_u, cv_u],
                                );
                            }
                            let ret_s = llvm_ty_to_scalar(*ty);
                            reject_u64_dxop(ret_s)?;
                            let final_id = coerce_scalar(&mut b, res, SpirvScalarTy::U32, ret_s)?;
                            vals.insert(*res_id, DxilVal::Scalar(final_id, ret_s));
                        }
                        DXOP_FABS | DXOP_SATURATE | DXOP_COS | DXOP_SIN | DXOP_EXP | DXOP_FRC
                        | DXOP_LOG | DXOP_SQRT | DXOP_RSQRT | DXOP_FLOOR | DXOP_CEIL => {
                            let v_vid = *args
                                .get(1)
                                .ok_or(ShaderBridgeError::Malformed("unary dx.op missing arg"))?;
                            let DxilVal::Scalar(v_id, v_s) = resolve_val(
                                v_vid,
                                &mut vals,
                                &mut b,
                                &mut u32_consts,
                                &mut i32_consts,
                                &mut f32_consts,
                                &mut u64_consts,
                            )?
                            else {
                                return Err(ShaderBridgeError::Malformed("unary dx.op non-scalar"));
                            };
                            reject_u64_dxop(v_s)?;
                            let f_id = coerce_scalar(&mut b, v_id, v_s, SpirvScalarTy::F32)?;
                            let out = b.alloc();
                            match dxop {
                                DXOP_FABS => SpvBuilder::emit(
                                    &mut b.body,
                                    OP_EXT_INST,
                                    &[ty_f32, out, glsl_ext, GLSL_FABS, f_id],
                                ),
                                DXOP_COS => SpvBuilder::emit(
                                    &mut b.body,
                                    OP_EXT_INST,
                                    &[ty_f32, out, glsl_ext, GLSL_COS, f_id],
                                ),
                                DXOP_SIN => SpvBuilder::emit(
                                    &mut b.body,
                                    OP_EXT_INST,
                                    &[ty_f32, out, glsl_ext, GLSL_SIN, f_id],
                                ),
                                DXOP_EXP => SpvBuilder::emit(
                                    &mut b.body,
                                    OP_EXT_INST,
                                    &[ty_f32, out, glsl_ext, GLSL_EXP2, f_id],
                                ),
                                DXOP_FRC => SpvBuilder::emit(
                                    &mut b.body,
                                    OP_EXT_INST,
                                    &[ty_f32, out, glsl_ext, GLSL_FRACT, f_id],
                                ),
                                DXOP_LOG => SpvBuilder::emit(
                                    &mut b.body,
                                    OP_EXT_INST,
                                    &[ty_f32, out, glsl_ext, GLSL_LOG2, f_id],
                                ),
                                DXOP_SQRT => SpvBuilder::emit(
                                    &mut b.body,
                                    OP_EXT_INST,
                                    &[ty_f32, out, glsl_ext, GLSL_SQRT, f_id],
                                ),
                                DXOP_RSQRT => SpvBuilder::emit(
                                    &mut b.body,
                                    OP_EXT_INST,
                                    &[ty_f32, out, glsl_ext, GLSL_INVERSE_SQRT, f_id],
                                ),
                                DXOP_FLOOR => SpvBuilder::emit(
                                    &mut b.body,
                                    OP_EXT_INST,
                                    &[ty_f32, out, glsl_ext, GLSL_FLOOR, f_id],
                                ),
                                DXOP_CEIL => SpvBuilder::emit(
                                    &mut b.body,
                                    OP_EXT_INST,
                                    &[ty_f32, out, glsl_ext, GLSL_CEIL, f_id],
                                ),
                                _ => SpvBuilder::emit(
                                    &mut b.body,
                                    OP_EXT_INST,
                                    &[ty_f32, out, glsl_ext, GLSL_FCLAMP, f_id, c_f32_0, c_f32_1],
                                ),
                            }
                            vals.insert(*res_id, DxilVal::Scalar(out, SpirvScalarTy::F32));
                        }
                        DXOP_FMAX | DXOP_FMIN | DXOP_IMAX | DXOP_IMIN | DXOP_UMAX | DXOP_UMIN => {
                            let a_vid = *args
                                .get(1)
                                .ok_or(ShaderBridgeError::Malformed("binary dx.op missing arg0"))?;
                            let b_vid = *args
                                .get(2)
                                .ok_or(ShaderBridgeError::Malformed("binary dx.op missing arg1"))?;
                            let (DxilVal::Scalar(a_id, a_s), DxilVal::Scalar(b_id, b_s)) = (
                                resolve_val(
                                    a_vid,
                                    &mut vals,
                                    &mut b,
                                    &mut u32_consts,
                                    &mut i32_consts,
                                    &mut f32_consts,
                                    &mut u64_consts,
                                )?,
                                resolve_val(
                                    b_vid,
                                    &mut vals,
                                    &mut b,
                                    &mut u32_consts,
                                    &mut i32_consts,
                                    &mut f32_consts,
                                    &mut u64_consts,
                                )?,
                            ) else {
                                return Err(ShaderBridgeError::Malformed(
                                    "binary dx.op non-scalar",
                                ));
                            };
                            let ret_s = llvm_ty_to_scalar(*ty);
                            if matches!(dxop, DXOP_IMAX | DXOP_IMIN | DXOP_UMAX | DXOP_UMIN)
                                && (a_s == SpirvScalarTy::U64
                                    || b_s == SpirvScalarTy::U64
                                    || ret_s == SpirvScalarTy::U64)
                            {
                                if a_s != SpirvScalarTy::U64
                                    || b_s != SpirvScalarTy::U64
                                    || ret_s != SpirvScalarTy::U64
                                {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported 64-bit integer dx.op operand in DXIL",
                                    ));
                                }
                                let (is_signed, is_max) = match dxop {
                                    DXOP_IMAX => (true, true),
                                    DXOP_IMIN => (true, false),
                                    DXOP_UMAX => (false, true),
                                    _ => (false, false),
                                };
                                let out = crate::dxil_i64::emit_minmax_u64(
                                    &mut b, ty_bool, ty_u32, ty_i32, ty_v2u32, a_id, b_id,
                                    is_signed, is_max,
                                );
                                vals.insert(*res_id, DxilVal::Scalar(out, SpirvScalarTy::U64));
                                continue;
                            }
                            reject_u64_dxop(a_s)?;
                            reject_u64_dxop(b_s)?;
                            reject_u64_dxop(ret_s)?;
                            let (target_s, ext_op) = match dxop {
                                DXOP_FMAX => (SpirvScalarTy::F32, GLSL_FMAX),
                                DXOP_FMIN => (SpirvScalarTy::F32, GLSL_FMIN),
                                DXOP_IMAX => (SpirvScalarTy::I32, GLSL_SMAX),
                                DXOP_IMIN => (SpirvScalarTy::I32, GLSL_SMIN),
                                DXOP_UMAX => (SpirvScalarTy::U32, GLSL_UMAX),
                                _ => (SpirvScalarTy::U32, GLSL_UMIN),
                            };
                            let ac = coerce_scalar(&mut b, a_id, a_s, target_s)?;
                            let bc = coerce_scalar(&mut b, b_id, b_s, target_s)?;
                            let spv_ty = spv_ty_for_scalar(target_s);
                            let out = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_EXT_INST,
                                &[spv_ty, out, glsl_ext, ext_op, ac, bc],
                            );
                            vals.insert(*res_id, DxilVal::Scalar(out, target_s));
                        }
                        DXOP_FMAD => {
                            let a_vid = *args
                                .get(1)
                                .ok_or(ShaderBridgeError::Malformed("fmad missing a"))?;
                            let b_vid = *args
                                .get(2)
                                .ok_or(ShaderBridgeError::Malformed("fmad missing b"))?;
                            let c_vid = *args
                                .get(3)
                                .ok_or(ShaderBridgeError::Malformed("fmad missing c"))?;
                            let (
                                DxilVal::Scalar(a_id, a_s),
                                DxilVal::Scalar(b_id, b_s),
                                DxilVal::Scalar(c_id, c_s),
                            ) = (
                                resolve_val(
                                    a_vid,
                                    &mut vals,
                                    &mut b,
                                    &mut u32_consts,
                                    &mut i32_consts,
                                    &mut f32_consts,
                                    &mut u64_consts,
                                )?,
                                resolve_val(
                                    b_vid,
                                    &mut vals,
                                    &mut b,
                                    &mut u32_consts,
                                    &mut i32_consts,
                                    &mut f32_consts,
                                    &mut u64_consts,
                                )?,
                                resolve_val(
                                    c_vid,
                                    &mut vals,
                                    &mut b,
                                    &mut u32_consts,
                                    &mut i32_consts,
                                    &mut f32_consts,
                                    &mut u64_consts,
                                )?,
                            )
                            else {
                                return Err(ShaderBridgeError::Malformed("fmad non-scalar"));
                            };
                            reject_u64_dxop(a_s)?;
                            reject_u64_dxop(b_s)?;
                            reject_u64_dxop(c_s)?;
                            let af = coerce_scalar(&mut b, a_id, a_s, SpirvScalarTy::F32)?;
                            let bf = coerce_scalar(&mut b, b_id, b_s, SpirvScalarTy::F32)?;
                            let cf = coerce_scalar(&mut b, c_id, c_s, SpirvScalarTy::F32)?;
                            let fma = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_EXT_INST,
                                &[ty_f32, fma, glsl_ext, GLSL_FMA, af, bf, cf],
                            );
                            vals.insert(*res_id, DxilVal::Scalar(fma, SpirvScalarTy::F32));
                        }
                        DXOP_DOT2 | DXOP_DOT3 | DXOP_DOT4 => {
                            let n = match dxop {
                                DXOP_DOT2 => 2usize,
                                DXOP_DOT3 => 3usize,
                                _ => 4usize,
                            };
                            let mut va = Vec::with_capacity(n);
                            let mut vb = Vec::with_capacity(n);
                            for i in 0..n {
                                let av = *args
                                    .get(1 + i)
                                    .ok_or(ShaderBridgeError::Malformed("dot missing arg"))?;
                                let bv = *args
                                    .get(1 + n + i)
                                    .ok_or(ShaderBridgeError::Malformed("dot missing arg"))?;
                                let (DxilVal::Scalar(ai, as_), DxilVal::Scalar(bi, bs)) = (
                                    resolve_val(
                                        av,
                                        &mut vals,
                                        &mut b,
                                        &mut u32_consts,
                                        &mut i32_consts,
                                        &mut f32_consts,
                                        &mut u64_consts,
                                    )?,
                                    resolve_val(
                                        bv,
                                        &mut vals,
                                        &mut b,
                                        &mut u32_consts,
                                        &mut i32_consts,
                                        &mut f32_consts,
                                        &mut u64_consts,
                                    )?,
                                ) else {
                                    return Err(ShaderBridgeError::Malformed("dot non-scalar"));
                                };
                                reject_u64_dxop(as_)?;
                                reject_u64_dxop(bs)?;
                                va.push(coerce_scalar(&mut b, ai, as_, SpirvScalarTy::F32)?);
                                vb.push(coerce_scalar(&mut b, bi, bs, SpirvScalarTy::F32)?);
                            }
                            let vec_ty = match n {
                                2 => ty_v2f32,
                                3 => ty_v3f32,
                                _ => ty_v4f32,
                            };
                            let vec_a = b.alloc();
                            let mut ops_a = vec![vec_ty, vec_a];
                            ops_a.extend_from_slice(&va);
                            SpvBuilder::emit(&mut b.body, OP_COMPOSITE_CONSTRUCT, &ops_a);
                            let vec_b = b.alloc();
                            let mut ops_b = vec![vec_ty, vec_b];
                            ops_b.extend_from_slice(&vb);
                            SpvBuilder::emit(&mut b.body, OP_COMPOSITE_CONSTRUCT, &ops_b);
                            let out = b.alloc();
                            SpvBuilder::emit(&mut b.body, OP_DOT, &[ty_f32, out, vec_a, vec_b]);
                            vals.insert(*res_id, DxilVal::Scalar(out, SpirvScalarTy::F32));
                        }
                        op if crate::dxil_ops::is_std_op_batch1(op) => {
                            let mut ctx = crate::dxil_ops::DxilOpCtx {
                                b: &mut b,
                                emitted_caps: &mut emitted_caps,
                                vals: &mut vals,
                                u32_consts: &mut u32_consts,
                                i32_consts: &mut i32_consts,
                                f32_consts: &mut f32_consts,
                                u64_consts: &mut u64_consts,
                                iface_vars: &mut iface_vars,
                                local_invocation_index_var: &mut local_invocation_index_var,
                                subgroup_lane_var: &mut subgroup_lane_var,
                                module,
                                func,
                                stage: module.header.stage,
                                types: dxil_op_types,
                            };
                            crate::dxil_ops::emit_std_dxop(&mut ctx, op, *res_id, *ty, args)?;
                        }
                        _ => {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported dx.op intrinsic in DXIL",
                            ));
                        }
                    }
                }
                LlvmInst::Phi { .. } => {}
                LlvmInst::Br { dest } => {
                    let target_lbl = node_lbl(cfg.edge_target[&(bb, *dest)]);
                    if cfg.loop_merge_node.contains_key(&bb) && !cfg.loop_hdr_split.contains(&bb) {
                        let m_lbl = node_lbl(cfg.loop_merge_node[&bb]);
                        let c_lbl = node_lbl(cfg.loop_cont_node[&bb]);
                        SpvBuilder::emit(&mut bb_term[bb], OP_LOOP_MERGE, &[m_lbl, c_lbl, 0]);
                    }
                    SpvBuilder::emit(&mut bb_term[bb], OP_BRANCH, &[target_lbl]);
                    terminated = true;
                }
                LlvmInst::BrCond {
                    cond,
                    true_bb,
                    false_bb,
                } => {
                    let cv = resolve_val(
                        *cond,
                        &mut vals,
                        &mut b,
                        &mut u32_consts,
                        &mut i32_consts,
                        &mut f32_consts,
                        &mut u64_consts,
                    )?;
                    let DxilVal::Scalar(c_id, c_s) = cv else {
                        return Err(ShaderBridgeError::Malformed("non-scalar branch condition"));
                    };
                    let cond_bool = if c_s == SpirvScalarTy::Bool {
                        c_id
                    } else {
                        let c_i = coerce_scalar(&mut b, c_id, c_s, SpirvScalarTy::I32)?;
                        let b_id = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_I_NOT_EQUAL,
                            &[ty_bool, b_id, c_i, c_i32_0],
                        );
                        b_id
                    };
                    let t_lbl = node_lbl(cfg.edge_target[&(bb, *true_bb)]);
                    let f_lbl = node_lbl(cfg.edge_target[&(bb, *false_bb)]);
                    if t_lbl == f_lbl {
                        SpvBuilder::emit(&mut bb_term[bb], OP_BRANCH, &[t_lbl]);
                    } else {
                        if cfg.loop_merge_node.contains_key(&bb)
                            && !cfg.loop_hdr_split.contains(&bb)
                        {
                            let m_lbl = node_lbl(cfg.loop_merge_node[&bb]);
                            let c_lbl = node_lbl(cfg.loop_cont_node[&bb]);
                            SpvBuilder::emit(&mut bb_term[bb], OP_LOOP_MERGE, &[m_lbl, c_lbl, 0]);
                        } else if let Some(&s_node) = cfg.sel_merge_node.get(&bb) {
                            SpvBuilder::emit(
                                &mut bb_term[bb],
                                OP_SELECTION_MERGE,
                                &[node_lbl(s_node), 0],
                            );
                        }
                        SpvBuilder::emit(
                            &mut bb_term[bb],
                            OP_BRANCH_CONDITIONAL,
                            &[cond_bool, t_lbl, f_lbl],
                        );
                    }
                    terminated = true;
                }
                LlvmInst::Unreachable => {
                    SpvBuilder::emit(&mut bb_term[bb], OP_UNREACHABLE, &[]);
                    terminated = true;
                }
                LlvmInst::Switch { .. } => {
                    return Err(ShaderBridgeError::Malformed(
                        "unnormalized switch terminator reached SPIR-V emit",
                    ));
                }
                LlvmInst::UnsupportedTerminator(_) => {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported terminator in DXIL",
                    ));
                }
                LlvmInst::AuditPlaceholder { .. } => {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "audit placeholder encountered in strict DXIL emit",
                    ));
                }
                LlvmInst::Ret(ret_val) => {
                    if ret_val.is_some() {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "non-void entry return in DXIL",
                        ));
                    }
                    SpvBuilder::emit(&mut bb_term[bb], OP_RETURN, &[]);
                    terminated = true;
                }
            }
        }
        if cfg.loop_hdr_split.contains(&bb) {
            let m_lbl = node_lbl(cfg.loop_merge_node[&bb]);
            let c_lbl = node_lbl(cfg.loop_cont_node[&bb]);
            SpvBuilder::emit(&mut bb_hdr_term[bb], OP_LOOP_MERGE, &[m_lbl, c_lbl, 0]);
            SpvBuilder::emit(&mut bb_hdr_term[bb], OP_BRANCH, &[loop_hdr_body_lbl[&bb]]);
        }
        if cur_block_lbl != initial_block_lbl {
            bb_exit_lbl.insert(bb, cur_block_lbl);
        }
        bb_insts[bb] = std::mem::take(&mut b.body);
        if !terminated {
            SpvBuilder::emit(&mut bb_term[bb], OP_RETURN, &[]);
        }
    }

    let outgoing_lbl = |node: NodeId| -> u32 {
        match node {
            NodeId::Real(bb) => bb_exit_lbl
                .get(&bb)
                .copied()
                .or_else(|| loop_hdr_body_lbl.get(&bb).copied())
                .unwrap_or(bb_lbls[bb]),
            NodeId::Synth(si) => synth_lbls[si],
        }
    };

    // Unified bottom-up OpPhi resolution across split headers and synthetic trampoline chains.
    let mut synth_phis: Vec<Vec<u32>> = vec![Vec::new(); cfg.synth_blocks.len()];
    let mut synth_by_dest: HashMap<usize, Vec<usize>> = HashMap::new();
    for (si, sb) in cfg.synth_blocks.iter().enumerate() {
        if sb.ultimate_dest != usize::MAX {
            synth_by_dest.entry(sb.ultimate_dest).or_default().push(si);
        }
    }
    for list in synth_by_dest.values_mut() {
        use std::cmp::Reverse;
        list.sort_by_key(|&si| {
            let sb = &cfg.synth_blocks[si];
            (Reverse(cfg.rpo_pos[sb.owner]), sb.kind as u8)
        });
        // Topological refinement in case of equal-sort edge chaining.
        let mut ordered = Vec::with_capacity(list.len());
        let mut indeg: HashMap<usize, usize> = list.iter().map(|&si| (si, 0usize)).collect();
        for &si in list.iter() {
            if let Some(NodeId::Synth(t_si)) = cfg.synth_blocks[si].target {
                if let Some(d) = indeg.get_mut(&t_si) {
                    *d += 1;
                }
            }
        }
        let mut ready: Vec<usize> = list.iter().copied().filter(|&si| indeg[&si] == 0).collect();
        while !ready.is_empty() {
            let cur = ready.remove(0);
            ordered.push(cur);
            if let Some(NodeId::Synth(t_si)) = cfg.synth_blocks[cur].target {
                if let Some(d) = indeg.get_mut(&t_si) {
                    *d -= 1;
                    if *d == 0 {
                        ready.push(t_si);
                    }
                }
            }
        }
        if ordered.len() == list.len() {
            *list = ordered;
        }
    }

    for (v, phi_id, dst_s, incoming) in pending_phis {
        let spv_ty = spv_ty_for_scalar(dst_s);
        let mut real_val: HashMap<usize, u32> = HashMap::new();
        let mut real_order: Vec<usize> = Vec::new();
        let mut val_from_node: HashMap<NodeId, u32> = HashMap::new();

        for &(val_id, pred_bb) in incoming {
            if pred_bb >= func.blocks.len() || !cfg.reachable[pred_bb] {
                continue;
            }
            if real_val.contains_key(&pred_bb) {
                continue;
            }
            let dv = resolve_val(
                val_id,
                &mut vals,
                &mut b,
                &mut u32_consts,
                &mut i32_consts,
                &mut f32_consts,
                &mut u64_consts,
            )?;
            let DxilVal::Scalar(v_id, v_s) = dv else {
                return Err(ShaderBridgeError::UnsupportedDxil("non-scalar PHI in DXIL"));
            };
            let coerced = if v_s == dst_s {
                v_id
            } else {
                b.body = std::mem::take(&mut bb_insts[pred_bb]);
                let c = coerce_scalar(&mut b, v_id, v_s, dst_s)?;
                bb_insts[pred_bb] = std::mem::take(&mut b.body);
                c
            };
            real_val.insert(pred_bb, coerced);
            real_order.push(pred_bb);
            val_from_node.insert(NodeId::Real(pred_bb), coerced);
        }

        let empty_synths: Vec<usize> = Vec::new();
        let synths = synth_by_dest.get(&v).unwrap_or(&empty_synths);

        for &si in synths {
            let mut pairs: Vec<(u32, NodeId)> = Vec::new();
            let mut seen_lbls: std::collections::HashSet<u32> = std::collections::HashSet::new();

            for &pred_bb in &real_order {
                if cfg.edge_target.get(&(pred_bb, v)) == Some(&NodeId::Synth(si)) {
                    let lbl = outgoing_lbl(NodeId::Real(pred_bb));
                    if seen_lbls.insert(lbl) {
                        pairs.push((real_val[&pred_bb], NodeId::Real(pred_bb)));
                    }
                }
            }
            for &p_si in synths {
                if cfg.synth_blocks[p_si].target == Some(NodeId::Synth(si)) {
                    if let Some(&val) = val_from_node.get(&NodeId::Synth(p_si)) {
                        let lbl = outgoing_lbl(NodeId::Synth(p_si));
                        if seen_lbls.insert(lbl) {
                            pairs.push((val, NodeId::Synth(p_si)));
                        }
                    }
                }
            }

            match pairs.len() {
                0 => {}
                1 => {
                    val_from_node.insert(NodeId::Synth(si), pairs[0].0);
                }
                _ => {
                    let tmp_id = b.alloc();
                    let mut c_ops = vec![spv_ty, tmp_id];
                    for (cid, pred_node) in pairs {
                        c_ops.push(cid);
                        c_ops.push(outgoing_lbl(pred_node));
                    }
                    SpvBuilder::emit(&mut synth_phis[si], OP_PHI, &c_ops);
                    val_from_node.insert(NodeId::Synth(si), tmp_id);
                }
            }
        }

        let mut phi_ops = vec![spv_ty, phi_id];
        let mut seen_lbls: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for &pred_bb in &real_order {
            if cfg.edge_target.get(&(pred_bb, v)) == Some(&NodeId::Real(v)) {
                let lbl = outgoing_lbl(NodeId::Real(pred_bb));
                if seen_lbls.insert(lbl) {
                    phi_ops.push(real_val[&pred_bb]);
                    phi_ops.push(lbl);
                }
            }
        }
        for &si in synths {
            if cfg.synth_blocks[si].target == Some(NodeId::Real(v)) {
                if let Some(&val) = val_from_node.get(&NodeId::Synth(si)) {
                    let lbl = outgoing_lbl(NodeId::Synth(si));
                    if seen_lbls.insert(lbl) {
                        phi_ops.push(val);
                        phi_ops.push(lbl);
                    }
                }
            }
        }
        SpvBuilder::emit(&mut bb_phis[v], OP_PHI, &phi_ops);
    }

    b.body = fn_header;
    for (pos, &bb) in cfg.rpo.iter().enumerate() {
        SpvBuilder::emit(&mut b.body, OP_LABEL, &[bb_lbls[bb]]);
        if pos == 0 {
            b.body.extend_from_slice(&fn_allocas);
        }
        b.body.extend_from_slice(&bb_phis[bb]);
        if cfg.loop_hdr_split.contains(&bb) {
            b.body.extend_from_slice(&bb_hdr_term[bb]);
            SpvBuilder::emit(&mut b.body, OP_LABEL, &[loop_hdr_body_lbl[&bb]]);
        }
        b.body.extend_from_slice(&bb_insts[bb]);
        b.body.extend_from_slice(&bb_term[bb]);
        if let Some(synth_list) = cfg.synth_after.get(&bb) {
            for &si in synth_list {
                SpvBuilder::emit(&mut b.body, OP_LABEL, &[synth_lbls[si]]);
                b.body.extend_from_slice(&synth_phis[si]);
                if let Some(target) = cfg.synth_blocks[si].target {
                    SpvBuilder::emit(&mut b.body, OP_BRANCH, &[node_lbl(target)]);
                } else {
                    SpvBuilder::emit(&mut b.body, OP_UNREACHABLE, &[]);
                }
            }
        }
    }

    SpvBuilder::emit(&mut b.body, OP_FUNCTION_END, &[]);
    SpvBuilder::emit_str(
        &mut b.entry_points,
        OP_ENTRY_POINT,
        &[exec_model, main_fn],
        "main",
        &iface_vars,
    );

    let _ = (OP_F_NEGATE, ptr_in_f32);
    Ok(b.finish(use_psb64))
}

pub(super) fn populate_root_table_push_sources(
    member_idx: usize,
    shader_register: u32,
    register_space: u32,
    ranges: &[gantry_host_api::pipeline::TableRange],
    cbv_sources: &mut HashMap<(u32, u32), CbvSource>,
    srv_sources: &mut HashMap<u32, BufferSource>,
    uav_sources: &mut HashMap<u32, BufferSource>,
    sampler_sources: &mut HashMap<u32, SamplerSource>,
) {
    let mut next_reg = [0u32; 4];
    let mut cumulative_slots = 0u32;
    for r in ranges {
        let kind_idx = match r.kind {
            DescriptorKind::ConstantBufferView => 0,
            DescriptorKind::ShaderResourceView => 1,
            DescriptorKind::UnorderedAccessView => 2,
            DescriptorKind::Sampler => 3,
            _ => 1,
        };
        let base_reg = shader_register + next_reg[kind_idx];
        next_reg[kind_idx] += r.count;
        let stride = if matches!(r.kind, DescriptorKind::Sampler) {
            16
        } else {
            32
        };
        for k in 0..r.count {
            let byte_offset = cumulative_slots.saturating_add(k).saturating_mul(stride);
            let slot = BufferSource::TableSlot {
                member_idx,
                byte_offset,
            };
            match r.kind {
                DescriptorKind::ConstantBufferView => {
                    cbv_sources.insert((base_reg + k, register_space), CbvSource::Buffer(slot));
                }
                DescriptorKind::ShaderResourceView => {
                    srv_sources.insert(base_reg + k, slot);
                }
                DescriptorKind::UnorderedAccessView => {
                    uav_sources.insert(base_reg + k, slot);
                }
                DescriptorKind::Sampler => {
                    sampler_sources.insert(
                        base_reg + k,
                        SamplerSource::TableSlot {
                            member_idx,
                            byte_offset,
                        },
                    );
                }
                _ => {}
            }
        }
        cumulative_slots = cumulative_slots.saturating_add(r.count);
    }
}
