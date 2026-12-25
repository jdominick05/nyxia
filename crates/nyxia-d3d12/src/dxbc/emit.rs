use std::collections::HashMap;

use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::pipeline::ShaderStage;

use crate::root_sig::{NyrsRootSignature, RootParamMeta};
use crate::shader::ShaderBridgeError;

use super::consts::*;
use super::container::DxbcContainer;
use super::decode::{Operand, RegType, SelMode, SmInst, SmProgram};
use super::spv_builder::SpvBuilder;

#[derive(Clone, Copy)]
enum CbvSource {
    RootDescriptor { member_idx: usize },
    TableSlot { member_idx: usize, byte_offset: u32 },
}

#[derive(Clone, Copy)]
struct TableSlot {
    member_idx: usize,
    byte_offset: u32,
}

#[derive(Clone, Copy)]
enum SamplerSource {
    StaticSampler { member_idx: usize, byte_offset: u32 },
    TableSlot { member_idx: usize, byte_offset: u32 },
}

pub(super) fn emit_spirv(
    container: &DxbcContainer<'_>,
    prog: &SmProgram,
    root_sig: Option<&NyrsRootSignature>,
) -> Result<Vec<u32>, ShaderBridgeError> {
    let mut b = SpvBuilder::new();
    SpvBuilder::emit(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER]);

    let glsl_ext = b.alloc();
    SpvBuilder::emit_str(
        &mut b.ext_imports,
        OP_EXT_INST_IMPORT,
        &[glsl_ext],
        "GLSL.std.450",
        &[],
    );

    // Basic types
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

    let ty_v2f32 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v2f32, ty_f32, 2]);
    let ty_v4f32 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v4f32, ty_f32, 4]);
    let ty_v2u32 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v2u32, ty_u32, 2]);
    let ty_v4u32 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v4u32, ty_u32, 4]);
    let ty_v3u32 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v3u32, ty_u32, 3]);
    let ty_v4bool = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_VECTOR,
        &[ty_v4bool, ty_bool, 4],
    );

    let ptr_fn_v4f32 = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_POINTER,
        &[ptr_fn_v4f32, SC_FUNCTION, ty_v4f32],
    );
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

    let ty_fn_void = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_FUNCTION,
        &[ty_fn_void, ty_void],
    );

    // Constants
    let c_u32_0 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_u32, c_u32_0, 0]);
    let c_u32_all_ones = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_CONSTANT,
        &[ty_u32, c_u32_all_ones, 0xFFFF_FFFF],
    );
    let c_f32_0 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_f32, c_f32_0, 0]);
    let c_f32_1 = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_CONSTANT,
        &[ty_f32, c_f32_1, 1.0f32.to_bits()],
    );
    let c_v4f32_zero = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_CONSTANT_COMPOSITE,
        &[ty_v4f32, c_v4f32_zero, c_f32_0, c_f32_0, c_f32_0, c_f32_0],
    );
    let c_v4f32_one = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_CONSTANT_COMPOSITE,
        &[ty_v4f32, c_v4f32_one, c_f32_1, c_f32_1, c_f32_1, c_f32_1],
    );
    let c_v4u32_zero = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_CONSTANT_COMPOSITE,
        &[ty_v4u32, c_v4u32_zero, c_u32_0, c_u32_0, c_u32_0, c_u32_0],
    );
    let c_v4u32_all_ones = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_CONSTANT_COMPOSITE,
        &[
            ty_v4u32,
            c_v4u32_all_ones,
            c_u32_all_ones,
            c_u32_all_ones,
            c_u32_all_ones,
            c_u32_all_ones,
        ],
    );

    // Collect declarations
    let mut temp_count = 0u32;
    let mut inputs: Vec<(u32, u8, u32)> = Vec::new(); // (reg, interp, siv)
    let mut outputs: Vec<(u32, u32)> = Vec::new(); // (reg, siv)
    let mut cbuffers: Vec<(u32, u32)> = Vec::new();
    let mut textures: Vec<u32> = Vec::new();
    let mut samplers: Vec<u32> = Vec::new();
    let mut thread_group = [1u32, 1, 1];

    for inst in &prog.insts {
        match *inst {
            SmInst::DclTemps(n) => temp_count = temp_count.max(n),
            SmInst::DclInput {
                reg, interp, siv, ..
            } => {
                if !inputs.iter().any(|&(r, _, _)| r == reg) {
                    inputs.push((reg, interp, siv));
                }
            }
            SmInst::DclOutput { reg, siv, .. } => {
                if !outputs.iter().any(|&(r, _)| r == reg) {
                    outputs.push((reg, siv));
                }
            }
            SmInst::DclConstantBuffer { slot, vec4_count } => {
                if !cbuffers.iter().any(|&(s, _)| s == slot) {
                    cbuffers.push((slot, vec4_count));
                }
            }
            SmInst::DclResource2D { slot } => {
                if !textures.contains(&slot) {
                    textures.push(slot);
                }
            }
            SmInst::DclSampler { slot } => {
                if !samplers.contains(&slot) {
                    samplers.push(slot);
                }
            }
            SmInst::DclThreadGroup(tg) => thread_group = tg,
            _ => {}
        }
    }

    // Global interface variables
    let mut iface_vars = Vec::new();
    let mut input_vars: HashMap<u32, u32> = HashMap::new();
    let mut output_vars: HashMap<u32, (u32, bool)> = HashMap::new(); // reg -> (var_id, is_sv_pos)

    for &(reg, interp, siv) in &inputs {
        let is_sv_pos = siv == 1
            || container
                .inputs
                .iter()
                .any(|e| e.register == reg && e.system_value_type == 1);
        if reg >= 0x100 {
            let var_id = b.alloc();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_VARIABLE,
                &[ptr_in_v3u32, var_id, SC_INPUT],
            );
            let builtin = match reg {
                0x100 => BUILTIN_GLOBAL_INVOCATION_ID,
                0x101 => BUILTIN_WORKGROUP_ID,
                _ => BUILTIN_LOCAL_INVOCATION_ID,
            };
            SpvBuilder::emit(
                &mut b.decorations,
                OP_DECORATE,
                &[var_id, DEC_BUILTIN, builtin],
            );
            iface_vars.push(var_id);
            input_vars.insert(reg, var_id);
        } else {
            let var_id = b.alloc();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_VARIABLE,
                &[ptr_in_v4f32, var_id, SC_INPUT],
            );
            if is_sv_pos && prog.stage == ShaderStage::Fragment {
                SpvBuilder::emit(
                    &mut b.decorations,
                    OP_DECORATE,
                    &[var_id, DEC_BUILTIN, BUILTIN_POSITION],
                );
            } else {
                SpvBuilder::emit(
                    &mut b.decorations,
                    OP_DECORATE,
                    &[var_id, DEC_LOCATION, reg],
                );
                if prog.stage == ShaderStage::Fragment {
                    if interp == 1 {
                        SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[var_id, DEC_FLAT]);
                    } else if interp == 4 || interp == 5 {
                        SpvBuilder::emit(
                            &mut b.decorations,
                            OP_DECORATE,
                            &[var_id, DEC_NO_PERSPECTIVE],
                        );
                    }
                }
            }
            iface_vars.push(var_id);
            input_vars.insert(reg, var_id);
        }
    }

    for &(reg, siv) in &outputs {
        let is_sv_pos = siv == 1
            || container
                .outputs
                .iter()
                .any(|e| e.register == reg && e.system_value_type == 1);
        let var_id = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_VARIABLE,
            &[ptr_out_v4f32, var_id, SC_OUTPUT],
        );
        if is_sv_pos && prog.stage == ShaderStage::Vertex {
            SpvBuilder::emit(
                &mut b.decorations,
                OP_DECORATE,
                &[var_id, DEC_BUILTIN, BUILTIN_POSITION],
            );
        } else {
            SpvBuilder::emit(
                &mut b.decorations,
                OP_DECORATE,
                &[var_id, DEC_LOCATION, reg],
            );
        }
        iface_vars.push(var_id);
        output_vars.insert(
            reg,
            (var_id, is_sv_pos && prog.stage == ShaderStage::Vertex),
        );
    }

    if root_sig.is_none() && (!cbuffers.is_empty() || !textures.is_empty() || !samplers.is_empty())
    {
        return Err(ShaderBridgeError::Unsupported(
            "DXBC descriptor declarations (CBV/SRV/sampler) are not yet mapped to Gantry RootBlock",
        ));
    }

    let use_psb64 = root_sig.is_some();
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
    let ty_carry_struct = b.alloc();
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
            OP_TYPE_STRUCT,
            &[ty_carry_struct, ty_u32, ty_u32],
        );
    }

    // Textures & samplers (Gantry RFC 0005 fixed set 0: binding 0 = sampled images, binding 1 = samplers)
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

    let has_images = !textures.is_empty();
    let has_samplers = !samplers.is_empty();
    if has_images || has_samplers {
        SpvBuilder::emit(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER_NON_UNIFORM]);
        SpvBuilder::emit(&mut b.caps, OP_CAPABILITY, &[CAP_RUNTIME_DESCRIPTOR_ARRAY]);
    }
    if has_images {
        SpvBuilder::emit(
            &mut b.caps,
            OP_CAPABILITY,
            &[CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM],
        );
    }

    let mut images_arr_var = None;
    let mut ptr_uc_img2d = 0;
    if has_images {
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
    if has_samplers {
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

    // Gantry VkHost PushConstant RootBlock matching RootSignature layout.
    let mut pc_member_types: Vec<u32> = Vec::new();
    let mut pc_member_offsets: Vec<u32> = Vec::new();
    let mut cbv_sources: HashMap<u32, CbvSource> = HashMap::new();
    let mut srv_sources: HashMap<u32, TableSlot> = HashMap::new();
    let mut sampler_sources: HashMap<u32, SamplerSource> = HashMap::new();

    if let Some(rs) = root_sig {
        let mut at_dwords = 0u32;
        for param in &rs.parameters {
            match param {
                RootParamMeta::Constants { dword_count, .. } => {
                    for _ in 0..*dword_count {
                        pc_member_types.push(ty_u32);
                        pc_member_offsets.push(at_dwords * 4);
                        at_dwords += 1;
                    }
                }
                RootParamMeta::Cbv {
                    shader_register, ..
                } => {
                    at_dwords = at_dwords.next_multiple_of(4);
                    let member_idx = pc_member_types.len();
                    pc_member_types.push(ty_v4u32);
                    pc_member_offsets.push(at_dwords * 4);
                    at_dwords += 4;
                    cbv_sources.insert(*shader_register, CbvSource::RootDescriptor { member_idx });
                }
                RootParamMeta::Srv { .. }
                | RootParamMeta::Uav { .. }
                | RootParamMeta::ResourceHeap
                | RootParamMeta::SamplerHeap => {
                    at_dwords = at_dwords.next_multiple_of(4);
                    pc_member_types.push(ty_v4u32);
                    pc_member_offsets.push(at_dwords * 4);
                    at_dwords += 4;
                }
                RootParamMeta::Table {
                    shader_register,
                    ranges,
                    ..
                } => {
                    if !ranges.is_empty() {
                        at_dwords = at_dwords.next_multiple_of(2);
                        let member_idx = pc_member_types.len();
                        pc_member_types.push(ty_v2u32);
                        pc_member_offsets.push(at_dwords * 4);
                        at_dwords += 2;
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
                                let byte_offset =
                                    cumulative_slots.saturating_add(k).saturating_mul(stride);
                                match r.kind {
                                    DescriptorKind::ConstantBufferView => {
                                        cbv_sources.insert(
                                            base_reg + k,
                                            CbvSource::TableSlot {
                                                member_idx,
                                                byte_offset,
                                            },
                                        );
                                    }
                                    DescriptorKind::ShaderResourceView => {
                                        srv_sources.insert(
                                            base_reg + k,
                                            TableSlot {
                                                member_idx,
                                                byte_offset,
                                            },
                                        );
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
    let var_pc = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_VARIABLE,
        &[ptr_pc, var_pc, SC_PUSH_CONSTANT],
    );
    iface_vars.push(var_pc);

    let main_fn = b.alloc();
    let exec_model = match prog.stage {
        ShaderStage::Vertex => EXEC_MODEL_VERTEX,
        ShaderStage::Fragment => EXEC_MODEL_FRAGMENT,
        ShaderStage::Compute => EXEC_MODEL_GLCOMPUTE,
        _ => EXEC_MODEL_VERTEX,
    };
    SpvBuilder::emit_str(
        &mut b.entry_points,
        OP_ENTRY_POINT,
        &[exec_model, main_fn],
        "main",
        &iface_vars,
    );

    match prog.stage {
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
                    thread_group[0],
                    thread_group[1],
                    thread_group[2],
                ],
            );
        }
        _ => {}
    }

    // Function body
    SpvBuilder::emit(&mut b.body, OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn_void]);
    let entry_lbl = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_LABEL, &[entry_lbl]);

    // Local variables for temps & outputs (SPIR-V requires all OpVariable before any OpStore)
    let mut temp_vars = Vec::with_capacity(temp_count as usize);
    for _ in 0..temp_count {
        let tv = b.alloc();
        SpvBuilder::emit(&mut b.body, OP_VARIABLE, &[ptr_fn_v4f32, tv, SC_FUNCTION]);
        temp_vars.push(tv);
    }
    let mut local_out_vars: HashMap<u32, u32> = HashMap::new();
    for &reg in output_vars.keys() {
        let ov = b.alloc();
        SpvBuilder::emit(&mut b.body, OP_VARIABLE, &[ptr_fn_v4f32, ov, SC_FUNCTION]);
        local_out_vars.insert(reg, ov);
    }
    for &tv in &temp_vars {
        SpvBuilder::emit(&mut b.body, OP_STORE, &[tv, c_v4f32_zero]);
    }
    for &ov in local_out_vars.values() {
        SpvBuilder::emit(&mut b.body, OP_STORE, &[ov, c_v4f32_zero]);
    }

    let mut imm_cache: HashMap<[u32; 4], u32> = HashMap::new();
    let mut u32_const_cache: HashMap<u32, u32> = HashMap::new();
    u32_const_cache.insert(0, c_u32_0);

    let load_src_v4f32 = |b: &mut SpvBuilder,
                          op: &Operand,
                          u32_consts: &mut HashMap<u32, u32>,
                          imms: &mut HashMap<[u32; 4], u32>|
     -> Result<u32, ShaderBridgeError> {
        let raw = match op.reg_type {
            RegType::Temp => {
                let tv = *temp_vars
                    .get(op.indices[0] as usize)
                    .ok_or(ShaderBridgeError::Malformed("temp register out of range"))?;
                let v = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_v4f32, v, tv]);
                v
            }
            RegType::Input => {
                let iv = *input_vars
                    .get(&op.indices[0])
                    .ok_or(ShaderBridgeError::Malformed("undeclared input register"))?;
                let v = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_v4f32, v, iv]);
                v
            }
            RegType::Output => {
                let ov = *local_out_vars
                    .get(&op.indices[0])
                    .ok_or(ShaderBridgeError::Malformed("undeclared output register"))?;
                let v = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_v4f32, v, ov]);
                v
            }
            RegType::Immediate32 => {
                if let Some(&id) = imms.get(&op.imm) {
                    id
                } else {
                    let mut comp_ids = [0u32; 4];
                    for (i, &bits) in op.imm.iter().enumerate() {
                        let cid = b.alloc();
                        SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_f32, cid, bits]);
                        comp_ids[i] = cid;
                    }
                    let id = b.alloc();
                    SpvBuilder::emit(
                        &mut b.types_consts,
                        OP_CONSTANT_COMPOSITE,
                        &[
                            ty_v4f32,
                            id,
                            comp_ids[0],
                            comp_ids[1],
                            comp_ids[2],
                            comp_ids[3],
                        ],
                    );
                    imms.insert(op.imm, id);
                    id
                }
            }
            RegType::ConstantBuffer => {
                let cb_src = cbv_sources.get(&op.indices[0]).copied().ok_or(
                    ShaderBridgeError::Unsupported(
                        "constant buffer slot not mapped in root signature",
                    ),
                )?;
                fn get_u32_const(
                    b: &mut SpvBuilder,
                    u32_consts: &mut HashMap<u32, u32>,
                    ty_u32: u32,
                    val: u32,
                ) -> u32 {
                    if let Some(&id) = u32_consts.get(&val) {
                        id
                    } else {
                        let id = b.alloc();
                        SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_u32, id, val]);
                        u32_consts.insert(val, id);
                        id
                    }
                }
                let add_u64_offset = |b: &mut SpvBuilder,
                                      base_uvec2: u32,
                                      offset: u32,
                                      off_const: u32|
                 -> u32 {
                    if offset == 0 {
                        return base_uvec2;
                    }
                    let lo = b.alloc();
                    SpvBuilder::emit(
                        &mut b.body,
                        OP_COMPOSITE_EXTRACT,
                        &[ty_u32, lo, base_uvec2, 0],
                    );
                    let hi = b.alloc();
                    SpvBuilder::emit(
                        &mut b.body,
                        OP_COMPOSITE_EXTRACT,
                        &[ty_u32, hi, base_uvec2, 1],
                    );
                    let sum = b.alloc();
                    SpvBuilder::emit(
                        &mut b.body,
                        OP_I_ADD_CARRY,
                        &[ty_carry_struct, sum, lo, off_const],
                    );
                    let new_lo = b.alloc();
                    SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, new_lo, sum, 0]);
                    let carry = b.alloc();
                    SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, carry, sum, 1]);
                    let new_hi = b.alloc();
                    SpvBuilder::emit(&mut b.body, OP_I_ADD, &[ty_u32, new_hi, hi, carry]);
                    let out = b.alloc();
                    SpvBuilder::emit(
                        &mut b.body,
                        OP_COMPOSITE_CONSTRUCT,
                        &[ty_v2u32, out, new_lo, new_hi],
                    );
                    out
                };

                let vsharp = match cb_src {
                    CbvSource::RootDescriptor { member_idx } => {
                        let m_const = get_u32_const(b, u32_consts, ty_u32, member_idx as u32);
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
                    CbvSource::TableSlot {
                        member_idx,
                        byte_offset,
                    } => {
                        let m_const = get_u32_const(b, u32_consts, ty_u32, member_idx as u32);
                        let off_const = get_u32_const(b, u32_consts, ty_u32, byte_offset);
                        let ptr = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_ACCESS_CHAIN,
                            &[ptr_pc_v2u32, ptr, var_pc, m_const],
                        );
                        let base = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_v2u32, base, ptr]);
                        let slot_addr = add_u64_offset(b, base, byte_offset, off_const);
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
                let cb_lo = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_COMPOSITE_EXTRACT,
                    &[ty_u32, cb_lo, vsharp, 0],
                );
                let cb_hi_raw = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_COMPOSITE_EXTRACT,
                    &[ty_u32, cb_hi_raw, vsharp, 1],
                );
                let mask_const = get_u32_const(b, u32_consts, ty_u32, 0xFFFF);
                let cb_hi = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_BITWISE_AND,
                    &[ty_u32, cb_hi, cb_hi_raw, mask_const],
                );
                let cb_base = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[ty_v2u32, cb_base, cb_lo, cb_hi],
                );
                let elem_byte_offset = op.indices[1].saturating_mul(16);
                let elem_off_const = get_u32_const(b, u32_consts, ty_u32, elem_byte_offset);
                let elem_addr = add_u64_offset(b, cb_base, elem_byte_offset, elem_off_const);
                let elem_ptr = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_BITCAST,
                    &[ptr_psb_v4f32, elem_ptr, elem_addr],
                );
                let v = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_LOAD,
                    &[ty_v4f32, v, elem_ptr, MEM_ACCESS_ALIGNED, 16],
                );
                v
            }
            RegType::ThreadId | RegType::ThreadGroupId | RegType::ThreadIdInGroup => {
                let key = match op.reg_type {
                    RegType::ThreadId => 0x100,
                    RegType::ThreadGroupId => 0x101,
                    _ => 0x102,
                };
                let iv = *input_vars
                    .get(&key)
                    .ok_or(ShaderBridgeError::Malformed("undeclared compute input"))?;
                let v3 = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_v3u32, v3, iv]);
                let c0 = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, c0, v3, 0]);
                let c1 = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, c1, v3, 1]);
                let c2 = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, c2, v3, 2]);
                let v4u = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[ty_v4u32, v4u, c0, c1, c2, c_u32_0],
                );
                let v4f = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ty_v4f32, v4f, v4u]);
                v4f
            }
            _ => {
                return Err(ShaderBridgeError::Unsupported(
                    "unsupported source operand register type",
                ));
            }
        };

        let swizzled = match op.sel {
            SelMode::Swizzle(s) if s != [0, 1, 2, 3] => {
                let out = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_VECTOR_SHUFFLE,
                    &[
                        ty_v4f32,
                        out,
                        raw,
                        raw,
                        u32::from(s[0]),
                        u32::from(s[1]),
                        u32::from(s[2]),
                        u32::from(s[3]),
                    ],
                );
                out
            }
            SelMode::Scalar(c) => {
                let out = b.alloc();
                let u = u32::from(c);
                SpvBuilder::emit(
                    &mut b.body,
                    OP_VECTOR_SHUFFLE,
                    &[ty_v4f32, out, raw, raw, u, u, u, u],
                );
                out
            }
            _ => raw,
        };

        let after_abs = if op.abs {
            let out = b.alloc();
            SpvBuilder::emit(
                &mut b.body,
                OP_EXT_INST,
                &[ty_v4f32, out, glsl_ext, GLSL_FABS, swizzled],
            );
            out
        } else {
            swizzled
        };

        let after_neg = if op.negate {
            let out = b.alloc();
            SpvBuilder::emit(&mut b.body, OP_F_NEGATE, &[ty_v4f32, out, after_abs]);
            out
        } else {
            after_abs
        };

        Ok(after_neg)
    };

    let store_dst_v4f32 = |b: &mut SpvBuilder,
                           dst: &Operand,
                           val: u32,
                           saturate: bool|
     -> Result<(), ShaderBridgeError> {
        let clamped = if saturate {
            let out = b.alloc();
            SpvBuilder::emit(
                &mut b.body,
                OP_EXT_INST,
                &[
                    ty_v4f32,
                    out,
                    glsl_ext,
                    GLSL_FCLAMP,
                    val,
                    c_v4f32_zero,
                    c_v4f32_one,
                ],
            );
            out
        } else {
            val
        };

        let ptr = match dst.reg_type {
            RegType::Temp => *temp_vars
                .get(dst.indices[0] as usize)
                .ok_or(ShaderBridgeError::Malformed("temp dst out of range"))?,
            RegType::Output => *local_out_vars
                .get(&dst.indices[0])
                .ok_or(ShaderBridgeError::Malformed("output dst undeclared"))?,
            RegType::Null => return Ok(()),
            _ => {
                return Err(ShaderBridgeError::Unsupported(
                    "unsupported destination register type",
                ));
            }
        };

        let mask = match dst.sel {
            SelMode::Mask(m) => m,
            _ => 0xF,
        };
        if mask == 0xF {
            SpvBuilder::emit(&mut b.body, OP_STORE, &[ptr, clamped]);
        } else if mask != 0 {
            let old = b.alloc();
            SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_v4f32, old, ptr]);
            let mut lanes = [0u32; 4];
            for (i, lane) in lanes.iter_mut().enumerate() {
                *lane = if (mask & (1 << i)) != 0 {
                    4 + i as u32
                } else {
                    i as u32
                };
            }
            let merged = b.alloc();
            SpvBuilder::emit(
                &mut b.body,
                OP_VECTOR_SHUFFLE,
                &[
                    ty_v4f32, merged, old, clamped, lanes[0], lanes[1], lanes[2], lanes[3],
                ],
            );
            SpvBuilder::emit(&mut b.body, OP_STORE, &[ptr, merged]);
        }
        Ok(())
    };

    let mut saw_ret = false;
    for inst in &prog.insts {
        match inst {
            SmInst::Alu {
                op,
                saturate,
                dst,
                srcs,
            } => {
                let mut s_vals = Vec::with_capacity(srcs.len());
                for s in srcs {
                    s_vals.push(load_src_v4f32(
                        &mut b,
                        s,
                        &mut u32_const_cache,
                        &mut imm_cache,
                    )?);
                }
                let res = match *op {
                    // mov
                    0x36 => s_vals[0],
                    // add
                    0x00 => {
                        let out = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_F_ADD,
                            &[ty_v4f32, out, s_vals[0], s_vals[1]],
                        );
                        out
                    }
                    // mul
                    0x38 => {
                        let out = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_F_MUL,
                            &[ty_v4f32, out, s_vals[0], s_vals[1]],
                        );
                        out
                    }
                    // div
                    0x0E => {
                        let out = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_F_DIV,
                            &[ty_v4f32, out, s_vals[0], s_vals[1]],
                        );
                        out
                    }
                    // mad
                    0x32 => {
                        let prod = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_F_MUL,
                            &[ty_v4f32, prod, s_vals[0], s_vals[1]],
                        );
                        let out = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_F_ADD, &[ty_v4f32, out, prod, s_vals[2]]);
                        out
                    }
                    // dp2 (0x0F), dp3 (0x10), dp4 (0x11)
                    0x0F | 0x10 | 0x11 => {
                        let count = match *op {
                            0x0F => 2u32,
                            0x10 => 3,
                            _ => 4,
                        };
                        let ty_vn = b.alloc();
                        SpvBuilder::emit(
                            &mut b.types_consts,
                            OP_TYPE_VECTOR,
                            &[ty_vn, ty_f32, count],
                        );
                        let a_n = b.alloc();
                        let b_n = b.alloc();
                        let idxs: Vec<u32> = (0..count).collect();
                        let mut shuf_a = vec![ty_vn, a_n, s_vals[0], s_vals[0]];
                        shuf_a.extend_from_slice(&idxs);
                        SpvBuilder::emit(&mut b.body, OP_VECTOR_SHUFFLE, &shuf_a);
                        let mut shuf_b = vec![ty_vn, b_n, s_vals[1], s_vals[1]];
                        shuf_b.extend_from_slice(&idxs);
                        SpvBuilder::emit(&mut b.body, OP_VECTOR_SHUFFLE, &shuf_b);
                        let dot_s = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_DOT, &[ty_f32, dot_s, a_n, b_n]);
                        let out = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_COMPOSITE_CONSTRUCT,
                            &[ty_v4f32, out, dot_s, dot_s, dot_s, dot_s],
                        );
                        out
                    }
                    // min (0x33) / max (0x34)
                    0x33 | 0x34 => {
                        let ext_op = if *op == 0x33 { GLSL_FMIN } else { GLSL_FMAX };
                        let out = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_EXT_INST,
                            &[ty_v4f32, out, glsl_ext, ext_op, s_vals[0], s_vals[1]],
                        );
                        out
                    }
                    // sqrt / rsq
                    0x4B | 0x44 => {
                        let ext_op = if *op == 0x4B {
                            GLSL_SQRT
                        } else {
                            GLSL_INVERSE_SQRT
                        };
                        let out = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_EXT_INST,
                            &[ty_v4f32, out, glsl_ext, ext_op, s_vals[0]],
                        );
                        out
                    }
                    // float comparisons: eq (0x18), ne (0x39), lt (0x31), ge (0x1D)
                    0x18 | 0x39 | 0x31 | 0x1D => {
                        let cmp_op = match *op {
                            0x18 => OP_F_ORD_EQUAL,
                            0x39 => OP_F_ORD_NOT_EQUAL,
                            0x31 => OP_F_ORD_LESS_THAN,
                            _ => OP_F_ORD_GREATER_THAN_EQUAL,
                        };
                        let bvec = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            cmp_op,
                            &[ty_v4bool, bvec, s_vals[0], s_vals[1]],
                        );
                        let uvec = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_SELECT,
                            &[ty_v4u32, uvec, bvec, c_v4u32_all_ones, c_v4u32_zero],
                        );
                        let out = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ty_v4f32, out, uvec]);
                        out
                    }
                    // movc (0x37)
                    0x37 => {
                        let cond_u = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ty_v4u32, cond_u, s_vals[0]]);
                        let bvec = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_I_NOT_EQUAL,
                            &[ty_v4bool, bvec, cond_u, c_v4u32_zero],
                        );
                        let out = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_SELECT,
                            &[ty_v4f32, out, bvec, s_vals[1], s_vals[2]],
                        );
                        out
                    }
                    // integer ops: ieq(0x20), ige(0x21), ilt(0x22), imax(0x24), imin(0x25), imul(0x26), ishl(0x29), ishr(0x2A), ushr(0x55)
                    0x20 | 0x21 | 0x22 | 0x24 | 0x25 | 0x26 | 0x29 | 0x2A | 0x55 => {
                        let u0 = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ty_v4u32, u0, s_vals[0]]);
                        let u1 = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ty_v4u32, u1, s_vals[1]]);
                        let ures = match *op {
                            0x20 | 0x21 | 0x22 => {
                                let cmp = match *op {
                                    0x20 => OP_I_EQUAL,
                                    0x21 => OP_S_GREATER_THAN_EQUAL,
                                    _ => OP_S_LESS_THAN,
                                };
                                let bv = b.alloc();
                                SpvBuilder::emit(&mut b.body, cmp, &[ty_v4bool, bv, u0, u1]);
                                let uv = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_SELECT,
                                    &[ty_v4u32, uv, bv, c_v4u32_all_ones, c_v4u32_zero],
                                );
                                uv
                            }
                            0x24 | 0x25 => {
                                let ext_op = if *op == 0x24 { GLSL_SMAX } else { GLSL_SMIN };
                                let uv = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_EXT_INST,
                                    &[ty_v4u32, uv, glsl_ext, ext_op, u0, u1],
                                );
                                uv
                            }
                            _ => {
                                let iop = match *op {
                                    0x26 => OP_I_MUL,
                                    0x29 => OP_SHIFT_LEFT_LOGICAL,
                                    0x2A => OP_SHIFT_RIGHT_ARITHMETIC,
                                    _ => OP_SHIFT_RIGHT_LOGICAL,
                                };
                                let uv = b.alloc();
                                SpvBuilder::emit(&mut b.body, iop, &[ty_v4u32, uv, u0, u1]);
                                uv
                            }
                        };
                        let out = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ty_v4f32, out, ures]);
                        out
                    }
                    // ftou (0x1C), ftoi (0x1B), itof (0x2B), utof (0x56)
                    0x1C | 0x1B | 0x2B | 0x56 => {
                        let out = match *op {
                            0x1C => {
                                let uv = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_CONVERT_F_TO_U,
                                    &[ty_v4u32, uv, s_vals[0]],
                                );
                                let fv = b.alloc();
                                SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ty_v4f32, fv, uv]);
                                fv
                            }
                            0x1B => {
                                let ty_v4i32 = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.types_consts,
                                    OP_TYPE_VECTOR,
                                    &[ty_v4i32, ty_i32, 4],
                                );
                                let iv = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_CONVERT_F_TO_S,
                                    &[ty_v4i32, iv, s_vals[0]],
                                );
                                let fv = b.alloc();
                                SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ty_v4f32, fv, iv]);
                                fv
                            }
                            0x2B => {
                                let ty_v4i32 = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.types_consts,
                                    OP_TYPE_VECTOR,
                                    &[ty_v4i32, ty_i32, 4],
                                );
                                let iv = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_BITCAST,
                                    &[ty_v4i32, iv, s_vals[0]],
                                );
                                let fv = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_CONVERT_S_TO_F,
                                    &[ty_v4f32, fv, iv],
                                );
                                fv
                            }
                            _ => {
                                let uv = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_BITCAST,
                                    &[ty_v4u32, uv, s_vals[0]],
                                );
                                let fv = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_CONVERT_U_TO_F,
                                    &[ty_v4f32, fv, uv],
                                );
                                fv
                            }
                        };
                        out
                    }
                    _ => {
                        return Err(ShaderBridgeError::Unsupported("unsupported ALU opcode"));
                    }
                };
                store_dst_v4f32(&mut b, dst, res, *saturate)?;
            }
            SmInst::Sample {
                dst,
                coord,
                resource,
                sampler,
            } => {
                let coord_v4 = load_src_v4f32(&mut b, coord, &mut u32_const_cache, &mut imm_cache)?;
                let coord_v2 = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_VECTOR_SHUFFLE,
                    &[ty_v2f32, coord_v2, coord_v4, coord_v4, 0, 1],
                );
                let images_var = images_arr_var
                    .ok_or(ShaderBridgeError::Malformed("undeclared texture in sample"))?;
                let samplers_var = samplers_arr_var
                    .ok_or(ShaderBridgeError::Malformed("undeclared sampler in sample"))?;
                let srv_slot = srv_sources.get(&resource.indices[0]).copied().ok_or(
                    ShaderBridgeError::Unsupported("SRV slot not mapped in root signature"),
                )?;
                let samp_src = sampler_sources.get(&sampler.indices[0]).copied().ok_or(
                    ShaderBridgeError::Unsupported("sampler slot not mapped in root signature"),
                )?;

                fn get_u32(
                    b: &mut SpvBuilder,
                    u32_const_cache: &mut HashMap<u32, u32>,
                    ty_u32: u32,
                    val: u32,
                ) -> u32 {
                    if let Some(&id) = u32_const_cache.get(&val) {
                        id
                    } else {
                        let id = b.alloc();
                        SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_u32, id, val]);
                        u32_const_cache.insert(val, id);
                        id
                    }
                }
                let load_slot_from_table = |b: &mut SpvBuilder,
                                            byte_offset: u32,
                                            m_const: u32,
                                            off_const: u32|
                 -> u32 {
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
                        let lo = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, lo, base, 0]);
                        let hi = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, hi, base, 1]);
                        let sum = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_I_ADD_CARRY,
                            &[ty_carry_struct, sum, lo, off_const],
                        );
                        let new_lo = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_COMPOSITE_EXTRACT,
                            &[ty_u32, new_lo, sum, 0],
                        );
                        let carry = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_COMPOSITE_EXTRACT,
                            &[ty_u32, carry, sum, 1],
                        );
                        let new_hi = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_I_ADD, &[ty_u32, new_hi, hi, carry]);
                        let out = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_COMPOSITE_CONSTRUCT,
                            &[ty_v2u32, out, new_lo, new_hi],
                        );
                        out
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
                    slot
                };

                let t_m = get_u32(
                    &mut b,
                    &mut u32_const_cache,
                    ty_u32,
                    srv_slot.member_idx as u32,
                );
                let t_off = get_u32(&mut b, &mut u32_const_cache, ty_u32, srv_slot.byte_offset);
                let t_slot = load_slot_from_table(&mut b, srv_slot.byte_offset, t_m, t_off);
                let (s_m_idx, s_off_val) = match samp_src {
                    SamplerSource::StaticSampler {
                        member_idx,
                        byte_offset,
                    }
                    | SamplerSource::TableSlot {
                        member_idx,
                        byte_offset,
                    } => (member_idx, byte_offset),
                };
                let s_m = get_u32(&mut b, &mut u32_const_cache, ty_u32, s_m_idx as u32);
                let s_off = get_u32(&mut b, &mut u32_const_cache, ty_u32, s_off_val);
                let s_slot = load_slot_from_table(&mut b, s_off_val, s_m, s_off);

                let img_ptr = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_uc_img2d, img_ptr, images_var, t_slot],
                );
                let img = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_img2d, img, img_ptr]);
                SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[img, DEC_NON_UNIFORM]);

                let samp_ptr = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_uc_sampler, samp_ptr, samplers_var, s_slot],
                );
                let samp = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_sampler, samp, samp_ptr]);
                SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[samp, DEC_NON_UNIFORM]);

                let sampled = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_SAMPLED_IMAGE,
                    &[ty_sampled_img, sampled, img, samp],
                );
                SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[sampled, DEC_NON_UNIFORM]);
                let res = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                    &[ty_v4f32, res, sampled, coord_v2],
                );
                store_dst_v4f32(&mut b, dst, res, false)?;
            }
            SmInst::Ret => {
                for (&reg, &(out_var, is_sv_pos)) in &output_vars {
                    if let Some(&local_out) = local_out_vars.get(&reg) {
                        let val = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_v4f32, val, local_out]);
                        let final_val = if is_sv_pos {
                            // Flip Y for Vulkan NDC (+Y down) while keeping D3D12 [0,1] Z.
                            let c0 = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_COMPOSITE_EXTRACT,
                                &[ty_f32, c0, val, 0],
                            );
                            let c1 = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_COMPOSITE_EXTRACT,
                                &[ty_f32, c1, val, 1],
                            );
                            let neg_c1 = b.alloc();
                            SpvBuilder::emit(&mut b.body, OP_F_NEGATE, &[ty_f32, neg_c1, c1]);
                            let c2 = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_COMPOSITE_EXTRACT,
                                &[ty_f32, c2, val, 2],
                            );
                            let c3 = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_COMPOSITE_EXTRACT,
                                &[ty_f32, c3, val, 3],
                            );
                            let flipped = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_COMPOSITE_CONSTRUCT,
                                &[ty_v4f32, flipped, c0, neg_c1, c2, c3],
                            );
                            flipped
                        } else {
                            val
                        };
                        SpvBuilder::emit(&mut b.body, OP_STORE, &[out_var, final_val]);
                    }
                }
                SpvBuilder::emit(&mut b.body, OP_RETURN, &[]);
                saw_ret = true;
            }
            _ => {}
        }
    }

    if !saw_ret {
        SpvBuilder::emit(&mut b.body, OP_RETURN, &[]);
    }
    SpvBuilder::emit(&mut b.body, OP_FUNCTION_END, &[]);
    Ok(b.finish(use_psb64))
}
