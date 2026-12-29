use std::cell::Cell;
use std::collections::HashMap;

use gantry_host_api::pipeline::ShaderStage;

use crate::dxbc::{DxbcContainer, SpvBuilder};
use crate::dxil_cfg::NormalizedCfgMeta;
use crate::root_sig::NyrsRootSignature;
use crate::shader::ShaderBridgeError;

use super::super::cfg::DxilCfg;

use super::super::consts::*;
use super::super::inline::*;
use super::super::ir::*;
use super::super::values::*;
use super::DxilEmitter;
use super::descriptors::{build_root_block_with_va_table, emit_descriptor_arrays};
use super::va_translate::emit_va_translate_helper;

const CAP_INT64: u32 = 11;

impl<'a, 'b> DxilEmitter<'a, 'b> {
    pub(super) fn init(
        container: &'a DxbcContainer<'b>,
        module: &'a DxilModule,
        func: &'a LlvmFunction,
        cfg_meta: &NormalizedCfgMeta,
        root_sig: Option<&NyrsRootSignature>,
        telemetry_tag: Option<u32>,
    ) -> Result<Self, ShaderBridgeError> {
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
        let mut uses_unrooted_console_mem = false;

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
                {
                    uses_global_mem = true;
                    uses_unrooted_console_mem = true;
                } else if let Some(kind) = crate::dxil_console_mem::console_mem_kind(cname) {
                    uses_global_mem = true;
                    if !matches!(
                        kind,
                        crate::dxil_console_mem::ConsoleMemIntrinsic::TypedLoadI32
                    ) {
                        uses_unrooted_console_mem = true;
                    }
                }
            } else if let LlvmInst::AtomicRmw { ptr, .. } = inst {
                // Non-TGSM `atomicrmw` operates on a raw 64-bit guest VA.
                if !module.is_tgsm_ptr(func, *ptr) {
                    uses_global_mem = true;
                    uses_unrooted_console_mem = true;
                }
            }
        }
        let uses_va_table =
            module.header.stage == ShaderStage::Compute && uses_unrooted_console_mem;
        let emit_fva_telemetry = telemetry_tag.is_some()
            && uses_va_table
            && module.header.stage == ShaderStage::Compute
            && root_sig.is_some();
        let va_pass_started = uses_va_table.then(std::time::Instant::now);

        let mut iface_vars = Vec::new();
        let mut input_vars: HashMap<u32, u32> = HashMap::new();
        let mut scalar_input_regs: std::collections::HashSet<u32> =
            std::collections::HashSet::new();
        for elem in &container.inputs {
            let is_vs = module.header.stage == ShaderStage::Vertex;
            let by_name_vid = elem.semantic_name.eq_ignore_ascii_case("SV_VertexID");
            let by_name_iid = elem.semantic_name.eq_ignore_ascii_case("SV_InstanceID");
            let is_vertex_id =
                is_vs && (by_name_vid || (!by_name_iid && elem.system_value_type == 6));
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
        let desc = emit_descriptor_arrays(
            &mut b,
            ty_f32,
            uses_srv_tex,
            uses_sampler,
            uses_uav_tex,
            &mut iface_vars,
        );
        let root = build_root_block_with_va_table(
            &mut b,
            ty_u32,
            ty_v2u32,
            ty_v4u32,
            use_psb64,
            root_sig,
            uses_va_table,
            emit_fva_telemetry,
            &mut iface_vars,
        );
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
        let bb_exit_lbl: HashMap<usize, u32> = HashMap::new();

        let mut u32_consts: HashMap<u32, u32> = HashMap::new();
        u32_consts.insert(0, c_u32_0);
        let mut i32_consts: HashMap<i32, u32> = HashMap::new();
        i32_consts.insert(0, c_i32_0);
        let mut f32_consts: HashMap<u32, u32> = HashMap::new();
        f32_consts.insert(0, c_f32_0);
        f32_consts.insert(1.0f32.to_bits(), c_f32_1);
        let mut u64_consts: HashMap<u64, u32> = HashMap::new();
        u64_consts.insert(0, c_v2u32_0);

        let mut ty_carry_struct_init: Option<u32> = None;
        let mut ptr_pc_u32: Option<u32> = None;
        let mut c_bool_true: Option<u32> = None;
        let (va_helper, va_helper_words) = if let Some(va_base) = root.va_table_member_base {
            let carry_id = b.alloc();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_TYPE_STRUCT,
                &[carry_id, ty_u32, ty_u32],
            );
            ty_carry_struct_init = Some(carry_id);
            let p_pc_u32 = b.alloc();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_TYPE_POINTER,
                &[p_pc_u32, SC_PUSH_CONSTANT, ty_u32],
            );
            ptr_pc_u32 = Some(p_pc_u32);
            let t_id = b.alloc();
            SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT_TRUE, &[ty_bool, t_id]);
            c_bool_true = Some(t_id);
            if root.bvh_telemetry_member_base.is_some() {
                ensure_cap(&mut b, &mut emitted_caps, CAP_INT64);
            }
            let (info, words) = emit_va_translate_helper(
                &mut b,
                &mut u32_consts,
                ty_bool,
                ty_u32,
                ty_v2u32,
                ty_v4u32,
                ptr_psb_v4u32,
                ptr_psb_u32,
                p_pc_u32,
                root.var_pc,
                carry_id,
                c_u32_0,
                c_bool_false,
                t_id,
                va_base,
                root.bvh_telemetry_member_base.zip(telemetry_tag),
            )?;
            (Some(info), words)
        } else {
            (None, Vec::new())
        };

        let vals: HashMap<usize, DxilVal> = HashMap::new();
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
            c_bool_false,
            c_bool_true: c_bool_true.unwrap_or(0),
            va_translate: va_helper.map(|h| (h.fn_id, h.ty_result)),
            use_psb64,
        };
        let bb_phis: Vec<Vec<u32>> = vec![Vec::new(); func.blocks.len()];
        let bb_hdr_term: Vec<Vec<u32>> = vec![Vec::new(); func.blocks.len()];
        let bb_insts: Vec<Vec<u32>> = vec![Vec::new(); func.blocks.len()];
        let bb_term: Vec<Vec<u32>> = vec![Vec::new(); func.blocks.len()];
        let pending_phis: Vec<(usize, u32, SpirvScalarTy, &'a Vec<(usize, usize)>)> = Vec::new();
        let gep_targets: HashMap<usize, (usize, Vec<usize>)> = HashMap::new();
        let global_spv_arrays: HashMap<usize, PrivateGlobalInfo> = HashMap::new();
        let null_consts: HashMap<u32, u32> = HashMap::new();
        let priv_arr_tys: HashMap<(u32, u32), u32> = HashMap::new();
        let workgroup_vars: HashMap<usize, (u32, u32, SpirvScalarTy, Option<u32>)> = HashMap::new();
        let fn_allocas: Vec<u32> = Vec::new();
        let ptr_sc_scalar_tys: HashMap<(u32, SpirvScalarTy), u32> = HashMap::new();
        let fn_array_tys: HashMap<(SpirvScalarTy, u32), (u32, u32)> = HashMap::new();
        let subgroup_lane_var: Option<u32> = None;
        let subgroup_size_var: Option<u32> = None;
        let local_invocation_index_var: Option<u32> = None;

        Ok(Self {
            container,
            module,
            func,
            cfg,
            b,
            emitted_caps,
            glsl_ext,
            ty_void,
            ty_bool,
            ty_u32,
            ty_i32,
            ty_f32,
            ty_v2u32,
            ty_v2i32,
            ty_v3u32,
            ty_v4u32,
            ty_v2f32,
            ty_v3f32,
            ty_v4f32,
            ptr_out_f32,
            ptr_in_f32,
            ptr_in_u32,
            c_u32_0,
            c_i32_0,
            c_f32_0,
            c_f32_1,
            c_bool_false,
            c_v2u32_0,
            iface_vars,
            input_vars,
            scalar_input_regs,
            output_vars,
            tid_var,
            gid_var,
            gtid_var,
            use_psb64,
            ptr_psb_v4u32,
            ptr_psb_v4f32,
            ptr_psb_u32,
            ptr_psb_f32,
            ty_carry_struct: Cell::new(ty_carry_struct_init),
            ty_img2d: desc.ty_img2d,
            ty_sampler: desc.ty_sampler,
            ty_sampled_img: desc.ty_sampled_img,
            images_arr_var: desc.images_arr_var,
            ptr_uc_img2d: desc.ptr_uc_img2d,
            samplers_arr_var: desc.samplers_arr_var,
            ptr_uc_sampler: desc.ptr_uc_sampler,
            uav_images_arr_var: desc.uav_images_arr_var,
            uav_images_coherent: false,
            ptr_uc_uav_img2d: desc.ptr_uc_uav_img2d,
            ty_uav_img2d: desc.ty_uav_img2d,
            cbv_sources: root.cbv_sources,
            srv_sources: root.srv_sources,
            uav_sources: root.uav_sources,
            sampler_sources: root.sampler_sources,
            resource_heap_member: root.resource_heap_member,
            sampler_heap_member: root.sampler_heap_member,
            ptr_pc_v2u32: root.ptr_pc_v2u32,
            ptr_pc_v4u32: root.ptr_pc_v4u32,
            ptr_pc_u32,
            var_pc: root.var_pc,
            va_helper,
            va_helper_words,
            va_callsite_words: 0,
            va_pass_started,
            main_fn,
            exec_model,
            fn_header,
            bb_lbls,
            loop_hdr_body_lbl,
            synth_lbls,
            bb_exit_lbl,
            cur_block_lbl: 0,
            u32_consts,
            i32_consts,
            f32_consts,
            u64_consts,
            vals,
            dxil_op_types,
            console_mem_types,
            gep_targets,
            global_spv_arrays,
            c_bool_true,
            null_consts,
            priv_arr_tys,
            workgroup_vars,
            fn_allocas,
            ptr_sc_scalar_tys,
            fn_array_tys,
            subgroup_lane_var,
            subgroup_size_var,
            local_invocation_index_var,
            bb_phis,
            bb_hdr_term,
            bb_insts,
            bb_term,
            pending_phis,
        })
    }
}
