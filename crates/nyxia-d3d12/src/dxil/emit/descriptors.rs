use std::collections::HashMap;

use gantry_host_api::descriptor::DescriptorKind;

use crate::dxbc::SpvBuilder;
use crate::root_sig::{NyrsRootSignature, RootParamMeta};
use crate::shader::ShaderBridgeError;

use super::super::consts::*;
use super::super::values::*;
use super::DxilEmitter;

pub(super) struct DescriptorArrays {
    pub(super) ty_img2d: u32,
    pub(super) ty_sampler: u32,
    pub(super) ty_sampled_img: u32,
    pub(super) images_arr_var: Option<u32>,
    pub(super) ptr_uc_img2d: u32,
    pub(super) samplers_arr_var: Option<u32>,
    pub(super) ptr_uc_sampler: u32,
    pub(super) uav_images_arr_var: Option<u32>,
    pub(super) ptr_uc_uav_img2d: u32,
    pub(super) ty_uav_img2d: u32,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_descriptor_arrays(
    b: &mut SpvBuilder,
    ty_f32: u32,
    uses_srv_tex: bool,
    uses_sampler: bool,
    uses_uav_tex: bool,
    iface_vars: &mut Vec<u32>,
) -> DescriptorArrays {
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
    DescriptorArrays {
        ty_img2d,
        ty_sampler,
        ty_sampled_img,
        images_arr_var,
        ptr_uc_img2d,
        samplers_arr_var,
        ptr_uc_sampler,
        uav_images_arr_var,
        ptr_uc_uav_img2d,
        ty_uav_img2d,
    }
}

pub(in crate::dxil) struct RootBlockState {
    pub(in crate::dxil) cbv_sources: HashMap<(u32, u32), CbvSource>,
    pub(in crate::dxil) srv_sources: HashMap<(u32, u32), BufferSource>,
    pub(in crate::dxil) uav_sources: HashMap<(u32, u32), BufferSource>,
    pub(in crate::dxil) sampler_sources: HashMap<(u32, u32), SamplerSource>,
    pub(super) resource_heap_member: Option<usize>,
    pub(super) sampler_heap_member: Option<usize>,
    pub(in crate::dxil) va_table_member_base: Option<usize>,
    pub(in crate::dxil) bvh_telemetry_member_base: Option<usize>,
    pub(super) ptr_pc_v2u32: u32,
    pub(super) ptr_pc_v4u32: u32,
    pub(super) var_pc: u32,
}

#[cfg(test)]
pub(in crate::dxil) fn build_root_block(
    b: &mut SpvBuilder,
    ty_u32: u32,
    ty_v2u32: u32,
    ty_v4u32: u32,
    use_psb64: bool,
    root_sig: Option<&NyrsRootSignature>,
    iface_vars: &mut Vec<u32>,
) -> RootBlockState {
    build_root_block_with_va_table(
        b, ty_u32, ty_v2u32, ty_v4u32, use_psb64, root_sig, false, false, iface_vars,
    )
}

#[allow(clippy::too_many_arguments)]
pub(in crate::dxil) fn build_root_block_with_va_table(
    b: &mut SpvBuilder,
    ty_u32: u32,
    ty_v2u32: u32,
    ty_v4u32: u32,
    use_psb64: bool,
    root_sig: Option<&NyrsRootSignature>,
    uses_va_table: bool,
    emit_fva_telemetry: bool,
    iface_vars: &mut Vec<u32>,
) -> RootBlockState {
    // PushConstant RootBlock layout
    let mut pc_member_types: Vec<u32> = Vec::new();
    let mut pc_member_offsets: Vec<u32> = Vec::new();
    let mut cbv_sources: HashMap<(u32, u32), CbvSource> = HashMap::new();
    let mut srv_sources: HashMap<(u32, u32), BufferSource> = HashMap::new();
    let mut uav_sources: HashMap<(u32, u32), BufferSource> = HashMap::new();
    let mut sampler_sources: HashMap<(u32, u32), SamplerSource> = HashMap::new();
    let mut resource_heap_member: Option<usize> = None;
    let mut sampler_heap_member: Option<usize> = None;
    let mut va_table_member_base: Option<usize> = None;
    let mut bvh_telemetry_member_base: Option<usize> = None;
    let mut at_dwords = 0u32;

    if let Some(rs) = root_sig {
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
                    shader_register,
                    register_space,
                } => {
                    at_dwords = at_dwords.next_multiple_of(4);
                    let member_idx = pc_member_types.len();
                    pc_member_types.push(ty_v4u32);
                    pc_member_offsets.push(at_dwords * 4);
                    at_dwords += 4;
                    srv_sources.insert(
                        (*shader_register, *register_space),
                        BufferSource::RootDescriptor { member_idx },
                    );
                }
                RootParamMeta::Uav {
                    shader_register,
                    register_space,
                } => {
                    at_dwords = at_dwords.next_multiple_of(4);
                    let member_idx = pc_member_types.len();
                    pc_member_types.push(ty_v4u32);
                    pc_member_offsets.push(at_dwords * 4);
                    at_dwords += 4;
                    uav_sources.insert(
                        (*shader_register, *register_space),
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
    }
    // Append private VA->BDA table root constants right after guest `parameters` and BEFORE any
    // trailing `static_samplers` `uvec2`, matching Gantry's `RootLayout::members()` order exactly.
    if uses_va_table {
        let base_member_idx = pc_member_types.len();
        for _ in 0..crate::cmdlist::va_table::VA_TABLE_SHADER_BINDING_DWORDS {
            pc_member_types.push(ty_u32);
            pc_member_offsets.push(at_dwords * 4);
            at_dwords += 1;
        }
        va_table_member_base = Some(base_member_idx);
        if emit_fva_telemetry {
            let telem_base_member_idx = pc_member_types.len();
            for _ in 0..crate::rt_control::BVH_TELEMETRY_BINDING_DWORDS {
                pc_member_types.push(ty_u32);
                pc_member_offsets.push(at_dwords * 4);
                at_dwords += 1;
            }
            bvh_telemetry_member_base = Some(telem_base_member_idx);
        }
    }
    if let Some(rs) = root_sig
        && !rs.static_samplers.is_empty()
    {
        at_dwords = at_dwords.next_multiple_of(2);
        let member_idx = pc_member_types.len();
        pc_member_types.push(ty_v2u32);
        pc_member_offsets.push(at_dwords * 4);
        for (i, ss) in rs.static_samplers.iter().enumerate() {
            sampler_sources.insert(
                (ss.shader_register, ss.register_space),
                SamplerSource::StaticSampler {
                    member_idx,
                    byte_offset: (i as u32) * 16,
                },
            );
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
    RootBlockState {
        cbv_sources,
        srv_sources,
        uav_sources,
        sampler_sources,
        resource_heap_member,
        sampler_heap_member,
        va_table_member_base,
        bvh_telemetry_member_base,
        ptr_pc_v2u32,
        ptr_pc_v4u32,
        var_pc,
    }
}

impl<'a, 'b> DxilEmitter<'a, 'b> {
    /// Extracts `(base_va: uvec2, byte_size: u32)` from a 4-dword V#.
    ///
    /// When `normalize_stride` is `true` (descriptor tables and heaps),
    /// normalizes `vsharp[2]` (`NUM_RECORDS`) using the 14-bit `STRIDE` field in
    /// `vsharp[1][29:16]`:
    /// - Raw views (`stride == 0`): `vsharp[2]` is already in bytes.
    /// - Structured / typed views and Xbox CBVs (`stride > 0`):
    ///   `byte_size = min(vsharp[2] * stride, u32::MAX)`.
    ///
    /// When `normalize_stride` is `false` (root descriptors, which Gantry always
    /// encodes with `stride == 0`), `vsharp[2]` is returned directly in bytes.
    fn extract_vsharp_base_and_size(&mut self, vsharp: u32, normalize_stride: bool) -> (u32, u32) {
        let lo = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_EXTRACT,
            &[self.ty_u32, lo, vsharp, 0],
        );
        let hi_raw = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_EXTRACT,
            &[self.ty_u32, hi_raw, vsharp, 1],
        );
        let mask_const = self.get_u32_const(0xFFFF);
        let hi = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_BITWISE_AND,
            &[self.ty_u32, hi, hi_raw, mask_const],
        );
        let base = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_CONSTRUCT,
            &[self.ty_v2u32, base, lo, hi],
        );
        let num_records = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_EXTRACT,
            &[self.ty_u32, num_records, vsharp, 2],
        );
        if !normalize_stride {
            return (base, num_records);
        }
        let c_16 = self.get_u32_const(16);
        let stride_shifted = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[self.ty_u32, stride_shifted, hi_raw, c_16],
        );
        let stride_mask = self.get_u32_const(0x3FFF);
        let stride = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_BITWISE_AND,
            &[self.ty_u32, stride, stride_shifted, stride_mask],
        );
        let carry_ty = self.ensure_carry_struct();
        let mul_ext = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_U_MUL_EXTENDED,
            &[carry_ty, mul_ext, num_records, stride],
        );
        let mul_lo = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_EXTRACT,
            &[self.ty_u32, mul_lo, mul_ext, 0],
        );
        let mul_hi = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_EXTRACT,
            &[self.ty_u32, mul_hi, mul_ext, 1],
        );
        let mul_overflow = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_I_NOT_EQUAL,
            &[self.ty_bool, mul_overflow, mul_hi, self.c_u32_0],
        );
        let c_u32_max = self.get_u32_const(u32::MAX);
        let struct_bytes = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_SELECT,
            &[self.ty_u32, struct_bytes, mul_overflow, c_u32_max, mul_lo],
        );
        let is_raw = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_I_EQUAL,
            &[self.ty_bool, is_raw, stride, self.c_u32_0],
        );
        let byte_size = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_SELECT,
            &[self.ty_u32, byte_size, is_raw, num_records, struct_bytes],
        );
        (base, byte_size)
    }

    pub(super) fn load_buffer_base_va(&mut self, src: BufferSource) -> (u32, u32) {
        let (vsharp, normalize_stride) = match src {
            BufferSource::RootDescriptor { member_idx } => {
                let m_const = self.get_u32_const(member_idx as u32);
                let ptr = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_ACCESS_CHAIN,
                    &[self.ptr_pc_v4u32, ptr, self.var_pc, m_const],
                );
                let v = self.b.alloc();
                SpvBuilder::emit(&mut self.b.body, OP_LOAD, &[self.ty_v4u32, v, ptr]);
                (v, false)
            }
            BufferSource::TableSlot {
                member_idx,
                byte_offset,
            } => {
                let m_const = self.get_u32_const(member_idx as u32);
                let ptr = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_ACCESS_CHAIN,
                    &[self.ptr_pc_v2u32, ptr, self.var_pc, m_const],
                );
                let base = self.b.alloc();
                SpvBuilder::emit(&mut self.b.body, OP_LOAD, &[self.ty_v2u32, base, ptr]);
                let slot_addr = if byte_offset == 0 {
                    base
                } else {
                    let off_const = self.get_u32_const(byte_offset);
                    self.add_u64_offset(base, off_const)
                };
                let psb_ptr = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_BITCAST,
                    &[self.ptr_psb_v4u32, psb_ptr, slot_addr],
                );
                let v = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_LOAD,
                    &[self.ty_v4u32, v, psb_ptr, MEM_ACCESS_ALIGNED, 16],
                );
                (v, true)
            }
        };
        self.extract_vsharp_base_and_size(vsharp, normalize_stride)
    }

    pub(super) fn load_heap_vsharp(
        &mut self,
        index_id: u32,
        is_sampler: bool,
    ) -> Result<u32, ShaderBridgeError> {
        let member_idx = if is_sampler {
            self.sampler_heap_member
        } else {
            self.resource_heap_member
        }
        .ok_or(ShaderBridgeError::Unsupported(
            "descriptor heap not mapped in root signature",
        ))?;
        let m_const = self.get_u32_const(member_idx as u32);
        let ptr = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_ACCESS_CHAIN,
            &[self.ptr_pc_v4u32, ptr, self.var_pc, m_const],
        );
        let heap_vsharp = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_LOAD,
            &[self.ty_v4u32, heap_vsharp, ptr],
        );
        let h_lo = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_EXTRACT,
            &[self.ty_u32, h_lo, heap_vsharp, 0],
        );
        let h_hi_raw = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_EXTRACT,
            &[self.ty_u32, h_hi_raw, heap_vsharp, 1],
        );
        let mask_const = self.get_u32_const(0xFFFF);
        let h_hi = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_BITWISE_AND,
            &[self.ty_u32, h_hi, h_hi_raw, mask_const],
        );
        let heap_base = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_CONSTRUCT,
            &[self.ty_v2u32, heap_base, h_lo, h_hi],
        );
        let stride = self.get_u32_const(if is_sampler { 16 } else { 32 });
        let byte_off = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_I_MUL,
            &[self.ty_u32, byte_off, index_id, stride],
        );
        let slot_addr = self.add_u64_offset(heap_base, byte_off);
        let psb_ptr = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_BITCAST,
            &[self.ptr_psb_v4u32, psb_ptr, slot_addr],
        );
        let vsharp = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_LOAD,
            &[self.ty_v4u32, vsharp, psb_ptr, MEM_ACCESS_ALIGNED, 16],
        );
        Ok(vsharp)
    }

    pub(super) fn load_handle_base_va(
        &mut self,
        handle: &DxilVal,
        is_uav: bool,
    ) -> Result<(u32, u32), ShaderBridgeError> {
        match *handle {
            DxilVal::Handle {
                class,
                register,
                space,
                ..
            } => {
                let src = if is_uav || class == 1 {
                    self.uav_sources.get(&(register, space)).copied()
                } else {
                    self.srv_sources.get(&(register, space)).copied()
                }
                .ok_or(ShaderBridgeError::Unsupported(
                    "SRV/UAV buffer slot not mapped in root signature",
                ))?;
                Ok(self.load_buffer_base_va(src))
            }
            DxilVal::HeapHandle {
                index_id,
                is_sampler,
                ..
            } => {
                let vsharp = self.load_heap_vsharp(index_id, is_sampler)?;
                Ok(self.extract_vsharp_base_and_size(vsharp, true))
            }
            _ => Err(ShaderBridgeError::Malformed("expected handle")),
        }
    }

    pub(super) fn load_handle_desc_slot(
        &mut self,
        handle: &DxilVal,
    ) -> Result<u32, ShaderBridgeError> {
        match *handle {
            DxilVal::Handle {
                class,
                register,
                space,
                ..
            } => {
                let src = match class {
                    3 => match self
                        .sampler_sources
                        .get(&(register, space))
                        .copied()
                        .ok_or(ShaderBridgeError::Unsupported(
                            "sampler slot not mapped in root signature",
                        ))? {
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
                    1 => self.uav_sources.get(&(register, space)).copied().ok_or(
                        ShaderBridgeError::Unsupported("UAV slot not mapped in root signature"),
                    )?,
                    _ => self.srv_sources.get(&(register, space)).copied().ok_or(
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
                let m_const = self.get_u32_const(member_idx as u32);
                let pc_ptr = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_ACCESS_CHAIN,
                    &[self.ptr_pc_v2u32, pc_ptr, self.var_pc, m_const],
                );
                let base = self.b.alloc();
                SpvBuilder::emit(&mut self.b.body, OP_LOAD, &[self.ty_v2u32, base, pc_ptr]);
                let addr = if byte_offset == 0 {
                    base
                } else {
                    let off_c = self.get_u32_const(byte_offset);
                    self.add_u64_offset(base, off_c)
                };
                let psb_ptr = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_BITCAST,
                    &[self.ptr_psb_v4u32, psb_ptr, addr],
                );
                let desc = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_LOAD,
                    &[self.ty_v4u32, desc, psb_ptr, MEM_ACCESS_ALIGNED, 16],
                );
                let slot = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_COMPOSITE_EXTRACT,
                    &[self.ty_u32, slot, desc, 0],
                );
                SpvBuilder::emit(
                    &mut self.b.decorations,
                    OP_DECORATE,
                    &[slot, DEC_NON_UNIFORM],
                );
                Ok(slot)
            }
            DxilVal::HeapHandle {
                index_id,
                is_sampler,
                ..
            } => {
                let desc = self.load_heap_vsharp(index_id, is_sampler)?;
                let slot = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_COMPOSITE_EXTRACT,
                    &[self.ty_u32, slot, desc, 0],
                );
                SpvBuilder::emit(
                    &mut self.b.decorations,
                    OP_DECORATE,
                    &[slot, DEC_NON_UNIFORM],
                );
                Ok(slot)
            }
            _ => Err(ShaderBridgeError::Malformed("expected handle")),
        }
    }
}

pub(in crate::dxil) fn populate_root_table_push_sources(
    member_idx: usize,
    shader_register: u32,
    register_space: u32,
    ranges: &[gantry_host_api::pipeline::TableRange],
    cbv_sources: &mut HashMap<(u32, u32), CbvSource>,
    srv_sources: &mut HashMap<(u32, u32), BufferSource>,
    uav_sources: &mut HashMap<(u32, u32), BufferSource>,
    sampler_sources: &mut HashMap<(u32, u32), SamplerSource>,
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
                    srv_sources.insert((base_reg + k, register_space), slot);
                }
                DescriptorKind::UnorderedAccessView => {
                    uav_sources.insert((base_reg + k, register_space), slot);
                }
                DescriptorKind::Sampler => {
                    sampler_sources.insert(
                        (base_reg + k, register_space),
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
