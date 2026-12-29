use crate::dxbc::SpvBuilder;
use crate::shader::ShaderBridgeError;

use super::super::consts::*;
use super::super::values::*;
use super::DxilEmitter;

impl<'a, 'b> DxilEmitter<'a, 'b> {
    pub(super) fn emit_dxop_textures(
        &mut self,
        dxop: u32,
        res_id: usize,
        args: &[usize],
    ) -> Result<(), ShaderBridgeError> {
        let res_id = &res_id;
        match dxop {
            DXOP_SAMPLE | DXOP_SAMPLE_LEVEL => {
                let srv_vid = *args
                    .get(1)
                    .ok_or(ShaderBridgeError::Malformed("sample missing SRV"))?;
                let samp_vid = *args
                    .get(2)
                    .ok_or(ShaderBridgeError::Malformed("sample missing sampler"))?;
                let srv_h = self
                    .vals
                    .get(&srv_vid)
                    .cloned()
                    .ok_or(ShaderBridgeError::Malformed("sample bad SRV"))?;
                let samp_h = self
                    .vals
                    .get(&samp_vid)
                    .cloned()
                    .ok_or(ShaderBridgeError::Malformed("sample bad sampler"))?;
                let u_vid = *args
                    .get(3)
                    .ok_or(ShaderBridgeError::Malformed("sample missing u"))?;
                let v_vid = *args
                    .get(4)
                    .ok_or(ShaderBridgeError::Malformed("sample missing v"))?;
                let (DxilVal::Scalar(u_id, u_s), DxilVal::Scalar(v_id, v_s)) =
                    (self.resolve_val(u_vid)?, self.resolve_val(v_vid)?)
                else {
                    return Err(ShaderBridgeError::Malformed("sample non-scalar coord"));
                };
                reject_u64_dxop(u_s)?;
                reject_u64_dxop(v_s)?;
                let u_f = self.coerce_scalar(u_id, u_s, SpirvScalarTy::F32)?;
                let v_f = self.coerce_scalar(v_id, v_s, SpirvScalarTy::F32)?;
                let uv = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[self.ty_v2f32, uv, u_f, v_f],
                );

                let images_var = self
                    .images_arr_var
                    .ok_or(ShaderBridgeError::Malformed("missing images array"))?;
                let samplers_var = self
                    .samplers_arr_var
                    .ok_or(ShaderBridgeError::Malformed("missing samplers array"))?;

                let t_slot = self.load_handle_desc_slot(&srv_h)?;
                let s_slot = self.load_handle_desc_slot(&samp_h)?;

                let img_ptr = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_ACCESS_CHAIN,
                    &[self.ptr_uc_img2d, img_ptr, images_var, t_slot],
                );
                let img = self.b.alloc();
                SpvBuilder::emit(&mut self.b.body, OP_LOAD, &[self.ty_img2d, img, img_ptr]);
                let samp_ptr = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_ACCESS_CHAIN,
                    &[self.ptr_uc_sampler, samp_ptr, samplers_var, s_slot],
                );
                let samp = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_LOAD,
                    &[self.ty_sampler, samp, samp_ptr],
                );
                let sampled = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_SAMPLED_IMAGE,
                    &[self.ty_sampled_img, sampled, img, samp],
                );
                let texel = self.b.alloc();
                if dxop == DXOP_SAMPLE_LEVEL {
                    let lod_vid = *args
                        .get(10)
                        .ok_or(ShaderBridgeError::Malformed("sampleLevel missing LOD"))?;
                    let DxilVal::Scalar(l_id, l_s) = self.resolve_val(lod_vid)? else {
                        return Err(ShaderBridgeError::Malformed("sampleLevel non-scalar LOD"));
                    };
                    reject_u64_dxop(l_s)?;
                    let lod_f = self.coerce_scalar(l_id, l_s, SpirvScalarTy::F32)?;
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                        &[self.ty_v4f32, texel, sampled, uv, IMG_OPERAND_LOD, lod_f],
                    );
                } else {
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                        &[self.ty_v4f32, texel, sampled, uv],
                    );
                }
                let mut fields = Vec::with_capacity(5);
                for ch in 0..4 {
                    let c = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_COMPOSITE_EXTRACT,
                        &[self.ty_f32, c, texel, ch],
                    );
                    fields.push((c, SpirvScalarTy::F32));
                }
                fields.push((self.c_i32_0, SpirvScalarTy::I32));
                self.vals.insert(*res_id, DxilVal::scalar_aggregate(fields));
            }
            DXOP_TEXTURE_LOAD => {
                let h_vid = *args
                    .get(1)
                    .ok_or(ShaderBridgeError::Malformed("textureLoad missing handle"))?;
                let h = self
                    .vals
                    .get(&h_vid)
                    .cloned()
                    .ok_or(ShaderBridgeError::Malformed("textureLoad bad handle"))?;
                let is_uav = matches!(
                    h,
                    DxilVal::Handle { class: 1, .. } | DxilVal::HeapHandle { class: 1, .. }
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
                    self.resolve_val(mip_vid)?,
                    self.resolve_val(x_vid)?,
                    self.resolve_val(y_vid)?,
                )
                else {
                    return Err(ShaderBridgeError::Malformed("textureLoad non-scalar coord"));
                };
                reject_u64_dxop(m_s)?;
                reject_u64_dxop(x_s)?;
                reject_u64_dxop(y_s)?;
                let mip_i = self.coerce_scalar(m_id, m_s, SpirvScalarTy::I32)?;
                let x_i = self.coerce_scalar(x_id, x_s, SpirvScalarTy::I32)?;
                let y_i = self.coerce_scalar(y_id, y_s, SpirvScalarTy::I32)?;
                let coord = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[self.ty_v2i32, coord, x_i, y_i],
                );
                let slot = self.load_handle_desc_slot(&h)?;
                let texel = self.b.alloc();
                if is_uav {
                    let uav_var = self
                        .uav_images_arr_var
                        .ok_or(ShaderBridgeError::Malformed("missing UAV images array"))?;
                    self.mark_coherent_uav_images(&h, uav_var);
                    let img_ptr = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_ACCESS_CHAIN,
                        &[self.ptr_uc_uav_img2d, img_ptr, uav_var, slot],
                    );
                    let img = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_LOAD,
                        &[self.ty_uav_img2d, img, img_ptr],
                    );
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_IMAGE_READ,
                        &[self.ty_v4f32, texel, img, coord],
                    );
                } else {
                    let images_var = self
                        .images_arr_var
                        .ok_or(ShaderBridgeError::Malformed("missing images array"))?;
                    let img_ptr = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_ACCESS_CHAIN,
                        &[self.ptr_uc_img2d, img_ptr, images_var, slot],
                    );
                    let img = self.b.alloc();
                    SpvBuilder::emit(&mut self.b.body, OP_LOAD, &[self.ty_img2d, img, img_ptr]);
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_IMAGE_FETCH,
                        &[self.ty_v4f32, texel, img, coord, IMG_OPERAND_LOD, mip_i],
                    );
                }
                let mut fields = Vec::with_capacity(5);
                for ch in 0..4 {
                    let c = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_COMPOSITE_EXTRACT,
                        &[self.ty_f32, c, texel, ch],
                    );
                    fields.push((c, SpirvScalarTy::F32));
                }
                fields.push((self.c_i32_0, SpirvScalarTy::I32));
                self.vals.insert(*res_id, DxilVal::scalar_aggregate(fields));
            }
            DXOP_TEXTURE_STORE => {
                let h_vid = *args
                    .get(1)
                    .ok_or(ShaderBridgeError::Malformed("textureStore missing handle"))?;
                let h = self
                    .vals
                    .get(&h_vid)
                    .cloned()
                    .ok_or(ShaderBridgeError::Malformed("textureStore bad handle"))?;
                let x_vid = *args
                    .get(2)
                    .ok_or(ShaderBridgeError::Malformed("textureStore missing x"))?;
                let y_vid = *args
                    .get(3)
                    .ok_or(ShaderBridgeError::Malformed("textureStore missing y"))?;
                let (DxilVal::Scalar(x_id, x_s), DxilVal::Scalar(y_id, y_s)) =
                    (self.resolve_val(x_vid)?, self.resolve_val(y_vid)?)
                else {
                    return Err(ShaderBridgeError::Malformed(
                        "textureStore non-scalar coord",
                    ));
                };
                reject_u64_dxop(x_s)?;
                reject_u64_dxop(y_s)?;
                let x_i = self.coerce_scalar(x_id, x_s, SpirvScalarTy::I32)?;
                let y_i = self.coerce_scalar(y_id, y_s, SpirvScalarTy::I32)?;
                let coord = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[self.ty_v2i32, coord, x_i, y_i],
                );
                let mut val_ids = [self.c_f32_0; 4];
                for ch in 0..4 {
                    let v_vid = *args
                        .get(5 + ch)
                        .ok_or(ShaderBridgeError::Malformed("textureStore missing value"))?;
                    let DxilVal::Scalar(v_id, v_s) = self.resolve_val(v_vid)? else {
                        return Err(ShaderBridgeError::Malformed(
                            "textureStore non-scalar value",
                        ));
                    };
                    reject_u64_dxop(v_s)?;
                    val_ids[ch] = self.coerce_scalar(v_id, v_s, SpirvScalarTy::F32)?;
                }
                let val_vec = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[
                        self.ty_v4f32,
                        val_vec,
                        val_ids[0],
                        val_ids[1],
                        val_ids[2],
                        val_ids[3],
                    ],
                );
                let uav_var = self
                    .uav_images_arr_var
                    .ok_or(ShaderBridgeError::Malformed("missing UAV images array"))?;
                self.mark_coherent_uav_images(&h, uav_var);
                let slot = self.load_handle_desc_slot(&h)?;
                let img_ptr = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_ACCESS_CHAIN,
                    &[self.ptr_uc_uav_img2d, img_ptr, uav_var, slot],
                );
                let img = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_LOAD,
                    &[self.ty_uav_img2d, img, img_ptr],
                );
                SpvBuilder::emit(&mut self.b.body, OP_IMAGE_WRITE, &[img, coord, val_vec]);
            }
            _ => {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported dx.op intrinsic in DXIL",
                ));
            }
        }
        Ok(())
    }

    /// Storage images share one descriptor array and GLSL450 has no coherent image operand,
    /// so one `globallycoherent` texture makes the whole array `Coherent`.
    fn mark_coherent_uav_images(&mut self, handle: &DxilVal, uav_var: u32) {
        if handle.mem_access() & MEM_ACCESS_VOLATILE != 0 && !self.uav_images_coherent {
            self.uav_images_coherent = true;
            SpvBuilder::emit(
                &mut self.b.decorations,
                OP_DECORATE,
                &[uav_var, DEC_COHERENT],
            );
        }
    }
}
