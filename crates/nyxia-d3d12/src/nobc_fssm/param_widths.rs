//! Clean-room inference and pairing of GFX10 parameter width specifications
//! ([`ParamWidthsSpec`]) for vertex and fragment `gfx10-spv` emission.

use gantry_host_api::pipeline::ShaderStage;
use gfx10_spv::gfx10::{self, Fields, Operand};

use crate::shader::{ParamWidthsSpec, ShaderBridgeError};

use super::diag::is_bvh_intersect_mnemonic;
use super::isa_patch::detect_wave64;
use super::param_map::renumber_pixel_attributes;
use super::unpack::unpack_nobc_fssm;
use crate::dxbc::DxbcSignatureElement;

/// Accumulator tracking per-row `half_mask`, `f32_mask`, and `used_dwords_mask`
/// across GFX10 parameter rows `0..=31`.
#[derive(Default)]
struct RowWidthAccumulator {
    present_mask: u32,
    half_masks: [u8; 32],
    f32_masks: [u8; 32],
    used_masks: [u8; 32],
}

impl RowWidthAccumulator {
    fn mark_row_present(&mut self, row: u8) -> Result<usize, ShaderBridgeError> {
        if row > 31 {
            return Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM parameter row index exceeds 31",
            ));
        }
        self.present_mask |= 1u32 << row;
        Ok(usize::from(row))
    }

    fn mark_half(&mut self, row: u8, chan: u8) -> Result<(), ShaderBridgeError> {
        if chan >= 4 {
            return Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM parameter channel index exceeds 3",
            ));
        }
        let idx = self.mark_row_present(row)?;
        let bit = 1u8 << chan;
        if (self.f32_masks[idx] & bit) != 0 {
            return Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM conflicting f16/f32 interpolation width on parameter channel",
            ));
        }
        self.half_masks[idx] |= bit;
        self.used_masks[idx] |= bit;
        Ok(())
    }

    fn mark_f32(&mut self, row: u8, chan: u8) -> Result<(), ShaderBridgeError> {
        if chan >= 4 {
            return Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM parameter channel index exceeds 3",
            ));
        }
        let idx = self.mark_row_present(row)?;
        let bit = 1u8 << chan;
        if (self.half_masks[idx] & bit) != 0 {
            return Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM conflicting f16/f32 interpolation width on parameter channel",
            ));
        }
        self.f32_masks[idx] |= bit;
        self.used_masks[idx] |= bit;
        Ok(())
    }

    fn mark_used(&mut self, row: u8, chan: u8) -> Result<(), ShaderBridgeError> {
        if chan >= 4 {
            return Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM parameter channel index exceeds 3",
            ));
        }
        let idx = self.mark_row_present(row)?;
        self.used_masks[idx] |= 1u8 << chan;
        Ok(())
    }

    fn finish(self) -> ParamWidthsSpec {
        let mut rows = [0u8; 32];
        for (row_idx, slot) in rows.iter_mut().enumerate() {
            if (self.present_mask & (1u32 << row_idx)) != 0 {
                debug_assert_eq!(self.half_masks[row_idx] & !0xF, 0);
                debug_assert_eq!(self.used_masks[row_idx] & !0xF, 0);
                *slot = (self.used_masks[row_idx] << 4) | self.half_masks[row_idx];
            }
        }
        ParamWidthsSpec {
            present_mask: self.present_mask,
            rows,
        }
    }
}

/// Infer a canonical [`ParamWidthsSpec`] from an instruction stream of
/// `(mnemonic, fields)` pairs for `stage`.
///
/// - **Fragment:**
///   - `v_interp_p1ll_f16` / `v_interp_p1lv_f16` / `v_interp_p2_f16` mark
///     `(index, chan)` as half and used.
///   - `v_interp_p1_f32` / `v_interp_p2_f32` mark `(index, chan)` as 32-bit and
///     used. A conflict with an f16 interp on the same `(index, chan)` fails
///     closed.
///   - `v_interp_mov_f32` marks `(index, chan)` as used only, because
///     `gfx10-spv` supports flat `v_interp_mov_f32` on both 32-bit and 16-bit
///     channels.
/// - **Vertex:**
///   - `exp param<0..=31>` marks `row = target - 32` present.
///   - Compressed exports (`compr == true`) mark each enabled dword pair
///     (`0` from `src[0..2]`, `1` from `src[2..4]`) as half and used.
///   - Plain exports (`compr == false`) mark each enabled channel as used only,
///     since a plain export may carry packed f16 pairs declared by the fragment
///     stage.
/// - **Other stages:** return [`ParamWidthsSpec::default()`].
pub(super) fn infer_param_widths_from_fields<'a>(
    insts: impl IntoIterator<Item = (&'a str, &'a Fields)>,
    stage: ShaderStage,
) -> Result<ParamWidthsSpec, ShaderBridgeError> {
    let mut acc = RowWidthAccumulator::default();
    match stage {
        ShaderStage::Fragment => {
            for (name, fields) in insts {
                match (name, fields) {
                    (
                        "v_interp_p1ll_f16" | "v_interp_p1lv_f16" | "v_interp_p2_f16",
                        Fields::Valu(v),
                    ) => {
                        if let Some(&Operand::Attr { index, chan, .. }) = v.src.first() {
                            acc.mark_half(index, chan)?;
                        }
                    }
                    (
                        "v_interp_p1_f32" | "v_interp_p2_f32",
                        Fields::Vintrp {
                            attr: Operand::Attr { index, chan, .. },
                            ..
                        },
                    ) => {
                        acc.mark_f32(*index, *chan)?;
                    }
                    (
                        "v_interp_mov_f32",
                        Fields::Vintrp {
                            attr: Operand::Attr { index, chan, .. },
                            ..
                        },
                    ) => {
                        acc.mark_used(*index, *chan)?;
                    }
                    _ => {}
                }
            }
        }
        ShaderStage::Vertex | ShaderStage::Mesh => {
            for (_, fields) in insts {
                if let Fields::Exp {
                    target: target @ 32..=63,
                    src,
                    compr,
                    ..
                } = fields
                {
                    let row = target - 32;
                    acc.mark_row_present(row)?;
                    if *compr {
                        for d in 0..2u8 {
                            let lo = usize::from(d) * 2;
                            if src[lo].is_some() || src[lo + 1].is_some() {
                                acc.mark_half(row, d)?;
                            }
                        }
                    } else {
                        for (c, op) in src.iter().enumerate() {
                            if op.is_some() {
                                acc.mark_used(row, c as u8)?;
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
    Ok(acc.finish())
}

/// Lightweight unpack + decode inference of [`ParamWidthsSpec`] for an
/// `NOBC`/`FSSM` DXIL payload without IR building or SPIR-V emission.
///
/// Used when a paired graphics pipeline hits a disk-loaded v3 cache entry whose
/// in-memory `param_widths` metadata was not persisted.
pub(crate) fn infer_nobc_fssm_param_widths(
    dxil_bytes: &[u8],
    signature: &[DxbcSignatureElement],
    expected_stage: ShaderStage,
) -> Result<ParamWidthsSpec, ShaderBridgeError> {
    if !matches!(
        expected_stage,
        ShaderStage::Vertex | ShaderStage::Fragment | ShaderStage::Mesh
    ) {
        return Ok(ParamWidthsSpec::default());
    }
    let mut unpacked = unpack_nobc_fssm(dxil_bytes)?;
    match unpacked.stage {
        Some(hdr_stage) if hdr_stage == expected_stage => {}
        Some(_) => {
            return Err(ShaderBridgeError::Malformed(
                "NOBC FSSM shader stage does not match pipeline stage",
            ));
        }
        None => {
            return Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM header has unsupported shader stage",
            ));
        }
    }
    renumber_pixel_attributes(&mut unpacked, signature)?;
    let decoded = gfx10::decode(&unpacked.isa).map_err(ShaderBridgeError::Gfx10Spv)?;
    let wave64 = detect_wave64(&decoded)?;
    infer_param_widths_from_decoded(&decoded, wave64, expected_stage)
}

/// Lightweight unpack + decode scan reporting whether a compute `NOBC`/`FSSM`
/// DXIL payload contains `image_bvh_intersect_ray` or
/// `image_bvh64_intersect_ray` without running IR build or SPIR-V emission.
///
/// Non-compute stages return `Ok(false)`. Any unpack, stage-mismatch, or decode
/// error is returned so callers can fail closed.
pub(crate) fn nobc_fssm_compute_uses_bvh(
    dxil_bytes: &[u8],
    expected_stage: ShaderStage,
) -> Result<bool, ShaderBridgeError> {
    if expected_stage != ShaderStage::Compute {
        return Ok(false);
    }
    let unpacked = unpack_nobc_fssm(dxil_bytes)?;
    match unpacked.stage {
        Some(ShaderStage::Compute) => {}
        Some(_) => {
            return Err(ShaderBridgeError::Malformed(
                "NOBC FSSM shader stage does not match pipeline stage",
            ));
        }
        None => {
            return Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM header has unsupported shader stage",
            ));
        }
    }
    let decoded = gfx10::decode(&unpacked.isa).map_err(ShaderBridgeError::Gfx10Spv)?;
    Ok(decoded
        .iter()
        .any(|inst| inst.name().is_some_and(is_bvh_intersect_mnemonic)))
}

/// Infer a canonical [`ParamWidthsSpec`] from decoded GFX10 instructions.
pub(super) fn infer_param_widths_from_decoded(
    decoded: &[gfx10::Instruction],
    wave64: bool,
    expected_stage: ShaderStage,
) -> Result<ParamWidthsSpec, ShaderBridgeError> {
    let pairs: Vec<(&str, Fields)> = decoded
        .iter()
        .map(|inst| (inst.name().unwrap_or(""), inst.fields(wave64)))
        .collect();
    infer_param_widths_from_fields(
        pairs.iter().map(|(name, fields)| (*name, fields)),
        expected_stage,
    )
}
