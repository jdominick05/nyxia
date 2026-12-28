//! Clean-room DXIL (SM 6.0+ LLVM 3.7 bitcode) parser and pure-Rust SPIR-V 1.6 translator.

mod audit;
mod bitcode;
mod cfg;
mod consts;
mod emit;
mod inline;
mod ir;
mod values;

use gantry_host_api::pipeline::ShaderStage;

use crate::dxbc::{DxbcContainer, parse_dxbc_container};
use crate::root_sig::NyrsRootSignature;
use crate::shader::{CompiledSpirv, ParamWidthsSpec, ShaderBridgeError};

#[allow(unused_imports)]
pub(crate) use audit::{
    DxilAuditIssue, DxilCallIssue, DxilCfgIssue, DxilInstIssue, DxilIntrinsicHit, DxilIrAuditFacts,
    DxilOpcodeHit, DxilVariantHit, collect_dxil_ir_audit, collect_dxil_ir_audit_with_desync,
};
pub use bitcode::parse_dxil_bitcode;
pub(crate) use bitcode::parse_dxil_bitcode_for_audit;
pub(crate) use consts::{
    BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID, CAP_GROUP_NON_UNIFORM, CAP_GROUP_NON_UNIFORM_ARITHMETIC,
    CAP_GROUP_NON_UNIFORM_BALLOT, CAP_GROUP_NON_UNIFORM_SHUFFLE, DEC_BUILTIN, GLSL_FMAX, GLSL_FMIN,
    GLSL_UMAX, GLSL_UMIN, MEM_ACCESS_ALIGNED, OP_ATOMIC_AND, OP_ATOMIC_COMPARE_EXCHANGE,
    OP_ATOMIC_EXCHANGE, OP_ATOMIC_I_ADD, OP_ATOMIC_OR, OP_ATOMIC_S_MAX, OP_ATOMIC_S_MIN,
    OP_ATOMIC_U_MAX, OP_ATOMIC_U_MIN, OP_ATOMIC_XOR, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR,
    OP_BITWISE_XOR, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CAPABILITY, OP_COMPOSITE_CONSTRUCT,
    OP_COMPOSITE_EXTRACT, OP_CONSTANT, OP_DECORATE, OP_EXT_INST, OP_F_ORD_GREATER_THAN,
    OP_F_ORD_LESS_THAN, OP_FUNCTION_CALL, OP_GROUP_NON_UNIFORM_BITWISE_AND,
    OP_GROUP_NON_UNIFORM_BITWISE_OR, OP_GROUP_NON_UNIFORM_BITWISE_XOR,
    OP_GROUP_NON_UNIFORM_BROADCAST_FIRST, OP_GROUP_NON_UNIFORM_F_ADD, OP_GROUP_NON_UNIFORM_F_MUL,
    OP_GROUP_NON_UNIFORM_I_ADD, OP_GROUP_NON_UNIFORM_I_MUL, OP_GROUP_NON_UNIFORM_SHUFFLE,
    OP_GROUP_NON_UNIFORM_U_MIN, OP_I_ADD, OP_I_ADD_CARRY, OP_I_EQUAL, OP_I_MUL, OP_I_SUB, OP_LABEL,
    OP_LOAD, OP_LOGICAL_AND, OP_LOGICAL_OR, OP_LOOP_MERGE, OP_PHI, OP_S_GREATER_THAN,
    OP_S_LESS_THAN, OP_SELECT, OP_SELECTION_MERGE, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL,
    OP_STORE, OP_TYPE_STRUCT, OP_U_GREATER_THAN, OP_U_GREATER_THAN_EQUAL, OP_U_LESS_THAN,
    OP_U_LESS_THAN_EQUAL, OP_U_MUL_EXTENDED, OP_VARIABLE, SC_INPUT, is_supported_dxop,
};
pub(crate) use inline::{
    instruction_result_id, llvm_function_type, substitute_value_in_inst, types_compatible,
};
#[allow(unused_imports)]
pub(crate) use ir::{AuditTermKind, LlvmConst, LlvmFunction, LlvmInst, LlvmType};
pub use ir::{DxilModule, DxilResourceBinding};
#[allow(unused_imports)]
pub(crate) use values::{
    DxilAggElem, DxilPtrKind, DxilVal, SpirvScalarTy, reject_u64_dxop, resolve_dxil_val,
};

#[cfg(test)]
use cfg::{DxilCfg, NodeId};
use emit::emit_dxil_spirv;
#[cfg(test)]
use emit::{build_root_block, populate_root_table_push_sources};
#[cfg(test)]
use gantry_host_api::descriptor::DescriptorKind;
use inline::inline_entry_calls;
#[cfg(test)]
use std::collections::HashMap;
#[cfg(test)]
use values::{BufferSource, CbvSource, SamplerSource};

#[cfg(test)]
use inline::{
    MAX_INLINED_BLOCKS, MAX_INLINED_INSTRUCTIONS, inline_budget_check, remap_helper_const,
    remap_helper_result, remap_helper_value, validate_reachable_functions,
};

/// DXIL program header magic (`0x4C495844`, `"DXIL"`).
pub const DXIL_MAGIC: u32 = 0x4C49_5844;

/// LLVM bitcode stream magic (`"BC\xC0\xDE"`).
pub const LLVM_BITCODE_MAGIC: [u8; 4] = [0x42, 0x43, 0xC0, 0xDE];

/// Parsed DXIL program header (`DxilProgramHeader`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DxilProgramHeader {
    /// Shader stage (`Vertex`, `Fragment`, or `Compute`).
    pub stage: ShaderStage,
    /// Shader model major version (e.g. `6`).
    pub major: u8,
    /// Shader model minor version (e.g. `0`).
    pub minor: u8,
    /// Program size in 32-bit words.
    pub size_in_uint32: u32,
    /// DXIL magic (`0x4C495844`, `"DXIL"`).
    pub dxil_magic: u32,
    /// DXIL version word.
    pub dxil_version: u32,
    /// Bitcode offset relative to `dxil_magic` (byte 8 of the chunk).
    pub bitcode_offset: u32,
    /// Bitcode byte length.
    pub bitcode_size: u32,
}

/// Parsed DXIL program header preserving raw shader kind for offline auditing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DxilRawHeader {
    pub(crate) kind: u16,
    pub(crate) stage: Option<ShaderStage>,
    pub(crate) major: u8,
    pub(crate) minor: u8,
    pub(crate) size_in_uint32: u32,
    pub(crate) dxil_magic: u32,
    pub(crate) dxil_version: u32,
    pub(crate) bitcode_offset: u32,
    pub(crate) bitcode_size: u32,
}

impl DxilRawHeader {
    /// Returns a `DxilProgramHeader` using `stage.unwrap_or(ShaderStage::Compute)`
    /// solely so the bitcode parser can inspect unsupported shader kinds.
    pub(crate) fn header_for_audit(self) -> DxilProgramHeader {
        DxilProgramHeader {
            stage: self.stage.unwrap_or(ShaderStage::Compute),
            major: self.major,
            minor: self.minor,
            size_in_uint32: self.size_in_uint32,
            dxil_magic: self.dxil_magic,
            dxil_version: self.dxil_version,
            bitcode_offset: self.bitcode_offset,
            bitcode_size: self.bitcode_size,
        }
    }
}

/// Parse a DXIL program header without rejecting unsupported shader kinds.
pub(crate) fn parse_dxil_program_header_raw(
    dxil_bytes: &[u8],
) -> Result<(DxilRawHeader, &[u8]), ShaderBridgeError> {
    if dxil_bytes.len() < 24 {
        return Err(ShaderBridgeError::Malformed(
            "truncated DXIL program header",
        ));
    }
    let read_u32 = |off: usize| -> u32 {
        u32::from_le_bytes([
            dxil_bytes[off],
            dxil_bytes[off + 1],
            dxil_bytes[off + 2],
            dxil_bytes[off + 3],
        ])
    };
    let program_version = read_u32(0);
    let kind = (program_version >> 16) as u16;
    let stage = match kind {
        0 => Some(ShaderStage::Fragment),
        1 => Some(ShaderStage::Vertex),
        5 => Some(ShaderStage::Compute),
        13 => Some(ShaderStage::Mesh),
        14 => Some(ShaderStage::Task),
        _ => None,
    };
    let major = ((program_version >> 4) & 0xF) as u8;
    let minor = (program_version & 0xF) as u8;
    let size_in_uint32 = read_u32(4);
    let dxil_magic = read_u32(8);
    if dxil_magic != DXIL_MAGIC {
        return Err(ShaderBridgeError::Malformed("invalid DXIL magic"));
    }
    let dxil_version = read_u32(12);
    let bitcode_offset = read_u32(16);
    let bitcode_size = read_u32(20);

    let bc_start = 8usize
        .checked_add(bitcode_offset as usize)
        .ok_or(ShaderBridgeError::Malformed("DXIL bitcode offset overflow"))?;
    let bc_end = bc_start
        .checked_add(bitcode_size as usize)
        .ok_or(ShaderBridgeError::Malformed("DXIL bitcode size overflow"))?;
    if bc_end > dxil_bytes.len() {
        return Err(ShaderBridgeError::Malformed(
            "truncated DXIL bitcode payload",
        ));
    }

    Ok((
        DxilRawHeader {
            kind,
            stage,
            major,
            minor,
            size_in_uint32,
            dxil_magic,
            dxil_version,
            bitcode_offset,
            bitcode_size,
        },
        &dxil_bytes[bc_start..bc_end],
    ))
}

/// Parse a `DxilProgramHeader` and return `(header, bitcode_slice)`.
pub fn parse_dxil_program_header(
    dxil_bytes: &[u8],
) -> Result<(DxilProgramHeader, &[u8]), ShaderBridgeError> {
    let (raw, bitcode) = parse_dxil_program_header_raw(dxil_bytes)?;
    let stage = raw.stage.ok_or(ShaderBridgeError::UnsupportedDxil(
        "unsupported DXIL shader kind",
    ))?;
    Ok((
        DxilProgramHeader {
            stage,
            major: raw.major,
            minor: raw.minor,
            size_in_uint32: raw.size_in_uint32,
            dxil_magic: raw.dxil_magic,
            dxil_version: raw.dxil_version,
            bitcode_offset: raw.bitcode_offset,
            bitcode_size: raw.bitcode_size,
        },
        bitcode,
    ))
}

/// Compile a raw DXBC container containing a `DXIL` chunk into SPIR-V 1.6 words.
pub fn compile_dxil_to_spirv(
    bytes: &[u8],
    expected_stage: ShaderStage,
    root_sig: Option<&NyrsRootSignature>,
) -> Result<Vec<u32>, ShaderBridgeError> {
    let container = parse_dxbc_container(bytes)?;
    let dxil_bytes = container.dxil_bytes.ok_or(ShaderBridgeError::Malformed(
        "DXBC container missing DXIL chunk",
    ))?;
    compile_dxil_to_spirv_with_container(&container, dxil_bytes, expected_stage, root_sig)
        .map(|compiled| compiled.words)
}

pub(crate) fn compile_dxil_to_spirv_with_container(
    container: &DxbcContainer<'_>,
    dxil_bytes: &[u8],
    expected_stage: ShaderStage,
    root_sig: Option<&NyrsRootSignature>,
) -> Result<CompiledSpirv, ShaderBridgeError> {
    compile_dxil_to_spirv_with_container_options(
        container,
        dxil_bytes,
        expected_stage,
        root_sig,
        None,
    )
}

pub(crate) fn compile_dxil_to_spirv_with_container_options(
    container: &DxbcContainer<'_>,
    dxil_bytes: &[u8],
    expected_stage: ShaderStage,
    root_sig: Option<&NyrsRootSignature>,
    telemetry_tag: Option<u32>,
) -> Result<CompiledSpirv, ShaderBridgeError> {
    let (header, bitcode) = parse_dxil_program_header(dxil_bytes)?;
    // Explicitly fail closed for standard LLVM DXIL mesh/amplification shaders;
    // only stripped NOBC/FSSM mesh binaries are supported in this layer.
    if matches!(header.stage, ShaderStage::Mesh | ShaderStage::Task) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported DXIL shader kind",
        ));
    }
    if header.stage != expected_stage {
        return Err(ShaderBridgeError::Malformed(
            "DXIL shader stage does not match pipeline stage",
        ));
    }
    let mut module = parse_dxil_bitcode(header, bitcode)?;
    let mut inlined = inline_entry_calls(&module)?;
    let cfg_meta = crate::dxil_cfg::normalize_cfg(&mut module.types, &mut inlined)?;
    let telemetry_tag =
        telemetry_tag.filter(|_| expected_stage == ShaderStage::Compute && root_sig.is_some());
    let words = emit_dxil_spirv(
        container,
        &module,
        &inlined,
        &cfg_meta,
        root_sig,
        telemetry_tag,
    )?;
    Ok(CompiledSpirv {
        words,
        required_subgroup_size: module.wave_size,
        inline_static_samplers: Vec::new(),
        param_widths: Some(ParamWidthsSpec::EMPTY),
    })
}

#[cfg(test)]
#[path = "tests/unit.rs"]
mod dxil_unit_tests;

#[cfg(test)]
#[path = "tests/cfg.rs"]
mod dxil_cfg_unit_tests;

#[cfg(test)]
#[path = "tests/fva_telemetry.rs"]
mod dxil_fva_telemetry_tests;
