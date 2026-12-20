//! Clean-room DXIL (SM 6.0+ LLVM 3.7 bitcode) parser and pure-Rust SPIR-V 1.6 translator.

use std::collections::HashMap;

use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::pipeline::ShaderStage;

use crate::dxbc::{DxbcContainer, SpvBuilder, parse_dxbc_container};
use crate::root_sig::{NyrsRootSignature, RootParamMeta};
use crate::shader::ShaderBridgeError;

/// DXIL program header magic (`0x4C495844`, `"DXIL"`).
pub const DXIL_MAGIC: u32 = 0x4C49_5844;

/// LLVM bitcode stream magic (`"BC\xC0\xDE"`).
pub const LLVM_BITCODE_MAGIC: [u8; 4] = [0x42, 0x43, 0xC0, 0xDE];

// Block IDs in LLVM 3.7 bitcode
const BLOCKINFO_BLOCK_ID: u32 = 0;
const MODULE_BLOCK_ID: u32 = 8;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const METADATA_BLOCK_ID: u32 = 15;
const TYPE_BLOCK_ID_NEW: u32 = 17;

// Module records
const MODULE_CODE_GLOBALVAR: u64 = 7;
const MODULE_CODE_FUNCTION: u64 = 8;
const MODULE_CODE_ALIAS: u64 = 9;
const MODULE_CODE_PURGEVALS: u64 = 10;

// Type records
const TYPE_CODE_NUMENTRY: u64 = 1;
const TYPE_CODE_VOID: u64 = 2;
const TYPE_CODE_FLOAT: u64 = 3;
const TYPE_CODE_DOUBLE: u64 = 4;
const TYPE_CODE_LABEL: u64 = 5;
const TYPE_CODE_OPAQUE: u64 = 6;
const TYPE_CODE_INTEGER: u64 = 7;
const TYPE_CODE_POINTER: u64 = 8;
const TYPE_CODE_HALF: u64 = 10;
const TYPE_CODE_ARRAY: u64 = 11;
const TYPE_CODE_VECTOR: u64 = 12;
const TYPE_CODE_METADATA: u64 = 16;
const TYPE_CODE_STRUCT_ANON: u64 = 18;
const TYPE_CODE_STRUCT_NAME: u64 = 19;
const TYPE_CODE_STRUCT_NAMED: u64 = 20;
const TYPE_CODE_FUNCTION: u64 = 21;

// Constants records
const CST_CODE_SETTYPE: u64 = 1;
const CST_CODE_NULL: u64 = 2;
const CST_CODE_UNDEF: u64 = 3;
const CST_CODE_INTEGER: u64 = 4;
const CST_CODE_WIDE_INTEGER: u64 = 5;
const CST_CODE_FLOAT: u64 = 6;
const CST_CODE_AGGREGATE: u64 = 7;
const CST_CODE_CE_GEP: u64 = 12;
const CST_CODE_CE_INBOUNDS_GEP: u64 = 20;
const CST_CODE_DATA: u64 = 22;

// Value symtab records
const VST_CODE_ENTRY: u64 = 1;
const VST_CODE_BBENTRY: u64 = 2;

// Metadata records
const METADATA_STRING: u64 = 1;
const METADATA_VALUE: u64 = 2;
const METADATA_NODE: u64 = 3;
const METADATA_NAME: u64 = 4;
const METADATA_DISTINCT_NODE: u64 = 5;
const METADATA_NAMED_NODE: u64 = 10;

// Function records
const FUNC_CODE_DECLAREBLOCKS: u64 = 1;
const FUNC_CODE_INST_BINOP: u64 = 2;
const FUNC_CODE_INST_CAST: u64 = 3;
const FUNC_CODE_INST_GEP_OLD: u64 = 4;
const FUNC_CODE_INST_SELECT: u64 = 5;
const FUNC_CODE_INST_EXTRACTELT: u64 = 6;
const FUNC_CODE_INST_INSERTELT: u64 = 7;
const FUNC_CODE_INST_SHUFFLEVEC: u64 = 8;
const FUNC_CODE_INST_CMP: u64 = 9;
const FUNC_CODE_INST_RET: u64 = 10;
const FUNC_CODE_INST_BR: u64 = 11;
const FUNC_CODE_INST_SWITCH: u64 = 12;
const FUNC_CODE_INST_INVOKE: u64 = 13;
const FUNC_CODE_INST_UNREACHABLE: u64 = 15;
const FUNC_CODE_INST_PHI: u64 = 16;
const FUNC_CODE_INST_ALLOCA: u64 = 19;
const FUNC_CODE_INST_LOAD: u64 = 20;
const FUNC_CODE_INST_VAARG: u64 = 23;
const FUNC_CODE_INST_STORE_OLD: u64 = 24;
const FUNC_CODE_INST_EXTRACTVAL: u64 = 26;
const FUNC_CODE_INST_INSERTVAL: u64 = 27;
const FUNC_CODE_INST_CMP2: u64 = 28;
const FUNC_CODE_INST_VSELECT: u64 = 29;
const FUNC_CODE_INST_INBOUNDS_GEP_OLD: u64 = 30;
const FUNC_CODE_INST_INDIRECTBR: u64 = 31;
const FUNC_CODE_DEBUG_LOC_AGAIN: u64 = 33;
const FUNC_CODE_INST_CALL: u64 = 34;
const FUNC_CODE_DEBUG_LOC: u64 = 35;
const FUNC_CODE_INST_FENCE: u64 = 36;
const FUNC_CODE_INST_CMPXCHG_OLD: u64 = 37;
const FUNC_CODE_INST_ATOMICRMW: u64 = 38;
const FUNC_CODE_INST_RESUME: u64 = 39;
const FUNC_CODE_INST_LANDINGPAD_OLD: u64 = 40;
const FUNC_CODE_INST_LOADATOMIC: u64 = 41;
const FUNC_CODE_INST_STOREATOMIC_OLD: u64 = 42;
const FUNC_CODE_INST_GEP: u64 = 43;
const FUNC_CODE_INST_STORE: u64 = 44;
const FUNC_CODE_INST_STOREATOMIC: u64 = 45;
const FUNC_CODE_INST_CMPXCHG: u64 = 46;
const FUNC_CODE_INST_LANDINGPAD: u64 = 47;

// DXIL opcodes
const DXOP_LOAD_INPUT: u32 = 4;
const DXOP_STORE_OUTPUT: u32 = 5;
const DXOP_FABS: u32 = 6;
const DXOP_SATURATE: u32 = 7;
const DXOP_COS: u32 = 12;
const DXOP_SIN: u32 = 13;
const DXOP_EXP: u32 = 21;
const DXOP_FRC: u32 = 22;
const DXOP_LOG: u32 = 23;
const DXOP_SQRT: u32 = 24;
const DXOP_RSQRT: u32 = 25;
const DXOP_FLOOR: u32 = 27;
const DXOP_CEIL: u32 = 28;
const DXOP_FMAX: u32 = 35;
const DXOP_FMIN: u32 = 36;
const DXOP_IMAX: u32 = 37;
const DXOP_IMIN: u32 = 38;
const DXOP_UMAX: u32 = 39;
const DXOP_UMIN: u32 = 40;
const DXOP_FMAD: u32 = 46;
const DXOP_DOT2: u32 = 54;
const DXOP_DOT3: u32 = 55;
const DXOP_DOT4: u32 = 56;
const DXOP_CREATE_HANDLE: u32 = 57;
const DXOP_CBUFFER_LOAD_LEGACY: u32 = 59;
const DXOP_SAMPLE: u32 = 60;
const DXOP_SAMPLE_LEVEL: u32 = 62;
const DXOP_TEXTURE_LOAD: u32 = 66;
const DXOP_TEXTURE_STORE: u32 = 67;
const DXOP_BUFFER_LOAD: u32 = 68;
const DXOP_BUFFER_STORE: u32 = 69;
const DXOP_ATOMIC_BIN_OP: u32 = 78;
const DXOP_ATOMIC_COMPARE_EXCHANGE: u32 = 79;
const DXOP_BARRIER: u32 = 80;
const DXOP_THREAD_ID: u32 = 93;
const DXOP_GROUP_ID: u32 = 94;
const DXOP_THREAD_ID_IN_GROUP: u32 = 95;
const DXOP_WAVE_GET_LANE_INDEX: u32 = 111;
const DXOP_WAVE_GET_LANE_COUNT: u32 = 112;
const DXOP_WAVE_ACTIVE_ANY_TRUE: u32 = 113;
const DXOP_WAVE_ACTIVE_ALL_TRUE: u32 = 114;
const DXOP_WAVE_READ_LANE_AT: u32 = 117;
const DXOP_WAVE_READ_LANE_FIRST: u32 = 118;
const DXOP_WAVE_ACTIVE_OP: u32 = 119;
const DXOP_WAVE_ACTIVE_BIT: u32 = 120;
const DXOP_RAW_BUFFER_LOAD: u32 = 139;
const DXOP_RAW_BUFFER_STORE: u32 = 140;
const DXOP_CREATE_HANDLE_FOR_LIB: u32 = 160;
const DXOP_ANNOTATE_HANDLE: u32 = 216;
const DXOP_CREATE_HANDLE_FROM_BINDING: u32 = 217;
const DXOP_CREATE_HANDLE_FROM_HEAP: u32 = 218;

/// Returns true if `opcode` is handled by `emit_dxil_spirv`'s `DXOP_*` match.
pub(crate) fn is_supported_dxop(opcode: u32) -> bool {
    crate::dxil_ops::is_std_op_batch1(opcode)
        || matches!(
            opcode,
            DXOP_LOAD_INPUT
                | DXOP_STORE_OUTPUT
                | DXOP_FABS
                | DXOP_SATURATE
                | DXOP_COS
                | DXOP_SIN
                | DXOP_EXP
                | DXOP_FRC
                | DXOP_LOG
                | DXOP_SQRT
                | DXOP_RSQRT
                | DXOP_FLOOR
                | DXOP_CEIL
                | DXOP_FMAX
                | DXOP_FMIN
                | DXOP_IMAX
                | DXOP_IMIN
                | DXOP_UMAX
                | DXOP_UMIN
                | DXOP_FMAD
                | DXOP_DOT2
                | DXOP_DOT3
                | DXOP_DOT4
                | DXOP_CREATE_HANDLE
                | DXOP_CBUFFER_LOAD_LEGACY
                | DXOP_SAMPLE
                | DXOP_SAMPLE_LEVEL
                | DXOP_TEXTURE_LOAD
                | DXOP_TEXTURE_STORE
                | DXOP_BUFFER_LOAD
                | DXOP_BUFFER_STORE
                | DXOP_ATOMIC_BIN_OP
                | DXOP_ATOMIC_COMPARE_EXCHANGE
                | DXOP_BARRIER
                | DXOP_THREAD_ID
                | DXOP_GROUP_ID
                | DXOP_THREAD_ID_IN_GROUP
                | DXOP_WAVE_GET_LANE_INDEX
                | DXOP_WAVE_GET_LANE_COUNT
                | DXOP_WAVE_ACTIVE_ANY_TRUE
                | DXOP_WAVE_ACTIVE_ALL_TRUE
                | DXOP_WAVE_READ_LANE_AT
                | DXOP_WAVE_READ_LANE_FIRST
                | DXOP_WAVE_ACTIVE_OP
                | DXOP_WAVE_ACTIVE_BIT
                | DXOP_RAW_BUFFER_LOAD
                | DXOP_RAW_BUFFER_STORE
                | DXOP_CREATE_HANDLE_FOR_LIB
                | DXOP_ANNOTATE_HANDLE
                | DXOP_CREATE_HANDLE_FROM_BINDING
                | DXOP_CREATE_HANDLE_FROM_HEAP
        )
}

// SPIR-V opcodes & constants
const OP_EXTENSION: u16 = 10;
pub(crate) const OP_CAPABILITY: u16 = 17;
const OP_EXT_INST_IMPORT: u16 = 11;
pub(crate) const OP_EXT_INST: u16 = 12;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLER: u16 = 26;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
pub(crate) const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
pub(crate) const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_CONSTANT_NULL: u16 = 46;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
pub(crate) const OP_VARIABLE: u16 = 59;
pub(crate) const OP_LOAD: u16 = 61;
pub(crate) const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
pub(crate) const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
pub(crate) const OP_COMPOSITE_CONSTRUCT: u16 = 80;
pub(crate) const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
pub(crate) const OP_BITCAST: u16 = 124;
const OP_F_NEGATE: u16 = 127;
pub(crate) const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
pub(crate) const OP_I_SUB: u16 = 130;
const OP_F_SUB: u16 = 131;
pub(crate) const OP_I_MUL: u16 = 132;
const OP_F_MUL: u16 = 133;
const OP_U_DIV: u16 = 134;
const OP_S_DIV: u16 = 135;
const OP_F_DIV: u16 = 136;
const OP_U_MOD: u16 = 138;
const OP_S_REM: u16 = 139;
const OP_F_REM: u16 = 140;
const OP_DOT: u16 = 148;
pub(crate) const OP_I_ADD_CARRY: u16 = 149;
const OP_I_SUB_BORROW: u16 = 150;
const OP_LOGICAL_NOT_EQUAL: u16 = 165;
pub(crate) const OP_LOGICAL_OR: u16 = 166;
pub(crate) const OP_LOGICAL_AND: u16 = 167;
pub(crate) const OP_SELECT: u16 = 169;
pub(crate) const OP_I_EQUAL: u16 = 170;
const OP_I_NOT_EQUAL: u16 = 171;
pub(crate) const OP_U_GREATER_THAN: u16 = 172;
pub(crate) const OP_S_GREATER_THAN: u16 = 173;
pub(crate) const OP_U_GREATER_THAN_EQUAL: u16 = 174;
const OP_S_GREATER_THAN_EQUAL: u16 = 175;
pub(crate) const OP_U_LESS_THAN: u16 = 176;
pub(crate) const OP_S_LESS_THAN: u16 = 177;
const OP_U_LESS_THAN_EQUAL: u16 = 178;
const OP_S_LESS_THAN_EQUAL: u16 = 179;
const OP_F_ORD_EQUAL: u16 = 180;
const OP_F_UNORD_EQUAL: u16 = 181;
const OP_F_ORD_NOT_EQUAL: u16 = 182;
const OP_F_UNORD_NOT_EQUAL: u16 = 183;
pub(crate) const OP_F_ORD_LESS_THAN: u16 = 184;
const OP_F_UNORD_LESS_THAN: u16 = 185;
pub(crate) const OP_F_ORD_GREATER_THAN: u16 = 186;
const OP_F_UNORD_GREATER_THAN: u16 = 187;
const OP_F_ORD_LESS_THAN_EQUAL: u16 = 188;
const OP_F_UNORD_LESS_THAN_EQUAL: u16 = 189;
const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;
const OP_F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
pub(crate) const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
pub(crate) const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
pub(crate) const OP_BITWISE_OR: u16 = 197;
pub(crate) const OP_BITWISE_XOR: u16 = 198;
pub(crate) const OP_BITWISE_AND: u16 = 199;
const OP_CONTROL_BARRIER: u16 = 224;
pub(crate) const OP_ATOMIC_EXCHANGE: u16 = 229;
pub(crate) const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
pub(crate) const OP_ATOMIC_I_ADD: u16 = 234;
pub(crate) const OP_ATOMIC_S_MIN: u16 = 236;
pub(crate) const OP_ATOMIC_U_MIN: u16 = 237;
pub(crate) const OP_ATOMIC_S_MAX: u16 = 238;
pub(crate) const OP_ATOMIC_U_MAX: u16 = 239;
pub(crate) const OP_ATOMIC_AND: u16 = 240;
pub(crate) const OP_ATOMIC_OR: u16 = 241;
pub(crate) const OP_ATOMIC_XOR: u16 = 242;
pub(crate) const OP_PHI: u16 = 245;
pub(crate) const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
pub(crate) const OP_LABEL: u16 = 248;
pub(crate) const OP_BRANCH: u16 = 249;
pub(crate) const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;
const OP_UNREACHABLE: u16 = 255;
const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
pub(crate) const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
pub(crate) const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
pub(crate) const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
pub(crate) const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
pub(crate) const OP_GROUP_NON_UNIFORM_I_MUL: u16 = 351;
pub(crate) const OP_GROUP_NON_UNIFORM_F_MUL: u16 = 352;
const OP_GROUP_NON_UNIFORM_S_MIN: u16 = 353;
pub(crate) const OP_GROUP_NON_UNIFORM_U_MIN: u16 = 354;
const OP_GROUP_NON_UNIFORM_F_MIN: u16 = 355;
const OP_GROUP_NON_UNIFORM_S_MAX: u16 = 356;
const OP_GROUP_NON_UNIFORM_U_MAX: u16 = 357;
const OP_GROUP_NON_UNIFORM_F_MAX: u16 = 358;
pub(crate) const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
pub(crate) const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
pub(crate) const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;

const GLSL_FABS: u32 = 4;
const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
const GLSL_FRACT: u32 = 10;
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_EXP2: u32 = 29;
const GLSL_LOG2: u32 = 30;
const GLSL_SQRT: u32 = 31;
const GLSL_INVERSE_SQRT: u32 = 32;
pub(crate) const GLSL_FMIN: u32 = 37;
pub(crate) const GLSL_UMIN: u32 = 38;
const GLSL_SMIN: u32 = 39;
pub(crate) const GLSL_FMAX: u32 = 40;
pub(crate) const GLSL_UMAX: u32 = 41;
const GLSL_SMAX: u32 = 42;
const GLSL_FCLAMP: u32 = 43;
const GLSL_FMA: u32 = 50;

const CAP_SHADER: u32 = 1;
const CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
const CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
pub(crate) const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
pub(crate) const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
pub(crate) const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
pub(crate) const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
const CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM: u32 = 5307;
const CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM: u32 = 5308;
const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
const IMG_OPERAND_LOD: u32 = 0x02;
pub(crate) const MEM_ACCESS_ALIGNED: u32 = 0x02;
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GLCOMPUTE: u32 = 5;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

const SC_UNIFORM_CONSTANT: u32 = 0;
pub(crate) const SC_INPUT: u32 = 1;
const SC_PRIVATE: u32 = 6;
const SC_OUTPUT: u32 = 3;
const SC_WORKGROUP: u32 = 4;
const SC_FUNCTION: u32 = 7;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

const MAX_ALLOCA_ELEMS: u64 = 1024;
const ALLOCA_ALIGN_MASK: u64 = 0x1F;
const ALLOCA_INALLOCA_BIT: u64 = 1 << 5;
const ALLOCA_EXPLICIT_TY_BIT: u64 = 1 << 6;
// Bit 7 is reserved/unset in LLVM 3.7 DXIL streams (later assigned in LLVM 3.9+); fail closed.
const ALLOCA_RESERVED_BIT7: u64 = 1 << 7;

const DEC_BLOCK: u32 = 2;
pub(crate) const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const DEC_NON_UNIFORM: u32 = 5300;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const BUILTIN_SUBGROUP_SIZE: u32 = 36;
pub(crate) const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
const BUILTIN_VERTEX_INDEX: u32 = 42;
const BUILTIN_INSTANCE_INDEX: u32 = 43;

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

// ---------------------------------------------------------------------------
// Clean-room LLVM 3.7 Bitcode Stream Reader
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum AbbrevOp {
    Literal(u64),
    Fixed(u32),
    Vbr(u32),
    Array(Box<AbbrevOp>),
    Char6,
    Blob,
}

#[derive(Clone, Debug)]
struct Abbrev {
    ops: Vec<AbbrevOp>,
}

struct BitReader<'a> {
    bytes: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Result<Self, ShaderBridgeError> {
        let total_bits = bytes
            .len()
            .checked_mul(8)
            .ok_or(ShaderBridgeError::Malformed("bitcode length overflow"))?;
        Ok(Self {
            bytes,
            bit_pos: 0,
            total_bits,
        })
    }

    fn read_bits(&mut self, width: u32) -> Result<u64, ShaderBridgeError> {
        if width == 0 {
            return Ok(0);
        }
        if width > 64 {
            return Err(ShaderBridgeError::Malformed("bit read width > 64"));
        }
        let end = self
            .bit_pos
            .checked_add(width as usize)
            .ok_or(ShaderBridgeError::Malformed("bit position overflow"))?;
        if end > self.total_bits {
            return Err(ShaderBridgeError::Malformed(
                "unexpected end of bitcode stream",
            ));
        }
        let mut val = 0u64;
        for i in 0..width as usize {
            let bp = self.bit_pos + i;
            let bit = (self.bytes[bp / 8] >> (bp % 8)) & 1;
            val |= u64::from(bit) << i;
        }
        self.bit_pos = end;
        Ok(val)
    }

    fn read_vbr(&mut self, width: u32) -> Result<u64, ShaderBridgeError> {
        if !(2..=32).contains(&width) {
            return Err(ShaderBridgeError::Malformed("invalid VBR width"));
        }
        let mask = (1u64 << (width - 1)) - 1;
        let cont_bit = 1u64 << (width - 1);
        let mut val = 0u64;
        let mut shift = 0u32;
        for _ in 0..14 {
            let chunk = self.read_bits(width)?;
            let payload = chunk & mask;
            if shift >= 64 {
                if payload != 0 {
                    return Err(ShaderBridgeError::Malformed("VBR integer too wide"));
                }
            } else {
                if shift > 0 && (payload >> (64 - shift)) != 0 {
                    return Err(ShaderBridgeError::Malformed("VBR integer too wide"));
                }
                val |= payload << shift;
            }
            if (chunk & cont_bit) == 0 {
                return Ok(val);
            }
            shift = shift.saturating_add(width - 1);
        }
        Err(ShaderBridgeError::Malformed("VBR integer too wide"))
    }

    fn align_32(&mut self) -> Result<(), ShaderBridgeError> {
        let rem = self.bit_pos % 32;
        if rem != 0 {
            let next = self
                .bit_pos
                .checked_add(32 - rem)
                .ok_or(ShaderBridgeError::Malformed("bit alignment overflow"))?;
            if next > self.total_bits {
                return Err(ShaderBridgeError::Malformed("truncated bitcode alignment"));
            }
            self.bit_pos = next;
        }
        Ok(())
    }

    fn read_char6(&mut self) -> Result<u64, ShaderBridgeError> {
        let v = self.read_bits(6)? as u8;
        let ch = match v {
            0..=25 => b'a' + v,
            26..=51 => b'A' + (v - 26),
            52..=61 => b'0' + (v - 52),
            62 => b'.',
            63 => b'_',
            _ => return Err(ShaderBridgeError::Malformed("invalid Char6 encoding")),
        };
        Ok(u64::from(ch))
    }
}

fn decode_sign_rotated(v: u64) -> i64 {
    if (v & 1) == 0 {
        (v >> 1) as i64
    } else if v == 1 {
        i64::MIN
    } else {
        -((v >> 1) as i64)
    }
}

fn parse_abbrev_op(r: &mut BitReader<'_>, is_elem: bool) -> Result<AbbrevOp, ShaderBridgeError> {
    let is_literal = r.read_bits(1)?;
    if is_literal == 1 {
        return Ok(AbbrevOp::Literal(r.read_vbr(8)?));
    }
    let enc = r.read_bits(3)?;
    match enc {
        1 => {
            let w = r.read_vbr(5)? as u32;
            if w > 64 {
                return Err(ShaderBridgeError::Malformed("abbrev Fixed width > 64"));
            }
            Ok(AbbrevOp::Fixed(w))
        }
        2 => {
            let w = r.read_vbr(5)? as u32;
            if !(2..=32).contains(&w) {
                return Err(ShaderBridgeError::Malformed("abbrev VBR width invalid"));
            }
            Ok(AbbrevOp::Vbr(w))
        }
        3 => {
            if is_elem {
                return Err(ShaderBridgeError::Malformed("nested array in abbrev"));
            }
            let elem = parse_abbrev_op(r, true)?;
            Ok(AbbrevOp::Array(Box::new(elem)))
        }
        4 => Ok(AbbrevOp::Char6),
        5 => {
            if is_elem {
                return Err(ShaderBridgeError::Malformed("blob inside array abbrev"));
            }
            Ok(AbbrevOp::Blob)
        }
        _ => Err(ShaderBridgeError::Malformed("unknown abbrev encoding")),
    }
}

fn read_abbrev_scalar(r: &mut BitReader<'_>, op: &AbbrevOp) -> Result<u64, ShaderBridgeError> {
    match op {
        AbbrevOp::Literal(v) => Ok(*v),
        AbbrevOp::Fixed(w) => r.read_bits(*w),
        AbbrevOp::Vbr(w) => r.read_vbr(*w),
        AbbrevOp::Char6 => r.read_char6(),
        AbbrevOp::Array(_) | AbbrevOp::Blob => {
            Err(ShaderBridgeError::Malformed("unexpected array/blob scalar"))
        }
    }
}

fn decode_abbrev_record(
    r: &mut BitReader<'_>,
    abbrev: &Abbrev,
) -> Result<(u64, Vec<u64>), ShaderBridgeError> {
    let mut vals = Vec::with_capacity(abbrev.ops.len());
    for (idx, op) in abbrev.ops.iter().enumerate() {
        match op {
            AbbrevOp::Array(elem) => {
                if idx + 1 != abbrev.ops.len() {
                    return Err(ShaderBridgeError::Malformed("array not last in abbrev"));
                }
                let len = r.read_vbr(6)? as usize;
                if len > 65536 {
                    return Err(ShaderBridgeError::Malformed("abbrev array too large"));
                }
                for _ in 0..len {
                    vals.push(read_abbrev_scalar(r, elem)?);
                }
            }
            AbbrevOp::Blob => {
                if idx + 1 != abbrev.ops.len() {
                    return Err(ShaderBridgeError::Malformed("blob not last in abbrev"));
                }
                let len = r.read_vbr(6)? as usize;
                r.align_32()?;
                if len > 1_048_576 {
                    return Err(ShaderBridgeError::Malformed("abbrev blob too large"));
                }
                for _ in 0..len {
                    vals.push(r.read_bits(8)?);
                }
                r.align_32()?;
            }
            _ => vals.push(read_abbrev_scalar(r, op)?),
        }
    }
    if vals.is_empty() {
        return Err(ShaderBridgeError::Malformed("empty abbrev record"));
    }
    let code = vals.remove(0);
    Ok((code, vals))
}

#[derive(Clone, Debug)]
pub(crate) enum LlvmType {
    Void,
    Half,
    Float,
    Double,
    Label,
    Opaque,
    Metadata,
    Integer(u32),
    Pointer(usize),
    Array(usize, u64),
    Vector(usize),
    Struct(Vec<usize>),
    Function {
        ret: usize,
        params: Vec<usize>,
        vararg: bool,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum LlvmConst {
    Null(usize),
    Undef(usize),
    Int(usize, i64),
    Float(u32),
    Aggregate(Vec<usize>),
    Data(Vec<u64>),
    CeGep { ptr: usize, indices: Vec<usize> },
}

#[derive(Clone, Debug)]
enum MetadataItem {
    String(String),
    Value(usize),
    Node(Vec<Option<usize>>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AuditTermKind {
    IndirectBr,
    Invoke,
    Resume,
    Switch,
}

#[derive(Clone, Debug)]
pub(crate) enum LlvmInst {
    BinOp {
        res_id: usize,
        ty: usize,
        lhs: usize,
        rhs: usize,
        opcode: u64,
    },
    Cast {
        res_id: usize,
        ty: usize,
        val: usize,
        opcode: u64,
    },
    Cmp {
        res_id: usize,
        lhs: usize,
        rhs: usize,
        pred: u64,
    },
    Select {
        res_id: usize,
        ty: usize,
        cond: usize,
        t_val: usize,
        f_val: usize,
    },
    ExtractVal {
        res_id: usize,
        agg: usize,
        indices: Vec<usize>,
    },
    InsertVal {
        res_id: usize,
        agg_ty: usize,
        agg: usize,
        val: usize,
        indices: Vec<usize>,
    },
    Alloca {
        res_id: usize,
        elem_ty: usize,
    },
    Gep {
        res_id: usize,
        ptr: usize,
        indices: Vec<usize>,
    },
    Load {
        res_id: usize,
        ty: usize,
        ptr: usize,
    },
    Store {
        ptr: usize,
        val: usize,
    },
    AtomicRmw {
        res_id: usize,
        ty: usize,
        ptr: usize,
        val: usize,
        op_code: u64,
        volatile: bool,
        ordering: u64,
        synch_scope: u64,
    },
    Call {
        res_id: usize,
        ty: usize,
        callee: usize,
        args: Vec<usize>,
        fnty: Option<usize>,
    },
    Phi {
        res_id: usize,
        ty: usize,
        incoming: Vec<(usize, usize)>,
    },
    Br {
        dest: usize,
    },
    BrCond {
        cond: usize,
        true_bb: usize,
        false_bb: usize,
    },
    Unreachable,
    Switch {
        cond: usize,
        cond_ty: usize,
        default_bb: usize,
        cases: Vec<(u64, usize)>,
    },
    UnsupportedTerminator(AuditTermKind),
    AuditPlaceholder {
        res_id: Option<usize>,
    },
    Ret(Option<usize>),
}

#[derive(Clone, Debug)]
pub(crate) struct LlvmFunction {
    name: Option<String>,
    pub(crate) ty_id: usize,
    pub(crate) is_proto: bool,
    val_id: usize,
    pub(crate) blocks: Vec<Vec<LlvmInst>>,
    cur_bb: usize,
    pub(crate) val_types: Vec<usize>,
    pub(crate) consts: HashMap<usize, LlvmConst>,
}

impl LlvmFunction {
    fn push_inst(&mut self, inst: LlvmInst, is_terminator: bool) {
        if self.cur_bb >= self.blocks.len() {
            self.blocks.resize_with(self.cur_bb + 1, Vec::new);
        }
        self.blocks[self.cur_bb].push(inst);
        if is_terminator {
            self.cur_bb += 1;
        }
    }

    fn all_insts(&self) -> impl Iterator<Item = &LlvmInst> {
        self.blocks.iter().flat_map(|bb| bb.iter())
    }
}

/// Decoded DXIL resource binding from `dx.resources` metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DxilResourceBinding {
    /// Resource class (`0`=SRV, `1`=UAV, `2`=CBV, `3`=Sampler).
    pub class: u8,
    /// Range ID used by `dx.op.createHandle`.
    pub range_id: u32,
    /// Register space (`space0`, etc.).
    pub space: u32,
    /// Base shader register (`b#`, `t#`, `u#`, `s#`).
    pub register: u32,
    /// Binding range size.
    pub count: u32,
    /// DXIL `ResourceKind` (`2`=Texture2D, `10`=TypedBuffer, `11`=RawBuffer, `12`=StructuredBuffer, `13`=CBuffer, `14`=Sampler).
    pub kind: u32,
    /// Element/struct stride in bytes for structured buffers (0 otherwise).
    pub stride: u32,
    /// Optional resource name.
    pub name: String,
}

#[derive(Clone, Copy, Debug)]
struct GlobalVarMeta {
    ty_id: usize,
    addrspace: u32,
    is_constant: bool,
}

#[derive(Clone, Debug)]
struct PrivateGlobalInfo {
    spv_var_id: u32,
    ptr_priv_elem: u32,
    backing_s: SpirvScalarTy,
    dims: Vec<u32>,
    is_constant: bool,
}

fn count_llvm_array_depth(types: &[LlvmType], mut ty_id: usize) -> usize {
    let mut depth = 0usize;
    while depth < 16 {
        match types.get(ty_id) {
            Some(LlvmType::Array(inner, _)) => {
                depth += 1;
                ty_id = *inner;
            }
            _ => break,
        }
    }
    depth
}

fn private_global_scalar_ty(types: &[LlvmType], ty_id: usize) -> Option<SpirvScalarTy> {
    match types.get(ty_id) {
        Some(LlvmType::Float | LlvmType::Half) => Some(SpirvScalarTy::F32),
        Some(LlvmType::Integer(1)) => Some(SpirvScalarTy::Bool),
        Some(LlvmType::Integer(8 | 16 | 32)) => Some(SpirvScalarTy::I32),
        Some(LlvmType::Integer(64)) => Some(SpirvScalarTy::U64),
        _ => None,
    }
}

fn unwrap_private_global_type(
    types: &[LlvmType],
    ty_id: usize,
) -> Option<(usize, SpirvScalarTy, Vec<u32>)> {
    let mut dims = Vec::new();
    let mut cur = ty_id;
    let mut depth = 0usize;
    loop {
        if depth >= 16 {
            return None;
        }
        match types.get(cur) {
            Some(LlvmType::Array(inner, len)) => {
                if *len == 0 || *len > (u32::MAX as u64) {
                    return None;
                }
                dims.push(*len as u32);
                cur = *inner;
                depth += 1;
            }
            _ => {
                let backing = private_global_scalar_ty(types, cur)?;
                return Some((cur, backing, dims));
            }
        }
    }
}

fn is_const_zero_in(module: &DxilModule, func: &LlvmFunction, vid: usize) -> bool {
    matches!(
        func.consts
            .get(&vid)
            .or_else(|| module.global_consts.get(&vid)),
        Some(LlvmConst::Null(_)) | Some(LlvmConst::Int(_, 0))
    )
}

fn resolve_gep_chain(
    module: &DxilModule,
    func: &LlvmFunction,
    gep_targets: &HashMap<usize, (usize, Vec<usize>)>,
    mut cur: usize,
) -> Option<(usize, Vec<usize>)> {
    let mut rev_chunks: Vec<Vec<usize>> = Vec::new();
    let mut seen = false;
    let mut terminated = false;
    for _ in 0..64 {
        if let Some((base, idxs)) = gep_targets.get(&cur) {
            rev_chunks.push(idxs.clone());
            cur = *base;
            seen = true;
            continue;
        }
        if let Some(LlvmConst::CeGep { ptr: base, indices }) = func
            .consts
            .get(&cur)
            .or_else(|| module.global_consts.get(&cur))
        {
            if indices.len() >= 2 && is_const_zero_in(module, func, indices[0]) {
                rev_chunks.push(indices[1..].to_vec());
                cur = *base;
                seen = true;
                continue;
            } else if indices.len() == 1 && is_const_zero_in(module, func, indices[0]) {
                cur = *base;
                seen = true;
                continue;
            } else {
                return None;
            }
        }
        terminated = true;
        break;
    }
    if !seen || !terminated {
        return None;
    }
    let mut flat = Vec::new();
    for chunk in rev_chunks.into_iter().rev() {
        flat.extend(chunk);
    }
    Some((cur, flat))
}

#[allow(clippy::too_many_arguments)]
fn build_private_global_init_const(
    module: &DxilModule,
    b: &mut SpvBuilder,
    ty_id: usize,
    level_spv_tys: &[u32],
    init_c: Option<&LlvmConst>,
    ty_bool: u32,
    ty_u32: u32,
    ty_i32: u32,
    ty_f32: u32,
    ty_v2u32: u32,
    u32_consts: &mut HashMap<u32, u32>,
    i32_consts: &mut HashMap<i32, u32>,
    f32_consts: &mut HashMap<u32, u32>,
    u64_consts: &mut HashMap<u64, u32>,
    c_bool_true: &mut Option<u32>,
    c_bool_false: u32,
    null_consts: &mut HashMap<u32, u32>,
) -> Result<u32, ShaderBridgeError> {
    let spv_ty = level_spv_tys[0];
    let get_u32_c = |b: &mut SpvBuilder, map: &mut HashMap<u32, u32>, val: u32| -> u32 {
        if let Some(&id) = map.get(&val) {
            id
        } else {
            let id = b.alloc();
            SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_u32, id, val]);
            map.insert(val, id);
            id
        }
    };
    let get_i32_c = |b: &mut SpvBuilder, map: &mut HashMap<i32, u32>, val: i32| -> u32 {
        if let Some(&id) = map.get(&val) {
            id
        } else {
            let id = b.alloc();
            SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_i32, id, val as u32]);
            map.insert(val, id);
            id
        }
    };
    let get_f32_c = |b: &mut SpvBuilder, map: &mut HashMap<u32, u32>, bits: u32| -> u32 {
        if let Some(&id) = map.get(&bits) {
            id
        } else {
            let id = b.alloc();
            SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_f32, id, bits]);
            map.insert(bits, id);
            id
        }
    };
    let get_u64_c = |b: &mut SpvBuilder,
                     map: &mut HashMap<u64, u32>,
                     u32_map: &mut HashMap<u32, u32>,
                     bits: u64|
     -> u32 {
        if let Some(&id) = map.get(&bits) {
            id
        } else {
            let lo = get_u32_c(b, u32_map, bits as u32);
            let hi = get_u32_c(b, u32_map, (bits >> 32) as u32);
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
    let get_bool_c = |b: &mut SpvBuilder, true_slot: &mut Option<u32>, val: bool| -> u32 {
        if val {
            if let Some(id) = *true_slot {
                id
            } else {
                let id = b.alloc();
                SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT_TRUE, &[ty_bool, id]);
                *true_slot = Some(id);
                id
            }
        } else {
            c_bool_false
        }
    };
    let get_null_c = |b: &mut SpvBuilder, map: &mut HashMap<u32, u32>, ty: u32| -> u32 {
        if let Some(&id) = map.get(&ty) {
            id
        } else {
            let id = b.alloc();
            SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT_NULL, &[ty, id]);
            map.insert(ty, id);
            id
        }
    };

    match init_c {
        None | Some(LlvmConst::Null(_)) | Some(LlvmConst::Undef(_)) => {
            return Ok(get_null_c(b, null_consts, spv_ty));
        }
        Some(_) => {}
    }
    let init_val = init_c.expect("checked above");
    match module.types.get(ty_id) {
        Some(LlvmType::Array(elem_ty, count)) => {
            if *count == 0 {
                return Err(ShaderBridgeError::Malformed("empty global array"));
            }
            let expected = *count as usize;
            let actual_len = match init_val {
                LlvmConst::Data(raw) => raw.len(),
                LlvmConst::Aggregate(elem_ids) => elem_ids.len(),
                _ => {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported global array initializer",
                    ));
                }
            };
            if actual_len != expected {
                return Err(ShaderBridgeError::Malformed(
                    "global array initializer length mismatch",
                ));
            }
            let mut comp = Vec::with_capacity(actual_len + 2);
            let comp_id = b.alloc();
            comp.push(spv_ty);
            comp.push(comp_id);
            match init_val {
                LlvmConst::Data(raw) => {
                    let elem_llvm_ty = module.types.get(*elem_ty);
                    for &w in raw {
                        let cid = match elem_llvm_ty {
                            Some(LlvmType::Float) => get_f32_c(b, f32_consts, w as u32),
                            Some(LlvmType::Half) => {
                                get_f32_c(b, f32_consts, f16_bits_to_f32_bits(w as u16))
                            }
                            Some(LlvmType::Integer(1)) => get_bool_c(b, c_bool_true, (w & 1) != 0),
                            Some(LlvmType::Integer(8)) => {
                                get_i32_c(b, i32_consts, (w as u8 as i8) as i32)
                            }
                            Some(LlvmType::Integer(16)) => {
                                get_i32_c(b, i32_consts, (w as u16 as i16) as i32)
                            }
                            Some(LlvmType::Integer(32)) => get_i32_c(b, i32_consts, w as i32),
                            Some(LlvmType::Integer(64)) => get_u64_c(b, u64_consts, u32_consts, w),
                            _ => {
                                return Err(ShaderBridgeError::UnsupportedDxil(
                                    "unsupported global array initializer",
                                ));
                            }
                        };
                        comp.push(cid);
                    }
                }
                LlvmConst::Aggregate(elem_ids) => {
                    for &eid in elem_ids {
                        let ec = module.global_consts.get(&eid).ok_or(
                            ShaderBridgeError::UnsupportedDxil(
                                "missing global initializer constant",
                            ),
                        )?;
                        let cid = build_private_global_init_const(
                            module,
                            b,
                            *elem_ty,
                            &level_spv_tys[1..],
                            Some(ec),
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
                        comp.push(cid);
                    }
                }
                _ => {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported global array initializer",
                    ));
                }
            }
            SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT_COMPOSITE, &comp);
            Ok(comp_id)
        }
        Some(LlvmType::Float | LlvmType::Half) => match init_val {
            LlvmConst::Float(bits) => Ok(get_f32_c(b, f32_consts, *bits)),
            _ => Err(ShaderBridgeError::UnsupportedDxil(
                "non-float element in global array initializer",
            )),
        },
        Some(LlvmType::Integer(1)) => match init_val {
            LlvmConst::Int(_, v) => Ok(get_bool_c(b, c_bool_true, (*v & 1) != 0)),
            _ => Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported global array initializer",
            )),
        },
        Some(LlvmType::Integer(8 | 16 | 32)) => match init_val {
            LlvmConst::Int(_, v) => Ok(get_i32_c(b, i32_consts, *v as i32)),
            _ => Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported global array initializer",
            )),
        },
        Some(LlvmType::Integer(64)) => match init_val {
            LlvmConst::Int(_, v) => Ok(get_u64_c(b, u64_consts, u32_consts, *v as u64)),
            _ => Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported global array initializer",
            )),
        },
        _ => Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported global array initializer",
        )),
    }
}

/// Parsed DXIL module ready for SPIR-V emission.
#[derive(Clone, Debug)]
pub struct DxilModule {
    /// Program header.
    pub header: DxilProgramHeader,
    /// Threadgroup size `[x, y, z]` for compute shaders.
    pub thread_group: [u32; 3],
    /// Decoded resource bindings (`dx.resources`).
    pub resources: Vec<DxilResourceBinding>,
    pub(crate) types: Vec<LlvmType>,
    pub(crate) global_consts: HashMap<usize, LlvmConst>,
    global_vars: HashMap<usize, usize>,
    global_var_metas: HashMap<usize, GlobalVarMeta>,
    aliases: HashMap<usize, usize>,
    value_names: HashMap<usize, String>,
    global_value_count: usize,
    pub(crate) functions: Vec<LlvmFunction>,
    function_by_val: HashMap<usize, usize>,
    entry_val: Option<usize>,
}

impl DxilModule {
    pub(crate) fn function_index(&self, val_id: usize) -> Option<usize> {
        self.function_by_val.get(&val_id).copied()
    }

    fn function_by_val(&self, val_id: usize) -> Option<&LlvmFunction> {
        self.function_index(val_id)
            .and_then(|idx| self.functions.get(idx))
    }

    pub(crate) fn function_name(&self, val_id: usize) -> Option<&str> {
        self.function_by_val(val_id).and_then(|f| f.name.as_deref())
    }

    fn entry_function(&self) -> Option<&LlvmFunction> {
        self.entry_val.and_then(|v| self.function_by_val(v))
    }
}

fn ensure_ptr_type(types: &mut Vec<LlvmType>, pointee: usize) -> usize {
    if let Some(idx) = types
        .iter()
        .position(|t| matches!(t, LlvmType::Pointer(inner) if *inner == pointee))
    {
        idx
    } else {
        let idx = types.len();
        types.push(LlvmType::Pointer(pointee));
        idx
    }
}

struct BlockFrame {
    block_id: u32,
    abbrev_width: u32,
    end_bit: usize,
    abbrevs: Vec<Abbrev>,
    current_setbid: u32,
}

/// Parse an LLVM 3.7 bitcode stream into a [`DxilModule`].
pub fn parse_dxil_bitcode(
    header: DxilProgramHeader,
    bitcode: &[u8],
) -> Result<DxilModule, ShaderBridgeError> {
    parse_dxil_bitcode_inner(header, bitcode, None)
}

/// Non-short-circuiting parser entry point for the offline compatibility scanner.
/// Structural framing errors (`ShaderBridgeError::Malformed`) still fail closed;
/// unsupported feature/record conditions are collected into the returned `Vec`.
pub(crate) fn parse_dxil_bitcode_for_audit(
    header: DxilProgramHeader,
    bitcode: &[u8],
) -> Result<(DxilModule, Vec<DxilAuditIssue>), ShaderBridgeError> {
    let mut issues = Vec::new();
    let module = parse_dxil_bitcode_inner(header, bitcode, Some(&mut issues))?;
    Ok((module, issues))
}

fn parse_dxil_bitcode_inner(
    header: DxilProgramHeader,
    bitcode: &[u8],
    mut audit: Option<&mut Vec<DxilAuditIssue>>,
) -> Result<DxilModule, ShaderBridgeError> {
    if bitcode.len() < 4 || bitcode[..4] != LLVM_BITCODE_MAGIC {
        return Err(ShaderBridgeError::Malformed("invalid LLVM bitcode magic"));
    }
    let mut r = BitReader::new(bitcode)?;
    r.bit_pos = 32;

    let mut stack: Vec<BlockFrame> = Vec::new();
    let mut blockinfo_abbrevs: HashMap<u32, Vec<Abbrev>> = HashMap::new();
    let mut abbrev_width = 2u32;

    let mut types: Vec<LlvmType> = Vec::new();
    let mut struct_name_pending = false;
    let mut global_consts: HashMap<usize, LlvmConst> = HashMap::new();
    let mut global_vars: HashMap<usize, usize> = HashMap::new();
    let mut global_var_metas: HashMap<usize, GlobalVarMeta> = HashMap::new();
    let mut aliases: HashMap<usize, usize> = HashMap::new();
    let mut global_val_types: Vec<usize> = Vec::new();
    let mut value_names: HashMap<usize, String> = HashMap::new();
    let mut functions: Vec<LlvmFunction> = Vec::new();
    let mut func_bodies_parsed: Vec<bool> = Vec::new();
    let mut module_values_frozen = false;
    let mut metadata_items: Vec<MetadataItem> = Vec::new();
    let mut named_metadata: HashMap<String, Vec<usize>> = HashMap::new();
    let mut pending_md_name: Option<String> = None;

    let mut cur_const_ty = 0usize;
    let mut active_func: Option<LlvmFunction> = None;
    let mut active_func_idx: Option<usize> = None;
    let mut func_next_val = 0usize;
    let mut audit_tainted_vals: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut pending_fwd_vals: Vec<(usize, &'static str)> = Vec::new();
    let mut pending_switch_conds: Vec<(usize, u32)> = Vec::new();

    while r.bit_pos < r.total_bits {
        if let Some(top) = stack.last() {
            if r.bit_pos >= top.end_bit {
                return Err(ShaderBridgeError::Malformed("bitcode block overrun"));
            }
        }
        let abbrev_id = r.read_bits(abbrev_width)? as u32;
        match abbrev_id {
            0 => {
                // END_BLOCK
                r.align_32()?;
                let frame = stack
                    .pop()
                    .ok_or(ShaderBridgeError::Malformed("END_BLOCK at root"))?;
                if frame.block_id == FUNCTION_BLOCK_ID {
                    let f = active_func.take().ok_or(ShaderBridgeError::Malformed(
                        "DXIL function block without body",
                    ))?;
                    if audit.is_none() {
                        for (val, err) in pending_fwd_vals.drain(..) {
                            if val >= f.val_types.len() {
                                return Err(ShaderBridgeError::Malformed(err));
                            }
                        }
                        for (cond, width) in pending_switch_conds.drain(..) {
                            match f.val_types.get(cond).and_then(|&t| types.get(t)) {
                                Some(LlvmType::Integer(cw)) if *cw == width => {}
                                Some(_) => {
                                    return Err(ShaderBridgeError::Malformed(
                                        "DXIL switch condition type mismatch",
                                    ));
                                }
                                None => {
                                    return Err(ShaderBridgeError::Malformed(
                                        "DXIL switch condition value out of bounds",
                                    ));
                                }
                            }
                        }
                    } else {
                        pending_fwd_vals.clear();
                        pending_switch_conds.clear();
                    }
                    let idx = active_func_idx.take().ok_or(ShaderBridgeError::Malformed(
                        "DXIL function block without body",
                    ))?;
                    if let Some(slot) = functions.get_mut(idx) {
                        *slot = f;
                    } else {
                        return Err(ShaderBridgeError::Malformed(
                            "DXIL function block without declaration",
                        ));
                    }
                }
                abbrev_width = frame.abbrev_width;
            }
            1 => {
                // ENTER_SUBBLOCK
                let block_id = r.read_vbr(8)? as u32;
                let new_width = r.read_vbr(4)? as u32;
                if !(2..=32).contains(&new_width) {
                    return Err(ShaderBridgeError::Malformed(
                        "invalid subblock abbrev width",
                    ));
                }
                r.align_32()?;
                let len_words = r.read_bits(32)? as usize;
                let block_bits = len_words
                    .checked_mul(32)
                    .ok_or(ShaderBridgeError::Malformed("subblock size overflow"))?;
                let end_bit = r
                    .bit_pos
                    .checked_add(block_bits)
                    .ok_or(ShaderBridgeError::Malformed("subblock end overflow"))?;
                if end_bit > r.total_bits {
                    return Err(ShaderBridgeError::Malformed("truncated bitcode subblock"));
                }
                let inherited = blockinfo_abbrevs
                    .get(&block_id)
                    .cloned()
                    .unwrap_or_default();
                if block_id == FUNCTION_BLOCK_ID {
                    module_values_frozen = true;
                    if active_func.is_some() {
                        return Err(ShaderBridgeError::Malformed("nested DXIL function block"));
                    }
                    let idx = (0..functions.len())
                        .find(|&i| !functions[i].is_proto && !func_bodies_parsed[i])
                        .ok_or(ShaderBridgeError::Malformed(
                            "DXIL function block has no matching function declaration",
                        ))?;
                    let params = match types.get(functions[idx].ty_id) {
                        Some(LlvmType::Function { params, .. }) => params.clone(),
                        _ => {
                            return Err(ShaderBridgeError::Malformed(
                                "DXIL function type is invalid",
                            ));
                        }
                    };
                    let mut f = functions[idx].clone();
                    f.blocks.clear();
                    f.consts.clear();
                    f.cur_bb = 0;
                    f.val_types = global_val_types.clone();
                    for &p in &params {
                        f.val_types.push(p);
                    }
                    func_next_val = f.val_types.len();
                    audit_tainted_vals.clear();
                    pending_fwd_vals.clear();
                    pending_switch_conds.clear();
                    func_bodies_parsed[idx] = true;
                    active_func = Some(f);
                    active_func_idx = Some(idx);
                }
                stack.push(BlockFrame {
                    block_id,
                    abbrev_width,
                    end_bit,
                    abbrevs: inherited,
                    current_setbid: 0,
                });
                abbrev_width = new_width;
            }
            2 => {
                // DEFINE_ABBREV
                let num_ops = r.read_vbr(5)? as usize;
                if num_ops == 0 || num_ops > 1024 {
                    return Err(ShaderBridgeError::Malformed(
                        "invalid DEFINE_ABBREV op count",
                    ));
                }
                let mut ops = Vec::with_capacity(num_ops);
                let mut i = 0;
                while i < num_ops {
                    let op = parse_abbrev_op(&mut r, false)?;
                    if matches!(op, AbbrevOp::Array(_)) {
                        i += 2;
                    } else {
                        i += 1;
                    }
                    ops.push(op);
                }
                let abbrev = Abbrev { ops };
                let top = stack
                    .last_mut()
                    .ok_or(ShaderBridgeError::Malformed("DEFINE_ABBREV at root"))?;
                if top.block_id == BLOCKINFO_BLOCK_ID {
                    blockinfo_abbrevs
                        .entry(top.current_setbid)
                        .or_default()
                        .push(abbrev);
                } else {
                    top.abbrevs.push(abbrev);
                }
            }
            _ => {
                let (code, ops) = if abbrev_id == 3 {
                    let code = r.read_vbr(6)?;
                    let num_ops = r.read_vbr(6)? as usize;
                    if num_ops > 65536 {
                        return Err(ShaderBridgeError::Malformed("UNABBREV_RECORD too large"));
                    }
                    let mut ops = Vec::with_capacity(num_ops.min(256));
                    for _ in 0..num_ops {
                        ops.push(r.read_vbr(6)?);
                    }
                    (code, ops)
                } else {
                    let top = stack
                        .last()
                        .ok_or(ShaderBridgeError::Malformed("abbrev record at root"))?;
                    let idx = (abbrev_id - 4) as usize;
                    let abbrev = top
                        .abbrevs
                        .get(idx)
                        .ok_or(ShaderBridgeError::Malformed("undefined abbrev ID"))?;
                    decode_abbrev_record(&mut r, abbrev)?
                };

                let cur_block = stack.last_mut().map(|f| f.block_id).unwrap_or(0);
                match cur_block {
                    BLOCKINFO_BLOCK_ID => {
                        if code == 1 && !ops.is_empty() {
                            if let Some(top) = stack.last_mut() {
                                top.current_setbid = ops[0] as u32;
                            }
                        }
                    }
                    MODULE_BLOCK_ID => match code {
                        MODULE_CODE_GLOBALVAR => {
                            if module_values_frozen {
                                return Err(ShaderBridgeError::Malformed(
                                    "module-level value after function block",
                                ));
                            }
                            if ops.is_empty() {
                                return Err(ShaderBridgeError::Malformed(
                                    "truncated module global record",
                                ));
                            }
                            let raw_ty = ops[0] as usize;
                            let flags = ops.get(1).copied().unwrap_or(0);
                            let is_constant = (flags & 1) != 0;
                            let is_explicit_ty = (flags & 2) != 0;
                            let addrspace = (flags >> 2) as u32;
                            let (ptr_ty, val_ty) = if is_explicit_ty {
                                let pt = ensure_ptr_type(&mut types, raw_ty);
                                (pt, raw_ty)
                            } else {
                                let vt = match types.get(raw_ty) {
                                    Some(LlvmType::Pointer(inner)) => *inner,
                                    _ => raw_ty,
                                };
                                (raw_ty, vt)
                            };
                            let val_id = global_val_types.len();
                            global_val_types.push(ptr_ty);
                            global_var_metas.insert(
                                val_id,
                                GlobalVarMeta {
                                    ty_id: val_ty,
                                    addrspace,
                                    is_constant,
                                },
                            );
                            if let Some(&init_enc) = ops.get(2)
                                && init_enc > 0
                            {
                                global_vars.insert(val_id, (init_enc - 1) as usize);
                            }
                        }
                        MODULE_CODE_FUNCTION => {
                            if module_values_frozen {
                                return Err(ShaderBridgeError::Malformed(
                                    "module-level value after function block",
                                ));
                            }
                            if ops.len() < 3 {
                                return Err(ShaderBridgeError::Malformed(
                                    "truncated module function record",
                                ));
                            }
                            let raw_ty = ops[0] as usize;
                            let fn_ty = match types.get(raw_ty) {
                                Some(LlvmType::Pointer(inner)) => *inner,
                                _ => raw_ty,
                            };
                            if !matches!(types.get(fn_ty), Some(LlvmType::Function { .. })) {
                                return Err(ShaderBridgeError::Malformed(
                                    "DXIL function type is invalid",
                                ));
                            }
                            let is_proto = ops[2] != 0;
                            let val_id = global_val_types.len();
                            global_val_types.push(raw_ty);
                            func_bodies_parsed.push(false);
                            functions.push(LlvmFunction {
                                name: None,
                                ty_id: fn_ty,
                                is_proto,
                                val_id,
                                blocks: Vec::new(),
                                cur_bb: 0,
                                val_types: Vec::new(),
                                consts: HashMap::new(),
                            });
                        }
                        MODULE_CODE_ALIAS => {
                            if module_values_frozen {
                                return Err(ShaderBridgeError::Malformed(
                                    "module-level value after function block",
                                ));
                            }
                            if ops.len() < 2 {
                                return Err(ShaderBridgeError::Malformed(
                                    "truncated module alias record",
                                ));
                            }
                            let alias_ty = ops[0] as usize;
                            let aliasee = ops[1] as usize;
                            let val_id = global_val_types.len();
                            global_val_types.push(alias_ty);
                            aliases.insert(val_id, aliasee);
                        }
                        MODULE_CODE_PURGEVALS => {
                            if let Some(issues) = audit.as_deref_mut() {
                                issues.push(DxilAuditIssue::UnsupportedModuleRecord {
                                    code,
                                    reason: "module value purge record is not supported in DXIL",
                                });
                            } else {
                                return Err(ShaderBridgeError::UnsupportedDxil(
                                    "module value purge record is not supported in DXIL",
                                ));
                            }
                        }
                        _ => {}
                    },
                    TYPE_BLOCK_ID_NEW => match code {
                        TYPE_CODE_NUMENTRY => {
                            if let Some(&n) = ops.first() {
                                types.reserve((n as usize).min(4096));
                            }
                        }
                        TYPE_CODE_VOID => types.push(LlvmType::Void),
                        TYPE_CODE_FLOAT => types.push(LlvmType::Float),
                        TYPE_CODE_DOUBLE => types.push(LlvmType::Double),
                        TYPE_CODE_HALF => types.push(LlvmType::Half),
                        TYPE_CODE_LABEL => types.push(LlvmType::Label),
                        TYPE_CODE_OPAQUE => types.push(LlvmType::Opaque),
                        TYPE_CODE_METADATA => types.push(LlvmType::Metadata),
                        TYPE_CODE_INTEGER => {
                            let bits = ops.first().copied().unwrap_or(32) as u32;
                            types.push(LlvmType::Integer(bits));
                        }
                        TYPE_CODE_POINTER => {
                            let pointee = ops.first().copied().unwrap_or(0) as usize;
                            types.push(LlvmType::Pointer(pointee));
                        }
                        TYPE_CODE_ARRAY => {
                            let count = ops.first().copied().unwrap_or(0);
                            let elem = ops.get(1).copied().unwrap_or(0) as usize;
                            types.push(LlvmType::Array(elem, count));
                        }
                        TYPE_CODE_VECTOR => {
                            let elem = ops.get(1).copied().unwrap_or(0) as usize;
                            types.push(LlvmType::Vector(elem));
                        }
                        TYPE_CODE_STRUCT_NAME => {
                            struct_name_pending = true;
                        }
                        TYPE_CODE_STRUCT_ANON | TYPE_CODE_STRUCT_NAMED => {
                            let _ = struct_name_pending;
                            struct_name_pending = false;
                            let fields: Vec<usize> =
                                ops.iter().skip(1).map(|&v| v as usize).collect();
                            types.push(LlvmType::Struct(fields));
                        }
                        TYPE_CODE_FUNCTION => {
                            if ops.len() < 2 {
                                return Err(ShaderBridgeError::Malformed(
                                    "truncated function type record",
                                ));
                            }
                            let vararg = ops[0] != 0;
                            let ret = ops[1] as usize;
                            let params = ops.iter().skip(2).map(|&v| v as usize).collect();
                            types.push(LlvmType::Function {
                                ret,
                                params,
                                vararg,
                            });
                        }
                        _ => types.push(LlvmType::Opaque),
                    },
                    CONSTANTS_BLOCK_ID => {
                        if code == CST_CODE_SETTYPE {
                            cur_const_ty = ops.first().copied().unwrap_or(0) as usize;
                        } else {
                            let c = match code {
                                CST_CODE_NULL => LlvmConst::Null(cur_const_ty),
                                CST_CODE_UNDEF => LlvmConst::Undef(cur_const_ty),
                                CST_CODE_INTEGER => {
                                    let v = decode_sign_rotated(ops.first().copied().unwrap_or(0));
                                    LlvmConst::Int(cur_const_ty, v)
                                }
                                CST_CODE_WIDE_INTEGER => {
                                    // DXC emits <= 64-bit integer constants via CST_CODE_INTEGER.
                                    // Accepting 1-word <= 64-bit CST_CODE_WIDE_INTEGER here is
                                    // defensive LLVM bitcode reader parity (matching LLVM's
                                    // per-word decodeSignRotatedValue); wider/multi-word records
                                    // stay explicitly refused.
                                    if ops.is_empty() {
                                        return Err(ShaderBridgeError::Malformed(
                                            "truncated DXIL WIDE_INTEGER constant",
                                        ));
                                    } else if ops.len() == 1
                                        && matches!(
                                            types.get(cur_const_ty),
                                            Some(LlvmType::Integer(w)) if *w <= 64
                                        )
                                    {
                                        LlvmConst::Int(cur_const_ty, decode_sign_rotated(ops[0]))
                                    } else if let Some(issues) = audit.as_deref_mut() {
                                        issues.push(DxilAuditIssue::UnsupportedConstRecord {
                                            code,
                                            reason: "unsupported wide integer constant in DXIL",
                                        });
                                        LlvmConst::Undef(cur_const_ty)
                                    } else {
                                        return Err(ShaderBridgeError::UnsupportedDxil(
                                            "unsupported wide integer constant in DXIL",
                                        ));
                                    }
                                }
                                CST_CODE_FLOAT => {
                                    let raw = ops.first().copied().unwrap_or(0);
                                    let bits = if matches!(
                                        types.get(cur_const_ty),
                                        Some(LlvmType::Half)
                                    ) {
                                        f16_bits_to_f32_bits(raw as u16)
                                    } else {
                                        raw as u32
                                    };
                                    LlvmConst::Float(bits)
                                }
                                CST_CODE_AGGREGATE => {
                                    LlvmConst::Aggregate(ops.iter().map(|&v| v as usize).collect())
                                }
                                CST_CODE_DATA => LlvmConst::Data(ops.clone()),
                                CST_CODE_CE_GEP | CST_CODE_CE_INBOUNDS_GEP => {
                                    // Format: [pointee_ty?, ptr_ty, ptr_val, idx0_ty, idx0_val, ...]
                                    let pair_start = if ops.len() % 2 == 1 { 1 } else { 0 };
                                    let ptr =
                                        ops.get(pair_start + 1).copied().unwrap_or(0) as usize;
                                    let mut indices = Vec::new();
                                    let mut k = pair_start + 2;
                                    while k + 1 < ops.len() {
                                        indices.push(ops[k + 1] as usize);
                                        k += 2;
                                    }
                                    LlvmConst::CeGep { ptr, indices }
                                }
                                _ => LlvmConst::Undef(cur_const_ty),
                            };
                            if let Some(f) = active_func.as_mut() {
                                let vid = func_next_val;
                                func_next_val += 1;
                                f.val_types.push(cur_const_ty);
                                f.consts.insert(vid, c);
                            } else {
                                if module_values_frozen {
                                    return Err(ShaderBridgeError::Malformed(
                                        "module-level value after function block",
                                    ));
                                }
                                let vid = global_val_types.len();
                                global_val_types.push(cur_const_ty);
                                global_consts.insert(vid, c);
                            }
                        }
                    }
                    VALUE_SYMTAB_BLOCK_ID => {
                        let module_scope =
                            stack.len() >= 2 && stack[stack.len() - 2].block_id == MODULE_BLOCK_ID;
                        match code {
                            VST_CODE_ENTRY => {
                                if ops.len() < 2 {
                                    return Err(ShaderBridgeError::Malformed(
                                        "truncated VALUE_SYMTAB entry",
                                    ));
                                }
                                if module_scope {
                                    let vid = ops[0] as usize;
                                    let bytes: Vec<u8> =
                                        ops[1..].iter().map(|&b| b as u8).collect();
                                    let name = String::from_utf8_lossy(&bytes).into_owned();
                                    value_names.insert(vid, name);
                                }
                            }
                            VST_CODE_BBENTRY => {}
                            _ => {}
                        }
                    }
                    METADATA_BLOCK_ID => match code {
                        METADATA_STRING => {
                            let bytes: Vec<u8> = ops.iter().map(|&b| b as u8).collect();
                            let s = String::from_utf8_lossy(&bytes).into_owned();
                            metadata_items.push(MetadataItem::String(s));
                        }
                        METADATA_VALUE => {
                            let val = ops.get(1).copied().unwrap_or(0) as usize;
                            metadata_items.push(MetadataItem::Value(val));
                        }
                        METADATA_NODE | METADATA_DISTINCT_NODE => {
                            let elems = ops
                                .iter()
                                .map(|&v| if v == 0 { None } else { Some((v - 1) as usize) })
                                .collect();
                            metadata_items.push(MetadataItem::Node(elems));
                        }
                        METADATA_NAME => {
                            let bytes: Vec<u8> = ops.iter().map(|&b| b as u8).collect();
                            pending_md_name = Some(String::from_utf8_lossy(&bytes).into_owned());
                        }
                        METADATA_NAMED_NODE => {
                            if let Some(name) = pending_md_name.take() {
                                let ids = ops.iter().map(|&v| v as usize).collect();
                                named_metadata.insert(name, ids);
                            }
                        }
                        _ => {}
                    },
                    FUNCTION_BLOCK_ID => {
                        let decode_rel =
                            |enc: u64, next_id: usize| -> Result<usize, ShaderBridgeError> {
                                let enc_u32 = u32::try_from(enc).map_err(|_| {
                                    ShaderBridgeError::Malformed(
                                        "DXIL relative value ID exceeds u32 range",
                                    )
                                })?;
                                let next_u32 = u32::try_from(next_id).map_err(|_| {
                                    ShaderBridgeError::Malformed(
                                        "DXIL value table index exceeds u32 range",
                                    )
                                })?;
                                Ok(next_u32.wrapping_sub(enc_u32) as usize)
                            };
                        let require_func =
                            |active: &mut Option<LlvmFunction>| -> Result<(), ShaderBridgeError> {
                                if active.is_none() {
                                    return Err(ShaderBridgeError::Malformed(
                                        "DXIL instruction outside function block",
                                    ));
                                }
                                Ok(())
                            };
                        match code {
                            FUNC_CODE_DECLAREBLOCKS => {
                                require_func(&mut active_func)?;
                                if ops.is_empty() {
                                    return Err(ShaderBridgeError::Malformed(
                                        "truncated DECLAREBLOCKS record",
                                    ));
                                }
                                let n = (ops[0] as usize).min(65536);
                                if let Some(f) = active_func.as_mut()
                                    && f.blocks.len() < n
                                {
                                    f.blocks.resize_with(n, Vec::new);
                                }
                            }
                            FUNC_CODE_INST_BINOP => {
                                require_func(&mut active_func)?;
                                let mut slot = 0usize;
                                let (lhs, ty) = {
                                    let f = active_func.as_ref().ok_or(
                                        ShaderBridgeError::Malformed(
                                            "DXIL instruction outside function block",
                                        ),
                                    )?;
                                    parse_value_type_pair(
                                        &ops,
                                        &mut slot,
                                        func_next_val,
                                        &f.val_types,
                                        &types,
                                        "truncated DXIL BINOP record",
                                        "invalid DXIL BINOP forward type",
                                        "invalid DXIL BINOP operand",
                                    )?
                                };
                                if ops.len() < slot + 2 {
                                    return Err(ShaderBridgeError::Malformed(
                                        "truncated DXIL BINOP record",
                                    ));
                                }
                                let rhs = decode_rel(ops[slot], func_next_val)?;
                                let opcode = ops[slot + 1];
                                if lhs >= func_next_val {
                                    pending_fwd_vals
                                        .push((lhs, "DXIL BINOP operand value out of bounds"));
                                }
                                if rhs >= func_next_val {
                                    pending_fwd_vals
                                        .push((rhs, "DXIL BINOP operand value out of bounds"));
                                }
                                let f =
                                    active_func.as_mut().ok_or(ShaderBridgeError::Malformed(
                                        "DXIL instruction outside function block",
                                    ))?;
                                let res_id = func_next_val;
                                func_next_val += 1;
                                f.val_types.push(ty);
                                f.push_inst(
                                    LlvmInst::BinOp {
                                        res_id,
                                        ty,
                                        lhs,
                                        rhs,
                                        opcode,
                                    },
                                    false,
                                );
                            }
                            FUNC_CODE_INST_CAST => {
                                require_func(&mut active_func)?;
                                let mut slot = 0usize;
                                let (val, _src_ty) = {
                                    let f = active_func.as_ref().ok_or(
                                        ShaderBridgeError::Malformed(
                                            "DXIL instruction outside function block",
                                        ),
                                    )?;
                                    parse_value_type_pair(
                                        &ops,
                                        &mut slot,
                                        func_next_val,
                                        &f.val_types,
                                        &types,
                                        "truncated DXIL CAST record",
                                        "invalid DXIL CAST forward type",
                                        "invalid DXIL CAST operand",
                                    )?
                                };
                                if ops.len() < slot + 2 {
                                    return Err(ShaderBridgeError::Malformed(
                                        "truncated DXIL CAST record",
                                    ));
                                }
                                let ty = usize::try_from(ops[slot]).map_err(|_| {
                                    ShaderBridgeError::Malformed(
                                        "invalid DXIL CAST destination type",
                                    )
                                })?;
                                let opcode = ops[slot + 1];
                                if val >= func_next_val {
                                    pending_fwd_vals
                                        .push((val, "DXIL CAST operand value out of bounds"));
                                }
                                let f =
                                    active_func.as_mut().ok_or(ShaderBridgeError::Malformed(
                                        "DXIL instruction outside function block",
                                    ))?;
                                let res_id = func_next_val;
                                func_next_val += 1;
                                f.val_types.push(ty);
                                f.push_inst(
                                    LlvmInst::Cast {
                                        res_id,
                                        ty,
                                        val,
                                        opcode,
                                    },
                                    false,
                                );
                            }
                            FUNC_CODE_INST_CMP2 => {
                                require_func(&mut active_func)?;
                                let mut slot = 0usize;
                                let (lhs, _lhs_ty) = {
                                    let f = active_func.as_ref().ok_or(
                                        ShaderBridgeError::Malformed(
                                            "DXIL instruction outside function block",
                                        ),
                                    )?;
                                    parse_value_type_pair(
                                        &ops,
                                        &mut slot,
                                        func_next_val,
                                        &f.val_types,
                                        &types,
                                        "truncated DXIL CMP record",
                                        "invalid DXIL CMP forward type",
                                        "invalid DXIL CMP operand",
                                    )?
                                };
                                if ops.len() < slot + 2 {
                                    return Err(ShaderBridgeError::Malformed(
                                        "truncated DXIL CMP record",
                                    ));
                                }
                                let rhs = decode_rel(ops[slot], func_next_val)?;
                                let pred = ops[slot + 1];
                                if lhs >= func_next_val {
                                    pending_fwd_vals
                                        .push((lhs, "DXIL CMP operand value out of bounds"));
                                }
                                if rhs >= func_next_val {
                                    pending_fwd_vals
                                        .push((rhs, "DXIL CMP operand value out of bounds"));
                                }
                                let ty_i1 = types
                                    .iter()
                                    .position(|t| matches!(t, LlvmType::Integer(1)))
                                    .unwrap_or(0);
                                let f =
                                    active_func.as_mut().ok_or(ShaderBridgeError::Malformed(
                                        "DXIL instruction outside function block",
                                    ))?;
                                let res_id = func_next_val;
                                func_next_val += 1;
                                f.val_types.push(ty_i1);
                                f.push_inst(
                                    LlvmInst::Cmp {
                                        res_id,
                                        lhs,
                                        rhs,
                                        pred,
                                    },
                                    false,
                                );
                            }
                            FUNC_CODE_INST_VSELECT => {
                                require_func(&mut active_func)?;
                                let mut slot = 0usize;
                                let (t_val, ty) = {
                                    let f = active_func.as_ref().ok_or(
                                        ShaderBridgeError::Malformed(
                                            "DXIL instruction outside function block",
                                        ),
                                    )?;
                                    parse_value_type_pair(
                                        &ops,
                                        &mut slot,
                                        func_next_val,
                                        &f.val_types,
                                        &types,
                                        "truncated DXIL SELECT record",
                                        "invalid DXIL SELECT forward type",
                                        "invalid DXIL SELECT operand",
                                    )?
                                };
                                let f_val_enc = *ops.get(slot).ok_or(
                                    ShaderBridgeError::Malformed("truncated DXIL SELECT record"),
                                )?;
                                slot += 1;
                                let f_val = decode_rel(f_val_enc, func_next_val)?;
                                let (cond, _cond_ty) = {
                                    let f = active_func.as_ref().ok_or(
                                        ShaderBridgeError::Malformed(
                                            "DXIL instruction outside function block",
                                        ),
                                    )?;
                                    parse_value_type_pair(
                                        &ops,
                                        &mut slot,
                                        func_next_val,
                                        &f.val_types,
                                        &types,
                                        "truncated DXIL SELECT record",
                                        "invalid DXIL SELECT condition forward type",
                                        "invalid DXIL SELECT condition operand",
                                    )?
                                };
                                if t_val >= func_next_val {
                                    pending_fwd_vals
                                        .push((t_val, "DXIL SELECT operand value out of bounds"));
                                }
                                if f_val >= func_next_val {
                                    pending_fwd_vals
                                        .push((f_val, "DXIL SELECT operand value out of bounds"));
                                }
                                if cond >= func_next_val {
                                    pending_fwd_vals
                                        .push((cond, "DXIL SELECT condition value out of bounds"));
                                }
                                let f =
                                    active_func.as_mut().ok_or(ShaderBridgeError::Malformed(
                                        "DXIL instruction outside function block",
                                    ))?;
                                let res_id = func_next_val;
                                func_next_val += 1;
                                f.val_types.push(ty);
                                f.push_inst(
                                    LlvmInst::Select {
                                        res_id,
                                        ty,
                                        cond,
                                        t_val,
                                        f_val,
                                    },
                                    false,
                                );
                            }
                            FUNC_CODE_INST_EXTRACTVAL => {
                                require_func(&mut active_func)?;
                                let mut slot = 0usize;
                                let (agg, agg_ty) = {
                                    let f = active_func.as_ref().ok_or(
                                        ShaderBridgeError::Malformed(
                                            "DXIL instruction outside function block",
                                        ),
                                    )?;
                                    let res = parse_value_type_pair(
                                        &ops,
                                        &mut slot,
                                        func_next_val,
                                        &f.val_types,
                                        &types,
                                        "truncated DXIL EXTRACTVAL record",
                                        "invalid DXIL EXTRACTVAL forward type",
                                        "invalid DXIL EXTRACTVAL operand",
                                    );
                                    match res {
                                        Ok(pair) => pair,
                                        Err(e)
                                            if audit.is_some()
                                                && ops.first().is_some_and(|&raw| {
                                                    decode_rel(raw, func_next_val).is_ok_and(
                                                        |vid| audit_tainted_vals.contains(&vid),
                                                    )
                                                }) =>
                                        {
                                            let f = active_func.as_mut().ok_or(
                                                ShaderBridgeError::Malformed(
                                                    "DXIL instruction outside function block",
                                                ),
                                            )?;
                                            let res_id = func_next_val;
                                            func_next_val += 1;
                                            f.val_types.push(0);
                                            audit_tainted_vals.insert(res_id);
                                            f.push_inst(
                                                LlvmInst::AuditPlaceholder {
                                                    res_id: Some(res_id),
                                                },
                                                false,
                                            );
                                            let _ = e;
                                            continue;
                                        }
                                        Err(e) => return Err(e),
                                    }
                                };
                                let raw_indices = &ops[slot..];
                                if raw_indices.is_empty() {
                                    return Err(ShaderBridgeError::Malformed(
                                        "truncated DXIL EXTRACTVAL record",
                                    ));
                                }
                                if audit.is_some() && audit_tainted_vals.contains(&agg) {
                                    let f = active_func.as_mut().ok_or(
                                        ShaderBridgeError::Malformed(
                                            "DXIL instruction outside function block",
                                        ),
                                    )?;
                                    let res_id = func_next_val;
                                    func_next_val += 1;
                                    f.val_types.push(0);
                                    audit_tainted_vals.insert(res_id);
                                    f.push_inst(
                                        LlvmInst::AuditPlaceholder {
                                            res_id: Some(res_id),
                                        },
                                        false,
                                    );
                                    continue;
                                }
                                if raw_indices.len() > MAX_AGGREGATE_DEPTH {
                                    if let Some(issues) = audit.as_deref_mut() {
                                        let function_index = active_func_idx.unwrap_or(0);
                                        let (function_name, block_index) = {
                                            let f = active_func.as_mut().ok_or(
                                                ShaderBridgeError::Malformed(
                                                    "DXIL instruction outside function block",
                                                ),
                                            )?;
                                            let name = f
                                                .name
                                                .clone()
                                                .or_else(|| value_names.get(&f.val_id).cloned());
                                            let bb = f.cur_bb;
                                            let res_id = func_next_val;
                                            func_next_val += 1;
                                            f.val_types.push(0);
                                            audit_tainted_vals.insert(res_id);
                                            f.push_inst(
                                                LlvmInst::AuditPlaceholder {
                                                    res_id: Some(res_id),
                                                },
                                                false,
                                            );
                                            (name, bb)
                                        };
                                        issues.push(DxilAuditIssue::UnsupportedAggregateOp {
                                            code,
                                            reason: "aggregate nesting depth exceeded in DXIL",
                                            function_index,
                                            function_name,
                                            block_index,
                                        });
                                        continue;
                                    }
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "aggregate nesting depth exceeded in DXIL",
                                    ));
                                }
                                let mut indices = Vec::with_capacity(raw_indices.len());
                                for &raw in raw_indices {
                                    indices.push(usize::try_from(raw).map_err(|_| {
                                        ShaderBridgeError::Malformed(
                                            "invalid DXIL EXTRACTVAL operand",
                                        )
                                    })?);
                                }
                                let elem_ty = match resolve_aggregate_index_path(
                                    &types, agg_ty, &indices, false,
                                ) {
                                    Ok(t) => t,
                                    Err(ShaderBridgeError::UnsupportedDxil(reason))
                                        if audit.is_some() =>
                                    {
                                        let function_index = active_func_idx.unwrap_or(0);
                                        let (function_name, block_index) = {
                                            let f = active_func.as_mut().ok_or(
                                                ShaderBridgeError::Malformed(
                                                    "DXIL instruction outside function block",
                                                ),
                                            )?;
                                            let name = f
                                                .name
                                                .clone()
                                                .or_else(|| value_names.get(&f.val_id).cloned());
                                            let bb = f.cur_bb;
                                            let res_id = func_next_val;
                                            func_next_val += 1;
                                            f.val_types.push(0);
                                            audit_tainted_vals.insert(res_id);
                                            f.push_inst(
                                                LlvmInst::AuditPlaceholder {
                                                    res_id: Some(res_id),
                                                },
                                                false,
                                            );
                                            (name, bb)
                                        };
                                        if let Some(issues) = audit.as_deref_mut() {
                                            issues.push(DxilAuditIssue::UnsupportedAggregateOp {
                                                code,
                                                reason,
                                                function_index,
                                                function_name,
                                                block_index,
                                            });
                                        }
                                        continue;
                                    }
                                    Err(e) => return Err(e),
                                };
                                let f =
                                    active_func.as_mut().ok_or(ShaderBridgeError::Malformed(
                                        "DXIL instruction outside function block",
                                    ))?;
                                let res_id = func_next_val;
                                func_next_val += 1;
                                f.val_types.push(elem_ty);
                                f.push_inst(
                                    LlvmInst::ExtractVal {
                                        res_id,
                                        agg,
                                        indices,
                                    },
                                    false,
                                );
                            }
                            FUNC_CODE_INST_INSERTVAL => {
                                require_func(&mut active_func)?;
                                let mut slot = 0usize;
                                let (agg, agg_ty, val, val_ty) = {
                                    let f = active_func.as_ref().ok_or(
                                        ShaderBridgeError::Malformed(
                                            "DXIL instruction outside function block",
                                        ),
                                    )?;
                                    let agg_pair = parse_value_type_pair(
                                        &ops,
                                        &mut slot,
                                        func_next_val,
                                        &f.val_types,
                                        &types,
                                        "truncated DXIL INSERTVAL record",
                                        "invalid DXIL INSERTVAL forward type",
                                        "invalid DXIL INSERTVAL operand",
                                    );
                                    let agg_val = ops
                                        .first()
                                        .and_then(|&r| decode_rel(r, func_next_val).ok());
                                    let (agg, agg_ty) = match agg_pair {
                                        Ok(pair) => pair,
                                        Err(_)
                                            if audit.is_some()
                                                && agg_val.is_some_and(|v| {
                                                    audit_tainted_vals.contains(&v)
                                                }) =>
                                        {
                                            let f = active_func.as_mut().ok_or(
                                                ShaderBridgeError::Malformed(
                                                    "DXIL instruction outside function block",
                                                ),
                                            )?;
                                            let res_id = func_next_val;
                                            func_next_val += 1;
                                            f.val_types.push(0);
                                            audit_tainted_vals.insert(res_id);
                                            f.push_inst(
                                                LlvmInst::AuditPlaceholder {
                                                    res_id: Some(res_id),
                                                },
                                                false,
                                            );
                                            continue;
                                        }
                                        Err(e) => return Err(e),
                                    };
                                    let val_slot_start = slot;
                                    let val_pair = parse_value_type_pair(
                                        &ops,
                                        &mut slot,
                                        func_next_val,
                                        &f.val_types,
                                        &types,
                                        "truncated DXIL INSERTVAL record",
                                        "invalid DXIL INSERTVAL forward type",
                                        "invalid DXIL INSERTVAL operand",
                                    );
                                    let (val, val_ty) = match val_pair {
                                        Ok(pair) => pair,
                                        Err(_)
                                            if audit.is_some()
                                                && ops.get(val_slot_start).is_some_and(|&r| {
                                                    decode_rel(r, func_next_val).is_ok_and(|v| {
                                                        audit_tainted_vals.contains(&v)
                                                    })
                                                }) =>
                                        {
                                            let f = active_func.as_mut().ok_or(
                                                ShaderBridgeError::Malformed(
                                                    "DXIL instruction outside function block",
                                                ),
                                            )?;
                                            let res_id = func_next_val;
                                            func_next_val += 1;
                                            f.val_types.push(agg_ty);
                                            audit_tainted_vals.insert(res_id);
                                            f.push_inst(
                                                LlvmInst::AuditPlaceholder {
                                                    res_id: Some(res_id),
                                                },
                                                false,
                                            );
                                            continue;
                                        }
                                        Err(e) => return Err(e),
                                    };
                                    (agg, agg_ty, val, val_ty)
                                };
                                let raw_indices = &ops[slot..];
                                if raw_indices.is_empty() {
                                    return Err(ShaderBridgeError::Malformed(
                                        "truncated DXIL INSERTVAL record",
                                    ));
                                }
                                if audit.is_some()
                                    && (audit_tainted_vals.contains(&agg)
                                        || audit_tainted_vals.contains(&val))
                                {
                                    let f = active_func.as_mut().ok_or(
                                        ShaderBridgeError::Malformed(
                                            "DXIL instruction outside function block",
                                        ),
                                    )?;
                                    let res_id = func_next_val;
                                    func_next_val += 1;
                                    f.val_types.push(agg_ty);
                                    audit_tainted_vals.insert(res_id);
                                    f.push_inst(
                                        LlvmInst::AuditPlaceholder {
                                            res_id: Some(res_id),
                                        },
                                        false,
                                    );
                                    continue;
                                }
                                if raw_indices.len() > MAX_AGGREGATE_DEPTH {
                                    if let Some(issues) = audit.as_deref_mut() {
                                        let function_index = active_func_idx.unwrap_or(0);
                                        let (function_name, block_index) = {
                                            let f = active_func.as_mut().ok_or(
                                                ShaderBridgeError::Malformed(
                                                    "DXIL instruction outside function block",
                                                ),
                                            )?;
                                            let name = f
                                                .name
                                                .clone()
                                                .or_else(|| value_names.get(&f.val_id).cloned());
                                            let bb = f.cur_bb;
                                            let res_id = func_next_val;
                                            func_next_val += 1;
                                            f.val_types.push(agg_ty);
                                            audit_tainted_vals.insert(res_id);
                                            f.push_inst(
                                                LlvmInst::AuditPlaceholder {
                                                    res_id: Some(res_id),
                                                },
                                                false,
                                            );
                                            (name, bb)
                                        };
                                        issues.push(DxilAuditIssue::UnsupportedAggregateOp {
                                            code,
                                            reason: "aggregate nesting depth exceeded in DXIL",
                                            function_index,
                                            function_name,
                                            block_index,
                                        });
                                        continue;
                                    }
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "aggregate nesting depth exceeded in DXIL",
                                    ));
                                }
                                let mut indices = Vec::with_capacity(raw_indices.len());
                                for &raw in raw_indices {
                                    indices.push(usize::try_from(raw).map_err(|_| {
                                        ShaderBridgeError::Malformed(
                                            "invalid DXIL INSERTVAL operand",
                                        )
                                    })?);
                                }
                                let target_ty = match resolve_aggregate_index_path(
                                    &types, agg_ty, &indices, true,
                                ) {
                                    Ok(t) => t,
                                    Err(ShaderBridgeError::UnsupportedDxil(reason))
                                        if audit.is_some() =>
                                    {
                                        let function_index = active_func_idx.unwrap_or(0);
                                        let (function_name, block_index) = {
                                            let f = active_func.as_mut().ok_or(
                                                ShaderBridgeError::Malformed(
                                                    "DXIL instruction outside function block",
                                                ),
                                            )?;
                                            let name = f
                                                .name
                                                .clone()
                                                .or_else(|| value_names.get(&f.val_id).cloned());
                                            let bb = f.cur_bb;
                                            let res_id = func_next_val;
                                            func_next_val += 1;
                                            f.val_types.push(agg_ty);
                                            audit_tainted_vals.insert(res_id);
                                            f.push_inst(
                                                LlvmInst::AuditPlaceholder {
                                                    res_id: Some(res_id),
                                                },
                                                false,
                                            );
                                            (name, bb)
                                        };
                                        if let Some(issues) = audit.as_deref_mut() {
                                            issues.push(DxilAuditIssue::UnsupportedAggregateOp {
                                                code,
                                                reason,
                                                function_index,
                                                function_name,
                                                block_index,
                                            });
                                        }
                                        continue;
                                    }
                                    Err(e) => return Err(e),
                                };
                                let tainted = audit.is_some() && (agg_ty == 0 || val_ty == 0);
                                if !tainted
                                    && (matches!(
                                        types.get(target_ty),
                                        Some(
                                            LlvmType::Void
                                                | LlvmType::Label
                                                | LlvmType::Metadata
                                                | LlvmType::Function { .. }
                                        ) | None
                                    ) || !types_compatible_in(&types, val_ty, target_ty))
                                {
                                    return Err(ShaderBridgeError::Malformed(
                                        "DXIL INSERTVAL value type mismatch",
                                    ));
                                }
                                let f =
                                    active_func.as_mut().ok_or(ShaderBridgeError::Malformed(
                                        "DXIL instruction outside function block",
                                    ))?;
                                let res_id = func_next_val;
                                func_next_val += 1;
                                f.val_types.push(agg_ty);
                                f.push_inst(
                                    LlvmInst::InsertVal {
                                        res_id,
                                        agg_ty,
                                        agg,
                                        val,
                                        indices,
                                    },
                                    false,
                                );
                            }
                            FUNC_CODE_INST_GEP => {
                                require_func(&mut active_func)?;
                                if ops.len() < 4 {
                                    return Err(ShaderBridgeError::Malformed(
                                        "truncated DXIL GEP record",
                                    ));
                                }
                                let pointee_ty = usize::try_from(ops[1]).map_err(|_| {
                                    ShaderBridgeError::Malformed("invalid DXIL GEP pointee type")
                                })?;
                                let mut slot = 2usize;
                                let (ptr, indices) = {
                                    let f = active_func.as_ref().ok_or(
                                        ShaderBridgeError::Malformed(
                                            "DXIL instruction outside function block",
                                        ),
                                    )?;
                                    let (ptr, _ptr_ty) = parse_value_type_pair(
                                        &ops,
                                        &mut slot,
                                        func_next_val,
                                        &f.val_types,
                                        &types,
                                        "truncated DXIL GEP record",
                                        "invalid DXIL GEP pointer forward type",
                                        "invalid DXIL GEP pointer operand",
                                    )?;
                                    let mut indices = Vec::new();
                                    while slot < ops.len() {
                                        let (idx, _idx_ty) = parse_value_type_pair(
                                            &ops,
                                            &mut slot,
                                            func_next_val,
                                            &f.val_types,
                                            &types,
                                            "truncated DXIL GEP record",
                                            "invalid DXIL GEP index forward type",
                                            "invalid DXIL GEP index operand",
                                        )?;
                                        indices.push(idx);
                                    }
                                    if indices.is_empty() {
                                        return Err(ShaderBridgeError::Malformed(
                                            "truncated DXIL GEP record",
                                        ));
                                    }
                                    (ptr, indices)
                                };
                                if ptr >= func_next_val {
                                    pending_fwd_vals
                                        .push((ptr, "DXIL GEP pointer value out of bounds"));
                                }
                                for &idx in &indices {
                                    if idx >= func_next_val {
                                        pending_fwd_vals
                                            .push((idx, "DXIL GEP index value out of bounds"));
                                    }
                                }
                                let elem_ty = match types.get(pointee_ty) {
                                    Some(LlvmType::Array(et, _)) | Some(LlvmType::Vector(et)) => {
                                        *et
                                    }
                                    _ => pointee_ty,
                                };
                                let ptr_ty = ensure_ptr_type(&mut types, elem_ty);
                                let f =
                                    active_func.as_mut().ok_or(ShaderBridgeError::Malformed(
                                        "DXIL instruction outside function block",
                                    ))?;
                                let res_id = func_next_val;
                                func_next_val += 1;
                                f.val_types.push(ptr_ty);
                                f.push_inst(
                                    LlvmInst::Gep {
                                        res_id,
                                        ptr,
                                        indices,
                                    },
                                    false,
                                );
                            }
                            FUNC_CODE_INST_LOAD => {
                                require_func(&mut active_func)?;
                                let mut slot = 0usize;
                                let (ptr, ptr_ty) = {
                                    let f = active_func.as_ref().ok_or(
                                        ShaderBridgeError::Malformed(
                                            "DXIL instruction outside function block",
                                        ),
                                    )?;
                                    parse_value_type_pair(
                                        &ops,
                                        &mut slot,
                                        func_next_val,
                                        &f.val_types,
                                        &types,
                                        "truncated DXIL LOAD record",
                                        "invalid DXIL LOAD forward type",
                                        "invalid DXIL LOAD operand",
                                    )?
                                };
                                let remaining = ops.len() - slot;
                                if remaining < 2 {
                                    return Err(ShaderBridgeError::Malformed(
                                        "truncated DXIL LOAD record",
                                    ));
                                }
                                let ty = if remaining >= 3 {
                                    usize::try_from(ops[slot]).map_err(|_| {
                                        ShaderBridgeError::Malformed("invalid DXIL LOAD type")
                                    })?
                                } else {
                                    match types.get(ptr_ty) {
                                        Some(LlvmType::Pointer(inner)) => *inner,
                                        _ => 0,
                                    }
                                };
                                if ptr >= func_next_val {
                                    pending_fwd_vals
                                        .push((ptr, "DXIL LOAD pointer value out of bounds"));
                                }
                                let f =
                                    active_func.as_mut().ok_or(ShaderBridgeError::Malformed(
                                        "DXIL instruction outside function block",
                                    ))?;
                                let res_id = func_next_val;
                                func_next_val += 1;
                                f.val_types.push(ty);
                                f.push_inst(LlvmInst::Load { res_id, ty, ptr }, false);
                            }
                            FUNC_CODE_INST_STORE | FUNC_CODE_INST_STORE_OLD => {
                                require_func(&mut active_func)?;
                                let mut slot = 0usize;
                                let (ptr, val) = {
                                    let f = active_func.as_ref().ok_or(
                                        ShaderBridgeError::Malformed(
                                            "DXIL instruction outside function block",
                                        ),
                                    )?;
                                    let (ptr, _ptr_ty) = parse_value_type_pair(
                                        &ops,
                                        &mut slot,
                                        func_next_val,
                                        &f.val_types,
                                        &types,
                                        "truncated DXIL STORE record",
                                        "invalid DXIL STORE pointer forward type",
                                        "invalid DXIL STORE pointer operand",
                                    )?;
                                    let val = if code == FUNC_CODE_INST_STORE {
                                        let (v, _val_ty) = parse_value_type_pair(
                                            &ops,
                                            &mut slot,
                                            func_next_val,
                                            &f.val_types,
                                            &types,
                                            "truncated DXIL STORE record",
                                            "invalid DXIL STORE value forward type",
                                            "invalid DXIL STORE value operand",
                                        )?;
                                        v
                                    } else {
                                        let enc =
                                            *ops.get(slot).ok_or(ShaderBridgeError::Malformed(
                                                "truncated DXIL STORE record",
                                            ))?;
                                        decode_rel(enc, func_next_val)?
                                    };
                                    (ptr, val)
                                };
                                if ptr >= func_next_val {
                                    pending_fwd_vals
                                        .push((ptr, "DXIL STORE pointer value out of bounds"));
                                }
                                if val >= func_next_val {
                                    pending_fwd_vals.push((val, "DXIL STORE value out of bounds"));
                                }
                                let f =
                                    active_func.as_mut().ok_or(ShaderBridgeError::Malformed(
                                        "DXIL instruction outside function block",
                                    ))?;
                                f.push_inst(LlvmInst::Store { ptr, val }, false);
                            }
                            FUNC_CODE_INST_CALL => {
                                require_func(&mut active_func)?;
                                if ops.len() < 2 {
                                    return Err(ShaderBridgeError::Malformed(
                                        "truncated DXIL call record",
                                    ));
                                }
                                let ccinfo = ops[1];
                                let has_fnty = ((ccinfo >> 15) & 1) != 0;
                                let mut slot = if has_fnty { 3 } else { 2 };
                                if ops.len() <= slot {
                                    return Err(ShaderBridgeError::Malformed(
                                        "truncated DXIL call record",
                                    ));
                                }
                                let fnty = if has_fnty {
                                    let id = ops[2] as usize;
                                    match types.get(id) {
                                        Some(LlvmType::Function { .. }) => Some(id),
                                        _ => {
                                            return Err(ShaderBridgeError::Malformed(
                                                "invalid call function type in DXIL",
                                            ));
                                        }
                                    }
                                } else {
                                    None
                                };
                                let (callee, callee_ptr_ty) = {
                                    let f = active_func.as_ref().ok_or(
                                        ShaderBridgeError::Malformed(
                                            "DXIL instruction outside function block",
                                        ),
                                    )?;
                                    parse_value_type_pair(
                                        &ops,
                                        &mut slot,
                                        func_next_val,
                                        &f.val_types,
                                        &types,
                                        "truncated DXIL call record",
                                        "invalid DXIL call callee forward type",
                                        "invalid DXIL call callee operand",
                                    )?
                                };
                                let fn_ty_id = if let Some(id) = fnty {
                                    id
                                } else {
                                    match types.get(callee_ptr_ty) {
                                        Some(LlvmType::Pointer(inner)) => *inner,
                                        _ => callee_ptr_ty,
                                    }
                                };
                                let ret_ty = match types.get(fn_ty_id) {
                                    Some(LlvmType::Function { ret, .. }) => *ret,
                                    _ => 0,
                                };
                                let mut args = Vec::with_capacity(ops.len() - slot);
                                for &a in &ops[slot..] {
                                    args.push(decode_rel(a, func_next_val)?);
                                }
                                if callee >= func_next_val {
                                    pending_fwd_vals
                                        .push((callee, "DXIL call callee value out of bounds"));
                                }
                                for &arg in &args {
                                    if arg >= func_next_val {
                                        pending_fwd_vals
                                            .push((arg, "DXIL call argument value out of bounds"));
                                    }
                                }
                                let f =
                                    active_func.as_mut().ok_or(ShaderBridgeError::Malformed(
                                        "DXIL instruction outside function block",
                                    ))?;
                                let is_void = matches!(types.get(ret_ty), Some(LlvmType::Void));
                                let res_id = if is_void {
                                    usize::MAX
                                } else {
                                    let id = func_next_val;
                                    func_next_val += 1;
                                    f.val_types.push(ret_ty);
                                    id
                                };
                                f.push_inst(
                                    LlvmInst::Call {
                                        res_id,
                                        ty: ret_ty,
                                        callee,
                                        args,
                                        fnty,
                                    },
                                    false,
                                );
                            }
                            FUNC_CODE_INST_PHI => {
                                require_func(&mut active_func)?;
                                if ops.is_empty() {
                                    return Err(ShaderBridgeError::Malformed(
                                        "truncated DXIL PHI record",
                                    ));
                                }
                                let ty = ops[0] as usize;
                                let res_id = func_next_val;
                                let mut incoming = Vec::new();
                                let mut i = 1;
                                while i + 1 < ops.len() {
                                    let rel = decode_sign_rotated(ops[i]);
                                    let val_signed = (func_next_val as i128) - (rel as i128);
                                    if val_signed < 0 || val_signed > usize::MAX as i128 {
                                        return Err(ShaderBridgeError::Malformed(
                                            "invalid DXIL PHI value",
                                        ));
                                    }
                                    let val_id = val_signed as usize;
                                    let pred_bb = ops[i + 1] as usize;
                                    incoming.push((val_id, pred_bb));
                                    i += 2;
                                }
                                let f =
                                    active_func.as_mut().ok_or(ShaderBridgeError::Malformed(
                                        "DXIL instruction outside function block",
                                    ))?;
                                func_next_val += 1;
                                f.val_types.push(ty);
                                f.push_inst(
                                    LlvmInst::Phi {
                                        res_id,
                                        ty,
                                        incoming,
                                    },
                                    false,
                                );
                            }
                            FUNC_CODE_INST_BR => {
                                require_func(&mut active_func)?;
                                if ops.is_empty() {
                                    return Err(ShaderBridgeError::Malformed(
                                        "truncated DXIL branch record",
                                    ));
                                }
                                if ops.len() == 1 {
                                    let dest = ops[0] as usize;
                                    if let Some(f) = active_func.as_mut() {
                                        f.push_inst(LlvmInst::Br { dest }, true);
                                    }
                                } else if ops.len() >= 3 {
                                    let true_bb = ops[0] as usize;
                                    let false_bb = ops[1] as usize;
                                    let cond = decode_rel(ops[2], func_next_val)?;
                                    if cond >= func_next_val {
                                        pending_fwd_vals.push((
                                            cond,
                                            "DXIL branch condition value out of bounds",
                                        ));
                                    }
                                    if let Some(f) = active_func.as_mut() {
                                        f.push_inst(
                                            LlvmInst::BrCond {
                                                cond,
                                                true_bb,
                                                false_bb,
                                            },
                                            true,
                                        );
                                    }
                                } else {
                                    return Err(ShaderBridgeError::Malformed(
                                        "truncated DXIL conditional branch record",
                                    ));
                                }
                            }
                            FUNC_CODE_INST_RET => {
                                require_func(&mut active_func)?;
                                if ops.len() == 1 {
                                    return Err(ShaderBridgeError::Malformed(
                                        "truncated DXIL return record",
                                    ));
                                }
                                let ret_val = if ops.is_empty() {
                                    None
                                } else {
                                    let v = decode_rel(ops[1], func_next_val)?;
                                    if v >= func_next_val {
                                        pending_fwd_vals
                                            .push((v, "DXIL return value out of bounds"));
                                    }
                                    Some(v)
                                };
                                if let Some(f) = active_func.as_mut() {
                                    f.push_inst(LlvmInst::Ret(ret_val), true);
                                }
                            }
                            FUNC_CODE_INST_UNREACHABLE => {
                                require_func(&mut active_func)?;
                                if let Some(f) = active_func.as_mut() {
                                    f.push_inst(LlvmInst::Unreachable, true);
                                }
                            }
                            FUNC_CODE_INST_SWITCH => {
                                require_func(&mut active_func)?;
                                let decode_res: Result<
                                    (LlvmInst, Option<(usize, u32)>),
                                    ShaderBridgeError,
                                > = (|| {
                                    // Historical SWITCH_INST_MAGIC case-range header (0x4B5 in bits 16..31).
                                    if !ops.is_empty() && (ops[0] >> 16) == 0x4B5 {
                                        return Err(ShaderBridgeError::UnsupportedDxil(
                                            "switch case-range format is not supported in DXIL",
                                        ));
                                    }
                                    if ops.len() < 3 || (ops.len() - 3) % 2 != 0 {
                                        return Err(ShaderBridgeError::Malformed(
                                            "truncated DXIL switch record",
                                        ));
                                    }
                                    let cond_ty = ops[0] as usize;
                                    let width = match types.get(cond_ty) {
                                        Some(LlvmType::Integer(w)) if (1..=64).contains(w) => *w,
                                        Some(_) => {
                                            return Err(ShaderBridgeError::UnsupportedDxil(
                                                "non-integer switch condition type in DXIL",
                                            ));
                                        }
                                        None => {
                                            return Err(ShaderBridgeError::Malformed(
                                                "DXIL switch condition type out of bounds",
                                            ));
                                        }
                                    };
                                    let f_ref = active_func.as_ref().ok_or(
                                        ShaderBridgeError::Malformed(
                                            "DXIL instruction outside function block",
                                        ),
                                    )?;
                                    let rel_cond = ops[1];
                                    let cond = decode_rel(rel_cond, func_next_val)?;
                                    let pending_cond = if cond < f_ref.val_types.len() {
                                        match f_ref.val_types.get(cond).and_then(|&t| types.get(t))
                                        {
                                            Some(LlvmType::Integer(cw)) if *cw == width => None,
                                            Some(_) => {
                                                return Err(ShaderBridgeError::Malformed(
                                                    "DXIL switch condition type mismatch",
                                                ));
                                            }
                                            None => {
                                                return Err(ShaderBridgeError::Malformed(
                                                    "DXIL switch condition value out of bounds",
                                                ));
                                            }
                                        }
                                    } else {
                                        Some((cond, width))
                                    };
                                    let default_bb = ops[2] as usize;
                                    let num_cases = (ops.len() - 3) / 2;
                                    if num_cases > crate::dxil_cfg::MAX_SWITCH_CASES {
                                        return Err(ShaderBridgeError::UnsupportedDxil(
                                            "switch case count exceeds limit in DXIL",
                                        ));
                                    }
                                    let mask = if width == 64 {
                                        u64::MAX
                                    } else {
                                        (1u64 << width) - 1
                                    };
                                    let mut cases = Vec::with_capacity(num_cases);
                                    let mut seen_lits =
                                        std::collections::HashSet::with_capacity(num_cases);
                                    for k in 0..num_cases {
                                        // ops[3 + 2*k] is an ABSOLUTE value ID (not relative).
                                        let case_val_abs_id = ops[3 + 2 * k] as usize;
                                        let case_bb = ops[3 + 2 * k + 1] as usize;
                                        let c = f_ref
                                            .consts
                                            .get(&case_val_abs_id)
                                            .or_else(|| global_consts.get(&case_val_abs_id))
                                            .ok_or(ShaderBridgeError::Malformed(
                                                "non-constant DXIL switch case value",
                                            ))?;
                                        let (c_ty, raw_bits) = match c {
                                            LlvmConst::Int(ty, v) => (*ty, *v as u64),
                                            LlvmConst::Null(ty) => (*ty, 0u64),
                                            _ => {
                                                return Err(ShaderBridgeError::Malformed(
                                                    "invalid DXIL switch case constant",
                                                ));
                                            }
                                        };
                                        match types.get(c_ty) {
                                            Some(LlvmType::Integer(cw)) if *cw == width => {}
                                            _ => {
                                                return Err(ShaderBridgeError::Malformed(
                                                    "DXIL switch case type mismatch",
                                                ));
                                            }
                                        }
                                        let lit = raw_bits & mask;
                                        if !seen_lits.insert(lit) {
                                            return Err(ShaderBridgeError::Malformed(
                                                "duplicate DXIL switch case literal",
                                            ));
                                        }
                                        cases.push((lit, case_bb));
                                    }
                                    Ok((
                                        LlvmInst::Switch {
                                            cond,
                                            cond_ty,
                                            default_bb,
                                            cases,
                                        },
                                        pending_cond,
                                    ))
                                })();
                                match decode_res {
                                    Ok((inst, pending_cond)) => {
                                        if let Some(pc) = pending_cond {
                                            pending_switch_conds.push(pc);
                                        }
                                        if let Some(f) = active_func.as_mut() {
                                            f.push_inst(inst, true);
                                        }
                                    }
                                    Err(e) => {
                                        if audit.is_some() {
                                            if let Some(f) = active_func.as_mut() {
                                                f.push_inst(
                                                    LlvmInst::UnsupportedTerminator(
                                                        AuditTermKind::Switch,
                                                    ),
                                                    true,
                                                );
                                            }
                                        } else {
                                            return Err(e);
                                        }
                                    }
                                }
                            }
                            FUNC_CODE_DEBUG_LOC | FUNC_CODE_DEBUG_LOC_AGAIN => {}
                            FUNC_CODE_INST_GEP_OLD | FUNC_CODE_INST_INBOUNDS_GEP_OLD => {
                                if let Some(issues) = audit.as_deref_mut() {
                                    require_func(&mut active_func)?;
                                    let function_index = active_func_idx.unwrap_or(0);
                                    let (function_name, block_index) = {
                                        let f = active_func.as_mut().ok_or(
                                            ShaderBridgeError::Malformed(
                                                "DXIL instruction outside function block",
                                            ),
                                        )?;
                                        let name = f
                                            .name
                                            .clone()
                                            .or_else(|| value_names.get(&f.val_id).cloned());
                                        let bb = f.cur_bb;
                                        let res_id = func_next_val;
                                        func_next_val += 1;
                                        f.val_types.push(0);
                                        audit_tainted_vals.insert(res_id);
                                        f.push_inst(
                                            LlvmInst::AuditPlaceholder {
                                                res_id: Some(res_id),
                                            },
                                            false,
                                        );
                                        (name, bb)
                                    };
                                    issues.push(DxilAuditIssue::UnsupportedFuncRecord {
                                        code,
                                        reason: "unsupported GEP record in DXIL",
                                        function_index,
                                        function_name,
                                        block_index,
                                        may_desync_values: false,
                                    });
                                } else {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported GEP record in DXIL",
                                    ));
                                }
                            }
                            FUNC_CODE_INST_SELECT => {
                                if let Some(issues) = audit.as_deref_mut() {
                                    require_func(&mut active_func)?;
                                    let function_index = active_func_idx.unwrap_or(0);
                                    let (function_name, block_index) = {
                                        let f = active_func.as_mut().ok_or(
                                            ShaderBridgeError::Malformed(
                                                "DXIL instruction outside function block",
                                            ),
                                        )?;
                                        let name = f
                                            .name
                                            .clone()
                                            .or_else(|| value_names.get(&f.val_id).cloned());
                                        let bb = f.cur_bb;
                                        let res_id = func_next_val;
                                        func_next_val += 1;
                                        f.val_types.push(0);
                                        audit_tainted_vals.insert(res_id);
                                        f.push_inst(
                                            LlvmInst::AuditPlaceholder {
                                                res_id: Some(res_id),
                                            },
                                            false,
                                        );
                                        (name, bb)
                                    };
                                    issues.push(DxilAuditIssue::UnsupportedFuncRecord {
                                        code,
                                        reason: "unsupported SELECT record in DXIL",
                                        function_index,
                                        function_name,
                                        block_index,
                                        may_desync_values: false,
                                    });
                                } else {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported SELECT record in DXIL",
                                    ));
                                }
                            }
                            FUNC_CODE_INST_EXTRACTELT | FUNC_CODE_INST_INSERTELT => {
                                if let Some(issues) = audit.as_deref_mut() {
                                    require_func(&mut active_func)?;
                                    let function_index = active_func_idx.unwrap_or(0);
                                    let (function_name, block_index) = {
                                        let f = active_func.as_mut().ok_or(
                                            ShaderBridgeError::Malformed(
                                                "DXIL instruction outside function block",
                                            ),
                                        )?;
                                        let name = f
                                            .name
                                            .clone()
                                            .or_else(|| value_names.get(&f.val_id).cloned());
                                        let bb = f.cur_bb;
                                        let res_id = func_next_val;
                                        func_next_val += 1;
                                        f.val_types.push(0);
                                        audit_tainted_vals.insert(res_id);
                                        f.push_inst(
                                            LlvmInst::AuditPlaceholder {
                                                res_id: Some(res_id),
                                            },
                                            false,
                                        );
                                        (name, bb)
                                    };
                                    issues.push(DxilAuditIssue::UnsupportedFuncRecord {
                                        code,
                                        reason: "unsupported vector element record in DXIL",
                                        function_index,
                                        function_name,
                                        block_index,
                                        may_desync_values: false,
                                    });
                                } else {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported vector element record in DXIL",
                                    ));
                                }
                            }
                            FUNC_CODE_INST_SHUFFLEVEC => {
                                if let Some(issues) = audit.as_deref_mut() {
                                    require_func(&mut active_func)?;
                                    let function_index = active_func_idx.unwrap_or(0);
                                    let (function_name, block_index) = {
                                        let f = active_func.as_mut().ok_or(
                                            ShaderBridgeError::Malformed(
                                                "DXIL instruction outside function block",
                                            ),
                                        )?;
                                        let name = f
                                            .name
                                            .clone()
                                            .or_else(|| value_names.get(&f.val_id).cloned());
                                        let bb = f.cur_bb;
                                        let res_id = func_next_val;
                                        func_next_val += 1;
                                        f.val_types.push(0);
                                        audit_tainted_vals.insert(res_id);
                                        f.push_inst(
                                            LlvmInst::AuditPlaceholder {
                                                res_id: Some(res_id),
                                            },
                                            false,
                                        );
                                        (name, bb)
                                    };
                                    issues.push(DxilAuditIssue::UnsupportedFuncRecord {
                                        code,
                                        reason: "unsupported vector shuffle record in DXIL",
                                        function_index,
                                        function_name,
                                        block_index,
                                        may_desync_values: false,
                                    });
                                } else {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported vector shuffle record in DXIL",
                                    ));
                                }
                            }
                            FUNC_CODE_INST_CMP => {
                                if let Some(issues) = audit.as_deref_mut() {
                                    require_func(&mut active_func)?;
                                    let function_index = active_func_idx.unwrap_or(0);
                                    let (function_name, block_index) = {
                                        let f = active_func.as_mut().ok_or(
                                            ShaderBridgeError::Malformed(
                                                "DXIL instruction outside function block",
                                            ),
                                        )?;
                                        let name = f
                                            .name
                                            .clone()
                                            .or_else(|| value_names.get(&f.val_id).cloned());
                                        let bb = f.cur_bb;
                                        let res_id = func_next_val;
                                        func_next_val += 1;
                                        f.val_types.push(0);
                                        audit_tainted_vals.insert(res_id);
                                        f.push_inst(
                                            LlvmInst::AuditPlaceholder {
                                                res_id: Some(res_id),
                                            },
                                            false,
                                        );
                                        (name, bb)
                                    };
                                    issues.push(DxilAuditIssue::UnsupportedFuncRecord {
                                        code,
                                        reason: "unsupported CMP record in DXIL",
                                        function_index,
                                        function_name,
                                        block_index,
                                        may_desync_values: false,
                                    });
                                } else {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported CMP record in DXIL",
                                    ));
                                }
                            }
                            FUNC_CODE_INST_INVOKE => {
                                if let Some(issues) = audit.as_deref_mut() {
                                    require_func(&mut active_func)?;
                                    let function_index = active_func_idx.unwrap_or(0);
                                    let (function_name, block_index, may_desync) = {
                                        let f = active_func.as_mut().ok_or(
                                            ShaderBridgeError::Malformed(
                                                "DXIL instruction outside function block",
                                            ),
                                        )?;
                                        let name = f
                                            .name
                                            .clone()
                                            .or_else(|| value_names.get(&f.val_id).cloned());
                                        let bb = f.cur_bb;
                                        // Best-effort decode ccinfo/fnty/callee return type.
                                        let ccinfo = ops.get(1).copied().unwrap_or(0);
                                        let has_fnty = ((ccinfo >> 15) & 1) != 0;
                                        let callee_pos = if has_fnty { 3 } else { 2 };
                                        let fn_ty_id = if has_fnty {
                                            ops.get(2).copied().map(|v| v as usize)
                                        } else {
                                            ops.get(callee_pos).copied().and_then(|c| {
                                                let callee = decode_rel(c, func_next_val).ok()?;
                                                let ptr_ty =
                                                    f.val_types.get(callee).copied().unwrap_or(0);
                                                match types.get(ptr_ty) {
                                                    Some(LlvmType::Pointer(inner)) => Some(*inner),
                                                    _ => Some(ptr_ty),
                                                }
                                            })
                                        };
                                        let resolved_fn_ty = fn_ty_id.filter(|&id| {
                                            matches!(types.get(id), Some(LlvmType::Function { .. }))
                                        });
                                        let may_desync = resolved_fn_ty.is_none();
                                        let ret_ty = resolved_fn_ty
                                            .and_then(|id| match types.get(id) {
                                                Some(LlvmType::Function { ret, .. }) => Some(*ret),
                                                _ => None,
                                            })
                                            .unwrap_or(0);
                                        let is_void =
                                            matches!(types.get(ret_ty), Some(LlvmType::Void));
                                        if !is_void {
                                            let res_id = func_next_val;
                                            func_next_val += 1;
                                            f.val_types.push(ret_ty);
                                            if may_desync {
                                                audit_tainted_vals.insert(res_id);
                                            }
                                        }
                                        f.push_inst(
                                            LlvmInst::UnsupportedTerminator(AuditTermKind::Invoke),
                                            true,
                                        );
                                        (name, bb, may_desync)
                                    };
                                    issues.push(DxilAuditIssue::UnsupportedTerminator {
                                        code,
                                        reason: "unsupported INVOKE record in DXIL",
                                        function_index,
                                        function_name,
                                        block_index,
                                        may_desync_values: may_desync,
                                    });
                                } else {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported INVOKE record in DXIL",
                                    ));
                                }
                            }
                            FUNC_CODE_INST_ALLOCA => {
                                require_func(&mut active_func)?;
                                if ops.len() < 4 {
                                    return Err(ShaderBridgeError::Malformed(
                                        "truncated DXIL ALLOCA record",
                                    ));
                                }
                                if ops.len() > 4 {
                                    return Err(ShaderBridgeError::Malformed(
                                        "invalid DXIL ALLOCA record",
                                    ));
                                }
                                let inst_ty_id = usize::try_from(ops[0]).map_err(|_| {
                                    ShaderBridgeError::Malformed("invalid DXIL ALLOCA type")
                                })?;
                                let size_ty_id = usize::try_from(ops[1]).map_err(|_| {
                                    ShaderBridgeError::Malformed("invalid DXIL ALLOCA size type")
                                })?;
                                // LLVM 3.7 ALLOCA encodes Record[2] as an absolute value ID, not relative.
                                let size_val_id = match usize::try_from(ops[2]) {
                                    Ok(v) => v,
                                    Err(_) if audit.is_some() => {
                                        let function_index = active_func_idx.unwrap_or(0);
                                        let (function_name, block_index) = {
                                            let f = active_func.as_mut().ok_or(
                                                ShaderBridgeError::Malformed(
                                                    "DXIL instruction outside function block",
                                                ),
                                            )?;
                                            let name = f
                                                .name
                                                .clone()
                                                .or_else(|| value_names.get(&f.val_id).cloned());
                                            let bb = f.cur_bb;
                                            let res_id = func_next_val;
                                            func_next_val += 1;
                                            f.val_types.push(0);
                                            audit_tainted_vals.insert(res_id);
                                            f.push_inst(
                                                LlvmInst::AuditPlaceholder {
                                                    res_id: Some(res_id),
                                                },
                                                false,
                                            );
                                            (name, bb)
                                        };
                                        if let Some(issues) = audit.as_deref_mut() {
                                            issues.push(DxilAuditIssue::UnsupportedAlloca {
                                                reason: "dynamic or non-unit ALLOCA count in DXIL",
                                                function_index,
                                                function_name,
                                                block_index,
                                            });
                                        }
                                        continue;
                                    }
                                    Err(_) => {
                                        return Err(ShaderBridgeError::UnsupportedDxil(
                                            "dynamic or non-unit ALLOCA count in DXIL",
                                        ));
                                    }
                                };
                                let align_field = ops[3];
                                if types.get(inst_ty_id).is_none() {
                                    return Err(ShaderBridgeError::Malformed(
                                        "invalid DXIL ALLOCA type",
                                    ));
                                }
                                if !matches!(types.get(size_ty_id), Some(LlvmType::Integer(_))) {
                                    return Err(ShaderBridgeError::Malformed(
                                        "invalid DXIL ALLOCA size type",
                                    ));
                                }
                                let bad_flags = (align_field
                                    & (ALLOCA_INALLOCA_BIT | ALLOCA_RESERVED_BIT7))
                                    != 0
                                    || (align_field & !0xFF) != 0;
                                if bad_flags {
                                    if let Some(issues) = audit.as_deref_mut() {
                                        let function_index = active_func_idx.unwrap_or(0);
                                        let explicit_type =
                                            (align_field & ALLOCA_EXPLICIT_TY_BIT) != 0;
                                        let ptr_ty = if explicit_type {
                                            ensure_ptr_type(&mut types, inst_ty_id)
                                        } else {
                                            inst_ty_id
                                        };
                                        let (function_name, block_index) = {
                                            let f = active_func.as_mut().ok_or(
                                                ShaderBridgeError::Malformed(
                                                    "DXIL instruction outside function block",
                                                ),
                                            )?;
                                            let name = f
                                                .name
                                                .clone()
                                                .or_else(|| value_names.get(&f.val_id).cloned());
                                            let bb = f.cur_bb;
                                            let res_id = func_next_val;
                                            func_next_val += 1;
                                            f.val_types.push(ptr_ty);
                                            audit_tainted_vals.insert(res_id);
                                            f.push_inst(
                                                LlvmInst::AuditPlaceholder {
                                                    res_id: Some(res_id),
                                                },
                                                false,
                                            );
                                            (name, bb)
                                        };
                                        issues.push(DxilAuditIssue::UnsupportedAlloca {
                                            reason: "unsupported ALLOCA flags in DXIL",
                                            function_index,
                                            function_name,
                                            block_index,
                                        });
                                        continue;
                                    }
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported ALLOCA flags in DXIL",
                                    ));
                                }
                                let _align_enc = align_field & ALLOCA_ALIGN_MASK;
                                let explicit_type = (align_field & ALLOCA_EXPLICIT_TY_BIT) != 0;
                                let is_unit_count = {
                                    let f = active_func.as_ref().ok_or(
                                        ShaderBridgeError::Malformed(
                                            "DXIL instruction outside function block",
                                        ),
                                    )?;
                                    matches!(
                                        f.consts
                                            .get(&size_val_id)
                                            .or_else(|| global_consts.get(&size_val_id)),
                                        Some(LlvmConst::Int(cty, 1))
                                            if matches!(types.get(*cty), Some(LlvmType::Integer(_)))
                                    )
                                };
                                if !is_unit_count {
                                    if let Some(issues) = audit.as_deref_mut() {
                                        let function_index = active_func_idx.unwrap_or(0);
                                        let ptr_ty = if explicit_type {
                                            ensure_ptr_type(&mut types, inst_ty_id)
                                        } else {
                                            inst_ty_id
                                        };
                                        let (function_name, block_index) = {
                                            let f = active_func.as_mut().ok_or(
                                                ShaderBridgeError::Malformed(
                                                    "DXIL instruction outside function block",
                                                ),
                                            )?;
                                            let name = f
                                                .name
                                                .clone()
                                                .or_else(|| value_names.get(&f.val_id).cloned());
                                            let bb = f.cur_bb;
                                            let res_id = func_next_val;
                                            func_next_val += 1;
                                            f.val_types.push(ptr_ty);
                                            audit_tainted_vals.insert(res_id);
                                            f.push_inst(
                                                LlvmInst::AuditPlaceholder {
                                                    res_id: Some(res_id),
                                                },
                                                false,
                                            );
                                            (name, bb)
                                        };
                                        issues.push(DxilAuditIssue::UnsupportedAlloca {
                                            reason: "dynamic or non-unit ALLOCA count in DXIL",
                                            function_index,
                                            function_name,
                                            block_index,
                                        });
                                        continue;
                                    }
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "dynamic or non-unit ALLOCA count in DXIL",
                                    ));
                                }
                                let (elem_ty, ptr_ty) = if explicit_type {
                                    let pt = ensure_ptr_type(&mut types, inst_ty_id);
                                    (inst_ty_id, pt)
                                } else {
                                    let Some(LlvmType::Pointer(inner)) = types.get(inst_ty_id)
                                    else {
                                        return Err(ShaderBridgeError::Malformed(
                                            "invalid DXIL ALLOCA pointer type",
                                        ));
                                    };
                                    (*inner, inst_ty_id)
                                };
                                let elem_ok = match types.get(elem_ty) {
                                    Some(
                                        LlvmType::Float
                                        | LlvmType::Integer(32)
                                        | LlvmType::Integer(64),
                                    ) => true,
                                    Some(LlvmType::Array(inner_ty, count)) => {
                                        1 <= *count
                                            && *count <= MAX_ALLOCA_ELEMS
                                            && matches!(
                                                types.get(*inner_ty),
                                                Some(
                                                    LlvmType::Float
                                                        | LlvmType::Integer(32)
                                                        | LlvmType::Integer(64)
                                                )
                                            )
                                    }
                                    _ => false,
                                };
                                if !elem_ok {
                                    if let Some(issues) = audit.as_deref_mut() {
                                        let function_index = active_func_idx.unwrap_or(0);
                                        let (function_name, block_index) = {
                                            let f = active_func.as_mut().ok_or(
                                                ShaderBridgeError::Malformed(
                                                    "DXIL instruction outside function block",
                                                ),
                                            )?;
                                            let name = f
                                                .name
                                                .clone()
                                                .or_else(|| value_names.get(&f.val_id).cloned());
                                            let bb = f.cur_bb;
                                            let res_id = func_next_val;
                                            func_next_val += 1;
                                            f.val_types.push(ptr_ty);
                                            audit_tainted_vals.insert(res_id);
                                            f.push_inst(
                                                LlvmInst::AuditPlaceholder {
                                                    res_id: Some(res_id),
                                                },
                                                false,
                                            );
                                            (name, bb)
                                        };
                                        issues.push(DxilAuditIssue::UnsupportedAlloca {
                                            reason: "unsupported ALLOCA type in DXIL",
                                            function_index,
                                            function_name,
                                            block_index,
                                        });
                                        continue;
                                    }
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported ALLOCA type in DXIL",
                                    ));
                                }
                                let f =
                                    active_func.as_mut().ok_or(ShaderBridgeError::Malformed(
                                        "DXIL instruction outside function block",
                                    ))?;
                                let res_id = func_next_val;
                                func_next_val += 1;
                                f.val_types.push(ptr_ty);
                                f.push_inst(LlvmInst::Alloca { res_id, elem_ty }, false);
                            }
                            FUNC_CODE_INST_VAARG => {
                                if let Some(issues) = audit.as_deref_mut() {
                                    require_func(&mut active_func)?;
                                    let function_index = active_func_idx.unwrap_or(0);
                                    let (function_name, block_index) = {
                                        let f = active_func.as_mut().ok_or(
                                            ShaderBridgeError::Malformed(
                                                "DXIL instruction outside function block",
                                            ),
                                        )?;
                                        let name = f
                                            .name
                                            .clone()
                                            .or_else(|| value_names.get(&f.val_id).cloned());
                                        let bb = f.cur_bb;
                                        let res_id = func_next_val;
                                        func_next_val += 1;
                                        f.val_types.push(0);
                                        audit_tainted_vals.insert(res_id);
                                        f.push_inst(
                                            LlvmInst::AuditPlaceholder {
                                                res_id: Some(res_id),
                                            },
                                            false,
                                        );
                                        (name, bb)
                                    };
                                    issues.push(DxilAuditIssue::UnsupportedFuncRecord {
                                        code,
                                        reason: "unsupported VAARG record in DXIL",
                                        function_index,
                                        function_name,
                                        block_index,
                                        may_desync_values: false,
                                    });
                                } else {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported VAARG record in DXIL",
                                    ));
                                }
                            }
                            FUNC_CODE_INST_INDIRECTBR => {
                                if let Some(issues) = audit.as_deref_mut() {
                                    require_func(&mut active_func)?;
                                    let function_index = active_func_idx.unwrap_or(0);
                                    let (function_name, block_index) = {
                                        let f = active_func.as_mut().ok_or(
                                            ShaderBridgeError::Malformed(
                                                "DXIL instruction outside function block",
                                            ),
                                        )?;
                                        let name = f
                                            .name
                                            .clone()
                                            .or_else(|| value_names.get(&f.val_id).cloned());
                                        let bb = f.cur_bb;
                                        f.push_inst(
                                            LlvmInst::UnsupportedTerminator(
                                                AuditTermKind::IndirectBr,
                                            ),
                                            true,
                                        );
                                        (name, bb)
                                    };
                                    issues.push(DxilAuditIssue::UnsupportedTerminator {
                                        code,
                                        reason: "unsupported INDIRECTBR record in DXIL",
                                        function_index,
                                        function_name,
                                        block_index,
                                        may_desync_values: false,
                                    });
                                } else {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported INDIRECTBR record in DXIL",
                                    ));
                                }
                            }
                            FUNC_CODE_INST_FENCE => {
                                if let Some(issues) = audit.as_deref_mut() {
                                    require_func(&mut active_func)?;
                                    let function_index = active_func_idx.unwrap_or(0);
                                    let (function_name, block_index) = {
                                        let f = active_func.as_ref().ok_or(
                                            ShaderBridgeError::Malformed(
                                                "DXIL instruction outside function block",
                                            ),
                                        )?;
                                        let name = f
                                            .name
                                            .clone()
                                            .or_else(|| value_names.get(&f.val_id).cloned());
                                        (name, f.cur_bb)
                                    };
                                    issues.push(DxilAuditIssue::UnsupportedFuncRecord {
                                        code,
                                        reason: "unsupported FENCE record in DXIL",
                                        function_index,
                                        function_name,
                                        block_index,
                                        may_desync_values: false,
                                    });
                                } else {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported FENCE record in DXIL",
                                    ));
                                }
                            }
                            FUNC_CODE_INST_ATOMICRMW => {
                                require_func(&mut active_func)?;
                                let mut slot = 0usize;
                                let (ptr, ptr_ty) = {
                                    let f = active_func.as_ref().ok_or(
                                        ShaderBridgeError::Malformed(
                                            "DXIL instruction outside function block",
                                        ),
                                    )?;
                                    parse_value_type_pair(
                                        &ops,
                                        &mut slot,
                                        func_next_val,
                                        &f.val_types,
                                        &types,
                                        "truncated DXIL ATOMICRMW record",
                                        "DXIL ATOMICRMW pointer type is invalid",
                                        "DXIL ATOMICRMW pointer value is invalid",
                                    )?
                                };
                                if ops.len() < slot + 5 {
                                    return Err(ShaderBridgeError::Malformed(
                                        "truncated DXIL ATOMICRMW record",
                                    ));
                                }
                                let val = decode_rel(ops[slot], func_next_val)?;
                                if ptr >= func_next_val {
                                    pending_fwd_vals
                                        .push((ptr, "DXIL ATOMICRMW pointer value out of bounds"));
                                }
                                if val >= func_next_val {
                                    pending_fwd_vals
                                        .push((val, "DXIL ATOMICRMW value out of bounds"));
                                }
                                let op_code = ops[slot + 1];
                                let volatile = ops[slot + 2] != 0;
                                let ordering = ops[slot + 3];
                                let synch_scope = ops[slot + 4];
                                let ty = match types.get(ptr_ty) {
                                    Some(LlvmType::Pointer(inner)) => *inner,
                                    _ => {
                                        return Err(ShaderBridgeError::Malformed(
                                            "DXIL ATOMICRMW pointer type is invalid",
                                        ));
                                    }
                                };
                                let f =
                                    active_func.as_mut().ok_or(ShaderBridgeError::Malformed(
                                        "DXIL instruction outside function block",
                                    ))?;
                                let res_id = func_next_val;
                                func_next_val += 1;
                                f.val_types.push(ty);
                                f.push_inst(
                                    LlvmInst::AtomicRmw {
                                        res_id,
                                        ty,
                                        ptr,
                                        val,
                                        op_code,
                                        volatile,
                                        ordering,
                                        synch_scope,
                                    },
                                    false,
                                );
                            }
                            FUNC_CODE_INST_CMPXCHG_OLD
                            | FUNC_CODE_INST_LOADATOMIC
                            | FUNC_CODE_INST_STOREATOMIC_OLD
                            | FUNC_CODE_INST_STOREATOMIC
                            | FUNC_CODE_INST_CMPXCHG => {
                                if let Some(issues) = audit.as_deref_mut() {
                                    require_func(&mut active_func)?;
                                    let produces_val = !matches!(
                                        code,
                                        FUNC_CODE_INST_STOREATOMIC_OLD | FUNC_CODE_INST_STOREATOMIC
                                    );
                                    let function_index = active_func_idx.unwrap_or(0);
                                    let (function_name, block_index) = {
                                        let f = active_func.as_mut().ok_or(
                                            ShaderBridgeError::Malformed(
                                                "DXIL instruction outside function block",
                                            ),
                                        )?;
                                        let name = f
                                            .name
                                            .clone()
                                            .or_else(|| value_names.get(&f.val_id).cloned());
                                        let bb = f.cur_bb;
                                        if produces_val {
                                            let res_id = func_next_val;
                                            func_next_val += 1;
                                            f.val_types.push(0);
                                            audit_tainted_vals.insert(res_id);
                                            f.push_inst(
                                                LlvmInst::AuditPlaceholder {
                                                    res_id: Some(res_id),
                                                },
                                                false,
                                            );
                                        }
                                        (name, bb)
                                    };
                                    issues.push(DxilAuditIssue::UnsupportedFuncRecord {
                                        code,
                                        reason: "unsupported atomic record in DXIL",
                                        function_index,
                                        function_name,
                                        block_index,
                                        may_desync_values: false,
                                    });
                                } else {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported atomic record in DXIL",
                                    ));
                                }
                            }
                            FUNC_CODE_INST_RESUME => {
                                if let Some(issues) = audit.as_deref_mut() {
                                    require_func(&mut active_func)?;
                                    let function_index = active_func_idx.unwrap_or(0);
                                    let (function_name, block_index) = {
                                        let f = active_func.as_mut().ok_or(
                                            ShaderBridgeError::Malformed(
                                                "DXIL instruction outside function block",
                                            ),
                                        )?;
                                        let name = f
                                            .name
                                            .clone()
                                            .or_else(|| value_names.get(&f.val_id).cloned());
                                        let bb = f.cur_bb;
                                        f.push_inst(
                                            LlvmInst::UnsupportedTerminator(AuditTermKind::Resume),
                                            true,
                                        );
                                        (name, bb)
                                    };
                                    issues.push(DxilAuditIssue::UnsupportedTerminator {
                                        code,
                                        reason: "unsupported exception record in DXIL",
                                        function_index,
                                        function_name,
                                        block_index,
                                        may_desync_values: false,
                                    });
                                } else {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported exception record in DXIL",
                                    ));
                                }
                            }
                            FUNC_CODE_INST_LANDINGPAD_OLD | FUNC_CODE_INST_LANDINGPAD => {
                                if let Some(issues) = audit.as_deref_mut() {
                                    require_func(&mut active_func)?;
                                    let function_index = active_func_idx.unwrap_or(0);
                                    let (function_name, block_index) = {
                                        let f = active_func.as_mut().ok_or(
                                            ShaderBridgeError::Malformed(
                                                "DXIL instruction outside function block",
                                            ),
                                        )?;
                                        let name = f
                                            .name
                                            .clone()
                                            .or_else(|| value_names.get(&f.val_id).cloned());
                                        let bb = f.cur_bb;
                                        let res_id = func_next_val;
                                        func_next_val += 1;
                                        f.val_types.push(0);
                                        audit_tainted_vals.insert(res_id);
                                        f.push_inst(
                                            LlvmInst::AuditPlaceholder {
                                                res_id: Some(res_id),
                                            },
                                            false,
                                        );
                                        (name, bb)
                                    };
                                    issues.push(DxilAuditIssue::UnsupportedFuncRecord {
                                        code,
                                        reason: "unsupported exception record in DXIL",
                                        function_index,
                                        function_name,
                                        block_index,
                                        may_desync_values: false,
                                    });
                                } else {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported exception record in DXIL",
                                    ));
                                }
                            }
                            _ => {
                                if let Some(issues) = audit.as_deref_mut() {
                                    require_func(&mut active_func)?;
                                    let function_index = active_func_idx.unwrap_or(0);
                                    let (function_name, block_index) = {
                                        let f = active_func.as_ref().ok_or(
                                            ShaderBridgeError::Malformed(
                                                "DXIL instruction outside function block",
                                            ),
                                        )?;
                                        let name = f
                                            .name
                                            .clone()
                                            .or_else(|| value_names.get(&f.val_id).cloned());
                                        (name, f.cur_bb)
                                    };
                                    issues.push(DxilAuditIssue::UnsupportedFuncRecord {
                                        code,
                                        reason: "unsupported DXIL function record",
                                        function_index,
                                        function_name,
                                        block_index,
                                        may_desync_values: true,
                                    });
                                } else {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "unsupported DXIL function record",
                                    ));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if !stack.is_empty() {
        return Err(ShaderBridgeError::Malformed("unclosed bitcode block"));
    }

    // Decode dx.resources metadata
    let mut resources = Vec::new();
    let get_md_int = |md_idx: Option<usize>| -> Option<u32> {
        let idx = md_idx?;
        if let Some(MetadataItem::Value(vid)) = metadata_items.get(idx) {
            if let Some(LlvmConst::Int(_, v)) = global_consts.get(vid) {
                return Some(*v as u32);
            }
        }
        None
    };
    let get_md_str = |md_idx: Option<usize>| -> Option<String> {
        let idx = md_idx?;
        if let Some(MetadataItem::String(s)) = metadata_items.get(idx) {
            return Some(s.clone());
        }
        None
    };

    if let Some(res_roots) = named_metadata.get("dx.resources") {
        if let Some(&root_id) = res_roots.first() {
            if let Some(MetadataItem::Node(classes)) = metadata_items.get(root_id) {
                for (class_idx, list_md) in classes.iter().enumerate().take(4) {
                    if let Some(list_id) = list_md {
                        if let Some(MetadataItem::Node(entries)) = metadata_items.get(*list_id) {
                            for entry_md in entries.iter().flatten() {
                                if let Some(MetadataItem::Node(fields)) =
                                    metadata_items.get(*entry_md)
                                {
                                    let range_id =
                                        get_md_int(fields.first().copied().flatten()).unwrap_or(0);
                                    let name = get_md_str(fields.get(2).copied().flatten())
                                        .unwrap_or_default();
                                    let space =
                                        get_md_int(fields.get(3).copied().flatten()).unwrap_or(0);
                                    let register =
                                        get_md_int(fields.get(4).copied().flatten()).unwrap_or(0);
                                    let count =
                                        get_md_int(fields.get(5).copied().flatten()).unwrap_or(1);
                                    let kind =
                                        get_md_int(fields.get(6).copied().flatten()).unwrap_or(0);
                                    let mut stride = 0u32;
                                    if kind == 12 {
                                        let tv_idx = if class_idx == 1 { 10 } else { 8 };
                                        if let Some(Some(tv_md)) = fields.get(tv_idx) {
                                            if let Some(MetadataItem::Node(tv)) =
                                                metadata_items.get(*tv_md)
                                            {
                                                let mut ti = 0;
                                                while ti + 1 < tv.len() {
                                                    if get_md_int(tv[ti]) == Some(1) {
                                                        stride =
                                                            get_md_int(tv[ti + 1]).unwrap_or(0);
                                                        break;
                                                    }
                                                    ti += 2;
                                                }
                                            }
                                        }
                                    }
                                    resources.push(DxilResourceBinding {
                                        class: class_idx as u8,
                                        range_id,
                                        space,
                                        register,
                                        count,
                                        kind,
                                        stride,
                                        name,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Decode dx.entryPoints threadgroup size
    let mut thread_group = [1u32, 1, 1];
    let mut entry_func_val: Option<usize> = None;
    if let Some(ep_roots) = named_metadata.get("dx.entryPoints") {
        if let Some(&ep_id) = ep_roots.first() {
            if let Some(MetadataItem::Node(fields)) = metadata_items.get(ep_id) {
                if let Some(Some(fn_md)) = fields.first() {
                    if let Some(MetadataItem::Value(vid)) = metadata_items.get(*fn_md) {
                        entry_func_val = Some(*vid);
                    }
                }
                if let Some(Some(props_id)) = fields.get(4) {
                    if let Some(MetadataItem::Node(props)) = metadata_items.get(*props_id) {
                        let mut i = 0;
                        while i + 1 < props.len() {
                            if get_md_int(props[i]) == Some(4) {
                                if let Some(tg_id) = props[i + 1] {
                                    if let Some(MetadataItem::Node(dims)) =
                                        metadata_items.get(tg_id)
                                    {
                                        for (d, md) in dims.iter().enumerate().take(3) {
                                            if let Some(v) = get_md_int(*md) {
                                                thread_group[d] = v.max(1);
                                            }
                                        }
                                    }
                                }
                            }
                            i += 2;
                        }
                    }
                }
            }
        }
    }

    let global_value_count = global_val_types.len();
    for (idx, f) in functions.iter_mut().enumerate() {
        if f.name.is_none() {
            f.name = value_names.get(&f.val_id).cloned();
        }
        if !f.is_proto {
            if !func_bodies_parsed.get(idx).copied().unwrap_or(false) || f.blocks.is_empty() {
                return Err(ShaderBridgeError::Malformed(
                    "DXIL defined function missing body block",
                ));
            }
        } else if f.val_types.is_empty() {
            let params = match types.get(f.ty_id) {
                Some(LlvmType::Function { params, .. }) => params.as_slice(),
                _ => {
                    return Err(ShaderBridgeError::Malformed(
                        "DXIL function type is invalid",
                    ));
                }
            };
            f.val_types = global_val_types.clone();
            for &p in params {
                f.val_types.push(p);
            }
        }
    }
    let mut function_by_val: HashMap<usize, usize> = HashMap::new();
    for (idx, f) in functions.iter().enumerate() {
        function_by_val.insert(f.val_id, idx);
    }
    let entry_val = match entry_func_val {
        Some(ev) => function_by_val.contains_key(&ev).then_some(ev),
        None => functions.iter().find(|f| !f.is_proto).map(|f| f.val_id),
    };

    Ok(DxilModule {
        header,
        thread_group,
        resources,
        types,
        global_consts,
        global_vars,
        global_var_metas,
        aliases,
        value_names,
        global_value_count,
        functions,
        function_by_val,
        entry_val,
    })
}

// ---------------------------------------------------------------------------
// Clean-room DXIL internal call classification, validation, and IR inlining
// ---------------------------------------------------------------------------

/// Static expansion budget for LLVM-IR helper inlining. Bounds code growth from
/// repeated/nested call sites on untrusted modules.
const MAX_INLINED_INSTRUCTIONS: usize = 1_000_000;
const MAX_INLINED_BLOCKS: usize = 1_000_000;

fn inline_budget_check(
    total_insts: usize,
    added_insts: usize,
    current_blocks: usize,
    added_blocks: usize,
) -> Result<(), ShaderBridgeError> {
    if total_insts.saturating_add(added_insts) > MAX_INLINED_INSTRUCTIONS
        || current_blocks.saturating_add(added_blocks) > MAX_INLINED_BLOCKS
    {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "DXIL inlining expansion limit exceeded",
        ));
    }
    Ok(())
}

const MAX_AGGREGATE_DEPTH: usize = 64;
const MAX_AGGREGATE_LEAVES: usize = 256;
const CONSOLE_GLOBAL_STORE_DWORD: &str = "xbox.global_store_dword_with_cache";
const CONSOLE_GLOBAL_STORE_DWORDX4: &str = "xbox.global_store_dwordx4_with_cache";
const CONSOLE_GLOBAL_LOAD_DWORD: &str = "xbox.global_load_dword_with_cache";
const CONSOLE_GLOBAL_LOAD_DWORDX2: &str = "xbox.global_load_dwordx2_with_cache";
const CONSOLE_GLOBAL_LOAD_DWORDX3: &str = "xbox.global_load_dwordx3_with_cache";
const CONSOLE_GLOBAL_LOAD_DWORDX4: &str = "xbox.global_load_dwordx4_with_cache";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConsoleGlobalStoreKind {
    Dword,
    DwordX4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConsoleGlobalLoadKind {
    Dword,
    DwordX2,
    DwordX3,
    DwordX4,
}

impl ConsoleGlobalLoadKind {
    const fn dword_count(self) -> usize {
        match self {
            Self::Dword => 1,
            Self::DwordX2 => 2,
            Self::DwordX3 => 3,
            Self::DwordX4 => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CalleeClass {
    Intrinsic,
    LlvmIntrinsic(crate::dxil_ops::LlvmIntrinsicKind),
    ConsoleGlobalStore(ConsoleGlobalStoreKind),
    ConsoleGlobalLoad(ConsoleGlobalLoadKind),
    ConsoleAlu(crate::dxil_console_alu::ConsoleAluKind),
    ConsoleMem(crate::dxil_console_mem::ConsoleMemIntrinsic),
    Helper(usize),
}

fn f16_bits_to_f32_bits(h: u16) -> u32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h as u32) >> 10) & 0x1F;
    let mant = (h as u32) & 0x03FF;
    if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    }
}

fn console_global_store_kind(name: &str) -> Option<ConsoleGlobalStoreKind> {
    match name {
        CONSOLE_GLOBAL_STORE_DWORD => Some(ConsoleGlobalStoreKind::Dword),
        CONSOLE_GLOBAL_STORE_DWORDX4 => Some(ConsoleGlobalStoreKind::DwordX4),
        _ => None,
    }
}

fn console_global_load_kind(name: &str) -> Option<ConsoleGlobalLoadKind> {
    match name {
        CONSOLE_GLOBAL_LOAD_DWORD => Some(ConsoleGlobalLoadKind::Dword),
        CONSOLE_GLOBAL_LOAD_DWORDX2 => Some(ConsoleGlobalLoadKind::DwordX2),
        CONSOLE_GLOBAL_LOAD_DWORDX3 => Some(ConsoleGlobalLoadKind::DwordX3),
        CONSOLE_GLOBAL_LOAD_DWORDX4 => Some(ConsoleGlobalLoadKind::DwordX4),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn parse_value_type_pair(
    ops: &[u64],
    slot: &mut usize,
    next_val: usize,
    val_types: &[usize],
    types: &[LlvmType],
    trunc_err: &'static str,
    bad_ty_err: &'static str,
    bad_val_err: &'static str,
) -> Result<(usize, usize), ShaderBridgeError> {
    let enc = *ops
        .get(*slot)
        .ok_or(ShaderBridgeError::Malformed(trunc_err))?;
    *slot += 1;
    let enc_u32 = u32::try_from(enc).map_err(|_| ShaderBridgeError::Malformed(bad_val_err))?;
    let next_u32 =
        u32::try_from(next_val).map_err(|_| ShaderBridgeError::Malformed(bad_val_err))?;
    if enc == 0 || enc > next_val as u64 {
        // Forward reference in LLVM 3.7 relative encoding: explicit type word follows immediately.
        let ty_raw = *ops
            .get(*slot)
            .ok_or(ShaderBridgeError::Malformed(trunc_err))?;
        *slot += 1;
        let ty = usize::try_from(ty_raw).map_err(|_| ShaderBridgeError::Malformed(bad_ty_err))?;
        if types.get(ty).is_none() {
            return Err(ShaderBridgeError::Malformed(bad_ty_err));
        }
        let val = next_u32.wrapping_sub(enc_u32) as usize;
        Ok((val, ty))
    } else {
        let val = next_val - enc as usize;
        let ty = val_types
            .get(val)
            .copied()
            .ok_or(ShaderBridgeError::Malformed(bad_val_err))?;
        if types.get(ty).is_none() {
            return Err(ShaderBridgeError::Malformed(bad_ty_err));
        }
        Ok((val, ty))
    }
}

fn resolve_aggregate_index_path(
    types: &[LlvmType],
    root_ty: usize,
    indices: &[usize],
    is_insert: bool,
) -> Result<usize, ShaderBridgeError> {
    let bad_agg = if is_insert {
        "invalid DXIL INSERTVAL aggregate type"
    } else {
        "invalid DXIL EXTRACTVAL aggregate type"
    };
    let vec_agg = if is_insert {
        "unsupported INSERTVAL aggregate type in DXIL"
    } else {
        "unsupported EXTRACTVAL aggregate type in DXIL"
    };
    let oob = if is_insert {
        "DXIL INSERTVAL index out of range"
    } else {
        "DXIL EXTRACTVAL index out of range"
    };
    match types.get(root_ty) {
        Some(LlvmType::Struct(_) | LlvmType::Array(_, _)) => {}
        Some(LlvmType::Vector(_)) => return Err(ShaderBridgeError::UnsupportedDxil(vec_agg)),
        _ => return Err(ShaderBridgeError::Malformed(bad_agg)),
    }
    let mut cur = root_ty;
    for &idx in indices {
        match types.get(cur) {
            Some(LlvmType::Struct(fields)) => {
                cur = *fields.get(idx).ok_or(ShaderBridgeError::Malformed(oob))?;
            }
            Some(LlvmType::Array(elem_ty, count)) => {
                if (idx as u64) >= *count {
                    return Err(ShaderBridgeError::Malformed(oob));
                }
                cur = *elem_ty;
            }
            Some(LlvmType::Vector(_)) => {
                return Err(ShaderBridgeError::UnsupportedDxil(vec_agg));
            }
            _ => return Err(ShaderBridgeError::Malformed(oob)),
        }
    }
    Ok(cur)
}

pub(crate) fn llvm_function_type(
    module: &DxilModule,
    ty_id: usize,
) -> Result<(usize, Vec<usize>, bool), ShaderBridgeError> {
    match module.types.get(ty_id) {
        Some(LlvmType::Function {
            ret,
            params,
            vararg,
        }) => Ok((*ret, params.clone(), *vararg)),
        _ => Err(ShaderBridgeError::Malformed(
            "DXIL function type is invalid",
        )),
    }
}

pub(crate) fn types_compatible(module: &DxilModule, a: usize, b: usize) -> bool {
    types_compatible_in(&module.types, a, b)
}

fn types_compatible_in(types: &[LlvmType], a: usize, b: usize) -> bool {
    let mut stack = vec![(a, b)];
    let mut visited: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
    while let Some((x, y)) = stack.pop() {
        let (Some(tx), Some(ty)) = (types.get(x), types.get(y)) else {
            return false;
        };
        if x == y {
            continue;
        }
        if !visited.insert((x, y)) {
            continue;
        }
        if visited.len() > 1_000_000 {
            return false;
        }
        match (tx, ty) {
            (LlvmType::Void, LlvmType::Void)
            | (LlvmType::Half, LlvmType::Half)
            | (LlvmType::Float, LlvmType::Float)
            | (LlvmType::Double, LlvmType::Double)
            | (LlvmType::Label, LlvmType::Label)
            | (LlvmType::Opaque, LlvmType::Opaque)
            | (LlvmType::Metadata, LlvmType::Metadata) => {}
            (LlvmType::Integer(ax), LlvmType::Integer(ay)) if ax == ay => {}
            (LlvmType::Pointer(ax), LlvmType::Pointer(ay)) => stack.push((*ax, *ay)),
            (LlvmType::Array(ax, an), LlvmType::Array(ay, bn)) if an == bn => {
                stack.push((*ax, *ay));
            }
            (LlvmType::Vector(ax), LlvmType::Vector(ay)) => stack.push((*ax, *ay)),
            (LlvmType::Struct(fa), LlvmType::Struct(fb)) if fa.len() == fb.len() => {
                for (&ax, &ay) in fa.iter().zip(fb.iter()) {
                    stack.push((ax, ay));
                }
            }
            (
                LlvmType::Function {
                    ret: ra,
                    params: pa,
                    vararg: va,
                },
                LlvmType::Function {
                    ret: rb,
                    params: pb,
                    vararg: vb,
                },
            ) if va == vb && pa.len() == pb.len() => {
                stack.push((*ra, *rb));
                for (&ax, &ay) in pa.iter().zip(pb.iter()) {
                    stack.push((ax, ay));
                }
            }
            _ => return false,
        }
    }
    true
}

fn pointer_targets_function(module: &DxilModule, ty_id: usize) -> Result<bool, ShaderBridgeError> {
    let mut cur = ty_id;
    for _ in 0..64 {
        match module.types.get(cur) {
            Some(LlvmType::Function { .. }) => return Ok(true),
            Some(LlvmType::Pointer(inner)) => cur = *inner,
            Some(_) => return Ok(false),
            None => {
                return Err(ShaderBridgeError::Malformed(
                    "missing DXIL type in callable signature",
                ));
            }
        }
    }
    Ok(true)
}

fn callable_type_supported(
    module: &DxilModule,
    ty_id: usize,
    is_return: bool,
) -> Result<bool, ShaderBridgeError> {
    let mut stack = vec![(ty_id, 0u32)];
    while let Some((id, depth)) = stack.pop() {
        if depth > 64 {
            return Ok(false);
        }
        let Some(ty) = module.types.get(id) else {
            return Err(ShaderBridgeError::Malformed(
                "missing DXIL type in callable signature",
            ));
        };
        match ty {
            LlvmType::Void => {
                if !is_return || id != ty_id {
                    return Ok(false);
                }
            }
            LlvmType::Float
            | LlvmType::Half
            | LlvmType::Double
            | LlvmType::Integer(_)
            | LlvmType::Opaque => {}
            LlvmType::Pointer(_) => {
                if pointer_targets_function(module, id)? {
                    return Ok(false);
                }
            }
            LlvmType::Struct(fields) => {
                for &field in fields {
                    stack.push((field, depth + 1));
                }
            }
            LlvmType::Vector(_)
            | LlvmType::Array(_, _)
            | LlvmType::Label
            | LlvmType::Metadata
            | LlvmType::Function { .. } => return Ok(false),
        }
    }
    Ok(true)
}

fn classify_callee(
    module: &DxilModule,
    caller: &LlvmFunction,
    callee: usize,
) -> Result<CalleeClass, ShaderBridgeError> {
    if module.aliases.contains_key(&callee) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "aliased function call in DXIL",
        ));
    }
    if let Some(idx) = module.function_index(callee) {
        let f = &module.functions[idx];
        let name = f.name.as_deref().unwrap_or("");
        if name.starts_with("dx.op.") {
            if f.is_proto {
                return Ok(CalleeClass::Intrinsic);
            }
            return Err(ShaderBridgeError::UnsupportedDxil(
                "defined dx.op intrinsic in DXIL",
            ));
        }
        if let Some(kind) = console_global_store_kind(name) {
            if f.is_proto && f.blocks.is_empty() {
                return Ok(CalleeClass::ConsoleGlobalStore(kind));
            }
            return Err(ShaderBridgeError::UnsupportedDxil(
                "defined console intrinsic in DXIL",
            ));
        }
        if let Some(kind) = console_global_load_kind(name) {
            if f.is_proto && f.blocks.is_empty() {
                return Ok(CalleeClass::ConsoleGlobalLoad(kind));
            }
            return Err(ShaderBridgeError::UnsupportedDxil(
                "defined console intrinsic in DXIL",
            ));
        }
        if let Some(kind) = crate::dxil_console_alu::console_alu_kind(name) {
            if f.is_proto && f.blocks.is_empty() {
                return Ok(CalleeClass::ConsoleAlu(kind));
            }
            return Err(ShaderBridgeError::UnsupportedDxil(
                "defined console intrinsic in DXIL",
            ));
        }
        if let Some(kind) = crate::dxil_console_mem::console_mem_kind(name) {
            if f.is_proto && f.blocks.is_empty() {
                return Ok(CalleeClass::ConsoleMem(kind));
            }
            return Err(ShaderBridgeError::UnsupportedDxil(
                "defined console intrinsic in DXIL",
            ));
        }
        if let Some(kind) = crate::dxil_ops::llvm_intrinsic_kind(name) {
            if f.is_proto && f.blocks.is_empty() {
                return Ok(CalleeClass::LlvmIntrinsic(kind));
            }
            return Err(ShaderBridgeError::UnsupportedDxil(
                "defined LLVM intrinsic in DXIL",
            ));
        }
        if f.is_proto || f.blocks.is_empty() {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "call to function without a body in DXIL",
            ));
        }
        return Ok(CalleeClass::Helper(idx));
    }
    if callee < module.global_value_count {
        if module.global_consts.contains_key(&callee)
            || module.global_vars.contains_key(&callee)
            || module.global_var_metas.contains_key(&callee)
            || module.value_names.contains_key(&callee)
        {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "indirect or non-function call in DXIL",
            ));
        }
        return Err(ShaderBridgeError::Malformed("unresolved DXIL callee"));
    }
    if caller.val_types.get(callee).is_some() {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "indirect or non-function call in DXIL",
        ));
    }
    Err(ShaderBridgeError::Malformed(
        "callee value is not a function",
    ))
}

#[allow(clippy::too_many_arguments)]
fn validate_console_global_store_call(
    module: &DxilModule,
    caller: &LlvmFunction,
    res_id: usize,
    call_ty: usize,
    fnty: Option<usize>,
    args: &[usize],
    callee_idx: usize,
    kind: ConsoleGlobalStoreKind,
) -> Result<(), ShaderBridgeError> {
    let callee_fn = module
        .functions
        .get(callee_idx)
        .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
    let (ret, params, vararg) = llvm_function_type(module, callee_fn.ty_id)?;
    if vararg {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "varargs function call in DXIL",
        ));
    }
    if let Some(fid) = fnty {
        let (fret, fparams, fvararg) = llvm_function_type(module, fid)?;
        if module.types.get(fret).is_none()
            || fparams.iter().any(|&p| module.types.get(p).is_none())
        {
            return Err(ShaderBridgeError::Malformed(
                "missing DXIL type in callable signature",
            ));
        }
        if fvararg {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "varargs function call in DXIL",
            ));
        }
        if !types_compatible(module, fret, ret)
            || fparams.len() != params.len()
            || fparams
                .iter()
                .zip(params.iter())
                .any(|(&a, &b)| !types_compatible(module, a, b))
        {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported console intrinsic signature in DXIL",
            ));
        }
    }
    if !matches!(module.types.get(ret), Some(LlvmType::Void))
        || res_id != usize::MAX
        || !matches!(module.types.get(call_ty), Some(LlvmType::Void))
    {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported console intrinsic signature in DXIL",
        ));
    }
    if params.len() != 5 || args.len() != 5 {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported console intrinsic signature in DXIL",
        ));
    }
    let is_i32 = |tid: usize| matches!(module.types.get(tid), Some(LlvmType::Integer(32)));
    let is_i64 = |tid: usize| matches!(module.types.get(tid), Some(LlvmType::Integer(64)));
    let data_ok = match kind {
        ConsoleGlobalStoreKind::Dword => is_i32(params[2]),
        ConsoleGlobalStoreKind::DwordX4 => matches!(
            module.types.get(params[2]),
            Some(LlvmType::Struct(fields))
                if fields.len() == 4 && fields.iter().all(|&ft| is_i32(ft))
        ),
    };
    if !is_i32(params[0])
        || !is_i64(params[1])
        || !data_ok
        || !is_i32(params[3])
        || !is_i32(params[4])
    {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported console intrinsic signature in DXIL",
        ));
    }
    for (&arg, &param) in args.iter().zip(params.iter()) {
        let Some(&arg_ty) = caller.val_types.get(arg) else {
            return Err(ShaderBridgeError::Malformed(
                "missing call argument type in DXIL",
            ));
        };
        if !types_compatible(module, arg_ty, param) {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported console intrinsic signature in DXIL",
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_console_global_load_call(
    module: &DxilModule,
    caller: &LlvmFunction,
    res_id: usize,
    call_ty: usize,
    fnty: Option<usize>,
    args: &[usize],
    callee_idx: usize,
    kind: ConsoleGlobalLoadKind,
) -> Result<(), ShaderBridgeError> {
    let callee_fn = module
        .functions
        .get(callee_idx)
        .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
    let (ret, params, vararg) = llvm_function_type(module, callee_fn.ty_id)?;
    if vararg {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "varargs function call in DXIL",
        ));
    }
    if let Some(fid) = fnty {
        let (fret, fparams, fvararg) = llvm_function_type(module, fid)?;
        if module.types.get(fret).is_none()
            || fparams.iter().any(|&p| module.types.get(p).is_none())
        {
            return Err(ShaderBridgeError::Malformed(
                "missing DXIL type in callable signature",
            ));
        }
        if fvararg {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "varargs function call in DXIL",
            ));
        }
        if !types_compatible(module, fret, ret)
            || fparams.len() != params.len()
            || fparams
                .iter()
                .zip(params.iter())
                .any(|(&a, &b)| !types_compatible(module, a, b))
        {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported console intrinsic signature in DXIL",
            ));
        }
    }
    if res_id == usize::MAX {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported console intrinsic signature in DXIL",
        ));
    }
    let is_i32 = |tid: usize| matches!(module.types.get(tid), Some(LlvmType::Integer(32)));
    let is_i64 = |tid: usize| matches!(module.types.get(tid), Some(LlvmType::Integer(64)));
    let ret_matches = |tid: usize| match kind {
        ConsoleGlobalLoadKind::Dword => is_i32(tid),
        ConsoleGlobalLoadKind::DwordX2
        | ConsoleGlobalLoadKind::DwordX3
        | ConsoleGlobalLoadKind::DwordX4 => matches!(
            module.types.get(tid),
            Some(LlvmType::Struct(fields))
                if fields.len() == kind.dword_count() && fields.iter().all(|&ft| is_i32(ft))
        ),
    };
    if !ret_matches(ret) || !ret_matches(call_ty) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported console intrinsic signature in DXIL",
        ));
    }
    if params.len() != 4 || args.len() != 4 {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported console intrinsic signature in DXIL",
        ));
    }
    if !is_i32(params[0]) || !is_i64(params[1]) || !is_i32(params[2]) || !is_i32(params[3]) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported console intrinsic signature in DXIL",
        ));
    }
    for (&arg, &param) in args.iter().zip(params.iter()) {
        let Some(&arg_ty) = caller.val_types.get(arg) else {
            return Err(ShaderBridgeError::Malformed(
                "missing call argument type in DXIL",
            ));
        };
        if !types_compatible(module, arg_ty, param) {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported console intrinsic signature in DXIL",
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_helper_call(
    module: &DxilModule,
    caller: &LlvmFunction,
    res_id: usize,
    call_ty: usize,
    fnty: Option<usize>,
    args: &[usize],
    helper_idx: usize,
) -> Result<(), ShaderBridgeError> {
    let helper = module
        .functions
        .get(helper_idx)
        .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
    let (helper_ret, helper_params, helper_vararg) = llvm_function_type(module, helper.ty_id)?;
    if helper_vararg {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "varargs function call in DXIL",
        ));
    }
    if let Some(fid) = fnty {
        let (fret, fparams, fvararg) = llvm_function_type(module, fid)?;
        if module.types.get(fret).is_none()
            || fparams.iter().any(|&p| module.types.get(p).is_none())
        {
            return Err(ShaderBridgeError::Malformed(
                "missing DXIL type in callable signature",
            ));
        }
        if fvararg {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "varargs function call in DXIL",
            ));
        }
        if !types_compatible(module, fret, helper_ret)
            || fparams.len() != helper_params.len()
            || fparams
                .iter()
                .zip(helper_params.iter())
                .any(|(&a, &b)| !types_compatible(module, a, b))
        {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "mismatched function call signature in DXIL",
            ));
        }
    }
    if module.types.get(helper_ret).is_none() {
        return Err(ShaderBridgeError::Malformed(
            "missing DXIL type in callable signature",
        ));
    }
    if helper_params.iter().any(|&p| module.types.get(p).is_none()) {
        return Err(ShaderBridgeError::Malformed(
            "missing DXIL type in callable signature",
        ));
    }
    let helper_ret_void = matches!(module.types.get(helper_ret), Some(LlvmType::Void));
    if helper_ret_void {
        if res_id != usize::MAX || !matches!(module.types.get(call_ty), Some(LlvmType::Void)) {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "mismatched function call signature in DXIL",
            ));
        }
    } else if res_id == usize::MAX || !types_compatible(module, call_ty, helper_ret) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "mismatched function call signature in DXIL",
        ));
    }
    if args.len() != helper_params.len() {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "mismatched function call signature in DXIL",
        ));
    }
    for (&arg, &param) in args.iter().zip(helper_params.iter()) {
        let Some(&arg_ty) = caller.val_types.get(arg) else {
            return Err(ShaderBridgeError::Malformed(
                "missing call argument type in DXIL",
            ));
        };
        if module.types.get(arg_ty).is_none() {
            return Err(ShaderBridgeError::Malformed(
                "missing DXIL type in callable signature",
            ));
        }
        if !types_compatible(module, arg_ty, param) {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "mismatched function call signature in DXIL",
            ));
        }
    }
    if !callable_type_supported(module, helper_ret, true)? {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported function signature type in DXIL",
        ));
    }
    for &param in &helper_params {
        if !callable_type_supported(module, param, false)? {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported function signature type in DXIL",
            ));
        }
    }
    Ok(())
}

fn validate_function(module: &DxilModule, idx: usize) -> Result<Vec<usize>, ShaderBridgeError> {
    let f = module
        .functions
        .get(idx)
        .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
    let (ret_ty, params, vararg) = llvm_function_type(module, f.ty_id)?;
    if vararg {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "varargs function in DXIL",
        ));
    }
    if f.blocks.is_empty() {
        return Err(ShaderBridgeError::Malformed(
            "DXIL defined function missing body block",
        ));
    }
    let param_end =
        module
            .global_value_count
            .checked_add(params.len())
            .ok_or(ShaderBridgeError::Malformed(
                "DXIL function value types missing",
            ))?;
    if f.val_types.len() < param_end {
        return Err(ShaderBridgeError::Malformed(
            "DXIL function value types missing",
        ));
    }
    if module.types.get(ret_ty).is_none() {
        return Err(ShaderBridgeError::Malformed(
            "DXIL function type is invalid",
        ));
    }
    let is_void = matches!(module.types.get(ret_ty), Some(LlvmType::Void));
    let mut helper_targets = Vec::new();
    for block in &f.blocks {
        for inst in block {
            match inst {
                LlvmInst::Ret(opt) => {
                    if is_void {
                        if opt.is_some() {
                            return Err(ShaderBridgeError::Malformed(
                                "void DXIL function returns a value",
                            ));
                        }
                    } else {
                        let Some(v) = opt else {
                            return Err(ShaderBridgeError::Malformed(
                                "non-void DXIL function missing return value",
                            ));
                        };
                        let Some(&vty) = f.val_types.get(*v) else {
                            return Err(ShaderBridgeError::Malformed(
                                "invalid DXIL return value type",
                            ));
                        };
                        if !types_compatible(module, vty, ret_ty) {
                            return Err(ShaderBridgeError::Malformed(
                                "mismatched DXIL return value type",
                            ));
                        }
                    }
                }
                LlvmInst::Call {
                    res_id,
                    ty,
                    callee,
                    args,
                    fnty,
                } => match classify_callee(module, f, *callee)? {
                    CalleeClass::Intrinsic => {}
                    CalleeClass::LlvmIntrinsic(kind) => {
                        let cidx = module
                            .function_index(*callee)
                            .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
                        crate::dxil_ops::validate_llvm_intrinsic_call(
                            module, f, *res_id, *ty, *fnty, args, cidx, kind,
                        )?;
                    }
                    CalleeClass::ConsoleGlobalStore(kind) => {
                        let cidx = module
                            .function_index(*callee)
                            .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
                        validate_console_global_store_call(
                            module, f, *res_id, *ty, *fnty, args, cidx, kind,
                        )?;
                    }
                    CalleeClass::ConsoleGlobalLoad(kind) => {
                        let cidx = module
                            .function_index(*callee)
                            .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
                        validate_console_global_load_call(
                            module, f, *res_id, *ty, *fnty, args, cidx, kind,
                        )?;
                    }
                    CalleeClass::ConsoleAlu(kind) => {
                        let cidx = module
                            .function_index(*callee)
                            .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
                        crate::dxil_console_alu::validate_console_alu_call(
                            module, f, *res_id, *ty, *fnty, args, cidx, kind,
                        )?;
                    }
                    CalleeClass::ConsoleMem(kind) => {
                        let cidx = module
                            .function_index(*callee)
                            .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
                        crate::dxil_console_mem::validate_console_mem_call(
                            module, f, *res_id, *ty, *fnty, args, cidx, kind,
                        )?;
                    }
                    CalleeClass::Helper(hidx) => {
                        validate_helper_call(module, f, *res_id, *ty, *fnty, args, hidx)?;
                        helper_targets.push(hidx);
                    }
                },
                _ => {}
            }
        }
    }
    Ok(helper_targets)
}

fn validate_reachable_functions(
    module: &DxilModule,
    entry_idx: usize,
) -> Result<(), ShaderBridgeError> {
    let n = module.functions.len();
    if entry_idx >= n {
        return Err(ShaderBridgeError::Malformed(
            "DXIL module missing entry function",
        ));
    }
    let mut state = vec![0u8; n];
    state[entry_idx] = 1;
    let targets = validate_function(module, entry_idx)?;
    let mut frames: Vec<(usize, Vec<usize>, usize)> = vec![(entry_idx, targets, 0)];
    while !frames.is_empty() {
        let Some(frame) = frames.last_mut() else {
            break;
        };
        let (idx, next) = if frame.2 < frame.1.len() {
            let target = frame.1[frame.2];
            frame.2 += 1;
            (frame.0, Some(target))
        } else {
            (frame.0, None)
        };
        match next {
            Some(target) => {
                if target >= n {
                    return Err(ShaderBridgeError::Malformed("DXIL unresolved callee"));
                }
                match state[target] {
                    0 => {
                        let child_targets = validate_function(module, target)?;
                        state[target] = 1;
                        frames.push((target, child_targets, 0));
                    }
                    1 => {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "recursive or cyclic function call graph in DXIL",
                        ));
                    }
                    2 => {}
                    _ => {
                        return Err(ShaderBridgeError::Malformed(
                            "invalid DXIL call graph state",
                        ));
                    }
                }
            }
            None => {
                state[idx] = 2;
                frames.pop();
            }
        }
    }
    Ok(())
}

fn remap_helper_value(
    v: usize,
    global_value_count: usize,
    value_map: &HashMap<usize, usize>,
) -> Result<usize, ShaderBridgeError> {
    if v < global_value_count {
        Ok(v)
    } else {
        value_map
            .get(&v)
            .copied()
            .ok_or(ShaderBridgeError::Malformed(
                "unresolved helper value in DXIL",
            ))
    }
}

fn remap_helper_result(
    res_id: usize,
    value_map: &HashMap<usize, usize>,
) -> Result<usize, ShaderBridgeError> {
    value_map
        .get(&res_id)
        .copied()
        .ok_or(ShaderBridgeError::Malformed(
            "unresolved helper value in DXIL",
        ))
}

fn remap_helper_const(
    c: &LlvmConst,
    global_value_count: usize,
    value_map: &HashMap<usize, usize>,
) -> Result<LlvmConst, ShaderBridgeError> {
    let map_val = |v: usize| -> Result<usize, ShaderBridgeError> {
        if v < global_value_count {
            Ok(v)
        } else {
            value_map
                .get(&v)
                .copied()
                .ok_or(ShaderBridgeError::Malformed(
                    "unresolved helper constant reference",
                ))
        }
    };
    Ok(match c {
        LlvmConst::Null(ty) => LlvmConst::Null(*ty),
        LlvmConst::Undef(ty) => LlvmConst::Undef(*ty),
        LlvmConst::Int(ty, v) => LlvmConst::Int(*ty, *v),
        LlvmConst::Float(bits) => LlvmConst::Float(*bits),
        LlvmConst::Data(words) => LlvmConst::Data(words.clone()),
        LlvmConst::Aggregate(elems) => {
            let mut mapped = Vec::with_capacity(elems.len());
            for &v in elems {
                mapped.push(map_val(v)?);
            }
            LlvmConst::Aggregate(mapped)
        }
        LlvmConst::CeGep { ptr, indices } => {
            let mut mapped = Vec::with_capacity(indices.len());
            for &v in indices {
                mapped.push(map_val(v)?);
            }
            LlvmConst::CeGep {
                ptr: map_val(*ptr)?,
                indices: mapped,
            }
        }
    })
}

pub(crate) fn instruction_result_id(inst: &LlvmInst) -> Option<usize> {
    match inst {
        LlvmInst::BinOp { res_id, .. }
        | LlvmInst::Cast { res_id, .. }
        | LlvmInst::Cmp { res_id, .. }
        | LlvmInst::Select { res_id, .. }
        | LlvmInst::ExtractVal { res_id, .. }
        | LlvmInst::InsertVal { res_id, .. }
        | LlvmInst::Alloca { res_id, .. }
        | LlvmInst::Gep { res_id, .. }
        | LlvmInst::Load { res_id, .. }
        | LlvmInst::AtomicRmw { res_id, .. }
        | LlvmInst::Phi { res_id, .. } => Some(*res_id),
        LlvmInst::Call { res_id, .. } if *res_id != usize::MAX => Some(*res_id),
        LlvmInst::AuditPlaceholder { res_id } => *res_id,
        _ => None,
    }
}

pub(crate) fn substitute_value_in_inst(inst: &mut LlvmInst, from: usize, to: usize) {
    let replace = |v: &mut usize| {
        if *v == from {
            *v = to;
        }
    };
    match inst {
        LlvmInst::BinOp { lhs, rhs, .. } => {
            replace(lhs);
            replace(rhs);
        }
        LlvmInst::Cast { val, .. } => replace(val),
        LlvmInst::Cmp { lhs, rhs, .. } => {
            replace(lhs);
            replace(rhs);
        }
        LlvmInst::Select {
            cond, t_val, f_val, ..
        } => {
            replace(cond);
            replace(t_val);
            replace(f_val);
        }
        LlvmInst::ExtractVal { agg, .. } => replace(agg),
        LlvmInst::InsertVal { agg, val, .. } => {
            replace(agg);
            replace(val);
        }
        LlvmInst::Gep { ptr, indices, .. } => {
            replace(ptr);
            for idx in indices {
                replace(idx);
            }
        }
        LlvmInst::Load { ptr, .. } => replace(ptr),
        LlvmInst::Store { ptr, val } | LlvmInst::AtomicRmw { ptr, val, .. } => {
            replace(ptr);
            replace(val);
        }
        LlvmInst::Call { callee, args, .. } => {
            replace(callee);
            for arg in args {
                replace(arg);
            }
        }
        LlvmInst::Phi { incoming, .. } => {
            for (v, _) in incoming {
                replace(v);
            }
        }
        LlvmInst::Alloca { .. }
        | LlvmInst::Br { .. }
        | LlvmInst::Unreachable
        | LlvmInst::UnsupportedTerminator(_)
        | LlvmInst::AuditPlaceholder { .. } => {}
        LlvmInst::BrCond { cond, .. } | LlvmInst::Switch { cond, .. } => replace(cond),
        LlvmInst::Ret(opt) => {
            if let Some(v) = opt {
                replace(v);
            }
        }
    }
}

fn substitute_value(func: &mut LlvmFunction, from: usize, to: usize) {
    for block in &mut func.blocks {
        for inst in block {
            substitute_value_in_inst(inst, from, to);
        }
    }
}

fn check_return_value_type(
    module: &DxilModule,
    func: &LlvmFunction,
    ret_val: usize,
    call_ty: usize,
) -> Result<(), ShaderBridgeError> {
    let Some(&ret_ty) = func.val_types.get(ret_val) else {
        return Err(ShaderBridgeError::Malformed(
            "unresolved helper value in DXIL",
        ));
    };
    if !types_compatible(module, ret_ty, call_ty) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "mismatched function call signature in DXIL",
        ));
    }
    Ok(())
}

fn inline_entry_calls(module: &DxilModule) -> Result<LlvmFunction, ShaderBridgeError> {
    let entry = module.entry_function().ok_or(ShaderBridgeError::Malformed(
        "DXIL module missing entry function",
    ))?;
    if entry.is_proto || entry.blocks.is_empty() {
        return Err(ShaderBridgeError::Malformed(
            "DXIL entry function has no body",
        ));
    }
    let (entry_ret, entry_params, entry_vararg) = llvm_function_type(module, entry.ty_id)?;
    if entry_vararg {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "varargs function in DXIL",
        ));
    }
    if !matches!(module.types.get(entry_ret), Some(LlvmType::Void)) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "non-void entry return in DXIL",
        ));
    }
    if !entry_params.is_empty() {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "entry function parameters are not supported in DXIL",
        ));
    }
    let entry_idx = module
        .function_index(entry.val_id)
        .ok_or(ShaderBridgeError::Malformed(
            "DXIL module missing entry function",
        ))?;
    validate_reachable_functions(module, entry_idx)?;

    let mut func = entry.clone();
    let global_count = module.global_value_count;
    let mut total_insts: usize = func.blocks.iter().map(Vec::len).sum();
    let mut scan_bb = 0usize;

    loop {
        let mut found: Option<(usize, usize, usize)> = None;
        'search: for b in scan_bb..func.blocks.len() {
            for (i, inst) in func.blocks[b].iter().enumerate() {
                if let LlvmInst::Call { callee, .. } = inst
                    && let CalleeClass::Helper(h) = classify_callee(module, &func, *callee)?
                {
                    found = Some((b, i, h));
                    break 'search;
                }
            }
        }
        let Some((bb, ii, helper_idx)) = found else {
            break;
        };
        scan_bb = bb;
        let (res_id, call_ty, args) = match &func.blocks[bb][ii] {
            LlvmInst::Call {
                res_id, ty, args, ..
            } => (*res_id, *ty, args.clone()),
            _ => {
                return Err(ShaderBridgeError::Malformed("DXIL inlining call missing"));
            }
        };
        let helper = &module.functions[helper_idx];
        let (helper_ret, helper_params, helper_vararg) = llvm_function_type(module, helper.ty_id)?;
        if helper_vararg {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "varargs function call in DXIL",
            ));
        }
        if args.len() != helper_params.len() {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "mismatched function call signature in DXIL",
            ));
        }
        if helper.blocks.is_empty() {
            return Err(ShaderBridgeError::Malformed(
                "DXIL defined function missing body block",
            ));
        }
        if helper.blocks.iter().any(|b| {
            !matches!(
                b.last(),
                Some(
                    LlvmInst::Br { .. }
                        | LlvmInst::BrCond { .. }
                        | LlvmInst::Ret(_)
                        | LlvmInst::Unreachable
                        | LlvmInst::Switch { .. }
                        | LlvmInst::UnsupportedTerminator(_)
                )
            )
        }) {
            return Err(ShaderBridgeError::Malformed(
                "DXIL helper block missing terminator",
            ));
        }
        if !types_compatible(module, call_ty, helper_ret) {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "mismatched function call signature in DXIL",
            ));
        }
        let helper_insts: usize = helper.blocks.iter().map(Vec::len).sum();
        let helper_ret_blocks = helper
            .blocks
            .iter()
            .filter(|b| matches!(b.last(), Some(LlvmInst::Ret(_))))
            .count();
        let added_phi = usize::from(res_id != usize::MAX && helper_ret_blocks >= 2);
        let added_insts = helper_insts.saturating_add(added_phi);
        inline_budget_check(
            total_insts,
            added_insts,
            func.blocks.len(),
            1usize.saturating_add(helper.blocks.len()),
        )?;

        let old_block_count = func.blocks.len();
        let cont_bb = old_block_count;
        let helper_entry = old_block_count + 1;
        let suffix = func.blocks[bb].split_off(ii + 1);
        let removed = func.blocks[bb]
            .pop()
            .ok_or(ShaderBridgeError::Malformed("DXIL inlining call missing"))?;
        if !matches!(removed, LlvmInst::Call { .. }) {
            return Err(ShaderBridgeError::Malformed("DXIL inlining call missing"));
        }
        func.blocks.push(suffix);
        func.blocks[bb].push(LlvmInst::Br { dest: helper_entry });
        for block in func.blocks.iter_mut() {
            for inst in block.iter_mut() {
                if let LlvmInst::Phi { incoming, .. } = inst {
                    for (_, pred) in incoming.iter_mut() {
                        if *pred == bb {
                            *pred = cont_bb;
                        }
                    }
                }
            }
        }

        let mut value_map: HashMap<usize, usize> = HashMap::new();
        let param_end =
            global_count
                .checked_add(helper_params.len())
                .ok_or(ShaderBridgeError::Malformed(
                    "DXIL helper value types missing",
                ))?;
        if helper.val_types.len() < param_end {
            return Err(ShaderBridgeError::Malformed(
                "DXIL helper value types missing",
            ));
        }
        for (pi, &arg) in args.iter().enumerate() {
            value_map.insert(global_count + pi, arg);
        }
        let mut const_ids: Vec<usize> = helper.consts.keys().copied().collect();
        const_ids.sort_unstable();
        for &old_id in &const_ids {
            if old_id < param_end {
                return Err(ShaderBridgeError::Malformed(
                    "invalid helper constant value ID in DXIL",
                ));
            }
            let Some(&old_ty) = helper.val_types.get(old_id) else {
                return Err(ShaderBridgeError::Malformed(
                    "DXIL helper value types missing",
                ));
            };
            let new_id = func.val_types.len();
            func.val_types.push(old_ty);
            if value_map.insert(old_id, new_id).is_some() {
                return Err(ShaderBridgeError::Malformed(
                    "duplicate helper value mapping in DXIL",
                ));
            }
        }
        for old_block in &helper.blocks {
            for inst in old_block {
                let Some(old_res) = instruction_result_id(inst) else {
                    continue;
                };
                if old_res < param_end {
                    return Err(ShaderBridgeError::Malformed(
                        "invalid helper result value ID in DXIL",
                    ));
                }
                let Some(&old_ty) = helper.val_types.get(old_res) else {
                    return Err(ShaderBridgeError::Malformed(
                        "DXIL helper value types missing",
                    ));
                };
                let new_id = func.val_types.len();
                func.val_types.push(old_ty);
                if value_map.insert(old_res, new_id).is_some() {
                    return Err(ShaderBridgeError::Malformed(
                        "duplicate helper value mapping in DXIL",
                    ));
                }
            }
        }
        for &old_id in &const_ids {
            let new_id = *value_map.get(&old_id).ok_or(ShaderBridgeError::Malformed(
                "unresolved helper value in DXIL",
            ))?;
            let old_c = helper
                .consts
                .get(&old_id)
                .ok_or(ShaderBridgeError::Malformed(
                    "unresolved helper constant in DXIL",
                ))?;
            let new_c = remap_helper_const(old_c, global_count, &value_map)?;
            func.consts.insert(new_id, new_c);
        }

        let block_map: Vec<usize> = (0..helper.blocks.len()).map(|j| helper_entry + j).collect();
        func.blocks
            .resize_with(helper_entry + helper.blocks.len(), Vec::new);
        let mut return_blocks: Vec<(usize, usize)> = Vec::new();
        for (j, old_block) in helper.blocks.iter().enumerate() {
            let new_bb = helper_entry + j;
            let mut cloned = Vec::with_capacity(old_block.len());
            for (inst_idx, inst) in old_block.iter().enumerate() {
                let remap_v = |v: usize| -> Result<usize, ShaderBridgeError> {
                    remap_helper_value(v, global_count, &value_map)
                };
                let remap_b = |b: usize| -> Result<usize, ShaderBridgeError> {
                    block_map
                        .get(b)
                        .copied()
                        .ok_or(ShaderBridgeError::Malformed(
                            "invalid helper block target in DXIL",
                        ))
                };
                match inst {
                    LlvmInst::Ret(opt) => {
                        if inst_idx + 1 != old_block.len() {
                            return Err(ShaderBridgeError::Malformed(
                                "instruction after terminator in DXIL block",
                            ));
                        }
                        if let Some(v) = opt {
                            return_blocks.push((new_bb, remap_v(*v)?));
                        }
                        cloned.push(LlvmInst::Br { dest: cont_bb });
                    }
                    LlvmInst::BinOp {
                        res_id,
                        ty,
                        lhs,
                        rhs,
                        opcode,
                    } => cloned.push(LlvmInst::BinOp {
                        res_id: remap_helper_result(*res_id, &value_map)?,
                        ty: *ty,
                        lhs: remap_v(*lhs)?,
                        rhs: remap_v(*rhs)?,
                        opcode: *opcode,
                    }),
                    LlvmInst::Cast {
                        res_id,
                        ty,
                        val,
                        opcode,
                    } => cloned.push(LlvmInst::Cast {
                        res_id: remap_helper_result(*res_id, &value_map)?,
                        ty: *ty,
                        val: remap_v(*val)?,
                        opcode: *opcode,
                    }),
                    LlvmInst::Cmp {
                        res_id,
                        lhs,
                        rhs,
                        pred,
                    } => cloned.push(LlvmInst::Cmp {
                        res_id: remap_helper_result(*res_id, &value_map)?,
                        lhs: remap_v(*lhs)?,
                        rhs: remap_v(*rhs)?,
                        pred: *pred,
                    }),
                    LlvmInst::Select {
                        res_id,
                        ty,
                        cond,
                        t_val,
                        f_val,
                    } => cloned.push(LlvmInst::Select {
                        res_id: remap_helper_result(*res_id, &value_map)?,
                        ty: *ty,
                        cond: remap_v(*cond)?,
                        t_val: remap_v(*t_val)?,
                        f_val: remap_v(*f_val)?,
                    }),
                    LlvmInst::ExtractVal {
                        res_id,
                        agg,
                        indices,
                    } => {
                        cloned.push(LlvmInst::ExtractVal {
                            res_id: remap_helper_result(*res_id, &value_map)?,
                            agg: remap_v(*agg)?,
                            indices: indices.clone(),
                        });
                    }
                    LlvmInst::InsertVal {
                        res_id,
                        agg_ty,
                        agg,
                        val,
                        indices,
                    } => {
                        cloned.push(LlvmInst::InsertVal {
                            res_id: remap_helper_result(*res_id, &value_map)?,
                            agg_ty: *agg_ty,
                            agg: remap_v(*agg)?,
                            val: remap_v(*val)?,
                            indices: indices.clone(),
                        });
                    }
                    LlvmInst::Alloca { res_id, elem_ty } => cloned.push(LlvmInst::Alloca {
                        res_id: remap_helper_result(*res_id, &value_map)?,
                        elem_ty: *elem_ty,
                    }),
                    LlvmInst::Gep {
                        res_id,
                        ptr,
                        indices,
                    } => {
                        let mut new_indices = Vec::with_capacity(indices.len());
                        for &idx in indices {
                            new_indices.push(remap_v(idx)?);
                        }
                        cloned.push(LlvmInst::Gep {
                            res_id: remap_helper_result(*res_id, &value_map)?,
                            ptr: remap_v(*ptr)?,
                            indices: new_indices,
                        });
                    }
                    LlvmInst::Load { res_id, ty, ptr } => cloned.push(LlvmInst::Load {
                        res_id: remap_helper_result(*res_id, &value_map)?,
                        ty: *ty,
                        ptr: remap_v(*ptr)?,
                    }),
                    LlvmInst::Store { ptr, val } => cloned.push(LlvmInst::Store {
                        ptr: remap_v(*ptr)?,
                        val: remap_v(*val)?,
                    }),
                    LlvmInst::AtomicRmw {
                        res_id,
                        ty,
                        ptr,
                        val,
                        op_code,
                        volatile,
                        ordering,
                        synch_scope,
                    } => cloned.push(LlvmInst::AtomicRmw {
                        res_id: remap_helper_result(*res_id, &value_map)?,
                        ty: *ty,
                        ptr: remap_v(*ptr)?,
                        val: remap_v(*val)?,
                        op_code: *op_code,
                        volatile: *volatile,
                        ordering: *ordering,
                        synch_scope: *synch_scope,
                    }),
                    LlvmInst::Call {
                        res_id,
                        ty,
                        callee,
                        args,
                        fnty,
                    } => {
                        let new_res = if *res_id == usize::MAX {
                            usize::MAX
                        } else {
                            remap_helper_result(*res_id, &value_map)?
                        };
                        let mut new_args = Vec::with_capacity(args.len());
                        for &arg in args {
                            new_args.push(remap_v(arg)?);
                        }
                        cloned.push(LlvmInst::Call {
                            res_id: new_res,
                            ty: *ty,
                            callee: remap_v(*callee)?,
                            args: new_args,
                            fnty: *fnty,
                        });
                    }
                    LlvmInst::Phi {
                        res_id,
                        ty,
                        incoming,
                    } => {
                        let mut new_incoming = Vec::with_capacity(incoming.len());
                        for &(v, pred) in incoming {
                            new_incoming.push((remap_v(v)?, remap_b(pred)?));
                        }
                        cloned.push(LlvmInst::Phi {
                            res_id: remap_helper_result(*res_id, &value_map)?,
                            ty: *ty,
                            incoming: new_incoming,
                        });
                    }
                    LlvmInst::Br { dest } => {
                        cloned.push(LlvmInst::Br {
                            dest: remap_b(*dest)?,
                        });
                    }
                    LlvmInst::BrCond {
                        cond,
                        true_bb,
                        false_bb,
                    } => cloned.push(LlvmInst::BrCond {
                        cond: remap_v(*cond)?,
                        true_bb: remap_b(*true_bb)?,
                        false_bb: remap_b(*false_bb)?,
                    }),
                    LlvmInst::Unreachable => cloned.push(LlvmInst::Unreachable),
                    LlvmInst::Switch {
                        cond,
                        cond_ty,
                        default_bb,
                        cases,
                    } => {
                        let mut new_cases = Vec::with_capacity(cases.len());
                        for &(lit, bb) in cases {
                            new_cases.push((lit, remap_b(bb)?));
                        }
                        cloned.push(LlvmInst::Switch {
                            cond: remap_v(*cond)?,
                            cond_ty: *cond_ty,
                            default_bb: remap_b(*default_bb)?,
                            cases: new_cases,
                        });
                    }
                    LlvmInst::UnsupportedTerminator(k) => {
                        cloned.push(LlvmInst::UnsupportedTerminator(*k));
                    }
                    LlvmInst::AuditPlaceholder { res_id } => {
                        cloned.push(LlvmInst::AuditPlaceholder { res_id: *res_id });
                    }
                }
            }
            func.blocks[new_bb] = cloned;
        }

        if res_id != usize::MAX {
            if return_blocks.len() == 1 {
                let (_, ret_val) = return_blocks[0];
                if ret_val == res_id {
                    return Err(ShaderBridgeError::Malformed(
                        "unresolved helper value in DXIL",
                    ));
                }
                check_return_value_type(module, &func, ret_val, call_ty)?;
                substitute_value(&mut func, res_id, ret_val);
            } else if return_blocks.len() >= 2 {
                let scalar = matches!(
                    module.types.get(call_ty),
                    Some(LlvmType::Float)
                        | Some(LlvmType::Half)
                        | Some(LlvmType::Double)
                        | Some(LlvmType::Integer(_))
                );
                if !scalar {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "multi-return non-scalar helper call in DXIL",
                    ));
                }
                let mut incoming = Vec::with_capacity(return_blocks.len());
                let mut seen_blocks = std::collections::HashSet::new();
                for &(ret_bb, ret_val) in &return_blocks {
                    if !seen_blocks.insert(ret_bb) {
                        continue;
                    }
                    check_return_value_type(module, &func, ret_val, call_ty)?;
                    incoming.push((ret_val, ret_bb));
                }
                func.blocks[cont_bb].insert(
                    0,
                    LlvmInst::Phi {
                        res_id,
                        ty: call_ty,
                        incoming,
                    },
                );
            }
        }
        total_insts = total_insts.saturating_add(added_insts);
    }

    for inst in func.all_insts() {
        if let LlvmInst::Call { callee, .. } = inst
            && let CalleeClass::Helper(_) = classify_callee(module, &func, *callee)?
        {
            return Err(ShaderBridgeError::Malformed(
                "unresolved non-dx.op call after inlining",
            ));
        }
    }
    Ok(func)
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
}

pub(crate) fn compile_dxil_to_spirv_with_container(
    container: &DxbcContainer<'_>,
    dxil_bytes: &[u8],
    expected_stage: ShaderStage,
    root_sig: Option<&NyrsRootSignature>,
) -> Result<Vec<u32>, ShaderBridgeError> {
    let (header, bitcode) = parse_dxil_program_header(dxil_bytes)?;
    if header.stage != expected_stage {
        return Err(ShaderBridgeError::Malformed(
            "DXIL shader stage does not match pipeline stage",
        ));
    }
    let mut module = parse_dxil_bitcode(header, bitcode)?;
    let mut inlined = inline_entry_calls(&module)?;
    let cfg_meta = crate::dxil_cfg::normalize_cfg(&mut module.types, &mut inlined)?;
    emit_dxil_spirv(container, &module, &inlined, &cfg_meta, root_sig)
}

#[derive(Clone, Copy)]
enum BufferSource {
    RootDescriptor { member_idx: usize },
    TableSlot { member_idx: usize, byte_offset: u32 },
}

#[derive(Clone, Copy)]
enum CbvSource {
    Buffer(BufferSource),
    Constants {
        base_member_idx: usize,
        dword_count: u32,
    },
}

#[derive(Clone, Copy)]
enum SamplerSource {
    StaticSampler { member_idx: usize, byte_offset: u32 },
    TableSlot { member_idx: usize, byte_offset: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SpirvScalarTy {
    Void,
    Bool,
    I32,
    U32,
    F32,
    U64,
}

#[derive(Clone, Debug)]
pub(crate) enum DxilAggElem {
    Scalar(u32, SpirvScalarTy),
    Aggregate(Vec<DxilAggElem>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DxilPtrKind {
    Function,
    Private,
    Workgroup,
}

impl DxilPtrKind {
    const fn storage_class(self) -> u32 {
        match self {
            Self::Function => SC_FUNCTION,
            Self::Private => SC_PRIVATE,
            Self::Workgroup => SC_WORKGROUP,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum DxilVal {
    Scalar(u32, SpirvScalarTy),
    Aggregate(Vec<DxilAggElem>),
    Ptr {
        spv_ptr_id: u32,
        backing_scalar_ty: SpirvScalarTy,
        view_scalar_ty: SpirvScalarTy,
        is_array_root: bool,
        array_len: Option<u32>,
        kind: DxilPtrKind,
        is_readonly: bool,
    },
    Handle {
        class: u8,
        register: u32,
        space: u32,
        stride: u32,
        kind: u32,
    },
    HeapHandle {
        index_id: u32,
        is_sampler: bool,
        class: u8,
        stride: u32,
        kind: u32,
    },
}

impl DxilVal {
    pub(crate) fn scalar_aggregate(fields: Vec<(u32, SpirvScalarTy)>) -> Self {
        Self::Aggregate(
            fields
                .into_iter()
                .map(|(id, ty)| DxilAggElem::Scalar(id, ty))
                .collect(),
        )
    }
}

fn agg_elem_shape_compatible(existing: &DxilAggElem, incoming: &DxilAggElem) -> bool {
    match (existing, incoming) {
        (DxilAggElem::Scalar(_, a), DxilAggElem::Scalar(_, b)) => {
            a == b
                || matches!(
                    (a, b),
                    (SpirvScalarTy::I32, SpirvScalarTy::U32)
                        | (SpirvScalarTy::U32, SpirvScalarTy::I32)
                )
        }
        (DxilAggElem::Aggregate(ea), DxilAggElem::Aggregate(eb)) => {
            ea.len() == eb.len()
                && ea
                    .iter()
                    .zip(eb.iter())
                    .all(|(x, y)| agg_elem_shape_compatible(x, y))
        }
        _ => false,
    }
}

pub(crate) fn reject_u64_dxop(s: SpirvScalarTy) -> Result<(), ShaderBridgeError> {
    if s == SpirvScalarTy::U64 {
        Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported 64-bit integer dx.op operand in DXIL",
        ))
    } else {
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_dxil_val(
    module: &DxilModule,
    func: &LlvmFunction,
    vid: usize,
    vals: &mut HashMap<usize, DxilVal>,
    b: &mut SpvBuilder,
    op_types: &crate::dxil_ops::DxilOpTypes,
    u32_consts: &mut HashMap<u32, u32>,
    i32_consts: &mut HashMap<i32, u32>,
    f32_consts: &mut HashMap<u32, u32>,
    u64_consts: &mut HashMap<u64, u32>,
) -> Result<DxilVal, ShaderBridgeError> {
    if let Some(v) = vals.get(&vid) {
        return Ok(v.clone());
    }
    let get_u32_c = |b: &mut SpvBuilder, map: &mut HashMap<u32, u32>, val: u32| -> u32 {
        if let Some(&id) = map.get(&val) {
            id
        } else {
            let id = b.alloc();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_CONSTANT,
                &[op_types.ty_u32, id, val],
            );
            map.insert(val, id);
            id
        }
    };
    let get_i32_c = |b: &mut SpvBuilder, map: &mut HashMap<i32, u32>, val: i32| -> u32 {
        if let Some(&id) = map.get(&val) {
            id
        } else {
            let id = b.alloc();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_CONSTANT,
                &[op_types.ty_i32, id, val as u32],
            );
            map.insert(val, id);
            id
        }
    };
    let get_f32_c = |b: &mut SpvBuilder, map: &mut HashMap<u32, u32>, bits: u32| -> u32 {
        if let Some(&id) = map.get(&bits) {
            id
        } else {
            let id = b.alloc();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_CONSTANT,
                &[op_types.ty_f32, id, bits],
            );
            map.insert(bits, id);
            id
        }
    };
    let get_u64_c = |b: &mut SpvBuilder,
                     map: &mut HashMap<u64, u32>,
                     u32_map: &mut HashMap<u32, u32>,
                     bits: u64|
     -> u32 {
        if let Some(&id) = map.get(&bits) {
            id
        } else {
            let lo = get_u32_c(b, u32_map, bits as u32);
            let hi = get_u32_c(b, u32_map, (bits >> 32) as u32);
            let id = b.alloc();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_CONSTANT_COMPOSITE,
                &[op_types.ty_v2u32, id, lo, hi],
            );
            map.insert(bits, id);
            id
        }
    };
    if let Some(c) = func
        .consts
        .get(&vid)
        .or_else(|| module.global_consts.get(&vid))
    {
        let dv = match c {
            LlvmConst::Int(ty, v) => match module.types.get(*ty) {
                Some(LlvmType::Integer(1)) => {
                    let id = if *v != 0 {
                        let tid = b.alloc();
                        SpvBuilder::emit(&mut b.types_consts, 41, &[op_types.ty_bool, tid]);
                        tid
                    } else {
                        op_types.c_bool_false
                    };
                    DxilVal::Scalar(id, SpirvScalarTy::Bool)
                }
                Some(LlvmType::Integer(64)) => {
                    let id = get_u64_c(b, u64_consts, u32_consts, *v as u64);
                    DxilVal::Scalar(id, SpirvScalarTy::U64)
                }
                _ => {
                    let id = get_i32_c(b, i32_consts, *v as i32);
                    DxilVal::Scalar(id, SpirvScalarTy::I32)
                }
            },
            LlvmConst::Float(bits) => {
                let id = get_f32_c(b, f32_consts, *bits);
                DxilVal::Scalar(id, SpirvScalarTy::F32)
            }
            LlvmConst::Null(ty) | LlvmConst::Undef(ty) => match module.types.get(*ty) {
                Some(LlvmType::Struct(_) | LlvmType::Array(_, _)) => {
                    let mut leaves = 0usize;
                    let elem = materialize_zero_or_undef(
                        &module.types,
                        *ty,
                        0,
                        &mut leaves,
                        op_types.c_f32_0,
                        op_types.c_bool_false,
                        op_types.c_u32_0,
                        op_types.c_v2u32_0,
                    )?;
                    match elem {
                        DxilAggElem::Aggregate(elems) => DxilVal::Aggregate(elems),
                        DxilAggElem::Scalar(id, s) => DxilVal::Scalar(id, s),
                    }
                }
                Some(LlvmType::Integer(64)) => {
                    DxilVal::Scalar(op_types.c_v2u32_0, SpirvScalarTy::U64)
                }
                _ => match module.types.get(*ty) {
                    Some(LlvmType::Float | LlvmType::Half | LlvmType::Double) => {
                        DxilVal::Scalar(op_types.c_f32_0, SpirvScalarTy::F32)
                    }
                    Some(LlvmType::Integer(1)) => {
                        DxilVal::Scalar(op_types.c_bool_false, SpirvScalarTy::Bool)
                    }
                    _ => DxilVal::Scalar(get_u32_c(b, u32_consts, 0), SpirvScalarTy::U32),
                },
            },
            LlvmConst::Aggregate(_) => {
                let Some(&val_ty) = func.val_types.get(vid) else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "aggregate constant in DXIL",
                    ));
                };
                if !matches!(
                    module.types.get(val_ty),
                    Some(LlvmType::Struct(_) | LlvmType::Array(_, _))
                ) {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "aggregate constant in DXIL",
                    ));
                }
                let mut leaves = 0usize;
                let elem = materialize_const_elem(
                    module,
                    func,
                    vid,
                    val_ty,
                    0,
                    &mut leaves,
                    b,
                    op_types.ty_bool,
                    op_types.ty_u32,
                    op_types.ty_i32,
                    op_types.ty_f32,
                    op_types.ty_v2u32,
                    op_types.c_f32_0,
                    op_types.c_bool_false,
                    op_types.c_u32_0,
                    op_types.c_v2u32_0,
                    u32_consts,
                    i32_consts,
                    f32_consts,
                    u64_consts,
                )?;
                match elem {
                    DxilAggElem::Aggregate(elems) => DxilVal::Aggregate(elems),
                    DxilAggElem::Scalar(id, s) => DxilVal::Scalar(id, s),
                }
            }
            LlvmConst::Data(_) | LlvmConst::CeGep { .. } => {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "aggregate constant in DXIL",
                ));
            }
        };
        vals.insert(vid, dv.clone());
        return Ok(dv);
    }
    Err(ShaderBridgeError::Malformed("unresolved DXIL SSA value"))
}

#[allow(clippy::too_many_arguments)]
fn materialize_zero_or_undef(
    types: &[LlvmType],
    ty_id: usize,
    depth: usize,
    leaves: &mut usize,
    c_f32_0: u32,
    c_bool_false: u32,
    c_u32_0: u32,
    c_v2u32_0: u32,
) -> Result<DxilAggElem, ShaderBridgeError> {
    if depth > MAX_AGGREGATE_DEPTH {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "aggregate nesting depth exceeded in DXIL",
        ));
    }
    match types.get(ty_id) {
        Some(LlvmType::Float | LlvmType::Half | LlvmType::Double) => {
            *leaves += 1;
            if *leaves > MAX_AGGREGATE_LEAVES {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            Ok(DxilAggElem::Scalar(c_f32_0, SpirvScalarTy::F32))
        }
        Some(LlvmType::Integer(1)) => {
            *leaves += 1;
            if *leaves > MAX_AGGREGATE_LEAVES {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            Ok(DxilAggElem::Scalar(c_bool_false, SpirvScalarTy::Bool))
        }
        Some(LlvmType::Integer(64)) => {
            *leaves += 1;
            if *leaves > MAX_AGGREGATE_LEAVES {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            Ok(DxilAggElem::Scalar(c_v2u32_0, SpirvScalarTy::U64))
        }
        Some(LlvmType::Integer(_)) => {
            *leaves += 1;
            if *leaves > MAX_AGGREGATE_LEAVES {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            Ok(DxilAggElem::Scalar(c_u32_0, SpirvScalarTy::U32))
        }
        Some(LlvmType::Struct(fields)) => {
            let mut out = Vec::with_capacity(fields.len());
            for &ft in fields {
                out.push(materialize_zero_or_undef(
                    types,
                    ft,
                    depth + 1,
                    leaves,
                    c_f32_0,
                    c_bool_false,
                    c_u32_0,
                    c_v2u32_0,
                )?);
            }
            Ok(DxilAggElem::Aggregate(out))
        }
        Some(LlvmType::Array(elem_ty, count)) => {
            if *count > MAX_AGGREGATE_LEAVES as u64 {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            if *count == 0 {
                return Ok(DxilAggElem::Aggregate(Vec::new()));
            }
            let mut elem_leaves = 0usize;
            let elem = materialize_zero_or_undef(
                types,
                *elem_ty,
                depth + 1,
                &mut elem_leaves,
                c_f32_0,
                c_bool_false,
                c_u32_0,
                c_v2u32_0,
            )?;
            let total_add = (*count as usize).checked_mul(elem_leaves).ok_or(
                ShaderBridgeError::UnsupportedDxil("unsupported aggregate constant in DXIL"),
            )?;
            *leaves = leaves
                .checked_add(total_add)
                .ok_or(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ))?;
            if *leaves > MAX_AGGREGATE_LEAVES {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            Ok(DxilAggElem::Aggregate(vec![elem; *count as usize]))
        }
        _ => Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported aggregate element type in DXIL",
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn materialize_const_elem(
    module: &DxilModule,
    func: &LlvmFunction,
    vid: usize,
    expected_ty: usize,
    depth: usize,
    leaves: &mut usize,
    b: &mut SpvBuilder,
    ty_bool: u32,
    ty_u32: u32,
    ty_i32: u32,
    ty_f32: u32,
    ty_v2u32: u32,
    c_f32_0: u32,
    c_bool_false: u32,
    c_u32_0: u32,
    c_v2u32_0: u32,
    u32_consts: &mut HashMap<u32, u32>,
    i32_consts: &mut HashMap<i32, u32>,
    f32_consts: &mut HashMap<u32, u32>,
    u64_consts: &mut HashMap<u64, u32>,
) -> Result<DxilAggElem, ShaderBridgeError> {
    if depth > MAX_AGGREGATE_DEPTH {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "aggregate nesting depth exceeded in DXIL",
        ));
    }
    let Some(c) = func
        .consts
        .get(&vid)
        .or_else(|| module.global_consts.get(&vid))
    else {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "aggregate constant in DXIL",
        ));
    };
    match c {
        LlvmConst::Null(ty) | LlvmConst::Undef(ty) => {
            if !types_compatible(module, *ty, expected_ty) {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            materialize_zero_or_undef(
                &module.types,
                expected_ty,
                depth,
                leaves,
                c_f32_0,
                c_bool_false,
                c_u32_0,
                c_v2u32_0,
            )
        }
        LlvmConst::Int(ty, v) => {
            if !types_compatible(module, *ty, expected_ty) {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            *leaves += 1;
            if *leaves > MAX_AGGREGATE_LEAVES {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            match module.types.get(*ty) {
                Some(LlvmType::Integer(1)) => {
                    let id = if *v != 0 {
                        let tid = b.alloc();
                        SpvBuilder::emit(&mut b.types_consts, 41, &[ty_bool, tid]);
                        tid
                    } else {
                        c_bool_false
                    };
                    Ok(DxilAggElem::Scalar(id, SpirvScalarTy::Bool))
                }
                Some(LlvmType::Integer(64)) => {
                    let bits = *v as u64;
                    let id = if let Some(&existing) = u64_consts.get(&bits) {
                        existing
                    } else {
                        let lo = *u32_consts.entry(bits as u32).or_insert_with(|| {
                            let cid = b.alloc();
                            SpvBuilder::emit(
                                &mut b.types_consts,
                                OP_CONSTANT,
                                &[ty_u32, cid, bits as u32],
                            );
                            cid
                        });
                        let hi_val = (bits >> 32) as u32;
                        let hi = *u32_consts.entry(hi_val).or_insert_with(|| {
                            let cid = b.alloc();
                            SpvBuilder::emit(
                                &mut b.types_consts,
                                OP_CONSTANT,
                                &[ty_u32, cid, hi_val],
                            );
                            cid
                        });
                        let cid = b.alloc();
                        SpvBuilder::emit(
                            &mut b.types_consts,
                            OP_CONSTANT_COMPOSITE,
                            &[ty_v2u32, cid, lo, hi],
                        );
                        u64_consts.insert(bits, cid);
                        cid
                    };
                    Ok(DxilAggElem::Scalar(id, SpirvScalarTy::U64))
                }
                Some(LlvmType::Integer(_)) => {
                    let iv = *v as i32;
                    let id = *i32_consts.entry(iv).or_insert_with(|| {
                        let cid = b.alloc();
                        SpvBuilder::emit(
                            &mut b.types_consts,
                            OP_CONSTANT,
                            &[ty_i32, cid, iv as u32],
                        );
                        cid
                    });
                    Ok(DxilAggElem::Scalar(id, SpirvScalarTy::I32))
                }
                _ => Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate element type in DXIL",
                )),
            }
        }
        LlvmConst::Float(bits) => {
            if !matches!(
                module.types.get(expected_ty),
                Some(LlvmType::Float | LlvmType::Half | LlvmType::Double)
            ) {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            *leaves += 1;
            if *leaves > MAX_AGGREGATE_LEAVES {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            let id = *f32_consts.entry(*bits).or_insert_with(|| {
                let cid = b.alloc();
                SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_f32, cid, *bits]);
                cid
            });
            Ok(DxilAggElem::Scalar(id, SpirvScalarTy::F32))
        }
        LlvmConst::Aggregate(elems) => match module.types.get(expected_ty) {
            Some(LlvmType::Struct(fields)) => {
                if fields.len() != elems.len() {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported aggregate constant in DXIL",
                    ));
                }
                let mut out = Vec::with_capacity(elems.len());
                for (&elem_vid, &ft) in elems.iter().zip(fields.iter()) {
                    out.push(materialize_const_elem(
                        module,
                        func,
                        elem_vid,
                        ft,
                        depth + 1,
                        leaves,
                        b,
                        ty_bool,
                        ty_u32,
                        ty_i32,
                        ty_f32,
                        ty_v2u32,
                        c_f32_0,
                        c_bool_false,
                        c_u32_0,
                        c_v2u32_0,
                        u32_consts,
                        i32_consts,
                        f32_consts,
                        u64_consts,
                    )?);
                }
                Ok(DxilAggElem::Aggregate(out))
            }
            Some(LlvmType::Array(elem_ty, count)) => {
                if *count > MAX_AGGREGATE_LEAVES as u64 || (*count as usize) != elems.len() {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported aggregate constant in DXIL",
                    ));
                }
                let mut out = Vec::with_capacity(elems.len());
                for &elem_vid in elems {
                    out.push(materialize_const_elem(
                        module,
                        func,
                        elem_vid,
                        *elem_ty,
                        depth + 1,
                        leaves,
                        b,
                        ty_bool,
                        ty_u32,
                        ty_i32,
                        ty_f32,
                        ty_v2u32,
                        c_f32_0,
                        c_bool_false,
                        c_u32_0,
                        c_v2u32_0,
                        u32_consts,
                        i32_consts,
                        f32_consts,
                        u64_consts,
                    )?);
                }
                Ok(DxilAggElem::Aggregate(out))
            }
            _ => Err(ShaderBridgeError::UnsupportedDxil(
                "aggregate constant in DXIL",
            )),
        },
        LlvmConst::Data(_) | LlvmConst::CeGep { .. } => Err(ShaderBridgeError::UnsupportedDxil(
            "aggregate constant in DXIL",
        )),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum NodeId {
    Real(usize),
    Synth(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SynthKind {
    /// Selection-merge trampoline (emits first for equal owner RPO position).
    SelMerge = 0,
    /// Loop synthetic continue block (sole back-edge block to `H_hdr`).
    Continue = 1,
    /// Loop-merge trampoline when the natural exit is shared or non-dominated.
    LoopMerge = 2,
}

#[derive(Clone, Debug)]
struct SynthBlock {
    kind: SynthKind,
    /// DXIL block whose RPO position governs emission ordering among sibling trampolines.
    owner: usize,
    /// Real DXIL block after which this synthetic block is emitted.
    anchor: usize,
    /// Ultimate real DXIL destination block (for bottom-up `OpPhi` resolution).
    ultimate_dest: usize,
    /// Next emitted node, or `None` for unreachable `OpUnreachable` merge blocks.
    target: Option<NodeId>,
}

struct DxilCfg {
    rpo: Vec<usize>,
    rpo_pos: Vec<usize>,
    reachable: Vec<bool>,
    #[allow(dead_code)]
    idom: Vec<usize>,
    /// DFS entry/exit times on the dominator tree for O(1) dominance queries.
    dom_tin: Vec<usize>,
    dom_tout: Vec<usize>,
    #[allow(dead_code)]
    loop_latches: HashMap<usize, Vec<usize>>,
    #[allow(dead_code)]
    loop_body: HashMap<usize, std::collections::HashSet<usize>>,
    /// Logical natural exit block per loop header (pre-trampoline).
    #[allow(dead_code)]
    loop_exit: HashMap<usize, usize>,
    /// Emitted `OpLoopMerge` merge target node per loop header.
    loop_merge_node: HashMap<usize, NodeId>,
    /// Emitted `OpLoopMerge` continue target node per loop header.
    loop_cont_node: HashMap<usize, NodeId>,
    /// Loop headers split into `H_hdr` (`OpLoopMerge` + `OpBranch`) and `H_body`.
    loop_hdr_split: std::collections::HashSet<usize>,
    /// Emitted `OpSelectionMerge` target node per selection header block (or split `H_body`).
    sel_merge_node: HashMap<usize, NodeId>,
    /// Synthetic blocks (`SelMerge`, `Continue`, `LoopMerge`) and their emission metadata.
    synth_blocks: Vec<SynthBlock>,
    /// Anchor real block -> ordered list of `SynthBlock` indices to emit immediately after it.
    synth_after: HashMap<usize, Vec<usize>>,
    /// Effective emitted target for every original CFG edge `(u, v)`.
    edge_target: HashMap<(usize, usize), NodeId>,
}

impl DxilCfg {
    fn compute_idom(
        num_nodes: usize,
        entry: usize,
        rpo: &[usize],
        rpo_pos: &[usize],
        preds: &[Vec<usize>],
    ) -> Vec<usize> {
        let mut idom = vec![usize::MAX; num_nodes];
        idom[entry] = entry;
        let intersect = |mut b1: usize, mut b2: usize, idom: &[usize]| -> usize {
            while b1 != b2 {
                while rpo_pos[b1] > rpo_pos[b2] {
                    b1 = idom[b1];
                }
                while rpo_pos[b2] > rpo_pos[b1] {
                    b2 = idom[b2];
                }
            }
            b1
        };
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo {
                if b == entry {
                    continue;
                }
                let mut iter = preds[b].iter().copied().filter(|&p| idom[p] != usize::MAX);
                let Some(first_p) = iter.next() else {
                    continue;
                };
                let mut new_idom = first_p;
                for p in iter {
                    new_idom = intersect(p, new_idom, &idom);
                }
                if idom[b] != new_idom {
                    idom[b] = new_idom;
                    changed = true;
                }
            }
        }
        idom
    }

    #[inline]
    fn dominates_ts(
        reachable: &[bool],
        dom_tin: &[usize],
        dom_tout: &[usize],
        a: usize,
        b: usize,
    ) -> bool {
        a < reachable.len()
            && b < reachable.len()
            && reachable[a]
            && reachable[b]
            && dom_tin[a] <= dom_tin[b]
            && dom_tout[b] <= dom_tout[a]
    }

    #[allow(dead_code)]
    fn dominates(&self, a: usize, b: usize) -> bool {
        Self::dominates_ts(&self.reachable, &self.dom_tin, &self.dom_tout, a, b)
    }

    #[allow(clippy::too_many_arguments)]
    fn contract_backedge_target(
        u: usize,
        target: usize,
        loop_exit: &HashMap<usize, usize>,
        stop_header: Option<usize>,
        scope: Option<&std::collections::HashSet<usize>>,
        reachable: &[bool],
        dom_tin: &[usize],
        dom_tout: &[usize],
    ) -> Option<usize> {
        let mut cur = target;
        let mut steps = 0usize;
        while Self::dominates_ts(reachable, dom_tin, dom_tout, cur, u) {
            if steps >= loop_exit.len() {
                return None;
            }
            steps += 1;
            if Some(cur) == stop_header {
                return None;
            }
            let &ex = loop_exit.get(&cur)?;
            if ex == cur {
                return None;
            }
            if scope.is_some_and(|body| !body.contains(&ex)) {
                return None;
            }
            cur = ex;
        }
        if scope.is_some_and(|body| !body.contains(&cur)) {
            return None;
        }
        Some(cur)
    }

    fn compute_forward_ipdom(
        n: usize,
        rpo: &[usize],
        succs: &[Vec<usize>],
        loop_exit: &HashMap<usize, usize>,
        reachable: &[bool],
        dom_tin: &[usize],
        dom_tout: &[usize],
    ) -> Vec<usize> {
        let vexit = n;
        let mut rev_succs = vec![Vec::new(); n + 1];
        let mut rev_preds = vec![Vec::new(); n + 1];
        for &u in rpo {
            let mut has_fwd = false;
            for &v in &succs[u] {
                let dest = if Self::dominates_ts(reachable, dom_tin, dom_tout, v, u) {
                    Self::contract_backedge_target(
                        u, v, loop_exit, None, None, reachable, dom_tin, dom_tout,
                    )
                } else {
                    Some(v)
                };
                if let Some(d) = dest {
                    if !rev_preds[u].contains(&d) {
                        rev_succs[d].push(u);
                        rev_preds[u].push(d);
                    }
                    has_fwd = true;
                }
            }
            if !has_fwd {
                rev_succs[vexit].push(u);
                rev_preds[u].push(vexit);
            }
        }

        let mut rev_visited = vec![false; n + 1];
        let mut rev_post = Vec::with_capacity(n + 1);
        let mut rev_stack: Vec<(usize, usize)> = vec![(vexit, 0)];
        rev_visited[vexit] = true;
        while let Some((u, idx)) = rev_stack.last_mut() {
            let u = *u;
            if *idx < rev_succs[u].len() {
                let v = rev_succs[u][*idx];
                *idx += 1;
                if !rev_visited[v] {
                    rev_visited[v] = true;
                    rev_stack.push((v, 0));
                }
            } else {
                rev_post.push(u);
                rev_stack.pop();
            }
        }
        let rev_rpo: Vec<usize> = rev_post.into_iter().rev().collect();
        let mut rev_rpo_pos = vec![usize::MAX; n + 1];
        for (pos, &b) in rev_rpo.iter().enumerate() {
            rev_rpo_pos[b] = pos;
        }
        Self::compute_idom(n + 1, vexit, &rev_rpo, &rev_rpo_pos, &rev_preds)
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_loop_ipdom(
        n: usize,
        header: usize,
        body: &std::collections::HashSet<usize>,
        succs: &[Vec<usize>],
        loop_exit: &HashMap<usize, usize>,
        reachable: &[bool],
        dom_tin: &[usize],
        dom_tout: &[usize],
    ) -> Vec<usize> {
        let vexit = n;
        let mut rev_succs = vec![Vec::new(); n + 1];
        let mut rev_preds = vec![Vec::new(); n + 1];
        for &u in body {
            let mut has_fwd = false;
            for &v in &succs[u] {
                if !body.contains(&v) {
                    continue;
                }
                let dest = if Self::dominates_ts(reachable, dom_tin, dom_tout, v, u) {
                    if v == header {
                        None
                    } else {
                        Self::contract_backedge_target(
                            u,
                            v,
                            loop_exit,
                            Some(header),
                            Some(body),
                            reachable,
                            dom_tin,
                            dom_tout,
                        )
                    }
                } else {
                    Some(v)
                };
                if let Some(d) = dest {
                    if !rev_preds[u].contains(&d) {
                        rev_succs[d].push(u);
                        rev_preds[u].push(d);
                    }
                    has_fwd = true;
                }
            }
            if !has_fwd {
                rev_succs[vexit].push(u);
                rev_preds[u].push(vexit);
            }
        }

        let mut rev_visited = vec![false; n + 1];
        let mut rev_post = Vec::with_capacity(body.len() + 1);
        let mut rev_stack: Vec<(usize, usize)> = vec![(vexit, 0)];
        rev_visited[vexit] = true;
        while let Some((u, idx)) = rev_stack.last_mut() {
            let u = *u;
            if *idx < rev_succs[u].len() {
                let v = rev_succs[u][*idx];
                *idx += 1;
                if !rev_visited[v] {
                    rev_visited[v] = true;
                    rev_stack.push((v, 0));
                }
            } else {
                rev_post.push(u);
                rev_stack.pop();
            }
        }
        let rev_rpo: Vec<usize> = rev_post.into_iter().rev().collect();
        let mut rev_rpo_pos = vec![usize::MAX; n + 1];
        for (pos, &b) in rev_rpo.iter().enumerate() {
            rev_rpo_pos[b] = pos;
        }
        Self::compute_idom(n + 1, vexit, &rev_rpo, &rev_rpo_pos, &rev_preds)
    }

    fn is_unredirected_cont(bb: usize, loop_cont_node: &HashMap<usize, NodeId>) -> bool {
        loop_cont_node
            .values()
            .any(|&node| node == NodeId::Real(bb))
    }

    #[allow(dead_code)]
    fn analyze(blocks: &[Vec<LlvmInst>]) -> Result<Self, ShaderBridgeError> {
        let empty = crate::dxil_cfg::NormalizedCfgMeta::default();
        Self::analyze_with_meta_and_cas(blocks, &empty, &[])
    }

    #[allow(dead_code)]
    fn analyze_with_meta(
        blocks: &[Vec<LlvmInst>],
        meta: &crate::dxil_cfg::NormalizedCfgMeta,
    ) -> Result<Self, ShaderBridgeError> {
        Self::analyze_with_meta_and_cas(blocks, meta, &[])
    }

    #[allow(dead_code)]
    fn analyze_with_cas_blocks(
        blocks: &[Vec<LlvmInst>],
        block_has_cas: &[bool],
    ) -> Result<Self, ShaderBridgeError> {
        let empty = crate::dxil_cfg::NormalizedCfgMeta::default();
        Self::analyze_with_meta_and_cas(blocks, &empty, block_has_cas)
    }

    fn analyze_with_meta_and_cas(
        blocks: &[Vec<LlvmInst>],
        meta: &crate::dxil_cfg::NormalizedCfgMeta,
        block_has_cas: &[bool],
    ) -> Result<Self, ShaderBridgeError> {
        use std::cmp::Reverse;
        use std::collections::HashSet;

        let n = blocks.len();
        if n == 0 {
            return Err(ShaderBridgeError::Malformed(
                "DXIL function has no basic blocks",
            ));
        }

        // Pass 1: CFG build, reachability, RPO, dominators, and O(1) dominance timestamps.
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, bb) in blocks.iter().enumerate() {
            match bb.last() {
                Some(LlvmInst::Br { dest }) => {
                    if *dest >= n {
                        return Err(ShaderBridgeError::Malformed(
                            "DXIL branch target out of bounds",
                        ));
                    }
                    succs[i].push(*dest);
                }
                Some(LlvmInst::BrCond {
                    true_bb, false_bb, ..
                }) => {
                    if *true_bb >= n || *false_bb >= n {
                        return Err(ShaderBridgeError::Malformed(
                            "DXIL branch target out of bounds",
                        ));
                    }
                    succs[i].push(*true_bb);
                    if *false_bb != *true_bb {
                        succs[i].push(*false_bb);
                    }
                }
                Some(LlvmInst::Switch { .. }) => {
                    return Err(ShaderBridgeError::Malformed(
                        "unnormalized switch terminator reached DxilCfg::analyze",
                    ));
                }
                Some(LlvmInst::UnsupportedTerminator(_)) => {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported terminator in DXIL",
                    ));
                }
                _ => {}
            }
        }

        let mut reachable = vec![false; n];
        let mut postorder = Vec::with_capacity(n);
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        reachable[0] = true;
        while let Some((u, idx)) = stack.last_mut() {
            let u = *u;
            if *idx < succs[u].len() {
                let v = succs[u][*idx];
                *idx += 1;
                if !reachable[v] {
                    reachable[v] = true;
                    stack.push((v, 0));
                }
            } else {
                postorder.push(u);
                stack.pop();
            }
        }
        let rpo: Vec<usize> = postorder.into_iter().rev().collect();
        let mut rpo_pos = vec![usize::MAX; n];
        for (pos, &b) in rpo.iter().enumerate() {
            rpo_pos[b] = pos;
        }

        let mut preds = vec![Vec::new(); n];
        for &u in &rpo {
            for &v in &succs[u] {
                if !preds[v].contains(&u) {
                    preds[v].push(u);
                }
            }
        }

        let idom = Self::compute_idom(n, 0, &rpo, &rpo_pos, &preds);

        let mut dom_children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &b in &rpo {
            if b != 0 && idom[b] != usize::MAX {
                dom_children[idom[b]].push(b);
            }
        }
        let mut dom_tin = vec![usize::MAX; n];
        let mut dom_tout = vec![0; n];
        let mut timer = 0usize;
        let mut dstack: Vec<(usize, usize)> = vec![(0, 0)];
        dom_tin[0] = timer;
        timer += 1;
        while let Some((u, idx)) = dstack.last_mut() {
            let u = *u;
            if *idx < dom_children[u].len() {
                let c = dom_children[u][*idx];
                *idx += 1;
                dom_tin[c] = timer;
                timer += 1;
                dstack.push((c, 0));
            } else {
                dom_tout[u] = timer;
                dstack.pop();
            }
        }

        let mut edge_target: HashMap<(usize, usize), NodeId> = HashMap::new();
        for &u in &rpo {
            for &v in &succs[u] {
                edge_target.insert((u, v), NodeId::Real(v));
            }
        }

        // Pass 2: Iterative DFS reducibility check & natural loop discovery.
        let mut dfs_state = vec![0u8; n]; // 0 = unvisited, 1 = active, 2 = finished
        let mut loop_latches: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut rstack: Vec<(usize, usize)> = vec![(0, 0)];
        dfs_state[0] = 1;
        while let Some((u, idx)) = rstack.last_mut() {
            let u = *u;
            if *idx < succs[u].len() {
                let v = succs[u][*idx];
                *idx += 1;
                match dfs_state[v] {
                    0 => {
                        dfs_state[v] = 1;
                        rstack.push((v, 0));
                    }
                    1 => {
                        if !Self::dominates_ts(&reachable, &dom_tin, &dom_tout, v, u) {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "irreducible control flow in DXIL",
                            ));
                        }
                        let latches = loop_latches.entry(v).or_default();
                        if !latches.contains(&u) {
                            latches.push(u);
                        }
                    }
                    _ => {}
                }
            } else {
                dfs_state[u] = 2;
                rstack.pop();
            }
        }

        for latches in loop_latches.values_mut() {
            latches.sort_by_key(|&l| rpo_pos[l]);
        }

        let mut core_loop_body: HashMap<usize, HashSet<usize>> = HashMap::new();
        let mut loop_body: HashMap<usize, HashSet<usize>> = HashMap::new();
        for (&h, latches) in &loop_latches {
            let mut body: HashSet<usize> = HashSet::new();
            body.insert(h);
            let mut wl = Vec::new();
            for &l in latches {
                if body.insert(l) {
                    wl.push(l);
                }
            }
            while let Some(cur) = wl.pop() {
                for &p in &preds[cur] {
                    if reachable[p] && body.insert(p) {
                        wl.push(p);
                    }
                }
            }
            core_loop_body.insert(h, body.clone());
            if let Some(extras) = meta.extra_loop_body.get(&h) {
                for &e in extras {
                    if e < n && reachable[e] {
                        body.insert(e);
                    }
                }
            }
            loop_body.insert(h, body);
        }

        // Strictly enclosing loop for each block (`h != b`).
        let mut enclosing_loop: Vec<Option<usize>> = vec![None; n];
        for &b in &rpo {
            enclosing_loop[b] = loop_body
                .iter()
                .filter(|&(&h, body)| h != b && body.contains(&b))
                .max_by_key(|&(&h, _)| rpo_pos[h])
                .map(|(&h, _)| h);
        }

        // Pass 3: Loop exit resolution (outermost-to-innermost).
        let mut loop_headers_rpo: Vec<usize> = loop_latches.keys().copied().collect();
        loop_headers_rpo.sort_by_key(|&h| rpo_pos[h]);

        let mut pre_exit_ipdom: Option<Vec<usize>> = None;
        let mut loop_exit: HashMap<usize, usize> = HashMap::new();
        for &h in &loop_headers_rpo {
            let body = &loop_body[&h];
            let mut exits = Vec::new();
            for &u in body {
                for &v in &succs[u] {
                    if !body.contains(&v) && !exits.contains(&v) {
                        exits.push(v);
                    }
                }
            }
            if exits.len() == 1 {
                loop_exit.insert(h, exits[0]);
            } else if exits.is_empty() {
                let empty_exits = HashMap::new();
                let fallback = pre_exit_ipdom.get_or_insert_with(|| {
                    Self::compute_forward_ipdom(
                        n,
                        &rpo,
                        &succs,
                        &empty_exits,
                        &reachable,
                        &dom_tin,
                        &dom_tout,
                    )
                });
                let m = fallback[h];
                if m < n && !body.contains(&m) {
                    loop_exit.insert(h, m);
                }
                // Otherwise leave `loop_exit` absent: Pass 6 synthesizes an `OpUnreachable`
                // `LoopMerge` for return-only / unreachable-only / infinite loops.
            } else {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "loop without structured exit in DXIL",
                ));
            }
        }

        // Enforce single-level loop exit: an inner loop may not exit directly outside its
        // enclosing loop's body (e.g. direct multi-level break to an outer loop's merge block).
        for &h in &loop_headers_rpo {
            if let Some(h_out) = enclosing_loop[h]
                && let Some(&ex) = loop_exit.get(&h)
                && !loop_body[&h_out].contains(&ex)
            {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "loop without structured exit in DXIL",
                ));
            }
        }

        // Pass 4: Global forward post-dominators (lazy per-loop post-dominators cached below).
        let ipdom = Self::compute_forward_ipdom(
            n, &rpo, &succs, &loop_exit, &reachable, &dom_tin, &dom_tout,
        );
        let mut loop_ipdom_cache: HashMap<usize, Vec<usize>> = HashMap::new();

        // Pass 5: Header split detection (Shape B) & initial synthetic continue blocks (Shape A1).
        let mut loop_hdr_split: HashSet<usize> = HashSet::new();
        for &h in &loop_headers_rpo {
            let m_opt = loop_exit.get(&h).copied();
            let cas_in_h = block_has_cas.get(h).copied().unwrap_or(false);
            match blocks[h].last() {
                Some(LlvmInst::BrCond {
                    true_bb, false_bb, ..
                }) if true_bb != false_bb
                    && ((Some(*true_bb) != m_opt && Some(*false_bb) != m_opt) || cas_in_h) =>
                {
                    loop_hdr_split.insert(h);
                }
                Some(LlvmInst::Br { .. }) if cas_in_h => {
                    loop_hdr_split.insert(h);
                }
                _ => {}
            }
        }

        let mut synth_blocks: Vec<SynthBlock> = Vec::new();
        let mut loop_cont_node: HashMap<usize, NodeId> = HashMap::new();

        let ensure_synth_cont = |h: usize,
                                 loop_latches: &HashMap<usize, Vec<usize>>,
                                 rpo_pos: &[usize],
                                 synth_blocks: &mut Vec<SynthBlock>,
                                 loop_cont_node: &mut HashMap<usize, NodeId>,
                                 edge_target: &mut HashMap<(usize, usize), NodeId>|
         -> usize {
            if let Some(&NodeId::Synth(cid)) = loop_cont_node.get(&h) {
                return cid;
            }
            let latches = &loop_latches[&h];
            let anchor = latches
                .iter()
                .copied()
                .max_by_key(|&l| rpo_pos[l])
                .unwrap_or(h);
            let cid = synth_blocks.len();
            synth_blocks.push(SynthBlock {
                kind: SynthKind::Continue,
                owner: h,
                anchor,
                ultimate_dest: h,
                target: Some(NodeId::Real(h)),
            });
            loop_cont_node.insert(h, NodeId::Synth(cid));
            for &l in latches {
                edge_target.insert((l, h), NodeId::Synth(cid));
            }
            cid
        };

        for &h in &loop_headers_rpo {
            let latches = &loop_latches[&h];
            let latch_is_br_cond = matches!(
                blocks[latches[0]].last(),
                Some(LlvmInst::BrCond {
                    true_bb, false_bb, ..
                }) if true_bb != false_bb
            );
            let latch_is_loop_hdr = loop_latches.contains_key(&latches[0]);
            let latch_is_other_loop_exit = loop_exit.values().any(|&ex| ex == latches[0]);
            let latch_in_inner_loop = loop_body.iter().any(|(&h_in, body)| {
                h_in != h && rpo_pos[h_in] > rpo_pos[h] && body.contains(&latches[0])
            });
            let latch_has_cas = block_has_cas.get(latches[0]).copied().unwrap_or(false);
            let needs_synth_cont = latches.len() > 1
                || latches[0] == h
                || latch_is_br_cond
                || latch_is_loop_hdr
                || latch_is_other_loop_exit
                || latch_in_inner_loop
                || latch_has_cas;
            if needs_synth_cont {
                ensure_synth_cont(
                    h,
                    &loop_latches,
                    &rpo_pos,
                    &mut synth_blocks,
                    &mut loop_cont_node,
                    &mut edge_target,
                );
            } else {
                loop_cont_node.insert(h, NodeId::Real(latches[0]));
            }
        }

        // Pass 6: Outermost-to-innermost merge claiming & trampoline synthesis.
        let mut claimed_real_merges: HashSet<usize> = HashSet::new();
        let mut loop_merge_node: HashMap<usize, NodeId> = HashMap::new();
        let mut sel_merge_node: HashMap<usize, NodeId> = HashMap::new();

        let arm_is_staying = |h: usize,
                              s: usize,
                              loop_cont_node: &HashMap<usize, NodeId>,
                              core_loop_body: &HashMap<usize, HashSet<usize>>|
         -> bool {
            (s == h && matches!(loop_cont_node.get(&h), Some(NodeId::Synth(_))))
                || core_loop_body[&h].contains(&s)
        };

        let emit_sel_merge_for_target =
            |b: usize,
             m: usize,
             encl: Option<usize>,
             lmerge_node_opt: Option<NodeId>,
             rpo: &[usize],
             rpo_pos: &[usize],
             succs: &[Vec<usize>],
             reachable: &[bool],
             dom_tin: &[usize],
             dom_tout: &[usize],
             loop_latches: &HashMap<usize, Vec<usize>>,
             loop_cont_node: &mut HashMap<usize, NodeId>,
             claimed_real_merges: &mut HashSet<usize>,
             synth_blocks: &mut Vec<SynthBlock>,
             edge_target: &mut HashMap<(usize, usize), NodeId>,
             sel_merge_node: &mut HashMap<usize, NodeId>| {
                let mut dom_m_sources = Vec::new();
                for &u in rpo {
                    if Self::dominates_ts(reachable, dom_tin, dom_tout, b, u)
                        && succs[u].contains(&m)
                    {
                        dom_m_sources.push(u);
                    }
                }
                let eff_m = dom_m_sources
                    .first()
                    .map(|&u| edge_target[&(u, m)])
                    .unwrap_or(NodeId::Real(m));
                let all_share_eff = dom_m_sources.iter().all(|&u| edge_target[&(u, m)] == eff_m);

                let can_claim_directly = all_share_eff
                    && eff_m == NodeId::Real(m)
                    && b != m
                    && Self::dominates_ts(reachable, dom_tin, dom_tout, b, m)
                    && !claimed_real_merges.contains(&m)
                    && !loop_latches.contains_key(&m)
                    && Some(NodeId::Real(m)) != lmerge_node_opt;

                if can_claim_directly {
                    let unredir_owner = loop_cont_node
                        .iter()
                        .find(|&(_, &node)| node == NodeId::Real(m))
                        .map(|(&lh, _)| lh);
                    if let Some(h2) = unredir_owner {
                        if encl == Some(h2) {
                            ensure_synth_cont(
                                h2,
                                loop_latches,
                                rpo_pos,
                                synth_blocks,
                                loop_cont_node,
                                edge_target,
                            );
                            claimed_real_merges.insert(m);
                            sel_merge_node.insert(b, NodeId::Real(m));
                            return Ok(());
                        }
                    } else {
                        claimed_real_merges.insert(m);
                        sel_merge_node.insert(b, NodeId::Real(m));
                        return Ok(());
                    }
                }

                // Shape D (or shared / non-dominated / loop-header / unrelated-continue merge):
                // synthesize a dedicated selection-merge trampoline anchored at the latest
                // redirected source block in RPO.
                let mut redir_edges: Vec<(usize, usize)> = Vec::new();
                for &u in rpo {
                    if !Self::dominates_ts(reachable, dom_tin, dom_tout, b, u) {
                        continue;
                    }
                    for &v in &succs[u] {
                        let cur = edge_target[&(u, v)];
                        if cur == eff_m && Some(cur) != lmerge_node_opt {
                            redir_edges.push((u, v));
                        }
                    }
                }
                if redir_edges.is_empty() {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "branch without structured merge block in DXIL",
                    ));
                }
                let anchor = redir_edges
                    .iter()
                    .map(|&(u, _)| u)
                    .max_by_key(|&u| rpo_pos[u])
                    .unwrap_or(b);
                let sid = synth_blocks.len();
                synth_blocks.push(SynthBlock {
                    kind: SynthKind::SelMerge,
                    owner: b,
                    anchor,
                    ultimate_dest: m,
                    target: Some(eff_m),
                });
                sel_merge_node.insert(b, NodeId::Synth(sid));
                for (u, v) in redir_edges {
                    edge_target.insert((u, v), NodeId::Synth(sid));
                }
                Ok(())
            };

        for &b in &rpo {
            // 1. If `b` is a loop header, claim or synthesize its `OpLoopMerge` target.
            if let Some(&ex) = loop_exit.get(&b) {
                let body = &loop_body[&b];
                let mut exit_sources: Vec<usize> = Vec::new();
                for &u in body {
                    if succs[u].contains(&ex) {
                        exit_sources.push(u);
                    }
                }
                exit_sources.sort_by_key(|&u| rpo_pos[u]);
                let eff_exit = exit_sources
                    .first()
                    .map(|&u| edge_target[&(u, ex)])
                    .unwrap_or(NodeId::Real(ex));
                let all_share_eff = exit_sources
                    .iter()
                    .all(|&u| edge_target[&(u, ex)] == eff_exit);

                let can_claim_loop_merge = all_share_eff
                    && eff_exit == NodeId::Real(ex)
                    && Self::dominates_ts(&reachable, &dom_tin, &dom_tout, b, ex)
                    && b != ex
                    && !claimed_real_merges.contains(&ex)
                    && !Self::is_unredirected_cont(ex, &loop_cont_node)
                    && !loop_latches.contains_key(&ex);

                if can_claim_loop_merge {
                    claimed_real_merges.insert(ex);
                    loop_merge_node.insert(b, NodeId::Real(ex));
                } else {
                    let anchor = exit_sources
                        .iter()
                        .copied()
                        .max_by_key(|&u| rpo_pos[u])
                        .unwrap_or_else(|| {
                            body.iter()
                                .copied()
                                .max_by_key(|&u| rpo_pos[u])
                                .unwrap_or(b)
                        });
                    let mid = synth_blocks.len();
                    synth_blocks.push(SynthBlock {
                        kind: SynthKind::LoopMerge,
                        owner: b,
                        anchor,
                        ultimate_dest: ex,
                        target: Some(eff_exit),
                    });
                    loop_merge_node.insert(b, NodeId::Synth(mid));
                    for u in exit_sources {
                        edge_target.insert((u, ex), NodeId::Synth(mid));
                    }
                }
            } else if loop_latches.contains_key(&b) {
                let body = &loop_body[&b];
                let anchor = body
                    .iter()
                    .copied()
                    .max_by_key(|&u| rpo_pos[u])
                    .unwrap_or(b);
                let mid = synth_blocks.len();
                synth_blocks.push(SynthBlock {
                    kind: SynthKind::LoopMerge,
                    owner: b,
                    anchor,
                    ultimate_dest: usize::MAX,
                    target: None,
                });
                loop_merge_node.insert(b, NodeId::Synth(mid));
            }

            // 2. If `b` needs `OpSelectionMerge`, resolve its merge target.
            let Some(LlvmInst::BrCond {
                true_bb, false_bb, ..
            }) = blocks[b].last()
            else {
                continue;
            };
            if true_bb == false_bb {
                continue;
            }
            if loop_latches.contains_key(&b) && !loop_hdr_split.contains(&b) {
                continue;
            }

            let t = *true_bb;
            let f = *false_bb;
            let encl = if loop_hdr_split.contains(&b) {
                Some(b)
            } else {
                enclosing_loop[b]
            };
            let lmerge_opt = encl.and_then(|h| loop_exit.get(&h).copied());
            let lmerge_node_opt = encl.map(|h| loop_merge_node[&h]);

            // Priority 1: Global forward post-dominator (when not colliding with loop exit).
            let mut skip_p1 = false;
            if let Some(h) = encl {
                let t_stay = arm_is_staying(h, t, &loop_cont_node, &core_loop_body);
                let f_stay = arm_is_staying(h, f, &loop_cont_node, &core_loop_body);
                if t_stay != f_stay || (!t_stay && !f_stay) {
                    skip_p1 = true;
                }
            }

            let m_global = ipdom[b];
            if !skip_p1
                && m_global < n
                && (encl.is_none()
                    || (Some(m_global) != lmerge_opt
                        && encl.is_some_and(|h| loop_body[&h].contains(&m_global))))
            {
                emit_sel_merge_for_target(
                    b,
                    m_global,
                    encl,
                    lmerge_node_opt,
                    &rpo,
                    &rpo_pos,
                    &succs,
                    &reachable,
                    &dom_tin,
                    &dom_tout,
                    &loop_latches,
                    &mut loop_cont_node,
                    &mut claimed_real_merges,
                    &mut synth_blocks,
                    &mut edge_target,
                    &mut sel_merge_node,
                )?;
                continue;
            }

            // Priority 2: Loop-scoped break/continue/local selection merge.
            if let Some(h) = encl {
                let t_stay = arm_is_staying(h, t, &loop_cont_node, &core_loop_body);
                let f_stay = arm_is_staying(h, f, &loop_cont_node, &core_loop_body);
                if t_stay != f_stay {
                    // Case 2a: One break/exit arm, one continuing/staying arm.
                    let cont_arm = if t_stay { t } else { f };
                    let cont_eff = edge_target[&(b, cont_arm)];
                    let cont_is_clean = cont_eff == NodeId::Real(cont_arm)
                        && cont_arm != h
                        && cont_arm != b
                        && Self::dominates_ts(&reachable, &dom_tin, &dom_tout, b, cont_arm)
                        && !claimed_real_merges.contains(&cont_arm)
                        && !Self::is_unredirected_cont(cont_arm, &loop_cont_node)
                        && !loop_latches.contains_key(&cont_arm)
                        && Some(NodeId::Real(cont_arm)) != lmerge_node_opt;
                    if cont_is_clean {
                        claimed_real_merges.insert(cont_arm);
                        sel_merge_node.insert(b, NodeId::Real(cont_arm));
                    } else {
                        let sid = synth_blocks.len();
                        synth_blocks.push(SynthBlock {
                            kind: SynthKind::SelMerge,
                            owner: b,
                            anchor: b,
                            ultimate_dest: cont_arm,
                            target: Some(cont_eff),
                        });
                        sel_merge_node.insert(b, NodeId::Synth(sid));
                        edge_target.insert((b, cont_arm), NodeId::Synth(sid));
                    }
                    continue;
                } else if !t_stay && !f_stay {
                    // Case 2b: Both arms exit/break out of the loop.
                    let sid = synth_blocks.len();
                    synth_blocks.push(SynthBlock {
                        kind: SynthKind::SelMerge,
                        owner: b,
                        anchor: b,
                        ultimate_dest: usize::MAX,
                        target: None,
                    });
                    sel_merge_node.insert(b, NodeId::Synth(sid));
                    continue;
                } else {
                    // Case 2c: Both arms stay inside loop `h`.
                    let body = &core_loop_body[&h];
                    let ipdom_h = loop_ipdom_cache.entry(h).or_insert_with(|| {
                        Self::compute_loop_ipdom(
                            n, h, body, &succs, &loop_exit, &reachable, &dom_tin, &dom_tout,
                        )
                    });
                    let m_h = ipdom_h[b];
                    if m_h < n && body.contains(&m_h) {
                        // `compute_loop_ipdom` skips backedges to `h`. If a block reachable
                        // from `b` inside `body` before `m_h` has a backedge to `h` already
                        // redirected to a synthetic trampoline owned outside `b`'s domination
                        // subtree (e.g. `Synth(sel_h)` created by a `loop_hdr_split` header),
                        // claiming `m_h` would leave that arm exiting `b`'s selection to a
                        // non-dominated outer block. Fall through to the `fwd_leaves`
                        // synthetic selection-merge path so those latch edges chain cleanly
                        // into `Synth(sel_h)`.
                        let mut valid_m_h = true;
                        let mut seen_chk = vec![false; n];
                        let mut cstack = vec![b];
                        seen_chk[b] = true;
                        while let Some(cur) = cstack.pop() {
                            if cur == m_h {
                                continue;
                            }
                            for &v in &succs[cur] {
                                if !body.contains(&v) {
                                    continue;
                                }
                                if v == h
                                    && Self::dominates_ts(&reachable, &dom_tin, &dom_tout, h, cur)
                                {
                                    if let Some(&NodeId::Synth(sid)) = edge_target.get(&(cur, h))
                                        && loop_cont_node.get(&h) != Some(&NodeId::Synth(sid))
                                        && !Self::dominates_ts(
                                            &reachable,
                                            &dom_tin,
                                            &dom_tout,
                                            b,
                                            synth_blocks[sid].owner,
                                        )
                                    {
                                        valid_m_h = false;
                                        break;
                                    }
                                    continue;
                                }
                                if Self::dominates_ts(&reachable, &dom_tin, &dom_tout, v, cur) {
                                    continue;
                                }
                                if !seen_chk[v] {
                                    seen_chk[v] = true;
                                    cstack.push(v);
                                }
                            }
                            if !valid_m_h {
                                break;
                            }
                        }
                        if valid_m_h {
                            emit_sel_merge_for_target(
                                b,
                                m_h,
                                encl,
                                lmerge_node_opt,
                                &rpo,
                                &rpo_pos,
                                &succs,
                                &reachable,
                                &dom_tin,
                                &dom_tout,
                                &loop_latches,
                                &mut loop_cont_node,
                                &mut claimed_real_merges,
                                &mut synth_blocks,
                                &mut edge_target,
                                &mut sel_merge_node,
                            )?;
                            continue;
                        }
                    }

                    // Generalized per-branch `sel_merge_synth` when all forward leaves inside
                    // `loop_body[h]` reachable from `b` are latches of `h`.
                    let mut fwd_leaves = Vec::new();
                    let mut seen = vec![false; n];
                    let mut fstack = vec![b];
                    seen[b] = true;
                    while let Some(cur) = fstack.pop() {
                        let mut any_fwd = false;
                        for &v in &succs[cur] {
                            if !body.contains(&v) {
                                continue;
                            }
                            let dest =
                                if Self::dominates_ts(&reachable, &dom_tin, &dom_tout, v, cur) {
                                    if v == h {
                                        None
                                    } else {
                                        Self::contract_backedge_target(
                                            cur,
                                            v,
                                            &loop_exit,
                                            Some(h),
                                            Some(body),
                                            &reachable,
                                            &dom_tin,
                                            &dom_tout,
                                        )
                                    }
                                } else {
                                    Some(v)
                                };
                            if let Some(d) = dest {
                                any_fwd = true;
                                if !seen[d] {
                                    seen[d] = true;
                                    fstack.push(d);
                                }
                            }
                        }
                        if !any_fwd {
                            fwd_leaves.push(cur);
                        }
                    }

                    let latches = &loop_latches[&h];
                    if !fwd_leaves.is_empty()
                        && fwd_leaves.iter().all(|leaf| latches.contains(leaf))
                    {
                        ensure_synth_cont(
                            h,
                            &loop_latches,
                            &rpo_pos,
                            &mut synth_blocks,
                            &mut loop_cont_node,
                            &mut edge_target,
                        );
                        let latch_sources: Vec<usize> = latches
                            .iter()
                            .copied()
                            .filter(|&l| Self::dominates_ts(&reachable, &dom_tin, &dom_tout, b, l))
                            .collect();
                        if latch_sources.is_empty() {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "branch without structured merge block in DXIL",
                            ));
                        }
                        let eff_cont = edge_target[&(latch_sources[0], h)];
                        if latch_sources
                            .iter()
                            .any(|&l| edge_target[&(l, h)] != eff_cont)
                        {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "branch without structured merge block in DXIL",
                            ));
                        }
                        let anchor = latch_sources
                            .iter()
                            .copied()
                            .max_by_key(|&l| rpo_pos[l])
                            .unwrap_or(b);
                        let sid = synth_blocks.len();
                        synth_blocks.push(SynthBlock {
                            kind: SynthKind::SelMerge,
                            owner: b,
                            anchor,
                            ultimate_dest: h,
                            target: Some(eff_cont),
                        });
                        sel_merge_node.insert(b, NodeId::Synth(sid));
                        for l in latch_sources {
                            edge_target.insert((l, h), NodeId::Synth(sid));
                        }
                        continue;
                    }

                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "branch without structured merge block in DXIL",
                    ));
                }
            }

            // Priority 3: Outside any loop and no forward post-dominator.
            // Trap 4c: distinguish a private early-return arm (`preds.len() == 1`) from a
            // shared terminating merge block (`preds.len() > 1` reached from the other arm).
            let reaches_node = |start: usize, goal: usize| -> bool {
                let mut seen = HashSet::new();
                let mut st = vec![start];
                while let Some(u) = st.pop() {
                    if !seen.insert(u) {
                        continue;
                    }
                    if u == goal {
                        return true;
                    }
                    for &v in &succs[u] {
                        st.push(v);
                    }
                }
                false
            };
            let is_direct_term = |x: usize| -> bool {
                matches!(
                    blocks[x].last(),
                    Some(LlvmInst::Ret(_) | LlvmInst::Unreachable)
                )
            };
            let is_private_term = |x: usize| {
                !claimed_real_merges.contains(&x) && preds[x].len() == 1 && is_direct_term(x)
            };

            // Case 3b: Shared terminating merge block reachable from the opposite arm.
            let t_shared_merge = is_direct_term(t) && preds[t].len() > 1 && reaches_node(f, t);
            let f_shared_merge = is_direct_term(f) && preds[f].len() > 1 && reaches_node(t, f);
            if t_shared_merge != f_shared_merge {
                let m_shared = if t_shared_merge { t } else { f };
                emit_sel_merge_for_target(
                    b,
                    m_shared,
                    encl,
                    lmerge_node_opt,
                    &rpo,
                    &rpo_pos,
                    &succs,
                    &reachable,
                    &dom_tin,
                    &dom_tout,
                    &loop_latches,
                    &mut loop_cont_node,
                    &mut claimed_real_merges,
                    &mut synth_blocks,
                    &mut edge_target,
                    &mut sel_merge_node,
                )?;
                continue;
            }

            // Case 3a: One private terminating arm, one continuing arm.
            let t_priv = is_private_term(t);
            let f_priv = is_private_term(f);
            if t_priv != f_priv {
                let cont = if f_priv { t } else { f };
                let cont_eff = edge_target[&(b, cont)];
                let cont_is_clean = cont_eff == NodeId::Real(cont)
                    && cont != b
                    && Self::dominates_ts(&reachable, &dom_tin, &dom_tout, b, cont)
                    && !claimed_real_merges.contains(&cont)
                    && !Self::is_unredirected_cont(cont, &loop_cont_node)
                    && !loop_latches.contains_key(&cont);
                if cont_is_clean {
                    claimed_real_merges.insert(cont);
                    sel_merge_node.insert(b, NodeId::Real(cont));
                } else {
                    let sid = synth_blocks.len();
                    synth_blocks.push(SynthBlock {
                        kind: SynthKind::SelMerge,
                        owner: b,
                        anchor: b,
                        ultimate_dest: cont,
                        target: Some(cont_eff),
                    });
                    sel_merge_node.insert(b, NodeId::Synth(sid));
                    edge_target.insert((b, cont), NodeId::Synth(sid));
                }
                continue;
            }

            let sid = synth_blocks.len();
            synth_blocks.push(SynthBlock {
                kind: SynthKind::SelMerge,
                owner: b,
                anchor: b,
                ultimate_dest: usize::MAX,
                target: None,
            });
            sel_merge_node.insert(b, NodeId::Synth(sid));
        }

        // Pass 7: Placement ordering per anchor block.
        let mut synth_after: HashMap<usize, Vec<usize>> = HashMap::new();
        for (si, sb) in synth_blocks.iter().enumerate() {
            synth_after.entry(sb.anchor).or_default().push(si);
        }
        for list in synth_after.values_mut() {
            list.sort_by_key(|&si| {
                let sb = &synth_blocks[si];
                (Reverse(rpo_pos[sb.owner]), sb.kind as u8)
            });
        }

        let cfg = Self {
            rpo,
            rpo_pos,
            reachable,
            idom,
            dom_tin,
            dom_tout,
            loop_latches,
            loop_body,
            loop_exit,
            loop_merge_node,
            loop_cont_node,
            loop_hdr_split,
            sel_merge_node,
            synth_blocks,
            synth_after,
            edge_target,
        };
        cfg.verify_structured_selection_exits(blocks)?;
        Ok(cfg)
    }

    /// Post-analysis invariant check: no selection construct may exit to a block
    /// it does not dominate except via its own `sel_merge_node` or an enclosing
    /// loop's merge/continue target.
    fn verify_structured_selection_exits(
        &self,
        blocks: &[Vec<LlvmInst>],
    ) -> Result<(), ShaderBridgeError> {
        use std::collections::HashSet;

        for (&s, &sel_merge) in &self.sel_merge_node {
            let mut allowed_loop_nodes: HashSet<NodeId> = HashSet::new();
            for (&lh, body) in &self.loop_body {
                if (lh == s && self.loop_hdr_split.contains(&s)) || (lh != s && body.contains(&s)) {
                    if let Some(&lm) = self.loop_merge_node.get(&lh) {
                        allowed_loop_nodes.insert(lm);
                    }
                    if let Some(&lc) = self.loop_cont_node.get(&lh) {
                        allowed_loop_nodes.insert(lc);
                    }
                    allowed_loop_nodes.insert(NodeId::Real(lh));
                }
            }

            let mut seen_real: HashSet<usize> = HashSet::new();
            let mut seen_synth: HashSet<usize> = HashSet::new();
            seen_real.insert(s);
            let mut wl = vec![s];

            while let Some(u) = wl.pop() {
                let targets: [Option<usize>; 2] = match blocks[u].last() {
                    Some(LlvmInst::Br { dest }) => [Some(*dest), None],
                    Some(LlvmInst::BrCond {
                        true_bb, false_bb, ..
                    }) => {
                        if true_bb == false_bb {
                            [Some(*true_bb), None]
                        } else {
                            [Some(*true_bb), Some(*false_bb)]
                        }
                    }
                    _ => [None, None],
                };
                for v in targets.into_iter().flatten() {
                    let Some(&start_node) = self.edge_target.get(&(u, v)) else {
                        continue;
                    };
                    let mut node = start_node;
                    loop {
                        if node == sel_merge || allowed_loop_nodes.contains(&node) {
                            break;
                        }
                        match node {
                            NodeId::Real(w) => {
                                if !self.dominates(s, w) {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "branch without structured merge block in DXIL",
                                    ));
                                }
                                if seen_real.insert(w) {
                                    wl.push(w);
                                }
                                break;
                            }
                            NodeId::Synth(sid) => {
                                if !seen_synth.insert(sid) {
                                    break;
                                }
                                let sb = &self.synth_blocks[sid];
                                if !self.dominates(s, sb.owner) {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "branch without structured merge block in DXIL",
                                    ));
                                }
                                if let Some(next) = sb.target {
                                    node = next;
                                } else {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

fn emit_dxil_spirv(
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

// ---------------------------------------------------------------------------
// Offline DXIL compatibility scanner audit types & collector
// ---------------------------------------------------------------------------

/// Typed diagnostic emitted during non-short-circuiting bitcode parsing.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(clippy::enum_variant_names)]
pub(crate) enum DxilAuditIssue {
    UnsupportedModuleRecord {
        code: u64,
        reason: &'static str,
    },
    UnsupportedConstRecord {
        code: u64,
        reason: &'static str,
    },
    UnsupportedFuncRecord {
        code: u64,
        reason: &'static str,
        function_index: usize,
        function_name: Option<String>,
        block_index: usize,
        may_desync_values: bool,
    },
    UnsupportedAlloca {
        reason: &'static str,
        function_index: usize,
        function_name: Option<String>,
        block_index: usize,
    },
    UnsupportedTerminator {
        code: u64,
        reason: &'static str,
        function_index: usize,
        function_name: Option<String>,
        block_index: usize,
        may_desync_values: bool,
    },
    UnsupportedAggregateOp {
        code: u64,
        reason: &'static str,
        function_index: usize,
        function_name: Option<String>,
        block_index: usize,
    },
}

/// One unsupported `dx.op.*` hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DxilOpcodeHit {
    pub(crate) opcode: u32,
    pub(crate) dynamic_or_missing: bool,
    pub(crate) callee_name: Option<String>,
}

/// One unsupported `dx.op.*` variant/constraint hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DxilVariantHit {
    pub(crate) opcode: u32,
    pub(crate) detail: &'static str,
}

/// One unsupported bodyless/external/console intrinsic symbol hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DxilIntrinsicHit {
    pub(crate) symbol: String,
    pub(crate) kind: &'static str,
}

/// One IR-level instruction incompatibility hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DxilInstIssue {
    pub(crate) key: &'static str,
}

/// One call-site validation issue hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DxilCallIssue {
    pub(crate) symbol: String,
    pub(crate) kind: &'static str,
}

/// One control-flow incompatibility hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DxilCfgIssue {
    pub(crate) reason: &'static str,
}

/// Static audit facts collected directly from a [`DxilModule`] without
/// exposing private IR types outside `dxil.rs`.
#[derive(Clone, Debug, Default)]
pub(crate) struct DxilIrAuditFacts {
    pub(crate) uses_resource_heap: bool,
    pub(crate) uses_sampler_heap: bool,
    pub(crate) declared_external_symbols: Vec<String>,
    pub(crate) unsupported_dxops: Vec<DxilOpcodeHit>,
    pub(crate) unsupported_dxop_variants: Vec<DxilVariantHit>,
    pub(crate) unsupported_intrinsics: Vec<DxilIntrinsicHit>,
    pub(crate) unsupported_insts: Vec<DxilInstIssue>,
    pub(crate) call_issues: Vec<DxilCallIssue>,
    pub(crate) cfg_failures: Vec<DxilCfgIssue>,
    pub(crate) module_issues: Vec<&'static str>,
    pub(crate) reachable_functions: usize,
    pub(crate) total_defined_functions: usize,
    pub(crate) desynced_functions: Vec<usize>,
}

/// Perform a non-short-circuiting static IR, call-graph, and CFG audit of `module`.
#[allow(dead_code)]
pub(crate) fn collect_dxil_ir_audit(module: &DxilModule) -> DxilIrAuditFacts {
    let empty = std::collections::HashSet::new();
    collect_dxil_ir_audit_with_desync(module, &empty)
}

/// Perform a non-short-circuiting static IR, call-graph, and CFG audit of `module`,
/// suppressing IR/CFG checks for any function indices known to have desynced value IDs.
pub(crate) fn collect_dxil_ir_audit_with_desync(
    module: &DxilModule,
    desynced_funcs: &std::collections::HashSet<usize>,
) -> DxilIrAuditFacts {
    use std::collections::HashSet;

    let mut facts = DxilIrAuditFacts::default();

    fn get_const<'a>(
        module: &'a DxilModule,
        f: &'a LlvmFunction,
        vid: usize,
    ) -> Option<&'a LlvmConst> {
        f.consts
            .get(&vid)
            .or_else(|| module.global_consts.get(&vid))
    }

    let get_const_u32 = |f: &LlvmFunction, vid: usize| -> Option<u32> {
        match get_const(module, f, vid) {
            Some(LlvmConst::Int(_, v)) => Some(*v as u32),
            Some(LlvmConst::Null(_)) => Some(0),
            _ => None,
        }
    };

    let get_const_i64 = |f: &LlvmFunction, vid: usize| -> Option<i64> {
        match get_const(module, f, vid) {
            Some(LlvmConst::Int(_, v)) => Some(*v),
            Some(LlvmConst::Null(_)) => Some(0),
            _ => None,
        }
    };

    let is_scalar_llvm_ty = |tid: usize| -> bool {
        !matches!(
            module.types.get(tid),
            Some(
                LlvmType::Vector(_)
                    | LlvmType::Array(_, _)
                    | LlvmType::Struct(_)
                    | LlvmType::Void
                    | LlvmType::Label
                    | LlvmType::Metadata
                    | LlvmType::Function { .. }
            )
        )
    };

    let is_i64_ty =
        |tid: usize| -> bool { matches!(module.types.get(tid), Some(LlvmType::Integer(64))) };
    let is_i32_ty =
        |tid: usize| -> bool { matches!(module.types.get(tid), Some(LlvmType::Integer(32))) };
    let is_f32_ty = |tid: usize| -> bool { matches!(module.types.get(tid), Some(LlvmType::Float)) };
    let is_i1_ty =
        |tid: usize| -> bool { matches!(module.types.get(tid), Some(LlvmType::Integer(1))) };

    let symbol_for_val = |val_id: usize| -> String {
        if let Some(name) = module.function_name(val_id) {
            return name.to_string();
        }
        if let Some(name) = module.value_names.get(&val_id) {
            return name.clone();
        }
        "<unnamed>".to_string()
    };

    // 1. Inventory all declared bodyless external symbols.
    for f in &module.functions {
        if !f.is_proto {
            facts.total_defined_functions += 1;
            continue;
        }
        if !f.blocks.is_empty() {
            continue;
        }
        let name = f.name.as_deref().unwrap_or("");
        if name.starts_with("dx.op.") {
            continue;
        }
        if console_global_store_kind(name).is_some()
            || console_global_load_kind(name).is_some()
            || crate::dxil_console_alu::console_alu_kind(name).is_some()
            || crate::dxil_console_mem::console_mem_kind(name).is_some()
            || crate::dxil_ops::llvm_intrinsic_kind(name).is_some()
        {
            continue;
        }
        let sym = if name.is_empty() {
            "<unnamed>".to_string()
        } else {
            name.to_string()
        };
        facts.declared_external_symbols.push(sym.clone());
        facts.unsupported_intrinsics.push(DxilIntrinsicHit {
            symbol: sym,
            kind: "external_bodyless",
        });
    }

    // Check entry function signature.
    if let Some(entry_fn) = module.entry_function() {
        if let Ok((ret_ty, params, vararg)) = llvm_function_type(module, entry_fn.ty_id) {
            if vararg {
                facts.module_issues.push("entry_varargs");
            }
            if !matches!(module.types.get(ret_ty), Some(LlvmType::Void)) {
                facts.module_issues.push("non_void_entry");
            }
            if !params.is_empty() {
                facts.module_issues.push("parameterized_entry");
            }
        }
    } else {
        facts.module_issues.push("missing_entry_function");
    }

    // Build adjacency list for call-graph cycle & reachability checks.
    let n_funcs = module.functions.len();
    let mut call_edges: Vec<Vec<usize>> = vec![Vec::new(); n_funcs];

    // 2. Audit every defined function without short-circuiting.
    for (func_idx, f) in module.functions.iter().enumerate() {
        if f.is_proto {
            continue;
        }
        if desynced_funcs.contains(&func_idx) {
            facts.desynced_functions.push(func_idx);
            continue;
        }
        if let Ok((_, _, vararg)) = llvm_function_type(module, f.ty_id)
            && vararg
        {
            let sym = f.name.clone().unwrap_or_else(|| "<unnamed>".to_string());
            facts.unsupported_intrinsics.push(DxilIntrinsicHit {
                symbol: sym.clone(),
                kind: "varargs",
            });
            facts.call_issues.push(DxilCallIssue {
                symbol: sym,
                kind: "varargs",
            });
        }

        let mut tainted_vals: HashSet<usize> = HashSet::new();
        let mut alloca_elem_tys: HashMap<usize, usize> = HashMap::new();
        let mut gep_targets: HashMap<usize, (usize, Vec<usize>)> = HashMap::new();
        for block in &f.blocks {
            for inst in block {
                match inst {
                    LlvmInst::AuditPlaceholder { res_id: Some(id) } => {
                        tainted_vals.insert(*id);
                    }
                    LlvmInst::Alloca { res_id, elem_ty } => {
                        alloca_elem_tys.insert(*res_id, *elem_ty);
                    }
                    LlvmInst::Gep {
                        res_id,
                        ptr,
                        indices,
                    } => {
                        if indices.len() >= 2 && get_const_i64(f, indices[0]) == Some(0) {
                            gep_targets.insert(*res_id, (*ptr, indices[1..].to_vec()));
                        } else if indices.len() == 1 && get_const_i64(f, indices[0]) == Some(0) {
                            gep_targets.insert(*res_id, (*ptr, Vec::new()));
                        }
                    }
                    _ => {}
                }
            }
        }
        // Propagate placeholder taint transitively through dependent SSA results.
        let mut taint_changed = true;
        while taint_changed {
            taint_changed = false;
            for block in &f.blocks {
                for inst in block {
                    let (res_id, is_tainted) = match inst {
                        LlvmInst::BinOp {
                            res_id, lhs, rhs, ..
                        } => (
                            Some(*res_id),
                            tainted_vals.contains(lhs) || tainted_vals.contains(rhs),
                        ),
                        LlvmInst::Cast { res_id, val, .. } => {
                            (Some(*res_id), tainted_vals.contains(val))
                        }
                        LlvmInst::Cmp {
                            res_id, lhs, rhs, ..
                        } => (
                            Some(*res_id),
                            tainted_vals.contains(lhs) || tainted_vals.contains(rhs),
                        ),
                        LlvmInst::Select {
                            res_id,
                            cond,
                            t_val,
                            f_val,
                            ..
                        } => (
                            Some(*res_id),
                            tainted_vals.contains(cond)
                                || tainted_vals.contains(t_val)
                                || tainted_vals.contains(f_val),
                        ),
                        LlvmInst::ExtractVal { res_id, agg, .. } => {
                            (Some(*res_id), tainted_vals.contains(agg))
                        }
                        LlvmInst::InsertVal {
                            res_id, agg, val, ..
                        } => (
                            Some(*res_id),
                            tainted_vals.contains(agg) || tainted_vals.contains(val),
                        ),
                        LlvmInst::Gep {
                            res_id,
                            ptr,
                            indices,
                        } => (
                            Some(*res_id),
                            tainted_vals.contains(ptr)
                                || indices.iter().any(|i| tainted_vals.contains(i)),
                        ),
                        LlvmInst::Load { res_id, ptr, .. } => {
                            (Some(*res_id), tainted_vals.contains(ptr))
                        }
                        LlvmInst::AtomicRmw {
                            res_id, ptr, val, ..
                        } => (
                            Some(*res_id),
                            tainted_vals.contains(ptr) || tainted_vals.contains(val),
                        ),
                        LlvmInst::Phi {
                            res_id, incoming, ..
                        } => (
                            Some(*res_id),
                            incoming.iter().any(|(v, _)| tainted_vals.contains(v)),
                        ),
                        LlvmInst::Call {
                            res_id,
                            callee,
                            args,
                            ..
                        } if *res_id != usize::MAX => (
                            Some(*res_id),
                            tainted_vals.contains(callee)
                                || args.iter().any(|a| tainted_vals.contains(a)),
                        ),
                        _ => (None, false),
                    };
                    if let Some(id) = res_id
                        && is_tainted
                        && tainted_vals.insert(id)
                    {
                        taint_changed = true;
                    }
                }
            }
        }

        let val_ty_if_clean = |vid: usize| -> Option<usize> {
            if tainted_vals.contains(&vid) {
                return None;
            }
            f.val_types.get(vid).copied()
        };

        let check_const_use = |vid: usize, facts: &mut DxilIrAuditFacts| {
            if let Some(c) = get_const(module, f, vid) {
                match c {
                    LlvmConst::Data(_) => {
                        facts.unsupported_insts.push(DxilInstIssue {
                            key: "const_data_materialization",
                        });
                    }
                    LlvmConst::CeGep { .. } => {
                        facts.unsupported_insts.push(DxilInstIssue {
                            key: "const_ce_gep_unsupported",
                        });
                    }
                    _ => {}
                }
            }
        };

        let mut has_unsupported_term_or_oob = false;

        for block in &f.blocks {
            for inst in block {
                match inst {
                    LlvmInst::AuditPlaceholder { .. } => {}
                    LlvmInst::BinOp {
                        ty,
                        lhs,
                        rhs,
                        opcode,
                        ..
                    } => {
                        if let (Some(lt), Some(rt)) = (val_ty_if_clean(*lhs), val_ty_if_clean(*rhs))
                        {
                            if !is_scalar_llvm_ty(lt)
                                || !is_scalar_llvm_ty(rt)
                                || !is_scalar_llvm_ty(*ty)
                            {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "binop_non_scalar",
                                });
                            } else if is_i64_ty(lt) || is_i64_ty(rt) {
                                if is_i64_ty(lt) != is_i64_ty(rt) {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "binop_mixed_i64",
                                    });
                                } else if !matches!(*opcode, 0 | 1 | 2 | 7 | 8 | 9 | 10 | 11 | 12) {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "binop_unsupported_i64",
                                    });
                                }
                            } else if is_f32_ty(*ty) || is_f32_ty(lt) {
                                if !matches!(*opcode, 0 | 1 | 2 | 4 | 6) {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "binop_unsupported_float",
                                    });
                                }
                            } else if *opcode > 12 {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "binop_unsupported_int",
                                });
                            }
                        }
                    }
                    LlvmInst::Cast {
                        ty, val, opcode, ..
                    } => {
                        if let Some(src_tid) = val_ty_if_clean(*val) {
                            let src_llvm = module.types.get(src_tid);
                            let dst_llvm = module.types.get(*ty);
                            let src_is_ptr = matches!(src_llvm, Some(LlvmType::Pointer(_)));
                            let dst_is_ptr = matches!(dst_llvm, Some(LlvmType::Pointer(_)));
                            let is_known_global_ptr = gep_targets.contains_key(val)
                                || module.global_var_metas.contains_key(val)
                                || module.global_vars.contains_key(val)
                                || matches!(
                                    get_const(module, f, *val),
                                    Some(LlvmConst::CeGep { .. })
                                );

                            if *opcode == 12 {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "cast_addrspacecast",
                                });
                            } else if *opcode == 9 && (src_is_ptr || is_known_global_ptr) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "cast_ptrtoint",
                                });
                            } else if *opcode == 10 && (src_is_ptr || dst_is_ptr) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "cast_inttoptr",
                                });
                            } else if *opcode == 11 && (src_is_ptr || dst_is_ptr) {
                                let ok = match (src_llvm, dst_llvm) {
                                    (Some(LlvmType::Pointer(si)), Some(LlvmType::Pointer(di))) => {
                                        match (module.types.get(*si), module.types.get(*di)) {
                                            (
                                                Some(LlvmType::Float | LlvmType::Integer(32)),
                                                Some(LlvmType::Float | LlvmType::Integer(32)),
                                            ) => true,
                                            (
                                                Some(LlvmType::Array(se, sn)),
                                                Some(LlvmType::Array(de, dn)),
                                            ) => {
                                                sn == dn
                                                    && matches!(
                                                        module.types.get(*se),
                                                        Some(
                                                            LlvmType::Float | LlvmType::Integer(32)
                                                        )
                                                    )
                                                    && matches!(
                                                        module.types.get(*de),
                                                        Some(
                                                            LlvmType::Float | LlvmType::Integer(32)
                                                        )
                                                    )
                                            }
                                            _ => false,
                                        }
                                    }
                                    _ => false,
                                };
                                if !ok {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "cast_unsupported_ptr_bitcast",
                                    });
                                }
                            } else if !is_scalar_llvm_ty(src_tid) || !is_scalar_llvm_ty(*ty) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "cast_non_scalar",
                                });
                            } else if is_i64_ty(src_tid) || is_i64_ty(*ty) {
                                let ok_i64 =
                                    matches!(
                                        (*opcode, src_llvm, dst_llvm),
                                        (
                                            1,
                                            Some(LlvmType::Integer(1)),
                                            Some(LlvmType::Integer(64))
                                        ) | (
                                            1,
                                            Some(LlvmType::Integer(32)),
                                            Some(LlvmType::Integer(64))
                                        ) | (
                                            2,
                                            Some(LlvmType::Integer(1)),
                                            Some(LlvmType::Integer(64))
                                        ) | (
                                            2,
                                            Some(LlvmType::Integer(32)),
                                            Some(LlvmType::Integer(64))
                                        ) | (
                                            0,
                                            Some(LlvmType::Integer(64)),
                                            Some(LlvmType::Integer(32))
                                        ) | (
                                            0,
                                            Some(LlvmType::Integer(64)),
                                            Some(LlvmType::Integer(1))
                                        ) | (
                                            11,
                                            Some(LlvmType::Integer(64)),
                                            Some(LlvmType::Integer(64))
                                        )
                                    );
                                if !ok_i64 {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "cast_unsupported_i64",
                                    });
                                }
                            } else if !matches!(*opcode, 0..=8 | 11) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "cast_unsupported_opcode",
                                });
                            }
                        }
                    }
                    LlvmInst::Cmp { lhs, rhs, pred, .. } => {
                        if let (Some(lt), Some(rt)) = (val_ty_if_clean(*lhs), val_ty_if_clean(*rhs))
                        {
                            if !is_scalar_llvm_ty(lt) || !is_scalar_llvm_ty(rt) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "cmp_non_scalar",
                                });
                            } else if is_i64_ty(lt) || is_i64_ty(rt) {
                                if is_i64_ty(lt) != is_i64_ty(rt) {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "cmp_mixed_i64",
                                    });
                                } else if !matches!(*pred, 32..=41) {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "cmp_unsupported_i64_pred",
                                    });
                                }
                            } else if !matches!(*pred, 1..=6 | 9..=14 | 32..=41) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "cmp_unsupported_pred",
                                });
                            }
                        }
                    }
                    LlvmInst::Select {
                        ty,
                        cond,
                        t_val,
                        f_val,
                        ..
                    } => {
                        if let (Some(ct), Some(tt), Some(ft)) = (
                            val_ty_if_clean(*cond),
                            val_ty_if_clean(*t_val),
                            val_ty_if_clean(*f_val),
                        ) && (!is_scalar_llvm_ty(ct)
                            || !is_scalar_llvm_ty(tt)
                            || !is_scalar_llvm_ty(ft)
                            || !is_scalar_llvm_ty(*ty))
                        {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "select_non_scalar",
                            });
                        }
                    }
                    LlvmInst::Phi { ty, .. } => {
                        if !is_scalar_llvm_ty(*ty) {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "phi_non_scalar",
                            });
                        }
                    }
                    LlvmInst::InsertVal { val, .. } => {
                        if let Some(vt) = val_ty_if_clean(*val)
                            && matches!(module.types.get(vt), Some(LlvmType::Pointer(_)))
                        {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "insertval_pointer_elem",
                            });
                        }
                    }
                    LlvmInst::Gep { ptr, indices, .. } => {
                        if let Some(pt) = val_ty_if_clean(*ptr) {
                            let array_depth = match module.types.get(pt) {
                                Some(LlvmType::Pointer(inner)) => {
                                    count_llvm_array_depth(&module.types, *inner)
                                }
                                _ => 0,
                            };
                            let is_array_ptr = array_depth > 0;
                            if is_array_ptr {
                                let root_ptr = resolve_gep_chain(module, f, &gep_targets, *ptr)
                                    .map(|(r, _)| r)
                                    .unwrap_or(*ptr);
                                let is_priv_root = module
                                    .global_var_metas
                                    .get(&root_ptr)
                                    .is_some_and(|m| m.addrspace == 0);
                                let max_indices = if is_priv_root { 1 + array_depth } else { 2 };
                                if indices.len() < 2 || indices.len() > max_indices {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "gep_non_2_index_array",
                                    });
                                } else if get_const_i64(f, indices[0]).is_some_and(|v| v != 0) {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "gep_nonzero_base_index",
                                    });
                                }
                            } else if !(indices.len() == 1
                                && get_const_i64(f, indices[0]) == Some(0))
                            {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "gep_unsupported_scalar_ptr",
                                });
                            }
                            for &idx_vid in indices {
                                if let Some(it) = val_ty_if_clean(idx_vid)
                                    && !is_i32_ty(it)
                                    && !is_i1_ty(it)
                                    && !matches!(
                                        module.types.get(it),
                                        Some(LlvmType::Integer(w)) if *w == 32
                                    )
                                {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "gep_unsupported_index_type",
                                    });
                                }
                            }
                        }
                    }
                    LlvmInst::Load { ty, ptr, .. } => {
                        let resolved = resolve_gep_chain(module, f, &gep_targets, *ptr);
                        let root_ptr = resolved.as_ref().map_or(*ptr, |(r, _)| *r);
                        let idx_count = resolved.as_ref().map_or(0, |(_, idxs)| idxs.len());
                        let alloca_elem_ty = alloca_elem_tys.get(&root_ptr).copied();
                        let is_alloca_ptr = alloca_elem_ty.is_some();
                        let gv_meta = module.global_var_metas.get(&root_ptr).copied();
                        let is_tgsm_ptr = gv_meta.is_some_and(|m| m.addrspace == 3);
                        let is_priv_ptr = gv_meta.is_some_and(|m| m.addrspace == 0);
                        let is_un_geped_alloca_arr = alloca_elem_ty.is_some_and(|et| {
                            matches!(module.types.get(et), Some(LlvmType::Array(_, _)))
                                && idx_count == 0
                        });
                        let is_un_geped_tgsm_arr = gv_meta.is_some_and(|m| {
                            m.addrspace == 3
                                && matches!(module.types.get(m.ty_id), Some(LlvmType::Array(_, _)))
                                && idx_count == 0
                        });
                        let priv_unwrap = gv_meta
                            .filter(|m| m.addrspace == 0)
                            .and_then(|m| unwrap_private_global_type(&module.types, m.ty_id));
                        let is_bad_priv_depth = priv_unwrap
                            .as_ref()
                            .is_some_and(|(_, _, dims)| idx_count != dims.len());
                        let is_agg_ty = matches!(
                            module.types.get(*ty),
                            Some(LlvmType::Array(_, _) | LlvmType::Struct(_) | LlvmType::Vector(_))
                        );
                        if is_i64_ty(*ty) && !tainted_vals.contains(&root_ptr) {
                            let ok_i64 = (is_alloca_ptr && !is_un_geped_alloca_arr)
                                || (is_tgsm_ptr && !is_un_geped_tgsm_arr && idx_count <= 1)
                                || (is_priv_ptr && priv_unwrap.is_some() && !is_bad_priv_depth);
                            if !ok_i64 {
                                facts
                                    .unsupported_insts
                                    .push(DxilInstIssue { key: "load_i64" });
                            }
                        }
                        if is_alloca_ptr && (is_agg_ty || is_un_geped_alloca_arr) {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "load_aggregate_from_alloca",
                            });
                        } else if is_priv_ptr {
                            if private_global_scalar_ty(&module.types, *ty).is_none()
                                || priv_unwrap.is_none()
                                || is_bad_priv_depth
                            {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "load_unsupported_type",
                                });
                            }
                        } else if is_tgsm_ptr && (is_un_geped_tgsm_arr || idx_count > 1) {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "load_unsupported_type",
                            });
                        } else if !is_f32_ty(*ty) && !is_i32_ty(*ty) && !is_i64_ty(*ty) {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "load_unsupported_type",
                            });
                        }
                        if !tainted_vals.contains(&root_ptr) && !is_alloca_ptr {
                            if let Some(meta) = gv_meta {
                                if meta.addrspace == 3 {
                                    // TGSM load handled above.
                                } else if meta.addrspace == 0 {
                                    if meta.is_constant
                                        && !module.global_vars.contains_key(&root_ptr)
                                    {
                                        facts.unsupported_insts.push(DxilInstIssue {
                                            key: "load_unsupported_addrspace",
                                        });
                                    }
                                } else {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "load_unsupported_addrspace",
                                    });
                                }
                            } else if !module.global_vars.contains_key(&root_ptr) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "load_unsupported_pointer",
                                });
                            }
                        }
                    }
                    LlvmInst::Store { ptr, val } => {
                        check_const_use(*val, &mut facts);
                        let resolved = resolve_gep_chain(module, f, &gep_targets, *ptr);
                        let root_ptr = resolved.as_ref().map_or(*ptr, |(r, _)| *r);
                        let idx_count = resolved.as_ref().map_or(0, |(_, idxs)| idxs.len());
                        let alloca_elem_ty = alloca_elem_tys.get(&root_ptr).copied();
                        let is_alloca_ptr = alloca_elem_ty.is_some();
                        let gv_meta = module.global_var_metas.get(&root_ptr).copied();
                        let is_tgsm_ptr = gv_meta.is_some_and(|m| m.addrspace == 3);
                        let is_priv_ptr = gv_meta.is_some_and(|m| m.addrspace == 0);
                        let is_un_geped_alloca_arr = alloca_elem_ty.is_some_and(|et| {
                            matches!(module.types.get(et), Some(LlvmType::Array(_, _)))
                                && idx_count == 0
                        });
                        let is_un_geped_tgsm_arr = gv_meta.is_some_and(|m| {
                            m.addrspace == 3
                                && matches!(module.types.get(m.ty_id), Some(LlvmType::Array(_, _)))
                                && idx_count == 0
                        });
                        let priv_unwrap = gv_meta
                            .filter(|m| m.addrspace == 0)
                            .and_then(|m| unwrap_private_global_type(&module.types, m.ty_id));
                        let is_bad_priv_depth = priv_unwrap
                            .as_ref()
                            .is_some_and(|(_, _, dims)| idx_count != dims.len());
                        if let Some(vt) = val_ty_if_clean(*val) {
                            let is_agg_ty = matches!(
                                module.types.get(vt),
                                Some(
                                    LlvmType::Array(_, _)
                                        | LlvmType::Struct(_)
                                        | LlvmType::Vector(_)
                                )
                            );
                            if is_i64_ty(vt) && !tainted_vals.contains(&root_ptr) {
                                let ok_i64 = (is_alloca_ptr && !is_un_geped_alloca_arr)
                                    || (is_tgsm_ptr && !is_un_geped_tgsm_arr && idx_count <= 1)
                                    || (is_priv_ptr && priv_unwrap.is_some() && !is_bad_priv_depth);
                                if !ok_i64 {
                                    facts
                                        .unsupported_insts
                                        .push(DxilInstIssue { key: "store_i64" });
                                }
                            }
                            if is_alloca_ptr && (is_agg_ty || is_un_geped_alloca_arr) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "store_aggregate_to_alloca",
                                });
                            } else if is_priv_ptr {
                                if private_global_scalar_ty(&module.types, vt).is_none()
                                    || priv_unwrap.is_none()
                                    || is_bad_priv_depth
                                {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "store_unsupported_type",
                                    });
                                }
                            } else if is_tgsm_ptr && (is_un_geped_tgsm_arr || idx_count > 1) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "store_unsupported_type",
                                });
                            } else if !is_f32_ty(vt) && !is_i32_ty(vt) && !is_i64_ty(vt) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "store_unsupported_type",
                                });
                            }
                        } else if is_alloca_ptr && is_un_geped_alloca_arr {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "store_aggregate_to_alloca",
                            });
                        } else if is_priv_ptr && (priv_unwrap.is_none() || is_bad_priv_depth) {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "store_unsupported_type",
                            });
                        } else if is_tgsm_ptr && (is_un_geped_tgsm_arr || idx_count > 1) {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "store_unsupported_type",
                            });
                        }
                        if !tainted_vals.contains(&root_ptr) && !is_alloca_ptr {
                            if let Some(meta) = gv_meta {
                                if meta.addrspace == 3 {
                                    // TGSM store allowed.
                                } else if meta.addrspace == 0 {
                                    if meta.is_constant {
                                        facts.unsupported_insts.push(DxilInstIssue {
                                            key: "store_readonly_private_global",
                                        });
                                    }
                                } else {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "store_non_tgsm_global",
                                    });
                                }
                            } else if module.global_vars.contains_key(&root_ptr) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "store_readonly_private_global",
                                });
                            } else {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "store_non_tgsm_global",
                                });
                            }
                        }
                    }
                    LlvmInst::AtomicRmw {
                        ty,
                        ptr,
                        val,
                        op_code,
                        ordering,
                        ..
                    } => {
                        if *op_code > 10 {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "atomicrmw_unsupported_op",
                            });
                        }
                        if !is_i32_ty(*ty) || val_ty_if_clean(*val).is_some_and(|vt| !is_i32_ty(vt))
                        {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "atomicrmw_unsupported_type",
                            });
                        }
                        if !matches!(*ordering, 2..=6) {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "atomicrmw_bad_ordering",
                            });
                        }
                        let resolved = resolve_gep_chain(module, f, &gep_targets, *ptr);
                        let root_ptr = resolved.as_ref().map_or(*ptr, |(r, _)| *r);
                        let idx_count = resolved.as_ref().map_or(0, |(_, idxs)| idxs.len());
                        if !tainted_vals.contains(&root_ptr) {
                            let is_tgsm = module
                                .global_var_metas
                                .get(&root_ptr)
                                .is_some_and(|m| m.addrspace == 3)
                                && idx_count <= 1;
                            let is_psb_ptr = val_ty_if_clean(*ptr).is_some_and(is_i64_ty);
                            if !is_tgsm && !is_psb_ptr {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "atomicrmw_unsupported_pointer",
                                });
                            }
                        }
                    }
                    LlvmInst::Call {
                        res_id,
                        ty,
                        callee,
                        args,
                        fnty,
                    } => {
                        for &a in args {
                            if !tainted_vals.contains(&a) {
                                check_const_use(a, &mut facts);
                            }
                        }
                        if tainted_vals.contains(callee) {
                            continue;
                        }
                        match classify_callee(module, f, *callee) {
                            Ok(CalleeClass::Intrinsic) => {
                                let cname = module.function_name(*callee).unwrap_or("");
                                let Some(dxop) = args.first().and_then(|&a| get_const_u32(f, a))
                                else {
                                    facts.unsupported_dxops.push(DxilOpcodeHit {
                                        opcode: u32::MAX,
                                        dynamic_or_missing: true,
                                        callee_name: (!cname.is_empty()).then(|| cname.to_string()),
                                    });
                                    continue;
                                };
                                if !is_supported_dxop(dxop) {
                                    facts.unsupported_dxops.push(DxilOpcodeHit {
                                        opcode: dxop,
                                        dynamic_or_missing: false,
                                        callee_name: (!cname.is_empty()).then(|| cname.to_string()),
                                    });
                                    continue;
                                }
                                // Check sub-constraints for supported DXOPs.
                                match dxop {
                                    DXOP_CREATE_HANDLE_FROM_HEAP => {
                                        let is_sampler = args
                                            .get(2)
                                            .and_then(|&a| get_const_u32(f, a))
                                            .unwrap_or(0)
                                            != 0;
                                        if is_sampler {
                                            facts.uses_sampler_heap = true;
                                        } else {
                                            facts.uses_resource_heap = true;
                                        }
                                    }
                                    DXOP_CREATE_HANDLE_FROM_BINDING => {
                                        let is_const = args
                                            .get(2)
                                            .and_then(|&a| get_const_u32(f, a))
                                            .is_some();
                                        if !is_const {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail: "dynamic_index",
                                            });
                                        }
                                    }
                                    DXOP_CREATE_HANDLE_FOR_LIB => {
                                        if let Some(&h_vid) = args.get(1)
                                            && (module.global_vars.contains_key(&h_vid)
                                                || module.global_var_metas.contains_key(&h_vid))
                                        {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail: "lib_global_handle",
                                            });
                                        }
                                    }
                                    DXOP_WAVE_ACTIVE_OP => {
                                        let ret_i64 = *res_id != usize::MAX && is_i64_ty(*ty);
                                        let val_i64 = args.get(1).is_some_and(|&a| {
                                            val_ty_if_clean(a).is_some_and(is_i64_ty)
                                        });
                                        let op_kind_opt =
                                            args.get(2).and_then(|&a| get_const_u32(f, a));
                                        if let Some(op_kind) = op_kind_opt
                                            && op_kind > 3
                                        {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail: "op_kind_gt_3",
                                            });
                                        } else if (ret_i64 || val_i64) && op_kind_opt.is_none() {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail: "non_const_op_kind",
                                            });
                                        }
                                        if (ret_i64 || val_i64)
                                            && let Some(sop_kind) =
                                                args.get(3).and_then(|&a| get_const_u32(f, a))
                                            && sop_kind > 1
                                        {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail: "sop_kind_gt_1",
                                            });
                                        }
                                    }
                                    DXOP_WAVE_ACTIVE_BIT => {
                                        let ret_i64 = *res_id != usize::MAX && is_i64_ty(*ty);
                                        let val_i64 = args.get(1).is_some_and(|&a| {
                                            val_ty_if_clean(a).is_some_and(is_i64_ty)
                                        });
                                        let op_kind_opt =
                                            args.get(2).and_then(|&a| get_const_u32(f, a));
                                        if let Some(op_kind) = op_kind_opt
                                            && op_kind > 2
                                        {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail: "op_kind_gt_2",
                                            });
                                        } else if (ret_i64 || val_i64) && op_kind_opt.is_none() {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail: "non_const_op_kind",
                                            });
                                        }
                                    }
                                    DXOP_ATOMIC_BIN_OP => {
                                        if let Some(bin_op) =
                                            args.get(2).and_then(|&a| get_const_u32(f, a))
                                            && bin_op > 8
                                        {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail: "bin_op_gt_8",
                                            });
                                        }
                                    }
                                    DXOP_RAW_BUFFER_LOAD => {
                                        let get_const_align = |a: usize| -> Option<Option<u32>> {
                                            match get_const(module, f, a) {
                                                Some(LlvmConst::Undef(_))
                                                | Some(LlvmConst::Null(_)) => Some(None),
                                                Some(LlvmConst::Int(_, v)) => {
                                                    Some(u32::try_from(*v).ok())
                                                }
                                                _ => None,
                                            }
                                        };
                                        let is_undef_or_null = |a: usize| -> bool {
                                            matches!(
                                                get_const(module, f, a),
                                                Some(LlvmConst::Undef(_))
                                                    | Some(LlvmConst::Null(_))
                                            )
                                        };
                                        if let Some(detail) =
                                            crate::dxil_console_mem::audit_raw_buffer_variant(
                                                false,
                                                cname,
                                                args,
                                                |a| get_const_u32(f, a),
                                                get_const_align,
                                                is_undef_or_null,
                                            )
                                        {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail,
                                            });
                                        }
                                    }
                                    DXOP_BUFFER_LOAD => {
                                        if cname.ends_with(".i64")
                                            || cname.ends_with(".f64")
                                            || cname.ends_with(".i16")
                                            || cname.ends_with(".f16")
                                        {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail: "unsupported_elem_type",
                                            });
                                        }
                                    }
                                    DXOP_RAW_BUFFER_STORE => {
                                        let get_const_align = |a: usize| -> Option<Option<u32>> {
                                            match get_const(module, f, a) {
                                                Some(LlvmConst::Undef(_))
                                                | Some(LlvmConst::Null(_)) => Some(None),
                                                Some(LlvmConst::Int(_, v)) => {
                                                    Some(u32::try_from(*v).ok())
                                                }
                                                _ => None,
                                            }
                                        };
                                        let is_undef_or_null = |a: usize| -> bool {
                                            matches!(
                                                get_const(module, f, a),
                                                Some(LlvmConst::Undef(_))
                                                    | Some(LlvmConst::Null(_))
                                            )
                                        };
                                        if let Some(detail) =
                                            crate::dxil_console_mem::audit_raw_buffer_variant(
                                                true,
                                                cname,
                                                args,
                                                |a| get_const_u32(f, a),
                                                get_const_align,
                                                is_undef_or_null,
                                            )
                                        {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail,
                                            });
                                        }
                                    }
                                    DXOP_CBUFFER_LOAD_LEGACY
                                        if !cname.is_empty()
                                            && !(cname.ends_with(".f32")
                                                || cname.ends_with(".i32")
                                                || cname.ends_with(".u32")
                                                || cname.ends_with(".i64")) =>
                                    {
                                        facts.unsupported_dxop_variants.push(DxilVariantHit {
                                            opcode: dxop,
                                            detail: "unsupported_elem_type",
                                        });
                                    }
                                    _ => {
                                        if let Some(detail) =
                                            crate::dxil_ops::audit_std_dxop_variant(
                                                dxop,
                                                args,
                                                |a| get_const_u32(f, a),
                                            )
                                        {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail,
                                            });
                                        }
                                    }
                                }
                                // Reject i64 scalar operands/results on dx.ops that do not support them.
                                let allows_i64_sig = matches!(
                                    dxop,
                                    DXOP_RAW_BUFFER_LOAD
                                        | DXOP_BUFFER_LOAD
                                        | DXOP_RAW_BUFFER_STORE
                                        | DXOP_BUFFER_STORE
                                        | DXOP_CBUFFER_LOAD_LEGACY
                                        | DXOP_CREATE_HANDLE
                                        | DXOP_CREATE_HANDLE_FROM_BINDING
                                        | DXOP_CREATE_HANDLE_FROM_HEAP
                                        | DXOP_CREATE_HANDLE_FOR_LIB
                                        | DXOP_ANNOTATE_HANDLE
                                        | DXOP_THREAD_ID
                                        | DXOP_GROUP_ID
                                        | DXOP_THREAD_ID_IN_GROUP
                                        | DXOP_WAVE_GET_LANE_INDEX
                                        | DXOP_WAVE_GET_LANE_COUNT
                                        | DXOP_BARRIER
                                );
                                if !allows_i64_sig {
                                    let ret_i64 = *res_id != usize::MAX && is_i64_ty(*ty);
                                    let arg1_i64 = args.get(1).is_some_and(|&a| {
                                        val_ty_if_clean(a).is_some_and(is_i64_ty)
                                    });
                                    let arg2_i64 = args.get(2).is_some_and(|&a| {
                                        val_ty_if_clean(a).is_some_and(is_i64_ty)
                                    });
                                    let extra_arg_i64 = |start: usize| -> bool {
                                        args.iter()
                                            .skip(start)
                                            .any(|&a| val_ty_if_clean(a).is_some_and(is_i64_ty))
                                    };
                                    let i64_sig_ok = match dxop {
                                        crate::dxil_ops::DXOP_FIRSTBIT_HI => {
                                            !ret_i64 && !extra_arg_i64(2)
                                        }
                                        DXOP_IMAX | DXOP_IMIN | DXOP_UMAX | DXOP_UMIN => {
                                            ((ret_i64 && arg1_i64 && arg2_i64)
                                                || (!ret_i64 && !arg1_i64 && !arg2_i64))
                                                && !extra_arg_i64(3)
                                        }
                                        DXOP_WAVE_ACTIVE_OP | DXOP_WAVE_ACTIVE_BIT => {
                                            (ret_i64 == arg1_i64) && !extra_arg_i64(2)
                                        }
                                        _ => !ret_i64 && !extra_arg_i64(1),
                                    };
                                    if !i64_sig_ok {
                                        facts.unsupported_dxop_variants.push(DxilVariantHit {
                                            opcode: dxop,
                                            detail: "i64_operand_or_result",
                                        });
                                    }
                                }
                            }
                            Ok(CalleeClass::LlvmIntrinsic(kind)) => {
                                let has_tainted_arg = args.iter().any(|a| tainted_vals.contains(a));
                                if !has_tainted_arg
                                    && let Some(cidx) = module.function_index(*callee)
                                    && let Err(e) = crate::dxil_ops::validate_llvm_intrinsic_call(
                                        module, f, *res_id, *ty, *fnty, args, cidx, kind,
                                    )
                                {
                                    let sym = symbol_for_val(*callee);
                                    let issue_kind = match e {
                                        ShaderBridgeError::UnsupportedDxil(m)
                                            if m.contains("varargs") =>
                                        {
                                            "varargs"
                                        }
                                        _ => "bad_signature",
                                    };
                                    facts.unsupported_intrinsics.push(DxilIntrinsicHit {
                                        symbol: sym.clone(),
                                        kind: issue_kind,
                                    });
                                    facts.call_issues.push(DxilCallIssue {
                                        symbol: sym,
                                        kind: issue_kind,
                                    });
                                }
                            }
                            Ok(CalleeClass::ConsoleGlobalStore(kind)) => {
                                let has_tainted_arg = args.iter().any(|a| tainted_vals.contains(a));
                                if !has_tainted_arg
                                    && let Some(cidx) = module.function_index(*callee)
                                    && let Err(e) = validate_console_global_store_call(
                                        module, f, *res_id, *ty, *fnty, args, cidx, kind,
                                    )
                                {
                                    let sym = symbol_for_val(*callee);
                                    let issue_kind = match e {
                                        ShaderBridgeError::UnsupportedDxil(m)
                                            if m.contains("varargs") =>
                                        {
                                            "varargs"
                                        }
                                        _ => "bad_signature",
                                    };
                                    facts.unsupported_intrinsics.push(DxilIntrinsicHit {
                                        symbol: sym.clone(),
                                        kind: issue_kind,
                                    });
                                    facts.call_issues.push(DxilCallIssue {
                                        symbol: sym,
                                        kind: issue_kind,
                                    });
                                }
                            }
                            Ok(CalleeClass::ConsoleGlobalLoad(kind)) => {
                                let has_tainted_arg = args.iter().any(|a| tainted_vals.contains(a));
                                if !has_tainted_arg
                                    && let Some(cidx) = module.function_index(*callee)
                                    && let Err(e) = validate_console_global_load_call(
                                        module, f, *res_id, *ty, *fnty, args, cidx, kind,
                                    )
                                {
                                    let sym = symbol_for_val(*callee);
                                    let issue_kind = match e {
                                        ShaderBridgeError::UnsupportedDxil(m)
                                            if m.contains("varargs") =>
                                        {
                                            "varargs"
                                        }
                                        _ => "bad_signature",
                                    };
                                    facts.unsupported_intrinsics.push(DxilIntrinsicHit {
                                        symbol: sym.clone(),
                                        kind: issue_kind,
                                    });
                                    facts.call_issues.push(DxilCallIssue {
                                        symbol: sym,
                                        kind: issue_kind,
                                    });
                                }
                            }
                            Ok(CalleeClass::ConsoleAlu(kind)) => {
                                let has_tainted_arg = args.iter().any(|a| tainted_vals.contains(a));
                                if !has_tainted_arg
                                    && let Some(cidx) = module.function_index(*callee)
                                {
                                    let sym = symbol_for_val(*callee);
                                    if let Err(e) =
                                        crate::dxil_console_alu::validate_console_alu_call(
                                            module, f, *res_id, *ty, *fnty, args, cidx, kind,
                                        )
                                    {
                                        let issue_kind = match e {
                                            ShaderBridgeError::UnsupportedDxil(m)
                                                if m.contains("varargs") =>
                                            {
                                                "varargs"
                                            }
                                            _ => "bad_signature",
                                        };
                                        facts.unsupported_intrinsics.push(DxilIntrinsicHit {
                                            symbol: sym.clone(),
                                            kind: issue_kind,
                                        });
                                        facts.call_issues.push(DxilCallIssue {
                                            symbol: sym,
                                            kind: issue_kind,
                                        });
                                    } else if let Some(issue_kind) =
                                        crate::dxil_console_alu::audit_console_alu_variant(
                                            kind,
                                            args,
                                            |a| get_const_u32(f, a),
                                        )
                                    {
                                        facts.unsupported_intrinsics.push(DxilIntrinsicHit {
                                            symbol: sym.clone(),
                                            kind: issue_kind,
                                        });
                                        facts.call_issues.push(DxilCallIssue {
                                            symbol: sym,
                                            kind: issue_kind,
                                        });
                                    }
                                }
                            }
                            Ok(CalleeClass::ConsoleMem(kind)) => {
                                let has_tainted_arg = args.iter().any(|a| tainted_vals.contains(a));
                                if !has_tainted_arg
                                    && let Some(cidx) = module.function_index(*callee)
                                    && let Err(e) =
                                        crate::dxil_console_mem::validate_console_mem_call(
                                            module, f, *res_id, *ty, *fnty, args, cidx, kind,
                                        )
                                {
                                    let sym = symbol_for_val(*callee);
                                    let issue_kind = match e {
                                        ShaderBridgeError::UnsupportedDxil(m)
                                            if m.contains("varargs") =>
                                        {
                                            "varargs"
                                        }
                                        _ => "bad_signature",
                                    };
                                    facts.unsupported_intrinsics.push(DxilIntrinsicHit {
                                        symbol: sym.clone(),
                                        kind: issue_kind,
                                    });
                                    facts.call_issues.push(DxilCallIssue {
                                        symbol: sym,
                                        kind: issue_kind,
                                    });
                                }
                            }
                            Ok(CalleeClass::Helper(hidx)) => {
                                call_edges[func_idx].push(hidx);
                                let has_tainted_arg = args.iter().any(|a| tainted_vals.contains(a));
                                if !has_tainted_arg
                                    && let Err(e) = validate_helper_call(
                                        module, f, *res_id, *ty, *fnty, args, hidx,
                                    )
                                {
                                    let sym = symbol_for_val(*callee);
                                    let issue_kind = match e {
                                        ShaderBridgeError::UnsupportedDxil(m)
                                            if m.contains("varargs") =>
                                        {
                                            "varargs"
                                        }
                                        _ => "helper_sig",
                                    };
                                    facts.call_issues.push(DxilCallIssue {
                                        symbol: sym.clone(),
                                        kind: issue_kind,
                                    });
                                    facts.unsupported_intrinsics.push(DxilIntrinsicHit {
                                        symbol: sym,
                                        kind: issue_kind,
                                    });
                                }
                            }
                            Err(ShaderBridgeError::UnsupportedDxil(msg)) => {
                                let sym = symbol_for_val(*callee);
                                let issue_kind = if msg.contains("aliased") {
                                    "aliased"
                                } else if msg.contains("indirect") {
                                    "indirect"
                                } else if msg.contains("defined dx.op")
                                    || msg.contains("defined console")
                                {
                                    "defined_intrinsic"
                                } else if msg.contains("without a body") {
                                    "external_bodyless"
                                } else {
                                    "bad_signature"
                                };
                                facts.call_issues.push(DxilCallIssue {
                                    symbol: sym.clone(),
                                    kind: issue_kind,
                                });
                                if issue_kind != "external_bodyless"
                                    || !facts.declared_external_symbols.contains(&sym)
                                {
                                    facts.unsupported_intrinsics.push(DxilIntrinsicHit {
                                        symbol: sym,
                                        kind: issue_kind,
                                    });
                                }
                            }
                            Err(_) => {
                                let sym = symbol_for_val(*callee);
                                facts.call_issues.push(DxilCallIssue {
                                    symbol: sym,
                                    kind: "indirect",
                                });
                            }
                        }
                    }
                    LlvmInst::Switch {
                        default_bb, cases, ..
                    } => {
                        if *default_bb >= f.blocks.len()
                            || cases.iter().any(|&(_, bb)| bb >= f.blocks.len())
                        {
                            has_unsupported_term_or_oob = true;
                            facts.cfg_failures.push(DxilCfgIssue {
                                reason: "branch_target_oob",
                            });
                        }
                    }
                    LlvmInst::UnsupportedTerminator(AuditTermKind::Switch) => {
                        has_unsupported_term_or_oob = true;
                        facts.cfg_failures.push(DxilCfgIssue {
                            reason: "switch_terminator",
                        });
                    }
                    LlvmInst::UnsupportedTerminator(AuditTermKind::IndirectBr) => {
                        has_unsupported_term_or_oob = true;
                        facts.cfg_failures.push(DxilCfgIssue {
                            reason: "indirectbr_terminator",
                        });
                    }
                    LlvmInst::UnsupportedTerminator(AuditTermKind::Invoke) => {
                        has_unsupported_term_or_oob = true;
                        facts.cfg_failures.push(DxilCfgIssue {
                            reason: "invoke_terminator",
                        });
                    }
                    LlvmInst::UnsupportedTerminator(AuditTermKind::Resume) => {
                        has_unsupported_term_or_oob = true;
                        facts.cfg_failures.push(DxilCfgIssue {
                            reason: "resume_terminator",
                        });
                    }
                    LlvmInst::Br { dest } => {
                        if *dest >= f.blocks.len() {
                            has_unsupported_term_or_oob = true;
                            facts.cfg_failures.push(DxilCfgIssue {
                                reason: "branch_target_oob",
                            });
                        }
                    }
                    LlvmInst::BrCond {
                        true_bb, false_bb, ..
                    } if *true_bb >= f.blocks.len() || *false_bb >= f.blocks.len() => {
                        has_unsupported_term_or_oob = true;
                        facts.cfg_failures.push(DxilCfgIssue {
                            reason: "branch_target_oob",
                        });
                    }
                    _ => {}
                }
            }
        }

        // 3. Per-function CFG normalization + CAS-aware analysis (skipped only if this function
        // had unsupported terminators or OOB branches).
        if !has_unsupported_term_or_oob && !f.blocks.is_empty() {
            let mut tmp_types = module.types.clone();
            let mut tmp_func = f.clone();
            let audit_res =
                crate::dxil_cfg::normalize_cfg(&mut tmp_types, &mut tmp_func).and_then(|meta| {
                    let block_has_cas: Vec<bool> = tmp_func
                        .blocks
                        .iter()
                        .map(|blk| {
                            crate::dxil_console_mem::block_may_emit_cas_loop(module, &tmp_func, blk)
                        })
                        .collect();
                    DxilCfg::analyze_with_meta_and_cas(&tmp_func.blocks, &meta, &block_has_cas)
                });
            if let Err(e) = audit_res {
                let reason = match e {
                    ShaderBridgeError::UnsupportedDxil("irreducible control flow in DXIL") => {
                        "irreducible_cfg"
                    }
                    ShaderBridgeError::UnsupportedDxil("loop without structured exit in DXIL") => {
                        "loop_without_structured_exit"
                    }
                    ShaderBridgeError::UnsupportedDxil(
                        "branch without structured merge block in DXIL",
                    ) => "branch_without_structured_merge",
                    ShaderBridgeError::UnsupportedDxil(msg) if msg.contains("switch") => {
                        "switch_terminator"
                    }
                    ShaderBridgeError::Malformed("DXIL branch target out of bounds") => {
                        "branch_target_oob"
                    }
                    _ => "cfg_analyze_error",
                };
                facts.cfg_failures.push(DxilCfgIssue { reason });
            }
        }
    }

    // 4. Iterative DFS call-graph cycle & reachability check from entry (and catch cycles in all functions).
    if let Some(entry_val) = module.entry_val
        && let Some(entry_idx) = module.function_index(entry_val)
    {
        let mut state = vec![0u8; n_funcs];
        let mut reachable = 0usize;
        let mut saw_cycle = false;
        let mut stack: Vec<(usize, usize)> = vec![(entry_idx, 0)];
        state[entry_idx] = 1;
        reachable += 1;
        while let Some((u, next_i)) = stack.last_mut() {
            let u = *u;
            if *next_i < call_edges[u].len() {
                let v = call_edges[u][*next_i];
                *next_i += 1;
                if v >= n_funcs {
                    continue;
                }
                match state[v] {
                    0 => {
                        state[v] = 1;
                        reachable += 1;
                        stack.push((v, 0));
                    }
                    1 => {
                        saw_cycle = true;
                    }
                    _ => {}
                }
            } else {
                state[u] = 2;
                stack.pop();
            }
        }
        facts.reachable_functions = reachable;
        if saw_cycle {
            let sym = module
                .functions
                .get(entry_idx)
                .and_then(|f| f.name.clone())
                .unwrap_or_else(|| "<entry>".to_string());
            facts.call_issues.push(DxilCallIssue {
                symbol: sym.clone(),
                kind: "recursion",
            });
            facts.unsupported_intrinsics.push(DxilIntrinsicHit {
                symbol: sym,
                kind: "recursion",
            });
        }
    }

    // Also run the strict inline_entry_calls budget check if no structural/recursive blockers already fired.
    if desynced_funcs.is_empty()
        && facts.call_issues.is_empty()
        && facts.cfg_failures.is_empty()
        && facts.module_issues.is_empty()
        && let Err(ShaderBridgeError::UnsupportedDxil(m)) = inline_entry_calls(module)
        && m.contains("inlining expansion limit")
    {
        facts.call_issues.push(DxilCallIssue {
            symbol: "<entry>".to_string(),
            kind: "inline_limit",
        });
        facts.unsupported_intrinsics.push(DxilIntrinsicHit {
            symbol: "<entry>".to_string(),
            kind: "inline_limit",
        });
    }

    facts
}

#[cfg(test)]
mod dxil_unit_tests {
    use super::*;

    fn dummy_header() -> DxilProgramHeader {
        DxilProgramHeader {
            stage: ShaderStage::Compute,
            major: 6,
            minor: 0,
            size_in_uint32: 0,
            dxil_magic: DXIL_MAGIC,
            dxil_version: 0,
            bitcode_offset: 0,
            bitcode_size: 0,
        }
    }

    fn func(
        val_id: usize,
        ty_id: usize,
        blocks: Vec<Vec<LlvmInst>>,
        val_types: Vec<usize>,
        consts: HashMap<usize, LlvmConst>,
        name: &str,
    ) -> LlvmFunction {
        LlvmFunction {
            name: Some(name.to_string()),
            ty_id,
            is_proto: false,
            val_id,
            blocks,
            cur_bb: 0,
            val_types,
            consts,
        }
    }

    fn module(
        types: Vec<LlvmType>,
        functions: Vec<LlvmFunction>,
        global_value_count: usize,
        global_consts: HashMap<usize, LlvmConst>,
        entry_val: Option<usize>,
    ) -> DxilModule {
        let mut function_by_val = HashMap::new();
        for (idx, f) in functions.iter().enumerate() {
            function_by_val.insert(f.val_id, idx);
        }
        DxilModule {
            header: dummy_header(),
            thread_group: [1, 1, 1],
            resources: Vec::new(),
            types,
            global_consts,
            global_vars: HashMap::new(),
            global_var_metas: HashMap::new(),
            aliases: HashMap::new(),
            value_names: HashMap::new(),
            global_value_count,
            functions,
            function_by_val,
            entry_val,
        }
    }

    fn fn_type(ret: usize, params: &[usize]) -> LlvmType {
        LlvmType::Function {
            ret,
            params: params.to_vec(),
            vararg: false,
        }
    }

    #[test]
    fn inliner_remaps_helper_values_constants_and_dense_val_types() {
        let types = vec![
            LlvmType::Void,
            LlvmType::Integer(32),
            fn_type(1, &[1]),
            fn_type(0, &[]),
        ];
        let mut global_consts = HashMap::new();
        global_consts.insert(2, LlvmConst::Int(1, 0));
        global_consts.insert(3, LlvmConst::Int(1, 1));

        let entry = func(
            0,
            3,
            vec![vec![
                LlvmInst::Call {
                    res_id: 4,
                    ty: 1,
                    callee: 1,
                    args: vec![3],
                    fnty: None,
                },
                LlvmInst::Call {
                    res_id: 5,
                    ty: 1,
                    callee: 1,
                    args: vec![4],
                    fnty: None,
                },
                LlvmInst::Ret(None),
            ]],
            vec![3, 2, 1, 1, 1, 1],
            HashMap::new(),
            "main",
        );
        let mut helper_consts = HashMap::new();
        helper_consts.insert(5, LlvmConst::Aggregate(vec![2, 7, 4]));
        helper_consts.insert(
            6,
            LlvmConst::CeGep {
                ptr: 2,
                indices: vec![3, 7],
            },
        );
        helper_consts.insert(7, LlvmConst::Int(1, 1));
        let helper = func(
            1,
            2,
            vec![vec![
                LlvmInst::BinOp {
                    res_id: 8,
                    ty: 1,
                    lhs: 4,
                    rhs: 7,
                    opcode: 0,
                },
                LlvmInst::Ret(Some(8)),
            ]],
            vec![3, 2, 1, 1, 1, 1, 1, 1, 1],
            helper_consts,
            "helper_sum",
        );
        let m = module(types, vec![entry, helper], 4, global_consts, Some(0));
        let inlined = inline_entry_calls(&m).expect("inline helper calls");

        // Dense val_types length: 6 original entry IDs + two clones x (3 consts + 1 result).
        assert_eq!(inlined.val_types.len(), 14);
        assert!(inlined.val_types.iter().all(|&ty| ty < m.types.len()));
        assert_eq!(inlined.consts.len(), 6);
        assert_eq!(
            inlined.consts.get(&6),
            Some(&LlvmConst::Aggregate(vec![2, 8, 3]))
        );
        assert_eq!(
            inlined.consts.get(&7),
            Some(&LlvmConst::CeGep {
                ptr: 2,
                indices: vec![3, 8],
            })
        );
        assert_eq!(inlined.consts.get(&8), Some(&LlvmConst::Int(1, 1)));
        assert_eq!(
            inlined.consts.get(&10),
            Some(&LlvmConst::Aggregate(vec![2, 12, 9]))
        );
        assert_eq!(
            inlined.consts.get(&11),
            Some(&LlvmConst::CeGep {
                ptr: 2,
                indices: vec![3, 12],
            })
        );
        assert_eq!(inlined.consts.get(&12), Some(&LlvmConst::Int(1, 1)));

        let mut binops = Vec::new();
        let mut has_call = false;
        for inst in inlined.all_insts() {
            match inst {
                LlvmInst::BinOp {
                    res_id,
                    lhs,
                    rhs,
                    opcode,
                    ..
                } => binops.push((*res_id, *lhs, *rhs, *opcode)),
                LlvmInst::Call { .. } => has_call = true,
                _ => {}
            }
        }
        assert!(!has_call, "all helper calls must be removed");
        assert_eq!(binops, vec![(9, 3, 8, 0), (13, 9, 12, 0)]);
        // Module-level globals and constants stay untouched below global_value_count.
        assert_eq!(m.global_consts.len(), 2);
        assert!(m.global_consts.contains_key(&2));
        assert!(m.global_consts.contains_key(&3));
    }

    #[test]
    fn helper_remap_rejects_unresolved_local_values() {
        let mut map = HashMap::new();
        map.insert(6usize, 10usize);
        assert_eq!(
            remap_helper_value(2, 4, &map).unwrap(),
            2,
            "module-global id must remain unchanged"
        );
        assert_eq!(remap_helper_value(6, 4, &map).unwrap(), 10);
        match remap_helper_value(7, 4, &map).unwrap_err() {
            ShaderBridgeError::Malformed(msg) => {
                assert_eq!(msg, "unresolved helper value in DXIL");
            }
            other => panic!("unexpected error: {other:?}"),
        }
        match remap_helper_result(9, &map).unwrap_err() {
            ShaderBridgeError::Malformed(msg) => {
                assert_eq!(msg, "unresolved helper value in DXIL");
            }
            other => panic!("unexpected error: {other:?}"),
        }
        let bad_agg = LlvmConst::Aggregate(vec![2, 7]);
        match remap_helper_const(&bad_agg, 4, &map).unwrap_err() {
            ShaderBridgeError::Malformed(msg) => {
                assert_eq!(msg, "unresolved helper constant reference");
            }
            other => panic!("unexpected error: {other:?}"),
        }
        let bad_gep = LlvmConst::CeGep {
            ptr: 7,
            indices: vec![6],
        };
        assert!(matches!(
            remap_helper_const(&bad_gep, 4, &map),
            Err(ShaderBridgeError::Malformed(
                "unresolved helper constant reference"
            ))
        ));
        let good_gep = LlvmConst::CeGep {
            ptr: 2,
            indices: vec![3, 6],
        };
        assert_eq!(
            remap_helper_const(&good_gep, 4, &map).unwrap(),
            LlvmConst::CeGep {
                ptr: 2,
                indices: vec![3, 10],
            }
        );
    }

    #[test]
    fn inliner_rewrites_split_block_phi_predecessors_and_substitutes_single_return() {
        let types = vec![
            LlvmType::Void,
            LlvmType::Integer(32),
            fn_type(1, &[]),
            fn_type(0, &[]),
        ];
        let mut global_consts = HashMap::new();
        global_consts.insert(2, LlvmConst::Int(1, 0));
        let entry = func(
            0,
            3,
            vec![
                vec![
                    LlvmInst::Phi {
                        res_id: 3,
                        ty: 1,
                        incoming: vec![(2, 0)],
                    },
                    LlvmInst::Call {
                        res_id: 4,
                        ty: 1,
                        callee: 1,
                        args: Vec::new(),
                        fnty: None,
                    },
                    LlvmInst::Ret(None),
                ],
                vec![
                    LlvmInst::Phi {
                        res_id: 5,
                        ty: 1,
                        incoming: vec![(4, 0)],
                    },
                    LlvmInst::Ret(None),
                ],
            ],
            vec![3, 2, 1, 1, 1, 1],
            HashMap::new(),
            "main",
        );
        let helper = func(
            1,
            2,
            vec![vec![LlvmInst::Ret(Some(2))]],
            vec![3, 2, 1],
            HashMap::new(),
            "helper_const",
        );
        let m = module(types, vec![entry, helper], 3, global_consts, Some(0));
        let inlined = inline_entry_calls(&m).expect("inline single-return helper");
        // Original blocks: 0 (split), 1 (successor). New: cont_bb=2, helper_entry=3.
        assert_eq!(inlined.blocks.len(), 4);
        assert!(matches!(
            inlined.blocks[0].last(),
            Some(LlvmInst::Br { dest: 3 })
        ));
        match &inlined.blocks[0][0] {
            LlvmInst::Phi { incoming, .. } => assert_eq!(incoming, &vec![(2, 2)]),
            other => panic!("expected phi in split block, got {other:?}"),
        }
        match &inlined.blocks[1][0] {
            LlvmInst::Phi { incoming, .. } => {
                assert_eq!(incoming, &vec![(2, 2)], "successor phi value/pred remapped")
            }
            other => panic!("expected phi in successor block, got {other:?}"),
        }
        assert!(matches!(
            inlined.blocks[2].as_slice(),
            [LlvmInst::Ret(None)]
        ));
        assert!(matches!(
            inlined.blocks[3].as_slice(),
            [LlvmInst::Br { dest: 2 }]
        ));
    }

    #[test]
    fn inliner_binds_multi_return_scalar_with_continuation_phi_edges() {
        let types = vec![
            LlvmType::Void,
            LlvmType::Integer(32),
            fn_type(1, &[]),
            fn_type(0, &[]),
        ];
        let mut global_consts = HashMap::new();
        global_consts.insert(2, LlvmConst::Int(1, 0));
        let entry = func(
            0,
            3,
            vec![vec![
                LlvmInst::Call {
                    res_id: 3,
                    ty: 1,
                    callee: 1,
                    args: Vec::new(),
                    fnty: None,
                },
                LlvmInst::Ret(None),
            ]],
            vec![3, 2, 1, 1],
            HashMap::new(),
            "main",
        );
        let helper = func(
            1,
            2,
            vec![vec![LlvmInst::Ret(Some(2))], vec![LlvmInst::Ret(Some(2))]],
            vec![3, 2, 1],
            HashMap::new(),
            "helper_branch",
        );
        let m = module(types, vec![entry, helper], 3, global_consts, Some(0));
        let inlined = inline_entry_calls(&m).expect("inline multi-return scalar helper");
        // Blocks: 0 split entry (Br helper_entry=2), 1 cont_bb, 2/3 cloned return blocks.
        assert_eq!(inlined.blocks.len(), 4);
        assert!(matches!(
            inlined.blocks[0].as_slice(),
            [LlvmInst::Br { dest: 2 }]
        ));
        match inlined.blocks[1].as_slice() {
            [
                LlvmInst::Phi {
                    res_id,
                    ty,
                    incoming,
                },
                LlvmInst::Ret(None),
            ] => {
                assert_eq!(*res_id, 3);
                assert_eq!(*ty, 1);
                assert_eq!(incoming, &vec![(2, 2), (2, 3)]);
            }
            other => panic!("expected continuation phi, got {other:?}"),
        }
        assert!(matches!(
            inlined.blocks[2].as_slice(),
            [LlvmInst::Br { dest: 1 }]
        ));
        assert!(matches!(
            inlined.blocks[3].as_slice(),
            [LlvmInst::Br { dest: 1 }]
        ));
    }

    #[test]
    fn inline_budget_check_enforces_static_limits() {
        assert!(inline_budget_check(0, 0, 0, 0).is_ok());
        assert!(inline_budget_check(MAX_INLINED_INSTRUCTIONS - 1, 1, 0, 0).is_ok());
        assert!(matches!(
            inline_budget_check(MAX_INLINED_INSTRUCTIONS, 1, 0, 0),
            Err(ShaderBridgeError::UnsupportedDxil(
                "DXIL inlining expansion limit exceeded"
            ))
        ));
        assert!(matches!(
            inline_budget_check(0, 0, MAX_INLINED_BLOCKS, 1),
            Err(ShaderBridgeError::UnsupportedDxil(
                "DXIL inlining expansion limit exceeded"
            ))
        ));
        assert!(matches!(
            inline_budget_check(usize::MAX, usize::MAX, usize::MAX, 1),
            Err(ShaderBridgeError::UnsupportedDxil(
                "DXIL inlining expansion limit exceeded"
            ))
        ));
    }

    #[test]
    fn type_compatibility_is_bounded_on_cyclic_types() {
        let types = vec![
            LlvmType::Struct(vec![1]),
            LlvmType::Struct(vec![0]),
            LlvmType::Struct(vec![3]),
            LlvmType::Struct(vec![2]),
            LlvmType::Struct(vec![5, 6]),
            LlvmType::Integer(32),
            LlvmType::Integer(32),
            LlvmType::Struct(vec![8, 9]),
            LlvmType::Integer(32),
            LlvmType::Float,
        ];
        let m = module(types, Vec::new(), 0, HashMap::new(), None);
        assert!(types_compatible(&m, 0, 2), "isomorphic cyclic structs");
        assert!(!types_compatible(&m, 0, 4), "cyclic vs non-cyclic structs");
        assert!(!types_compatible(&m, 4, 7), "field type mismatch");
        assert!(!types_compatible(&m, 0, 99), "missing type id");
        assert!(types_compatible(&m, 0, 0), "identical type ids");
        assert!(types_compatible(&m, 4, 4));
    }

    #[test]
    fn reachable_function_validation_is_iterative_for_deep_chains_and_cycles() {
        let depth = 12_000usize;
        let types = vec![
            LlvmType::Void,
            LlvmType::Function {
                ret: 0,
                params: Vec::new(),
                vararg: false,
            },
        ];
        let mut functions = Vec::with_capacity(depth);
        for i in 0..depth {
            let mut insts = Vec::new();
            if i + 1 < depth {
                insts.push(LlvmInst::Call {
                    res_id: usize::MAX,
                    ty: 0,
                    callee: i + 1,
                    args: Vec::new(),
                    fnty: None,
                });
            }
            insts.push(LlvmInst::Ret(None));
            functions.push(LlvmFunction {
                name: Some(format!("f{i}")),
                ty_id: 1,
                is_proto: false,
                val_id: i,
                blocks: vec![insts],
                cur_bb: 0,
                val_types: vec![0; depth],
                consts: HashMap::new(),
            });
        }
        let m = module(types.clone(), functions, depth, HashMap::new(), Some(0));
        validate_reachable_functions(&m, 0).expect("deep acyclic chain validates iteratively");

        // Close the deep chain into a cycle: last helper calls entry again.
        let mut cyclic = m.clone();
        let last = cyclic.functions.last_mut().expect("last function");
        last.blocks[0].insert(
            0,
            LlvmInst::Call {
                res_id: usize::MAX,
                ty: 0,
                callee: 0,
                args: Vec::new(),
                fnty: None,
            },
        );
        assert!(matches!(
            validate_reachable_functions(&cyclic, 0),
            Err(ShaderBridgeError::UnsupportedDxil(
                "recursive or cyclic function call graph in DXIL"
            ))
        ));
    }

    #[test]
    fn inliner_enforces_expansion_budget_on_actual_path() {
        let types = vec![
            LlvmType::Void,
            LlvmType::Integer(32),
            fn_type(1, &[]),
            fn_type(0, &[]),
        ];
        let mut global_consts = HashMap::new();
        global_consts.insert(2, LlvmConst::Int(1, 0));
        let mut insts = Vec::with_capacity(MAX_INLINED_INSTRUCTIONS + 2);
        insts.push(LlvmInst::Call {
            res_id: 3,
            ty: 1,
            callee: 1,
            args: Vec::new(),
            fnty: None,
        });
        insts.resize(MAX_INLINED_INSTRUCTIONS + 2, LlvmInst::Unreachable);
        let entry = func(0, 3, vec![insts], vec![3, 2, 1, 1], HashMap::new(), "main");
        let helper = func(
            1,
            2,
            vec![vec![LlvmInst::Ret(Some(2))]],
            vec![3, 2, 1],
            HashMap::new(),
            "helper_const",
        );
        let m = module(types, vec![entry, helper], 3, global_consts, Some(0));
        assert!(matches!(
            inline_entry_calls(&m),
            Err(ShaderBridgeError::UnsupportedDxil(
                "DXIL inlining expansion limit exceeded"
            ))
        ));
    }
}

fn populate_root_table_push_sources(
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

#[cfg(test)]
mod dxil_cfg_unit_tests {
    use super::*;

    fn br(dest: usize) -> Vec<LlvmInst> {
        vec![LlvmInst::Br { dest }]
    }

    fn br_cond(true_bb: usize, false_bb: usize) -> Vec<LlvmInst> {
        vec![LlvmInst::BrCond {
            cond: 0,
            true_bb,
            false_bb,
        }]
    }

    fn ret() -> Vec<LlvmInst> {
        vec![LlvmInst::Ret(None)]
    }

    fn assert_unique_merges(cfg: &DxilCfg) {
        let mut seen: std::collections::HashSet<NodeId> = std::collections::HashSet::new();
        for (&h, &m) in &cfg.loop_merge_node {
            assert!(seen.insert(m), "duplicate loop merge {m:?} for header {h}");
            assert_ne!(
                m, cfg.loop_cont_node[&h],
                "loop header {h} merge equals continue target"
            );
        }
        for (&b, &m) in &cfg.sel_merge_node {
            assert!(
                seen.insert(m),
                "duplicate selection merge {m:?} for branch {b}"
            );
            for (&h, &c) in &cfg.loop_cont_node {
                assert_ne!(
                    m, c,
                    "selection merge {m:?} for branch {b} collides with continue of loop {h}"
                );
            }
        }
    }

    #[test]
    fn cfg_unit_shape_a1_and_a2_do_while_latches() {
        // Shape A1: 0 -> 1 -> 2 -> {3, 1}, 3: ret
        let a1 = vec![br(1), br(2), br_cond(3, 1), ret()];
        let cfg = DxilCfg::analyze(&a1).expect("Shape A1");
        assert!(cfg.dominates(0, 1) && cfg.dominates(1, 2) && cfg.dominates(2, 3));
        assert!(matches!(cfg.loop_cont_node[&1], NodeId::Synth(_)));
        assert_eq!(cfg.loop_merge_node[&1], NodeId::Real(3));
        assert!(matches!(cfg.sel_merge_node[&2], NodeId::Synth(_)));
        assert_unique_merges(&cfg);

        // Shape A2: 0 -> 1 -> 2 -> {4, 3}, 3 -> 1, 4: ret
        let a2 = vec![br(1), br(2), br_cond(4, 3), br(1), ret()];
        let cfg = DxilCfg::analyze(&a2).expect("Shape A2");
        assert_eq!(cfg.loop_cont_node[&1], NodeId::Real(3));
        assert_eq!(cfg.loop_merge_node[&1], NodeId::Real(4));
        assert!(matches!(cfg.sel_merge_node[&2], NodeId::Synth(_)));
        assert_unique_merges(&cfg);
    }

    #[test]
    fn cfg_unit_shape_b_header_split_and_shape_c_shared_join() {
        // Shape C:
        // 0 -> 1 (H_out, split) -> {2, 4}
        // 2 -> 3 (H_in1) -> {4 (J), 3}
        // 4 -> 5 (H_in2) -> {6, 5}
        // 6 (L_out) -> {7 (exit), 1}
        // 7: ret
        let blocks = vec![
            br(1),         // 0
            br_cond(2, 4), // 1: H_out (split!)
            br(3),         // 2
            br_cond(4, 3), // 3: H_in1 (self-loop, exits to J=4)
            br(5),         // 4: J
            br_cond(6, 5), // 5: H_in2 (self-loop, exits to L_out=6)
            br_cond(7, 1), // 6: L_out
            ret(),         // 7: exit
        ];
        let cfg = DxilCfg::analyze(&blocks).expect("Shape C");
        assert!(cfg.loop_hdr_split.contains(&1));
        assert_eq!(cfg.loop_merge_node[&1], NodeId::Real(7));
        assert_eq!(cfg.sel_merge_node[&1], NodeId::Real(4));
        assert!(matches!(cfg.loop_merge_node[&3], NodeId::Synth(_)));
        assert_eq!(cfg.loop_merge_node[&5], NodeId::Real(6));
        assert_unique_merges(&cfg);

        // Verify emission ordering inside synth_after[3] and synth_after[6].
        for list in cfg.synth_after.values() {
            for w in list.windows(2) {
                let sa = &cfg.synth_blocks[w[0]];
                let sb = &cfg.synth_blocks[w[1]];
                let ka = (std::cmp::Reverse(cfg.rpo_pos[sa.owner]), sa.kind as u8);
                let kb = (std::cmp::Reverse(cfg.rpo_pos[sb.owner]), sb.kind as u8);
                assert!(ka <= kb, "synth_after out of order: {sa:?} before {sb:?}");
            }
        }
    }

    #[test]
    fn cfg_unit_shape_d_and_multiple_sel_merge_synth() {
        // Shape D: 0 -> {1, 4}, 1 -> {2, 4}, 2 -> {3, 4}, 3 -> 4, 4: ret
        let d = vec![br_cond(1, 4), br_cond(2, 4), br_cond(3, 4), br(4), ret()];
        let cfg = DxilCfg::analyze(&d).expect("Shape D");
        assert_eq!(cfg.sel_merge_node[&0], NodeId::Real(4));
        assert!(matches!(cfg.sel_merge_node[&1], NodeId::Synth(_)));
        assert!(matches!(cfg.sel_merge_node[&2], NodeId::Synth(_)));
        assert_unique_merges(&cfg);

        // Multiple sel_merge_synth in one loop:
        // 0 -> 1, 1 -> {2, 3}, 2 -> {4, 5}, 3 -> {6, 7}, 4,5,6,7 -> 1
        let m = vec![
            br(1),
            br_cond(2, 3),
            br_cond(4, 5),
            br_cond(6, 7),
            br(1),
            br(1),
            br(1),
            br(1),
        ];
        // Wait: add an exit edge so loop 1 has a structured exit.
        let mut m_with_exit = m;
        m_with_exit[7] = br_cond(8, 1);
        m_with_exit.push(ret());
        let cfg_m = DxilCfg::analyze(&m_with_exit).expect("multi sel_merge_synth");
        assert_unique_merges(&cfg_m);
    }

    #[test]
    fn cfg_unit_rejects_irreducible_multi_exit_and_multilevel_break() {
        // Irreducible: 0 -> {1, 2}, 1 -> {2, 3}, 2 -> {1, 3}, 3: ret
        let irred = vec![br_cond(1, 2), br_cond(2, 3), br_cond(1, 3), ret()];
        assert!(matches!(
            DxilCfg::analyze(&irred),
            Err(ShaderBridgeError::UnsupportedDxil(
                "irreducible control flow in DXIL"
            ))
        ));

        // Multi-exit: 0 -> 1, 1 -> {2, 3}, 2 -> {1, 4}, 3: ret, 4: ret
        let mut multi_types = vec![LlvmType::Void, LlvmType::Integer(32)];
        let mut multi_func = LlvmFunction {
            name: None,
            ty_id: 0,
            is_proto: false,
            val_id: 0,
            blocks: vec![br(1), br_cond(2, 3), br_cond(1, 4), ret(), ret()],
            cur_bb: 5,
            val_types: vec![1],
            consts: HashMap::new(),
        };
        let multi_meta =
            crate::dxil_cfg::normalize_cfg(&mut multi_types, &mut multi_func).expect("multi_exit");
        let multi_cfg =
            DxilCfg::analyze_with_meta(&multi_func.blocks, &multi_meta).expect("multi_exit cfg");
        assert_unique_merges(&multi_cfg);

        // Multi-level break: outer 1 exits to 4; inner 2 exits directly to 4.
        let mut ml_types = vec![LlvmType::Void, LlvmType::Integer(32)];
        let mut ml_func = LlvmFunction {
            name: None,
            ty_id: 0,
            is_proto: false,
            val_id: 0,
            blocks: vec![
                br(1),         // 0
                br(2),         // 1: outer
                br_cond(3, 4), // 2: inner exits straight to outer exit 4
                br_cond(2, 1), // 3: inner latch or outer latch
                ret(),         // 4
            ],
            cur_bb: 5,
            val_types: vec![1],
            consts: HashMap::new(),
        };
        let ml_meta =
            crate::dxil_cfg::normalize_cfg(&mut ml_types, &mut ml_func).expect("multilevel");
        let ml_cfg = DxilCfg::analyze_with_meta(&ml_func.blocks, &ml_meta).expect("multilevel cfg");
        assert_unique_merges(&ml_cfg);
    }

    #[test]
    fn cfg_unit_backedge_contraction_topologies_and_multistep() {
        // Topology 1: outer if around loop with dedicated continue block.
        // 0 -> {1, 4}, 1 -> 2, 2 -> {4, 3}, 3 -> 1, 4: ret
        let t1 = vec![br_cond(1, 4), br(2), br_cond(4, 3), br(1), ret()];
        let cfg1 = DxilCfg::analyze(&t1).expect("outer if + dedicated continue");
        assert_eq!(cfg1.sel_merge_node[&0], NodeId::Real(4));
        assert!(matches!(cfg1.loop_merge_node[&1], NodeId::Synth(_)));
        assert_eq!(cfg1.loop_cont_node[&1], NodeId::Real(3));
        assert_unique_merges(&cfg1);

        // Topology 2: chained early exits before nested bottom-tested loops with dedicated continues.
        let t2 = vec![
            br_cond(1, 10), // 0: B0
            br_cond(10, 2), // 1: B1
            br_cond(3, 6),  // 2: H_out (split)
            br(4),          // 3: B_pre1
            br_cond(6, 5),  // 4: H_in1
            br(4),          // 5: C_in1
            br(7),          // 6: J
            br_cond(9, 8),  // 7: H_in2
            br(7),          // 8: C_in2
            br_cond(10, 2), // 9: L_out
            ret(),          // 10: Exit
        ];
        let cfg2 = DxilCfg::analyze(&t2).expect("chained exits + nested dedicated continues");
        assert!(cfg2.loop_hdr_split.contains(&2));
        assert_eq!(cfg2.sel_merge_node[&0], NodeId::Real(10));
        assert!(matches!(cfg2.sel_merge_node[&1], NodeId::Synth(_)));
        assert!(matches!(cfg2.loop_merge_node[&2], NodeId::Synth(_)));
        assert_eq!(cfg2.sel_merge_node[&2], NodeId::Real(6));
        assert!(matches!(cfg2.loop_merge_node[&4], NodeId::Synth(_)));
        assert_eq!(cfg2.loop_cont_node[&4], NodeId::Real(5));
        assert_eq!(cfg2.loop_merge_node[&7], NodeId::Real(9));
        assert_eq!(cfg2.loop_cont_node[&7], NodeId::Real(8));
        assert!(matches!(cfg2.sel_merge_node[&9], NodeId::Synth(_)));
        assert_unique_merges(&cfg2);

        // Topology 3: outer loop with header if, inner loop with dedicated continue, fwd_leaves.
        // 0 -> 1, 1 -> {2, 5}, 2 -> {4, 3}, 3 -> 2, 4 -> 1, 5 -> {6, 1}, 6: ret
        let t3 = vec![
            br(1),         // 0
            br_cond(2, 5), // 1: H_out (split)
            br_cond(4, 3), // 2: H_in
            br(2),         // 3: C_in
            br(1),         // 4: L1
            br_cond(6, 1), // 5: L2
            ret(),         // 6: Exit
        ];
        let cfg3 = DxilCfg::analyze(&t3).expect("outer loop if + inner dedicated continue");
        assert!(cfg3.loop_hdr_split.contains(&1));
        assert_eq!(cfg3.loop_merge_node[&1], NodeId::Real(6));
        assert_eq!(cfg3.loop_cont_node[&2], NodeId::Real(3));
        assert_eq!(cfg3.loop_merge_node[&2], NodeId::Real(4));
        assert!(matches!(cfg3.sel_merge_node[&1], NodeId::Synth(_)));
        assert_unique_merges(&cfg3);

        // Multi-step contraction: inner loop exits directly to enclosing loop header `h_out`.
        // 0 -> {1, 4}, 1 (h_out) -> {2, 4}, 2 (h_in) -> {1, 3}, 3 (c_in) -> 2, 4: exit
        // Here loop_body[2] = {2, 3}, loop_exit[2] = 1 (h_out), loop_exit[1] = 4.
        // For u = 3 -> v = 2: both 2 and 1 dominate 3!
        // Single-step contraction 3 -> 1 would leave a cycle; multi-step resolves 3 -> 1 -> 4.
        let multistep = vec![
            br_cond(1, 4), // 0: outer if
            br_cond(2, 4), // 1: h_out (exits to 4)
            br_cond(1, 3), // 2: h_in (exits directly to h_out = 1)
            br(2),         // 3: c_in (dedicated continue backedge to 2)
            ret(),         // 4: exit
        ];
        // Directly verify contract_backedge_target multi-step walk & stop_header guard.
        let mut loop_exit = HashMap::new();
        loop_exit.insert(2, 1);
        loop_exit.insert(1, 4);
        // Dominance timestamps for 0 -> 1 -> 2 -> 3, 0 -> 4:
        let reachable = vec![true, true, true, true, true];
        let dom_tin = vec![0, 1, 2, 3, 4];
        let dom_tout = vec![5, 4, 4, 4, 5];
        let outer_body: std::collections::HashSet<usize> = [1, 2, 3].into_iter().collect();
        // Global contraction walks 2 -> 1 -> 4.
        assert_eq!(
            DxilCfg::contract_backedge_target(
                3, 2, &loop_exit, None, None, &reachable, &dom_tin, &dom_tout
            ),
            Some(4)
        );
        // Inside h_out scope with stop_header = Some(1), walking 2 -> 1 stops cleanly with None.
        assert_eq!(
            DxilCfg::contract_backedge_target(
                3,
                2,
                &loop_exit,
                Some(1),
                Some(&outer_body),
                &reachable,
                &dom_tin,
                &dom_tout
            ),
            None
        );
        // Fail-safe: a synthetic cyclic `loop_exit` map must terminate and return None.
        let mut cyclic_exit = HashMap::new();
        cyclic_exit.insert(2, 1);
        cyclic_exit.insert(1, 2);
        assert_eq!(
            DxilCfg::contract_backedge_target(
                3,
                2,
                &cyclic_exit,
                None,
                None,
                &reachable,
                &dom_tin,
                &dom_tout
            ),
            None
        );
        // Full analyze succeeds cleanly with unique merges and no cycles.
        let cfg_ms = DxilCfg::analyze(&multistep).expect("multi-step contraction CFG");
        assert_eq!(cfg_ms.sel_merge_node[&0], NodeId::Real(4));
        assert!(matches!(cfg_ms.loop_merge_node[&1], NodeId::Synth(_)));
        assert_eq!(cfg_ms.loop_cont_node[&2], NodeId::Real(3));
        assert!(matches!(cfg_ms.loop_merge_node[&2], NodeId::Synth(_)));
        assert_unique_merges(&cfg_ms);
    }

    #[test]
    fn cfg_unit_post_analysis_rejects_unnormalized_overlapping_selection() {
        // Unnormalized Shape 1: 0 -> {2, 1}, 1 -> {2, 3}, 2 -> 3, 3: ret
        // Direct DxilCfg::analyze (bypassing normalize_cfg) must fail closed via
        // verify_structured_selection_exits.
        let shape1 = vec![br_cond(2, 1), br_cond(2, 3), br(3), ret()];
        assert!(matches!(
            DxilCfg::analyze(&shape1),
            Err(ShaderBridgeError::UnsupportedDxil(
                "branch without structured merge block in DXIL"
            ))
        ));
    }

    #[test]
    fn root_table_push_sources_coalesce_multi_range_offsets() {
        use gantry_host_api::pipeline::TableRange;
        let mut cbv = HashMap::new();
        let mut srv = HashMap::new();
        let mut uav = HashMap::new();
        let mut smp = HashMap::new();
        let view_ranges = [
            TableRange::new(DescriptorKind::ConstantBufferView, 2),
            TableRange::new(DescriptorKind::ShaderResourceView, 3),
            TableRange::new(DescriptorKind::UnorderedAccessView, 1),
        ];
        populate_root_table_push_sources(
            7,
            10,
            2,
            &view_ranges,
            &mut cbv,
            &mut srv,
            &mut uav,
            &mut smp,
        );
        assert!(matches!(
            cbv.get(&(10, 2)),
            Some(CbvSource::Buffer(BufferSource::TableSlot {
                member_idx: 7,
                byte_offset: 0,
            }))
        ));
        assert!(matches!(
            cbv.get(&(11, 2)),
            Some(CbvSource::Buffer(BufferSource::TableSlot {
                member_idx: 7,
                byte_offset: 32,
            }))
        ));
        assert!(matches!(
            srv.get(&10),
            Some(BufferSource::TableSlot {
                member_idx: 7,
                byte_offset: 64,
            })
        ));
        assert!(matches!(
            srv.get(&12),
            Some(BufferSource::TableSlot {
                member_idx: 7,
                byte_offset: 128,
            })
        ));
        assert!(matches!(
            uav.get(&10),
            Some(BufferSource::TableSlot {
                member_idx: 7,
                byte_offset: 160,
            })
        ));

        let smp_ranges = [
            TableRange::new(DescriptorKind::Sampler, 2),
            TableRange::new(DescriptorKind::Sampler, 2),
        ];
        populate_root_table_push_sources(
            8,
            4,
            0,
            &smp_ranges,
            &mut cbv,
            &mut srv,
            &mut uav,
            &mut smp,
        );
        assert!(matches!(
            smp.get(&4),
            Some(SamplerSource::TableSlot {
                member_idx: 8,
                byte_offset: 0,
            })
        ));
        assert!(matches!(
            smp.get(&6),
            Some(SamplerSource::TableSlot {
                member_idx: 8,
                byte_offset: 32,
            })
        ));
        assert!(matches!(
            smp.get(&7),
            Some(SamplerSource::TableSlot {
                member_idx: 8,
                byte_offset: 48,
            })
        ));
    }
}
