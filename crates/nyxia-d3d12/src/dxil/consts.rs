// Block IDs in LLVM 3.7 bitcode
pub(super) const BLOCKINFO_BLOCK_ID: u32 = 0;
pub(super) const MODULE_BLOCK_ID: u32 = 8;
pub(super) const CONSTANTS_BLOCK_ID: u32 = 11;
pub(super) const FUNCTION_BLOCK_ID: u32 = 12;
pub(super) const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
pub(super) const METADATA_BLOCK_ID: u32 = 15;
pub(super) const TYPE_BLOCK_ID_NEW: u32 = 17;

// Module records
pub(super) const MODULE_CODE_GLOBALVAR: u64 = 7;
pub(super) const MODULE_CODE_FUNCTION: u64 = 8;
pub(super) const MODULE_CODE_ALIAS: u64 = 9;
pub(super) const MODULE_CODE_PURGEVALS: u64 = 10;

// Type records
pub(super) const TYPE_CODE_NUMENTRY: u64 = 1;
pub(super) const TYPE_CODE_VOID: u64 = 2;
pub(super) const TYPE_CODE_FLOAT: u64 = 3;
pub(super) const TYPE_CODE_DOUBLE: u64 = 4;
pub(super) const TYPE_CODE_LABEL: u64 = 5;
pub(super) const TYPE_CODE_OPAQUE: u64 = 6;
pub(super) const TYPE_CODE_INTEGER: u64 = 7;
pub(super) const TYPE_CODE_POINTER: u64 = 8;
pub(super) const TYPE_CODE_HALF: u64 = 10;
pub(super) const TYPE_CODE_ARRAY: u64 = 11;
pub(super) const TYPE_CODE_VECTOR: u64 = 12;
pub(super) const TYPE_CODE_METADATA: u64 = 16;
pub(super) const TYPE_CODE_STRUCT_ANON: u64 = 18;
pub(super) const TYPE_CODE_STRUCT_NAME: u64 = 19;
pub(super) const TYPE_CODE_STRUCT_NAMED: u64 = 20;
pub(super) const TYPE_CODE_FUNCTION: u64 = 21;

// Constants records
pub(super) const CST_CODE_SETTYPE: u64 = 1;
pub(super) const CST_CODE_NULL: u64 = 2;
pub(super) const CST_CODE_UNDEF: u64 = 3;
pub(super) const CST_CODE_INTEGER: u64 = 4;
pub(super) const CST_CODE_WIDE_INTEGER: u64 = 5;
pub(super) const CST_CODE_FLOAT: u64 = 6;
pub(super) const CST_CODE_AGGREGATE: u64 = 7;
pub(super) const CST_CODE_CE_GEP: u64 = 12;
pub(super) const CST_CODE_CE_INBOUNDS_GEP: u64 = 20;
pub(super) const CST_CODE_DATA: u64 = 22;

// Value symtab records
pub(super) const VST_CODE_ENTRY: u64 = 1;
pub(super) const VST_CODE_BBENTRY: u64 = 2;

// Metadata records
pub(super) const METADATA_STRING: u64 = 1;
pub(super) const METADATA_VALUE: u64 = 2;
pub(super) const METADATA_NODE: u64 = 3;
pub(super) const METADATA_NAME: u64 = 4;
pub(super) const METADATA_DISTINCT_NODE: u64 = 5;
pub(super) const METADATA_NAMED_NODE: u64 = 10;

// Function records
pub(super) const FUNC_CODE_DECLAREBLOCKS: u64 = 1;
pub(super) const FUNC_CODE_INST_BINOP: u64 = 2;
pub(super) const FUNC_CODE_INST_CAST: u64 = 3;
pub(super) const FUNC_CODE_INST_GEP_OLD: u64 = 4;
pub(super) const FUNC_CODE_INST_SELECT: u64 = 5;
pub(super) const FUNC_CODE_INST_EXTRACTELT: u64 = 6;
pub(super) const FUNC_CODE_INST_INSERTELT: u64 = 7;
pub(super) const FUNC_CODE_INST_SHUFFLEVEC: u64 = 8;
pub(super) const FUNC_CODE_INST_CMP: u64 = 9;
pub(super) const FUNC_CODE_INST_RET: u64 = 10;
pub(super) const FUNC_CODE_INST_BR: u64 = 11;
pub(super) const FUNC_CODE_INST_SWITCH: u64 = 12;
pub(super) const FUNC_CODE_INST_INVOKE: u64 = 13;
pub(super) const FUNC_CODE_INST_UNREACHABLE: u64 = 15;
pub(super) const FUNC_CODE_INST_PHI: u64 = 16;
pub(super) const FUNC_CODE_INST_ALLOCA: u64 = 19;
pub(super) const FUNC_CODE_INST_LOAD: u64 = 20;
pub(super) const FUNC_CODE_INST_VAARG: u64 = 23;
pub(super) const FUNC_CODE_INST_STORE_OLD: u64 = 24;
pub(super) const FUNC_CODE_INST_EXTRACTVAL: u64 = 26;
pub(super) const FUNC_CODE_INST_INSERTVAL: u64 = 27;
pub(super) const FUNC_CODE_INST_CMP2: u64 = 28;
pub(super) const FUNC_CODE_INST_VSELECT: u64 = 29;
pub(super) const FUNC_CODE_INST_INBOUNDS_GEP_OLD: u64 = 30;
pub(super) const FUNC_CODE_INST_INDIRECTBR: u64 = 31;
pub(super) const FUNC_CODE_DEBUG_LOC_AGAIN: u64 = 33;
pub(super) const FUNC_CODE_INST_CALL: u64 = 34;
pub(super) const FUNC_CODE_DEBUG_LOC: u64 = 35;
pub(super) const FUNC_CODE_INST_FENCE: u64 = 36;
pub(super) const FUNC_CODE_INST_CMPXCHG_OLD: u64 = 37;
pub(super) const FUNC_CODE_INST_ATOMICRMW: u64 = 38;
pub(super) const FUNC_CODE_INST_RESUME: u64 = 39;
pub(super) const FUNC_CODE_INST_LANDINGPAD_OLD: u64 = 40;
pub(super) const FUNC_CODE_INST_LOADATOMIC: u64 = 41;
pub(super) const FUNC_CODE_INST_STOREATOMIC_OLD: u64 = 42;
pub(super) const FUNC_CODE_INST_GEP: u64 = 43;
pub(super) const FUNC_CODE_INST_STORE: u64 = 44;
pub(super) const FUNC_CODE_INST_STOREATOMIC: u64 = 45;
pub(super) const FUNC_CODE_INST_CMPXCHG: u64 = 46;
pub(super) const FUNC_CODE_INST_LANDINGPAD: u64 = 47;

// DXIL opcodes
pub(super) const DXOP_LOAD_INPUT: u32 = 4;
pub(super) const DXOP_STORE_OUTPUT: u32 = 5;
pub(super) const DXOP_FABS: u32 = 6;
pub(super) const DXOP_SATURATE: u32 = 7;
pub(super) const DXOP_COS: u32 = 12;
pub(super) const DXOP_SIN: u32 = 13;
pub(super) const DXOP_EXP: u32 = 21;
pub(super) const DXOP_FRC: u32 = 22;
pub(super) const DXOP_LOG: u32 = 23;
pub(super) const DXOP_SQRT: u32 = 24;
pub(super) const DXOP_RSQRT: u32 = 25;
pub(super) const DXOP_FLOOR: u32 = 27;
pub(super) const DXOP_CEIL: u32 = 28;
pub(super) const DXOP_FMAX: u32 = 35;
pub(super) const DXOP_FMIN: u32 = 36;
pub(super) const DXOP_IMAX: u32 = 37;
pub(super) const DXOP_IMIN: u32 = 38;
pub(super) const DXOP_UMAX: u32 = 39;
pub(super) const DXOP_UMIN: u32 = 40;
pub(super) const DXOP_FMAD: u32 = 46;
pub(super) const DXOP_DOT2: u32 = 54;
pub(super) const DXOP_DOT3: u32 = 55;
pub(super) const DXOP_DOT4: u32 = 56;
pub(super) const DXOP_CREATE_HANDLE: u32 = 57;
pub(super) const DXOP_CBUFFER_LOAD_LEGACY: u32 = 59;
pub(super) const DXOP_SAMPLE: u32 = 60;
pub(super) const DXOP_SAMPLE_LEVEL: u32 = 62;
pub(super) const DXOP_TEXTURE_LOAD: u32 = 66;
pub(super) const DXOP_TEXTURE_STORE: u32 = 67;
pub(super) const DXOP_BUFFER_LOAD: u32 = 68;
pub(super) const DXOP_BUFFER_STORE: u32 = 69;
pub(super) const DXOP_ATOMIC_BIN_OP: u32 = 78;
pub(super) const DXOP_ATOMIC_COMPARE_EXCHANGE: u32 = 79;
pub(super) const DXOP_BARRIER: u32 = 80;
pub(super) const DXOP_THREAD_ID: u32 = 93;
pub(super) const DXOP_GROUP_ID: u32 = 94;
pub(super) const DXOP_THREAD_ID_IN_GROUP: u32 = 95;
pub(super) const DXOP_WAVE_GET_LANE_INDEX: u32 = 111;
pub(super) const DXOP_WAVE_GET_LANE_COUNT: u32 = 112;
pub(super) const DXOP_WAVE_ACTIVE_ANY_TRUE: u32 = 113;
pub(super) const DXOP_WAVE_ACTIVE_ALL_TRUE: u32 = 114;
pub(super) const DXOP_WAVE_READ_LANE_AT: u32 = 117;
pub(super) const DXOP_WAVE_READ_LANE_FIRST: u32 = 118;
pub(super) const DXOP_WAVE_ACTIVE_OP: u32 = 119;
pub(super) const DXOP_WAVE_ACTIVE_BIT: u32 = 120;
pub(super) const DXOP_RAW_BUFFER_LOAD: u32 = 139;
pub(super) const DXOP_RAW_BUFFER_STORE: u32 = 140;
pub(super) const DXOP_CREATE_HANDLE_FOR_LIB: u32 = 160;
pub(super) const DXOP_ANNOTATE_HANDLE: u32 = 216;
pub(super) const DXOP_CREATE_HANDLE_FROM_BINDING: u32 = 217;
pub(super) const DXOP_CREATE_HANDLE_FROM_HEAP: u32 = 218;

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
pub(super) const OP_EXTENSION: u16 = 10;
pub(crate) const OP_CAPABILITY: u16 = 17;
pub(super) const OP_EXT_INST_IMPORT: u16 = 11;
pub(crate) const OP_EXT_INST: u16 = 12;
pub(super) const OP_ENTRY_POINT: u16 = 15;
pub(super) const OP_EXECUTION_MODE: u16 = 16;
pub(super) const OP_TYPE_VOID: u16 = 19;
pub(super) const OP_TYPE_BOOL: u16 = 20;
pub(super) const OP_TYPE_INT: u16 = 21;
pub(super) const OP_TYPE_FLOAT: u16 = 22;
pub(super) const OP_TYPE_VECTOR: u16 = 23;
pub(super) const OP_TYPE_IMAGE: u16 = 25;
pub(super) const OP_TYPE_SAMPLER: u16 = 26;
pub(super) const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
pub(super) const OP_TYPE_ARRAY: u16 = 28;
pub(super) const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
pub(crate) const OP_TYPE_STRUCT: u16 = 30;
pub(super) const OP_TYPE_POINTER: u16 = 32;
pub(super) const OP_TYPE_FUNCTION: u16 = 33;
pub(super) const OP_CONSTANT_TRUE: u16 = 41;
pub(crate) const OP_CONSTANT: u16 = 43;
pub(super) const OP_CONSTANT_COMPOSITE: u16 = 44;
pub(super) const OP_CONSTANT_NULL: u16 = 46;
pub(super) const OP_FUNCTION: u16 = 54;
pub(super) const OP_FUNCTION_PARAMETER: u16 = 55;
pub(super) const OP_FUNCTION_END: u16 = 56;
pub(crate) const OP_FUNCTION_CALL: u16 = 57;
pub(super) const FUNC_CONTROL_DONT_INLINE: u32 = 2;
pub(crate) const OP_VARIABLE: u16 = 59;
pub(crate) const OP_LOAD: u16 = 61;
pub(crate) const OP_STORE: u16 = 62;
pub(super) const OP_ACCESS_CHAIN: u16 = 65;
pub(crate) const OP_DECORATE: u16 = 71;
pub(super) const OP_MEMBER_DECORATE: u16 = 72;
pub(crate) const OP_COMPOSITE_CONSTRUCT: u16 = 80;
pub(crate) const OP_COMPOSITE_EXTRACT: u16 = 81;
pub(super) const OP_SAMPLED_IMAGE: u16 = 86;
pub(super) const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
pub(super) const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
pub(super) const OP_IMAGE_FETCH: u16 = 95;
pub(super) const OP_IMAGE_READ: u16 = 98;
pub(super) const OP_IMAGE_WRITE: u16 = 99;
pub(super) const OP_CONVERT_F_TO_U: u16 = 109;
pub(super) const OP_CONVERT_F_TO_S: u16 = 110;
pub(super) const OP_CONVERT_S_TO_F: u16 = 111;
pub(super) const OP_CONVERT_U_TO_F: u16 = 112;
pub(crate) const OP_BITCAST: u16 = 124;
pub(super) const OP_F_NEGATE: u16 = 127;
pub(crate) const OP_I_ADD: u16 = 128;
pub(super) const OP_F_ADD: u16 = 129;
pub(crate) const OP_I_SUB: u16 = 130;
pub(super) const OP_F_SUB: u16 = 131;
pub(crate) const OP_I_MUL: u16 = 132;
pub(super) const OP_F_MUL: u16 = 133;
pub(super) const OP_U_DIV: u16 = 134;
pub(super) const OP_S_DIV: u16 = 135;
pub(super) const OP_F_DIV: u16 = 136;
pub(super) const OP_U_MOD: u16 = 138;
pub(super) const OP_S_REM: u16 = 139;
pub(super) const OP_F_REM: u16 = 140;
pub(super) const OP_DOT: u16 = 148;
pub(crate) const OP_I_ADD_CARRY: u16 = 149;
pub(super) const OP_I_SUB_BORROW: u16 = 150;
pub(crate) const OP_U_MUL_EXTENDED: u16 = 151;
pub(super) const OP_LOGICAL_NOT_EQUAL: u16 = 165;
pub(crate) const OP_LOGICAL_OR: u16 = 166;
pub(crate) const OP_LOGICAL_AND: u16 = 167;
pub(crate) const OP_SELECT: u16 = 169;
pub(crate) const OP_I_EQUAL: u16 = 170;
pub(crate) const OP_I_NOT_EQUAL: u16 = 171;
pub(crate) const OP_U_GREATER_THAN: u16 = 172;
pub(crate) const OP_S_GREATER_THAN: u16 = 173;
pub(crate) const OP_U_GREATER_THAN_EQUAL: u16 = 174;
pub(super) const OP_S_GREATER_THAN_EQUAL: u16 = 175;
pub(crate) const OP_U_LESS_THAN: u16 = 176;
pub(crate) const OP_S_LESS_THAN: u16 = 177;
pub(crate) const OP_U_LESS_THAN_EQUAL: u16 = 178;
pub(super) const OP_S_LESS_THAN_EQUAL: u16 = 179;
pub(super) const OP_F_ORD_EQUAL: u16 = 180;
pub(super) const OP_F_UNORD_EQUAL: u16 = 181;
pub(super) const OP_F_ORD_NOT_EQUAL: u16 = 182;
pub(super) const OP_F_UNORD_NOT_EQUAL: u16 = 183;
pub(crate) const OP_F_ORD_LESS_THAN: u16 = 184;
pub(super) const OP_F_UNORD_LESS_THAN: u16 = 185;
pub(crate) const OP_F_ORD_GREATER_THAN: u16 = 186;
pub(super) const OP_F_UNORD_GREATER_THAN: u16 = 187;
pub(super) const OP_F_ORD_LESS_THAN_EQUAL: u16 = 188;
pub(super) const OP_F_UNORD_LESS_THAN_EQUAL: u16 = 189;
pub(super) const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;
pub(super) const OP_F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
pub(crate) const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
pub(super) const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
pub(crate) const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
pub(crate) const OP_BITWISE_OR: u16 = 197;
pub(crate) const OP_BITWISE_XOR: u16 = 198;
pub(crate) const OP_BITWISE_AND: u16 = 199;
pub(super) const OP_CONTROL_BARRIER: u16 = 224;
pub(super) const OP_MEMORY_BARRIER: u16 = 225;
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
pub(crate) const OP_SELECTION_MERGE: u16 = 247;
pub(crate) const OP_LABEL: u16 = 248;
pub(crate) const OP_BRANCH: u16 = 249;
pub(crate) const OP_BRANCH_CONDITIONAL: u16 = 250;
pub(super) const OP_RETURN: u16 = 253;
pub(super) const OP_RETURN_VALUE: u16 = 254;
pub(super) const OP_UNREACHABLE: u16 = 255;
pub(super) const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
pub(super) const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
pub(crate) const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
pub(crate) const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
pub(crate) const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
pub(crate) const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
pub(crate) const OP_GROUP_NON_UNIFORM_I_MUL: u16 = 351;
pub(crate) const OP_GROUP_NON_UNIFORM_F_MUL: u16 = 352;
pub(super) const OP_GROUP_NON_UNIFORM_S_MIN: u16 = 353;
pub(crate) const OP_GROUP_NON_UNIFORM_U_MIN: u16 = 354;
pub(super) const OP_GROUP_NON_UNIFORM_F_MIN: u16 = 355;
pub(super) const OP_GROUP_NON_UNIFORM_S_MAX: u16 = 356;
pub(super) const OP_GROUP_NON_UNIFORM_U_MAX: u16 = 357;
pub(super) const OP_GROUP_NON_UNIFORM_F_MAX: u16 = 358;
pub(crate) const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
pub(crate) const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
pub(crate) const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;

pub(super) const GLSL_FABS: u32 = 4;
pub(super) const GLSL_FLOOR: u32 = 8;
pub(super) const GLSL_CEIL: u32 = 9;
pub(super) const GLSL_FRACT: u32 = 10;
pub(super) const GLSL_SIN: u32 = 13;
pub(super) const GLSL_COS: u32 = 14;
pub(super) const GLSL_EXP2: u32 = 29;
pub(super) const GLSL_LOG2: u32 = 30;
pub(super) const GLSL_SQRT: u32 = 31;
pub(super) const GLSL_INVERSE_SQRT: u32 = 32;
pub(crate) const GLSL_FMIN: u32 = 37;
pub(crate) const GLSL_UMIN: u32 = 38;
pub(super) const GLSL_SMIN: u32 = 39;
pub(crate) const GLSL_FMAX: u32 = 40;
pub(crate) const GLSL_UMAX: u32 = 41;
pub(super) const GLSL_SMAX: u32 = 42;
pub(super) const GLSL_FCLAMP: u32 = 43;
pub(super) const GLSL_FMA: u32 = 50;

pub(super) const CAP_SHADER: u32 = 1;
pub(super) const CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
pub(super) const CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
pub(crate) const CAP_GROUP_NON_UNIFORM: u32 = 61;
pub(super) const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
pub(crate) const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
pub(crate) const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
pub(crate) const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
pub(super) const CAP_SHADER_NON_UNIFORM: u32 = 5301;
pub(super) const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
pub(super) const CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM: u32 = 5307;
pub(super) const CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM: u32 = 5308;
pub(super) const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
pub(super) const IMG_OPERAND_LOD: u32 = 0x02;
pub(crate) const MEM_ACCESS_ALIGNED: u32 = 0x02;
/// Memory operand of every load and store through a `globallycoherent` UAV. Under the GLSL450
/// memory model a volatile access is also a coherent one (GLSL 4.60 section 4.10).
pub(crate) const MEM_ACCESS_VOLATILE: u32 = 0x01;
pub(super) const EXEC_MODEL_VERTEX: u32 = 0;
pub(super) const EXEC_MODEL_FRAGMENT: u32 = 4;
pub(super) const EXEC_MODEL_GLCOMPUTE: u32 = 5;
pub(super) const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
pub(super) const EXEC_MODE_LOCAL_SIZE: u32 = 17;

pub(super) const SC_UNIFORM_CONSTANT: u32 = 0;
pub(crate) const SC_INPUT: u32 = 1;
pub(super) const SC_PRIVATE: u32 = 6;
pub(super) const SC_OUTPUT: u32 = 3;
pub(super) const SC_WORKGROUP: u32 = 4;
pub(super) const SC_FUNCTION: u32 = 7;
pub(super) const SC_PUSH_CONSTANT: u32 = 9;
pub(super) const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

pub(super) const MAX_ALLOCA_ELEMS: u64 = 1024;
pub(super) const ALLOCA_ALIGN_MASK: u64 = 0x1F;
pub(super) const ALLOCA_INALLOCA_BIT: u64 = 1 << 5;
pub(super) const ALLOCA_EXPLICIT_TY_BIT: u64 = 1 << 6;
// Bit 7 is reserved/unset in LLVM 3.7 DXIL streams (later assigned in LLVM 3.9+); fail closed.
pub(super) const ALLOCA_RESERVED_BIT7: u64 = 1 << 7;

pub(super) const DEC_BLOCK: u32 = 2;
pub(super) const DEC_COHERENT: u32 = 23;
pub(crate) const DEC_BUILTIN: u32 = 11;
pub(super) const DEC_LOCATION: u32 = 30;
pub(super) const DEC_BINDING: u32 = 33;
pub(super) const DEC_DESCRIPTOR_SET: u32 = 34;
pub(super) const DEC_OFFSET: u32 = 35;
pub(super) const DEC_NON_UNIFORM: u32 = 5300;

pub(super) const BUILTIN_POSITION: u32 = 0;
pub(super) const BUILTIN_WORKGROUP_ID: u32 = 26;
pub(super) const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
pub(super) const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
pub(super) const BUILTIN_SUBGROUP_SIZE: u32 = 36;
pub(crate) const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
pub(super) const BUILTIN_VERTEX_INDEX: u32 = 42;
pub(super) const BUILTIN_INSTANCE_INDEX: u32 = 43;
