/// DXBC container magic (`b"DXBC"`).
pub const DXBC_MAGIC: [u8; 4] = *b"DXBC";

pub(super) const SPIRV_MAGIC: u32 = 0x0723_0203;
pub(super) const SPIRV_VERSION_1_6: u32 = 0x0001_0600;

// SPIR-V opcodes
pub(super) const OP_EXTENSION: u16 = 10;
pub(super) const OP_CAPABILITY: u16 = 17;
pub(super) const OP_EXT_INST_IMPORT: u16 = 11;
pub(super) const OP_EXT_INST: u16 = 12;
pub(super) const OP_MEMORY_MODEL: u16 = 14;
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
pub(super) const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
pub(super) const OP_TYPE_STRUCT: u16 = 30;
pub(super) const OP_TYPE_POINTER: u16 = 32;
pub(super) const OP_TYPE_FUNCTION: u16 = 33;
pub(super) const OP_CONSTANT: u16 = 43;
pub(super) const OP_CONSTANT_COMPOSITE: u16 = 44;
pub(super) const OP_FUNCTION: u16 = 54;
pub(super) const OP_FUNCTION_END: u16 = 56;
pub(super) const OP_VARIABLE: u16 = 59;
pub(super) const OP_LOAD: u16 = 61;
pub(super) const OP_STORE: u16 = 62;
pub(super) const OP_ACCESS_CHAIN: u16 = 65;
pub(super) const OP_DECORATE: u16 = 71;
pub(super) const OP_MEMBER_DECORATE: u16 = 72;
pub(super) const OP_VECTOR_SHUFFLE: u16 = 79;
pub(super) const OP_COMPOSITE_CONSTRUCT: u16 = 80;
pub(super) const OP_COMPOSITE_EXTRACT: u16 = 81;
pub(super) const OP_SAMPLED_IMAGE: u16 = 86;
pub(super) const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
pub(super) const OP_CONVERT_F_TO_U: u16 = 109;
pub(super) const OP_CONVERT_F_TO_S: u16 = 110;
pub(super) const OP_CONVERT_S_TO_F: u16 = 111;
pub(super) const OP_CONVERT_U_TO_F: u16 = 112;
pub(super) const OP_BITCAST: u16 = 124;
pub(super) const OP_F_NEGATE: u16 = 127;
pub(super) const OP_I_ADD: u16 = 128;
pub(super) const OP_F_ADD: u16 = 129;
#[allow(dead_code)]
pub(super) const OP_F_SUB: u16 = 131;
pub(super) const OP_F_MUL: u16 = 133;
pub(super) const OP_F_DIV: u16 = 136;
pub(super) const OP_DOT: u16 = 148;
pub(super) const OP_I_ADD_CARRY: u16 = 149;
pub(super) const OP_SELECT: u16 = 169;
pub(super) const OP_I_EQUAL: u16 = 170;
pub(super) const OP_I_NOT_EQUAL: u16 = 171;
pub(super) const OP_F_ORD_EQUAL: u16 = 180;
pub(super) const OP_F_ORD_NOT_EQUAL: u16 = 182;
pub(super) const OP_F_ORD_LESS_THAN: u16 = 184;
pub(super) const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;
pub(super) const OP_S_GREATER_THAN_EQUAL: u16 = 175;
pub(super) const OP_S_LESS_THAN: u16 = 177;
pub(super) const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
pub(super) const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
pub(super) const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
pub(super) const OP_BITWISE_AND: u16 = 199;
pub(super) const OP_I_MUL: u16 = 132;
pub(super) const OP_LABEL: u16 = 248;
pub(super) const OP_RETURN: u16 = 253;

// GLSL.std.450 ext inst opcodes
pub(super) const GLSL_FABS: u32 = 4;
pub(super) const GLSL_SQRT: u32 = 31;
pub(super) const GLSL_INVERSE_SQRT: u32 = 32;
pub(super) const GLSL_FMIN: u32 = 37;
pub(super) const GLSL_FMAX: u32 = 40;
pub(super) const GLSL_FCLAMP: u32 = 43;
pub(super) const GLSL_SMIN: u32 = 39;
pub(super) const GLSL_SMAX: u32 = 42;

// SPIR-V constants
pub(super) const CAP_SHADER: u32 = 1;
pub(super) const CAP_SHADER_NON_UNIFORM: u32 = 5301;
pub(super) const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
pub(super) const CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM: u32 = 5307;
pub(super) const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
pub(super) const ADDR_LOGICAL: u32 = 0;
pub(super) const ADDR_PHYSICAL_STORAGE_BUFFER64: u32 = 5348;
pub(super) const MEM_GLSL450: u32 = 1;
pub(super) const MEM_ACCESS_ALIGNED: u32 = 0x02;
pub(super) const EXEC_MODEL_VERTEX: u32 = 0;
pub(super) const EXEC_MODEL_FRAGMENT: u32 = 4;
pub(super) const EXEC_MODEL_GLCOMPUTE: u32 = 5;
pub(super) const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
pub(super) const EXEC_MODE_LOCAL_SIZE: u32 = 17;

pub(super) const SC_UNIFORM_CONSTANT: u32 = 0;
pub(super) const SC_INPUT: u32 = 1;
pub(super) const SC_OUTPUT: u32 = 3;
pub(super) const SC_FUNCTION: u32 = 7;
pub(super) const SC_PUSH_CONSTANT: u32 = 9;
pub(super) const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

pub(super) const DEC_BLOCK: u32 = 2;
pub(super) const DEC_BUILTIN: u32 = 11;
pub(super) const DEC_FLAT: u32 = 14;
pub(super) const DEC_NO_PERSPECTIVE: u32 = 13;
pub(super) const DEC_LOCATION: u32 = 30;
pub(super) const DEC_BINDING: u32 = 33;
pub(super) const DEC_DESCRIPTOR_SET: u32 = 34;
pub(super) const DEC_OFFSET: u32 = 35;
pub(super) const DEC_NON_UNIFORM: u32 = 5300;

pub(super) const BUILTIN_POSITION: u32 = 0;
pub(super) const BUILTIN_WORKGROUP_ID: u32 = 26;
pub(super) const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
pub(super) const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
