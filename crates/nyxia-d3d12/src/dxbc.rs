//! Clean-room DXBC (`b"DXBC"`) container parser and pure-Rust SM4/SM5 → SPIR-V 1.6 translator.

use std::collections::HashMap;

use gantry_host_api::pipeline::ShaderStage;

use crate::shader::ShaderBridgeError;

/// DXBC container magic (`b"DXBC"`).
pub const DXBC_MAGIC: [u8; 4] = *b"DXBC";

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_6: u32 = 0x0001_0600;

// SPIR-V opcodes
const OP_CAPABILITY: u16 = 17;
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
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
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_VECTOR_SHUFFLE: u16 = 79;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_BITCAST: u16 = 124;
const OP_F_NEGATE: u16 = 127;
const OP_F_ADD: u16 = 129;
#[allow(dead_code)]
const OP_F_SUB: u16 = 131;
const OP_F_MUL: u16 = 133;
const OP_F_DIV: u16 = 136;
const OP_DOT: u16 = 148;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 170;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_F_ORD_EQUAL: u16 = 180;
const OP_F_ORD_NOT_EQUAL: u16 = 182;
const OP_F_ORD_LESS_THAN: u16 = 184;
const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;
const OP_S_GREATER_THAN_EQUAL: u16 = 175;
const OP_S_LESS_THAN: u16 = 177;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_I_MUL: u16 = 132;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

// GLSL.std.450 ext inst opcodes
const GLSL_FABS: u32 = 4;
const GLSL_SQRT: u32 = 31;
const GLSL_INVERSE_SQRT: u32 = 32;
const GLSL_FMIN: u32 = 37;
const GLSL_FMAX: u32 = 40;
const GLSL_FCLAMP: u32 = 43;
const GLSL_SMIN: u32 = 39;
const GLSL_SMAX: u32 = 42;

// SPIR-V constants
const CAP_SHADER: u32 = 1;
const ADDR_LOGICAL: u32 = 0;
const MEM_GLSL450: u32 = 1;
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GLCOMPUTE: u32 = 5;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_UNIFORM: u32 = 2;
const SC_OUTPUT: u32 = 3;
const SC_FUNCTION: u32 = 7;
const SC_PUSH_CONSTANT: u32 = 9;

const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_FLAT: u32 = 14;
const DEC_NO_PERSPECTIVE: u32 = 13;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;

/// Parsed DXBC signature element (`ISGN` / `OSGN`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DxbcSignatureElement {
    /// Semantic name (e.g. `"POSITION"`, `"COLOR"`, `"SV_Position"`).
    pub semantic_name: String,
    /// Semantic index.
    pub semantic_index: u32,
    /// System value type (`1` = `SV_Position`).
    pub system_value_type: u32,
    /// Component type (`1` = uint, `2` = int, `3` = float).
    pub component_type: u32,
    /// Register index (`v#` or `o#`).
    pub register: u32,
    /// Component mask (`0x1..=0xF`).
    pub mask: u8,
}

/// Parsed DXBC container chunks.
#[derive(Clone, Debug)]
pub struct DxbcContainer<'a> {
    /// Input signature elements (`ISGN` or `ISG1`).
    pub inputs: Vec<DxbcSignatureElement>,
    /// Output signature elements (`OSGN` or `OSG1`).
    pub outputs: Vec<DxbcSignatureElement>,
    /// SM4/SM5 token stream (`SHEX` or `SHDR`) if present.
    pub shader_bytes: Option<&'a [u8]>,
    /// Whether a `DXIL` chunk (SM 6.x LLVM bitcode) is present.
    pub has_dxil: bool,
    /// Resource definition chunk (`RDEF`) if present.
    pub rdef_bytes: Option<&'a [u8]>,
}

/// Parse a DXBC (`b"DXBC"`) container into its signature and shader chunks.
pub fn parse_dxbc_container(bytes: &[u8]) -> Result<DxbcContainer<'_>, ShaderBridgeError> {
    if bytes.len() < 32 || bytes[..4] != DXBC_MAGIC {
        return Err(ShaderBridgeError::Malformed("invalid DXBC header"));
    }
    let total_size = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]) as usize;
    if total_size > bytes.len() {
        return Err(ShaderBridgeError::Malformed("truncated DXBC container"));
    }
    let chunk_count = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]) as usize;
    let table_end = 32usize
        .checked_add(
            chunk_count
                .checked_mul(4)
                .ok_or(ShaderBridgeError::Malformed("DXBC chunk table overflow"))?,
        )
        .ok_or(ShaderBridgeError::Malformed("DXBC chunk table overflow"))?;
    if table_end > bytes.len() {
        return Err(ShaderBridgeError::Malformed("truncated DXBC chunk table"));
    }

    let mut container = DxbcContainer {
        inputs: Vec::new(),
        outputs: Vec::new(),
        shader_bytes: None,
        has_dxil: false,
        rdef_bytes: None,
    };

    for i in 0..chunk_count {
        let off_pos = 32 + i * 4;
        let offset = u32::from_le_bytes([
            bytes[off_pos],
            bytes[off_pos + 1],
            bytes[off_pos + 2],
            bytes[off_pos + 3],
        ]) as usize;
        if offset + 8 > bytes.len() {
            return Err(ShaderBridgeError::Malformed("truncated DXBC chunk header"));
        }
        let fourcc = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let payload_end = offset
            .checked_add(8)
            .and_then(|s| s.checked_add(size))
            .ok_or(ShaderBridgeError::Malformed("DXBC chunk size overflow"))?;
        if payload_end > bytes.len() {
            return Err(ShaderBridgeError::Malformed("truncated DXBC chunk payload"));
        }
        let payload = &bytes[offset + 8..payload_end];
        match fourcc {
            b"ISGN" => container.inputs = parse_signature_chunk(payload, false)?,
            b"ISG1" => container.inputs = parse_signature_chunk(payload, true)?,
            b"OSGN" => container.outputs = parse_signature_chunk(payload, false)?,
            b"OSG1" => container.outputs = parse_signature_chunk(payload, true)?,
            b"SHEX" | b"SHDR" => container.shader_bytes = Some(payload),
            b"DXIL" => container.has_dxil = true,
            b"RDEF" => container.rdef_bytes = Some(payload),
            _ => {}
        }
    }

    Ok(container)
}

fn parse_signature_chunk(
    payload: &[u8],
    is_v1: bool,
) -> Result<Vec<DxbcSignatureElement>, ShaderBridgeError> {
    if payload.len() < 8 {
        return Err(ShaderBridgeError::Malformed("truncated DXBC signature"));
    }
    let count = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
    let stride = if is_v1 { 32 } else { 24 };
    let table_end = 8usize
        .checked_add(
            count
                .checked_mul(stride)
                .ok_or(ShaderBridgeError::Malformed("DXBC signature overflow"))?,
        )
        .ok_or(ShaderBridgeError::Malformed("DXBC signature overflow"))?;
    if table_end > payload.len() {
        return Err(ShaderBridgeError::Malformed(
            "truncated DXBC signature table",
        ));
    }

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = 8 + i * stride;
        let off = if is_v1 { base + 4 } else { base };
        let read_u32 = |pos: usize| -> u32 {
            u32::from_le_bytes([
                payload[pos],
                payload[pos + 1],
                payload[pos + 2],
                payload[pos + 3],
            ])
        };
        let name_offset = read_u32(off) as usize;
        let semantic_index = read_u32(off + 4);
        let system_value_type = read_u32(off + 8);
        let component_type = read_u32(off + 12);
        let register = read_u32(off + 16);
        let mask = payload[off + 20] & 0xF;

        let name = if name_offset < payload.len() {
            let tail = &payload[name_offset..];
            let nul = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
            String::from_utf8_lossy(&tail[..nul]).into_owned()
        } else {
            String::new()
        };

        out.push(DxbcSignatureElement {
            semantic_name: name,
            semantic_index,
            system_value_type,
            component_type,
            register,
            mask,
        });
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RegType {
    Temp,
    Input,
    Output,
    Immediate32,
    Sampler,
    Resource,
    ConstantBuffer,
    ThreadId,
    ThreadGroupId,
    ThreadIdInGroup,
    Null,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SelMode {
    Mask(u8),
    Swizzle([u8; 4]),
    Scalar(u8),
}

#[derive(Clone, Debug)]
struct Operand {
    reg_type: RegType,
    indices: [u32; 2],
    index_count: usize,
    sel: SelMode,
    imm: [u32; 4],
    negate: bool,
    abs: bool,
}

#[derive(Clone, Debug)]
enum SmInst {
    DclTemps(u32),
    DclInput {
        reg: u32,
        interp: u8,
        siv: u32,
    },
    DclOutput {
        reg: u32,
        siv: u32,
    },
    DclConstantBuffer {
        slot: u32,
        vec4_count: u32,
    },
    DclResource2D {
        slot: u32,
    },
    DclSampler {
        slot: u32,
    },
    DclThreadGroup([u32; 3]),
    Alu {
        op: u16,
        saturate: bool,
        dst: Operand,
        srcs: Vec<Operand>,
    },
    Sample {
        dst: Operand,
        coord: Operand,
        resource: Operand,
        sampler: Operand,
    },
    Ret,
}

struct SmProgram {
    stage: ShaderStage,
    insts: Vec<SmInst>,
}

fn decode_operand(words: &[u32], pos: &mut usize) -> Result<Operand, ShaderBridgeError> {
    if *pos >= words.len() {
        return Err(ShaderBridgeError::Malformed("truncated SM5 operand"));
    }
    let tok = words[*pos];
    *pos += 1;

    let num_comp = tok & 0x3;
    let sel_mode = (tok >> 2) & 0x3;
    let sel = match sel_mode {
        0 => SelMode::Mask(((tok >> 4) & 0xF) as u8),
        1 => SelMode::Swizzle([
            ((tok >> 4) & 0x3) as u8,
            ((tok >> 6) & 0x3) as u8,
            ((tok >> 8) & 0x3) as u8,
            ((tok >> 10) & 0x3) as u8,
        ]),
        _ => SelMode::Scalar(((tok >> 4) & 0x3) as u8),
    };

    let raw_type = (tok >> 12) & 0xFF;
    let reg_type = match raw_type {
        0 => RegType::Temp,
        1 => RegType::Input,
        2 => RegType::Output,
        4 => RegType::Immediate32,
        6 => RegType::Sampler,
        7 => RegType::Resource,
        8 => RegType::ConstantBuffer,
        13 => RegType::Null,
        32 => RegType::ThreadId,
        33 => RegType::ThreadGroupId,
        34 => RegType::ThreadIdInGroup,
        _ => {
            return Err(ShaderBridgeError::Unsupported(
                "unsupported SM4/5 operand register type",
            ));
        }
    };

    let mut negate = false;
    let mut abs = false;
    if (tok & (1 << 31)) != 0 {
        let mut has_ext = true;
        while has_ext {
            if *pos >= words.len() {
                return Err(ShaderBridgeError::Malformed(
                    "truncated SM5 extended operand",
                ));
            }
            let ext = words[*pos];
            *pos += 1;
            if (ext & 0x3F) == 1 {
                negate = (ext & (1 << 6)) != 0;
                abs = (ext & (1 << 7)) != 0;
            }
            has_ext = (ext & (1 << 31)) != 0;
        }
    }

    let index_dim = ((tok >> 20) & 0x3) as usize;
    let mut indices = [0u32; 2];
    for i in 0..index_dim.min(2) {
        let repr = (tok >> (22 + i * 3)) & 0x7;
        match repr {
            0 => {
                if *pos >= words.len() {
                    return Err(ShaderBridgeError::Malformed("truncated SM5 index"));
                }
                indices[i] = words[*pos];
                *pos += 1;
            }
            _ => {
                return Err(ShaderBridgeError::Unsupported(
                    "relative operand indexing not supported",
                ));
            }
        }
    }

    let mut imm = [0u32; 4];
    if reg_type == RegType::Immediate32 {
        match num_comp {
            1 => {
                if *pos >= words.len() {
                    return Err(ShaderBridgeError::Malformed("truncated SM5 immediate"));
                }
                let v = words[*pos];
                *pos += 1;
                imm = [v, v, v, v];
            }
            2 => {
                if *pos + 4 > words.len() {
                    return Err(ShaderBridgeError::Malformed("truncated SM5 vec4 immediate"));
                }
                imm = [
                    words[*pos],
                    words[*pos + 1],
                    words[*pos + 2],
                    words[*pos + 3],
                ];
                *pos += 4;
            }
            _ => {}
        }
    }

    Ok(Operand {
        reg_type,
        indices,
        index_count: index_dim,
        sel,
        imm,
        negate,
        abs,
    })
}

fn parse_sm_program(bytes: &[u8]) -> Result<SmProgram, ShaderBridgeError> {
    if bytes.len() < 8 || bytes.len() % 4 != 0 {
        return Err(ShaderBridgeError::Malformed("invalid SM4/5 token stream"));
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let ver = words[0];
    let prog_type = ver >> 16;
    let major = (ver >> 4) & 0xF;
    if major != 4 && major != 5 {
        return Err(ShaderBridgeError::Unsupported(
            "only SM4/SM5 DXBC shaders are supported",
        ));
    }
    let stage = match prog_type {
        0 => ShaderStage::Fragment,
        1 => ShaderStage::Vertex,
        5 => ShaderStage::Compute,
        _ => {
            return Err(ShaderBridgeError::Unsupported(
                "unsupported DXBC shader stage",
            ));
        }
    };
    let declared_len = words[1] as usize;
    if declared_len < 2 || declared_len > words.len() {
        return Err(ShaderBridgeError::Malformed(
            "DXBC SM4/5 declared length out of bounds",
        ));
    }
    let stream_end = declared_len;
    let mut pos = 2usize;
    let mut insts = Vec::new();

    while pos < stream_end {
        let op_tok = words[pos];
        let opcode = (op_tok & 0x7FF) as u16;
        let len = ((op_tok >> 24) & 0x7F) as usize;
        if len == 0 || pos + len > stream_end {
            return Err(ShaderBridgeError::Malformed(
                "invalid SM5 instruction length",
            ));
        }
        let next_inst = pos + len;
        let inst_words = &words[..next_inst];
        pos += 1;

        if (op_tok & (1 << 31)) != 0 {
            let mut has_ext = true;
            while has_ext && pos < next_inst {
                let ext = inst_words[pos];
                pos += 1;
                has_ext = (ext & (1 << 31)) != 0;
            }
        }

        let saturate = (op_tok & (1 << 13)) != 0;

        match opcode {
            // dcl_global_flags (0x6A) - ignore
            0x6A => {}
            // dcl_temps (0x68)
            0x68 => {
                if pos < next_inst {
                    insts.push(SmInst::DclTemps(inst_words[pos]));
                }
            }
            // dcl_input (0x5F), dcl_input_siv (0x61), dcl_input_ps (0x62), dcl_input_ps_siv (0x64)
            0x5F | 0x61 | 0x62 | 0x64 => {
                let op = decode_operand(inst_words, &mut pos)?;
                let interp = if opcode == 0x62 || opcode == 0x64 {
                    ((op_tok >> 11) & 0xF) as u8
                } else {
                    2
                };
                let siv = if (opcode == 0x61 || opcode == 0x64) && pos < next_inst {
                    inst_words[pos]
                } else {
                    0
                };
                let reg = match op.reg_type {
                    RegType::Input => op.indices[0],
                    RegType::ThreadId => 0x100,
                    RegType::ThreadGroupId => 0x101,
                    RegType::ThreadIdInGroup => 0x102,
                    _ => 0,
                };
                insts.push(SmInst::DclInput { reg, interp, siv });
            }
            // dcl_output (0x65), dcl_output_siv (0x67)
            0x65 | 0x67 => {
                let op = decode_operand(inst_words, &mut pos)?;
                let siv = if opcode == 0x67 && pos < next_inst {
                    inst_words[pos]
                } else {
                    0
                };
                insts.push(SmInst::DclOutput {
                    reg: op.indices[0],
                    siv,
                });
            }
            // dcl_constantbuffer (0x59)
            0x59 => {
                let op = decode_operand(inst_words, &mut pos)?;
                let slot = op.indices[0];
                let vec4_count = if op.index_count >= 2 {
                    op.indices[1].max(1)
                } else {
                    16
                };
                insts.push(SmInst::DclConstantBuffer { slot, vec4_count });
            }
            // dcl_resource (0x58)
            0x58 => {
                let op = decode_operand(inst_words, &mut pos)?;
                insts.push(SmInst::DclResource2D {
                    slot: op.indices[0],
                });
            }
            // dcl_sampler (0x5A)
            0x5A => {
                let op = decode_operand(inst_words, &mut pos)?;
                insts.push(SmInst::DclSampler {
                    slot: op.indices[0],
                });
            }
            // dcl_thread_group (0x9B)
            0x9B => {
                if pos + 3 <= next_inst {
                    insts.push(SmInst::DclThreadGroup([
                        inst_words[pos],
                        inst_words[pos + 1],
                        inst_words[pos + 2],
                    ]));
                }
            }
            // ret (0x3E)
            0x3E => {
                insts.push(SmInst::Ret);
            }
            // sample (0x45)
            0x45 => {
                let dst = decode_operand(inst_words, &mut pos)?;
                let coord = decode_operand(inst_words, &mut pos)?;
                let resource = decode_operand(inst_words, &mut pos)?;
                let sampler = decode_operand(inst_words, &mut pos)?;
                insts.push(SmInst::Sample {
                    dst,
                    coord,
                    resource,
                    sampler,
                });
            }
            // Unary ALU: mov (0x36), rsq (0x44), sqrt (0x4B), ftoi (0x1B), ftou (0x1C), itof (0x2B), utof (0x56)
            0x36 | 0x44 | 0x4B | 0x1B | 0x1C | 0x2B | 0x56 => {
                let dst = decode_operand(inst_words, &mut pos)?;
                let src0 = decode_operand(inst_words, &mut pos)?;
                insts.push(SmInst::Alu {
                    op: opcode,
                    saturate,
                    dst,
                    srcs: vec![src0],
                });
            }
            // Binary ALU (D3D10_SB_OPCODE_TYPE):
            // add(0x00), div(0x0E), dp2(0x0F), dp3(0x10), dp4(0x11), eq(0x18), ge(0x1D),
            // ieq(0x20), ige(0x21), ilt(0x22), imax(0x24), imin(0x25), imul(0x26),
            // ishl(0x29), ishr(0x2A), lt(0x31), min(0x33), max(0x34), mul(0x38), ne(0x39), ushr(0x55)
            0x00 | 0x0E | 0x0F | 0x10 | 0x11 | 0x18 | 0x1D | 0x20 | 0x21 | 0x22 | 0x24 | 0x25
            | 0x26 | 0x29 | 0x2A | 0x31 | 0x33 | 0x34 | 0x38 | 0x39 | 0x55 => {
                let dst = decode_operand(inst_words, &mut pos)?;
                let src0 = decode_operand(inst_words, &mut pos)?;
                let src1 = decode_operand(inst_words, &mut pos)?;
                insts.push(SmInst::Alu {
                    op: opcode,
                    saturate,
                    dst,
                    srcs: vec![src0, src1],
                });
            }
            // Ternary ALU: mad (0x32), movc (0x37)
            0x32 | 0x37 => {
                let dst = decode_operand(inst_words, &mut pos)?;
                let src0 = decode_operand(inst_words, &mut pos)?;
                let src1 = decode_operand(inst_words, &mut pos)?;
                let src2 = decode_operand(inst_words, &mut pos)?;
                insts.push(SmInst::Alu {
                    op: opcode,
                    saturate,
                    dst,
                    srcs: vec![src0, src1, src2],
                });
            }
            _ => {
                return Err(ShaderBridgeError::Unsupported(
                    "unsupported SM4/5 opcode in DXBC shader",
                ));
            }
        }

        pos = next_inst;
    }

    Ok(SmProgram { stage, insts })
}

struct SpvBuilder {
    next_id: u32,
    caps: Vec<u32>,
    ext_imports: Vec<u32>,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    decorations: Vec<u32>,
    types_consts: Vec<u32>,
    body: Vec<u32>,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            next_id: 1,
            caps: Vec::new(),
            ext_imports: Vec::new(),
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            decorations: Vec::new(),
            types_consts: Vec::new(),
            body: Vec::new(),
        }
    }

    fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn emit(buf: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
        let wc = (1 + operands.len()) as u32;
        buf.push((wc << 16) | u32::from(opcode));
        buf.extend_from_slice(operands);
    }

    fn emit_str(buf: &mut Vec<u32>, opcode: u16, prefix: &[u32], s: &str, suffix: &[u32]) {
        let bytes = s.as_bytes();
        let word_count = (bytes.len() + 1).div_ceil(4);
        let mut str_words = vec![0u32; word_count];
        for (i, &b) in bytes.iter().enumerate() {
            str_words[i / 4] |= u32::from(b) << ((i % 4) * 8);
        }
        let total = 1 + prefix.len() + str_words.len() + suffix.len();
        buf.push(((total as u32) << 16) | u32::from(opcode));
        buf.extend_from_slice(prefix);
        buf.extend_from_slice(&str_words);
        buf.extend_from_slice(suffix);
    }

    fn finish(self) -> Vec<u32> {
        let mut words = Vec::with_capacity(
            5 + self.caps.len()
                + self.ext_imports.len()
                + 3
                + self.entry_points.len()
                + self.exec_modes.len()
                + self.decorations.len()
                + self.types_consts.len()
                + self.body.len(),
        );
        words.push(SPIRV_MAGIC);
        words.push(SPIRV_VERSION_1_6);
        words.push(0);
        words.push(self.next_id);
        words.push(0);
        words.extend_from_slice(&self.caps);
        words.extend_from_slice(&self.ext_imports);
        Self::emit(&mut words, OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
        words.extend_from_slice(&self.entry_points);
        words.extend_from_slice(&self.exec_modes);
        words.extend_from_slice(&self.decorations);
        words.extend_from_slice(&self.types_consts);
        words.extend_from_slice(&self.body);
        words
    }
}

/// Compile a DXBC (`b"DXBC"`) shader container into Vulkan 1.3 SPIR-V 1.6 words.
pub fn compile_dxbc_to_spirv(
    bytes: &[u8],
    expected_stage: ShaderStage,
) -> Result<Vec<u32>, ShaderBridgeError> {
    let container = parse_dxbc_container(bytes)?;
    if container.has_dxil && container.shader_bytes.is_none() {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "DXBC container holds DXIL (SM 6.x LLVM bitcode); SM4/5 DXBC bytecode is required",
        ));
    }
    let shdr_bytes = container.shader_bytes.ok_or(ShaderBridgeError::Malformed(
        "DXBC container missing SHEX/SHDR chunk",
    ))?;
    let prog = parse_sm_program(shdr_bytes)?;
    if prog.stage != expected_stage {
        return Err(ShaderBridgeError::Malformed(
            "DXBC shader stage does not match pipeline stage",
        ));
    }

    emit_spirv(&container, &prog)
}

fn emit_spirv(
    container: &DxbcContainer<'_>,
    prog: &SmProgram,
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

    if !cbuffers.is_empty() || !textures.is_empty() || !samplers.is_empty() {
        return Err(ShaderBridgeError::Unsupported(
            "DXBC descriptor declarations (CBV/SRV/sampler) are not yet mapped to Gantry RootBlock",
        ));
    }
    let mut cb_vars: HashMap<u32, (u32, u32)> = HashMap::new(); // slot -> (var_id, ptr_uniform_v4f32)
    let ptr_uniform_v4f32 = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_POINTER,
        &[ptr_uniform_v4f32, SC_UNIFORM, ty_v4f32],
    );

    for &(slot, vec4_count) in &cbuffers {
        let c_len = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_CONSTANT,
            &[ty_u32, c_len, vec4_count.max(1)],
        );
        let ty_arr = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_ARRAY,
            &[ty_arr, ty_v4f32, c_len],
        );
        SpvBuilder::emit(
            &mut b.decorations,
            OP_DECORATE,
            &[ty_arr, DEC_ARRAY_STRIDE, 16],
        );
        let ty_struct = b.alloc();
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_STRUCT, &[ty_struct, ty_arr]);
        SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[ty_struct, DEC_BLOCK]);
        SpvBuilder::emit(
            &mut b.decorations,
            OP_MEMBER_DECORATE,
            &[ty_struct, 0, DEC_OFFSET, 0],
        );
        let ptr_cb = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[ptr_cb, SC_UNIFORM, ty_struct],
        );
        let var_cb = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_VARIABLE,
            &[ptr_cb, var_cb, SC_UNIFORM],
        );
        SpvBuilder::emit(
            &mut b.decorations,
            OP_DECORATE,
            &[var_cb, DEC_DESCRIPTOR_SET, 0],
        );
        SpvBuilder::emit(
            &mut b.decorations,
            OP_DECORATE,
            &[var_cb, DEC_BINDING, slot],
        );
        iface_vars.push(var_cb);
        cb_vars.insert(slot, (var_cb, ptr_uniform_v4f32));
    }

    // Textures & samplers
    let ty_img2d = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_IMAGE,
        &[ty_img2d, ty_f32, 1, 0, 0, 0, 1, 0],
    );
    let ptr_img2d = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_POINTER,
        &[ptr_img2d, SC_UNIFORM_CONSTANT, ty_img2d],
    );
    let ty_sampler = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_SAMPLER, &[ty_sampler]);
    let ptr_sampler = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_POINTER,
        &[ptr_sampler, SC_UNIFORM_CONSTANT, ty_sampler],
    );
    let ty_sampled_img = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_SAMPLED_IMAGE,
        &[ty_sampled_img, ty_img2d],
    );

    let mut tex_vars: HashMap<u32, u32> = HashMap::new();
    for &slot in &textures {
        let var_t = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_VARIABLE,
            &[ptr_img2d, var_t, SC_UNIFORM_CONSTANT],
        );
        SpvBuilder::emit(
            &mut b.decorations,
            OP_DECORATE,
            &[var_t, DEC_DESCRIPTOR_SET, 0],
        );
        SpvBuilder::emit(
            &mut b.decorations,
            OP_DECORATE,
            &[var_t, DEC_BINDING, 16 + slot],
        );
        iface_vars.push(var_t);
        tex_vars.insert(slot, var_t);
    }

    let mut samp_vars: HashMap<u32, u32> = HashMap::new();
    for &slot in &samplers {
        let var_s = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_VARIABLE,
            &[ptr_sampler, var_s, SC_UNIFORM_CONSTANT],
        );
        SpvBuilder::emit(
            &mut b.decorations,
            OP_DECORATE,
            &[var_s, DEC_DESCRIPTOR_SET, 0],
        );
        SpvBuilder::emit(
            &mut b.decorations,
            OP_DECORATE,
            &[var_s, DEC_BINDING, 32 + slot],
        );
        iface_vars.push(var_s);
        samp_vars.insert(slot, var_s);
    }

    // Gantry VkHost requires a PushConstant root block variable in every shader's interface
    // (an empty root layout is one `u32` member at offset 0).
    let ty_pc_struct = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_STRUCT, &[ty_pc_struct, ty_u32]);
    SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[ty_pc_struct, DEC_BLOCK]);
    SpvBuilder::emit(
        &mut b.decorations,
        OP_MEMBER_DECORATE,
        &[ty_pc_struct, 0, DEC_OFFSET, 0],
    );
    let ptr_pc = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_POINTER,
        &[ptr_pc, SC_PUSH_CONSTANT, ty_pc_struct],
    );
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
                let &(cb_var, ptr_ty) = cb_vars
                    .get(&op.indices[0])
                    .ok_or(ShaderBridgeError::Malformed("undeclared constant buffer"))?;
                let idx_const = if let Some(&id) = u32_consts.get(&op.indices[1]) {
                    id
                } else {
                    let id = b.alloc();
                    SpvBuilder::emit(
                        &mut b.types_consts,
                        OP_CONSTANT,
                        &[ty_u32, id, op.indices[1]],
                    );
                    u32_consts.insert(op.indices[1], id);
                    id
                };
                let ptr = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_ty, ptr, cb_var, c_u32_0, idx_const],
                );
                let v = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_v4f32, v, ptr]);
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
                let t_var = *tex_vars
                    .get(&resource.indices[0])
                    .ok_or(ShaderBridgeError::Malformed("undeclared texture in sample"))?;
                let s_var = *samp_vars
                    .get(&sampler.indices[0])
                    .ok_or(ShaderBridgeError::Malformed("undeclared sampler in sample"))?;
                let img = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_img2d, img, t_var]);
                let samp = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_sampler, samp, s_var]);
                let sampled = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_SAMPLED_IMAGE,
                    &[ty_sampled_img, sampled, img, samp],
                );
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
    Ok(b.finish())
}
