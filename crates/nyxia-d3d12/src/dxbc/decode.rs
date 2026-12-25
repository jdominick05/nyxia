use gantry_host_api::pipeline::ShaderStage;

use crate::shader::ShaderBridgeError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RegType {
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
pub(super) enum SelMode {
    Mask(u8),
    Swizzle([u8; 4]),
    Scalar(u8),
}

#[derive(Clone, Debug)]
pub(super) struct Operand {
    pub(super) reg_type: RegType,
    pub(super) indices: [u32; 2],
    pub(super) index_count: usize,
    pub(super) sel: SelMode,
    pub(super) imm: [u32; 4],
    pub(super) negate: bool,
    pub(super) abs: bool,
}

#[derive(Clone, Debug)]
pub(super) enum SmInst {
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

pub(super) struct SmProgram {
    pub(super) stage: ShaderStage,
    pub(super) insts: Vec<SmInst>,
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

pub(super) fn parse_sm_program(bytes: &[u8]) -> Result<SmProgram, ShaderBridgeError> {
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
