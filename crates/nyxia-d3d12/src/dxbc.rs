//! Clean-room DXBC (`b"DXBC"`) container parser and pure-Rust SM4/SM5 → SPIR-V 1.6 translator.

use std::collections::HashMap;

use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::pipeline::ShaderStage;

use crate::root_sig::{NyrsRootSignature, RootParamMeta};
use crate::shader::{CompiledSpirv, ShaderBridgeError};

/// DXBC container magic (`b"DXBC"`).
pub const DXBC_MAGIC: [u8; 4] = *b"DXBC";

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_6: u32 = 0x0001_0600;

// SPIR-V opcodes
const OP_EXTENSION: u16 = 10;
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
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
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
const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
#[allow(dead_code)]
const OP_F_SUB: u16 = 131;
const OP_F_MUL: u16 = 133;
const OP_F_DIV: u16 = 136;
const OP_DOT: u16 = 148;
const OP_I_ADD_CARRY: u16 = 149;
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
const OP_BITWISE_AND: u16 = 199;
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
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
const CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM: u32 = 5307;
const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
const ADDR_LOGICAL: u32 = 0;
const ADDR_PHYSICAL_STORAGE_BUFFER64: u32 = 5348;
const MEM_GLSL450: u32 = 1;
const MEM_ACCESS_ALIGNED: u32 = 0x02;
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GLCOMPUTE: u32 = 5;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_FUNCTION: u32 = 7;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

const DEC_BLOCK: u32 = 2;
const DEC_BUILTIN: u32 = 11;
const DEC_FLAT: u32 = 14;
const DEC_NO_PERSPECTIVE: u32 = 13;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const DEC_NON_UNIFORM: u32 = 5300;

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
    /// Read/write component mask (`0x0..=0xF`).
    ///
    /// For `ISGN`/`ISG1`, this indicates components actually read by the shader.
    /// For `OSGN`/`OSG1`, this indicates components never written by the shader.
    pub read_write_mask: u8,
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
    /// Whether a `PRIV` chunk (opaque private payload) is present.
    pub has_priv: bool,
    /// Raw `DXIL` chunk bytes (SM 6.x program header + LLVM 3.7 bitcode) if present.
    pub dxil_bytes: Option<&'a [u8]>,
    /// Raw `PRIV` chunk bytes (opaque private payload) if present.
    pub priv_bytes: Option<&'a [u8]>,
    /// Resource definition chunk (`RDEF`) if present.
    pub rdef_bytes: Option<&'a [u8]>,
    /// Pipeline State Validation chunk (`PSV0`) if present.
    pub psv0_bytes: Option<&'a [u8]>,
}

/// Clean-room parsed mesh shader metadata from a DXBC `PSV0` chunk
/// (per public Microsoft `DxilPipelineStateValidation.h` / `DxilConstants.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DxbcPsvMeshInfo {
    /// Declared `MSInfo.GroupSharedBytesUsed` (`+0x00` in `PSVRuntimeInfo0`).
    pub group_shared_bytes_used: u32,
    /// Declared `MSInfo.GroupSharedBytesDependentOnViewID` (`+0x04` in `PSVRuntimeInfo0`).
    pub group_shared_bytes_dependent_on_view_id: u32,
    /// Declared `MSInfo.PayloadSizeInBytes` (`+0x08` in `PSVRuntimeInfo0`).
    pub payload_size_in_bytes: u32,
    /// Declared `MSInfo.MaxOutputVertices` (`+0x0C` in `PSVRuntimeInfo0`, `1..=256`).
    pub max_output_vertices: u16,
    /// Declared `MSInfo.MaxOutputPrimitives` (`+0x0E` in `PSVRuntimeInfo0`, `1..=256`).
    pub max_output_primitives: u16,
    /// `PSVRuntimeInfo1.SigPrimVectors` (`+0x1A`).
    pub sig_prim_vectors: u8,
    /// Validated output topology (`1` = `Lines`, `2` = `Triangles`).
    pub topology: gfx10_spv::spirv::MeshTopology,
    /// `PSVRuntimeInfo2.NumThreadsX` (`+0x24`).
    pub num_threads_x: u32,
    /// `PSVRuntimeInfo2.NumThreadsY` (`+0x28`).
    pub num_threads_y: u32,
    /// `PSVRuntimeInfo2.NumThreadsZ` (`+0x2C`).
    pub num_threads_z: u32,
    /// Checked product `num_threads_x * num_threads_y * num_threads_z` (`1..=256`).
    pub group_size: u32,
}

/// Parse mesh-stage runtime metadata from a raw DXBC `PSV0` chunk payload.
///
/// Validates `PSVRuntimeInfo0`..=`PSVRuntimeInfo2` bounds, `ShaderStage == 13` (Mesh),
/// `MaxOutputVertices in 1..=256`, `MaxOutputPrimitives in 1..=256`,
/// `group_size in 1..=256`, and fails closed on undefined/unsupported output topology.
pub fn parse_dxbc_psv0_mesh_info(psv0_bytes: &[u8]) -> Result<DxbcPsvMeshInfo, ShaderBridgeError> {
    const PSV_RUNTIME_INFO2_MIN_SIZE: usize = 48;
    const DXIL_SHADER_KIND_MESH: u8 = 13;
    const PSV_MESH_TOPOLOGY_LINE: u8 = 1;
    const PSV_MESH_TOPOLOGY_TRIANGLE: u8 = 2;

    if psv0_bytes.len() < 4 {
        return Err(ShaderBridgeError::Malformed("truncated DXBC PSV0 header"));
    }
    let read_u32 = |off: usize| -> u32 {
        u32::from_le_bytes([
            psv0_bytes[off],
            psv0_bytes[off + 1],
            psv0_bytes[off + 2],
            psv0_bytes[off + 3],
        ])
    };
    let read_u16 =
        |off: usize| -> u16 { u16::from_le_bytes([psv0_bytes[off], psv0_bytes[off + 1]]) };

    let info_size = read_u32(0) as usize;
    let info_end = 4usize
        .checked_add(info_size)
        .ok_or(ShaderBridgeError::Malformed("DXBC PSV0 size overflow"))?;
    if info_end > psv0_bytes.len() {
        return Err(ShaderBridgeError::Malformed(
            "truncated DXBC PSV0 runtime info",
        ));
    }
    if info_size < PSV_RUNTIME_INFO2_MIN_SIZE {
        return Err(ShaderBridgeError::Malformed(
            "DXBC PSV0 runtime info smaller than PSVRuntimeInfo2",
        ));
    }

    let base = 4usize;
    let group_shared_bytes_used = read_u32(base);
    let group_shared_bytes_dependent_on_view_id = read_u32(base + 0x04);
    let payload_size_in_bytes = read_u32(base + 0x08);
    let max_output_vertices = read_u16(base + 0x0C);
    let max_output_primitives = read_u16(base + 0x0E);

    let shader_stage = psv0_bytes[base + 0x18];
    if shader_stage != DXIL_SHADER_KIND_MESH {
        return Err(ShaderBridgeError::Malformed(
            "DXBC PSV0 shader stage is not Mesh",
        ));
    }
    let sig_prim_vectors = psv0_bytes[base + 0x1A];
    let raw_topology = psv0_bytes[base + 0x1B];
    let topology = match raw_topology {
        PSV_MESH_TOPOLOGY_LINE => gfx10_spv::spirv::MeshTopology::Lines,
        PSV_MESH_TOPOLOGY_TRIANGLE => gfx10_spv::spirv::MeshTopology::Triangles,
        _ => {
            return Err(ShaderBridgeError::Unsupported(
                "DXBC PSV0 unsupported mesh output topology",
            ));
        }
    };

    if !(1..=256).contains(&max_output_vertices) {
        return Err(ShaderBridgeError::Malformed(
            "DXBC PSV0 mesh max_output_vertices out of range",
        ));
    }
    if !(1..=256).contains(&max_output_primitives) {
        return Err(ShaderBridgeError::Malformed(
            "DXBC PSV0 mesh max_output_primitives out of range",
        ));
    }

    let num_threads_x = read_u32(base + 0x24);
    let num_threads_y = read_u32(base + 0x28);
    let num_threads_z = read_u32(base + 0x2C);
    let group_size = num_threads_x
        .checked_mul(num_threads_y)
        .and_then(|xy| xy.checked_mul(num_threads_z))
        .filter(|&n| (1..=256).contains(&n))
        .ok_or(ShaderBridgeError::Malformed(
            "DXBC PSV0 mesh threadgroup size out of range",
        ))?;

    Ok(DxbcPsvMeshInfo {
        group_shared_bytes_used,
        group_shared_bytes_dependent_on_view_id,
        payload_size_in_bytes,
        max_output_vertices,
        max_output_primitives,
        sig_prim_vectors,
        topology,
        num_threads_x,
        num_threads_y,
        num_threads_z,
        group_size,
    })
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
        has_priv: false,
        dxil_bytes: None,
        priv_bytes: None,
        rdef_bytes: None,
        psv0_bytes: None,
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
            b"DXIL" => {
                container.has_dxil = true;
                container.dxil_bytes = Some(payload);
            }
            b"PRIV" => {
                container.has_priv = true;
                container.priv_bytes = Some(payload);
            }
            b"RDEF" => container.rdef_bytes = Some(payload),
            b"PSV0" => container.psv0_bytes = Some(payload),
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
        let read_write_mask = payload[off + 21] & 0xF;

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
            read_write_mask,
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

pub(crate) struct SpvBuilder {
    pub(crate) next_id: u32,
    pub(crate) caps: Vec<u32>,
    pub(crate) exts: Vec<u32>,
    pub(crate) ext_imports: Vec<u32>,
    pub(crate) entry_points: Vec<u32>,
    pub(crate) exec_modes: Vec<u32>,
    pub(crate) decorations: Vec<u32>,
    pub(crate) types_consts: Vec<u32>,
    pub(crate) body: Vec<u32>,
}

impl SpvBuilder {
    pub(crate) fn new() -> Self {
        Self {
            next_id: 1,
            caps: Vec::new(),
            exts: Vec::new(),
            ext_imports: Vec::new(),
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            decorations: Vec::new(),
            types_consts: Vec::new(),
            body: Vec::new(),
        }
    }

    pub(crate) fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub(crate) fn emit(buf: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
        let wc = (1 + operands.len()) as u32;
        buf.push((wc << 16) | u32::from(opcode));
        buf.extend_from_slice(operands);
    }

    pub(crate) fn emit_str(
        buf: &mut Vec<u32>,
        opcode: u16,
        prefix: &[u32],
        s: &str,
        suffix: &[u32],
    ) {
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

    pub(crate) fn finish(self, use_psb64: bool) -> Vec<u32> {
        let mut words = Vec::with_capacity(
            5 + self.caps.len()
                + self.exts.len()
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
        words.extend_from_slice(&self.exts);
        words.extend_from_slice(&self.ext_imports);
        let addr_model = if use_psb64 {
            ADDR_PHYSICAL_STORAGE_BUFFER64
        } else {
            ADDR_LOGICAL
        };
        Self::emit(&mut words, OP_MEMORY_MODEL, &[addr_model, MEM_GLSL450]);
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
    compile_dxbc_to_spirv_with_root(bytes, expected_stage, None)
}

/// Compile a DXBC (`b"DXBC"`) shader container into Vulkan 1.3 SPIR-V 1.6 words
/// using an explicit [`NyrsRootSignature`] for Gantry `RootBlock` layout.
pub fn compile_dxbc_to_spirv_with_root(
    bytes: &[u8],
    expected_stage: ShaderStage,
    root_sig: Option<&NyrsRootSignature>,
) -> Result<Vec<u32>, ShaderBridgeError> {
    compile_dxbc_to_spirv_with_root_meta(bytes, expected_stage, root_sig).map(|c| c.words)
}

/// Compile a DXBC (`b"DXBC"`) shader container into Vulkan 1.3 SPIR-V 1.6 words
/// and optional required subgroup size / inline static sampler metadata using an
/// explicit [`NyrsRootSignature`].
pub fn compile_dxbc_to_spirv_with_root_meta(
    bytes: &[u8],
    expected_stage: ShaderStage,
    root_sig: Option<&NyrsRootSignature>,
) -> Result<CompiledSpirv, ShaderBridgeError> {
    compile_dxbc_to_spirv_with_root_options_meta(
        bytes,
        expected_stage,
        root_sig,
        crate::shader::ShaderCompileOptions::default(),
    )
}

#[cfg(test)]
thread_local! {
    static INFER_DXBC_PARAM_WIDTHS_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_infer_param_widths_calls() {
    INFER_DXBC_PARAM_WIDTHS_CALLS.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn infer_param_widths_calls() -> usize {
    INFER_DXBC_PARAM_WIDTHS_CALLS.with(std::cell::Cell::get)
}

/// Infer the canonical [`crate::shader::ParamWidthsSpec`] for a DXBC shader
/// container carrying an `NOBC`/`FSSM` payload without running IR build or
/// SPIR-V emission. Non-`NOBC` containers return `ParamWidthsSpec::default()`.
pub(crate) fn infer_dxbc_param_widths(
    bytes: &[u8],
    expected_stage: ShaderStage,
) -> Result<crate::shader::ParamWidthsSpec, ShaderBridgeError> {
    #[cfg(test)]
    INFER_DXBC_PARAM_WIDTHS_CALLS.with(|c| c.set(c.get() + 1));

    if bytes.len() < 4 || bytes[..4] != DXBC_MAGIC {
        return Ok(crate::shader::ParamWidthsSpec::default());
    }
    let container = parse_dxbc_container(bytes)?;
    if let Some(dxil_bytes) = container.dxil_bytes
        && crate::nobc_fssm::is_nobc_dxil(dxil_bytes)
    {
        return crate::nobc_fssm::infer_nobc_fssm_param_widths(dxil_bytes, expected_stage);
    }
    Ok(crate::shader::ParamWidthsSpec::default())
}

/// Compile a DXBC (`b"DXBC"`) shader container into Vulkan 1.3 SPIR-V 1.6 words
/// and optional required subgroup size / inline static sampler metadata using an
/// explicit [`NyrsRootSignature`] and [`crate::shader::ShaderCompileOptions`].
pub fn compile_dxbc_to_spirv_with_root_options_meta(
    bytes: &[u8],
    expected_stage: ShaderStage,
    root_sig: Option<&NyrsRootSignature>,
    options: crate::shader::ShaderCompileOptions,
) -> Result<CompiledSpirv, ShaderBridgeError> {
    let container = parse_dxbc_container(bytes)?;
    if let Some(dxil_bytes) = container.dxil_bytes {
        if crate::nobc_fssm::is_nobc_dxil(dxil_bytes) {
            return crate::nobc_fssm::compile_nobc_fssm_to_spirv_with_options_meta(
                &container,
                dxil_bytes,
                expected_stage,
                root_sig,
                options,
            );
        }
        return crate::dxil::compile_dxil_to_spirv_with_container(
            &container,
            dxil_bytes,
            expected_stage,
            root_sig,
        )
        .map(CompiledSpirv::without_subgroup_size);
    }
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

    emit_spirv(&container, &prog, root_sig).map(CompiledSpirv::without_subgroup_size)
}

#[derive(Clone, Copy)]
enum CbvSource {
    RootDescriptor { member_idx: usize },
    TableSlot { member_idx: usize, byte_offset: u32 },
}

#[derive(Clone, Copy)]
struct TableSlot {
    member_idx: usize,
    byte_offset: u32,
}

#[derive(Clone, Copy)]
enum SamplerSource {
    StaticSampler { member_idx: usize, byte_offset: u32 },
    TableSlot { member_idx: usize, byte_offset: u32 },
}

fn emit_spirv(
    container: &DxbcContainer<'_>,
    prog: &SmProgram,
    root_sig: Option<&NyrsRootSignature>,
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
    let ty_v2u32 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v2u32, ty_u32, 2]);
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

    if root_sig.is_none() && (!cbuffers.is_empty() || !textures.is_empty() || !samplers.is_empty())
    {
        return Err(ShaderBridgeError::Unsupported(
            "DXBC descriptor declarations (CBV/SRV/sampler) are not yet mapped to Gantry RootBlock",
        ));
    }

    let use_psb64 = root_sig.is_some();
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
    let ty_carry_struct = b.alloc();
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
            OP_TYPE_STRUCT,
            &[ty_carry_struct, ty_u32, ty_u32],
        );
    }

    // Textures & samplers (Gantry RFC 0005 fixed set 0: binding 0 = sampled images, binding 1 = samplers)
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

    let has_images = !textures.is_empty();
    let has_samplers = !samplers.is_empty();
    if has_images || has_samplers {
        SpvBuilder::emit(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER_NON_UNIFORM]);
        SpvBuilder::emit(&mut b.caps, OP_CAPABILITY, &[CAP_RUNTIME_DESCRIPTOR_ARRAY]);
    }
    if has_images {
        SpvBuilder::emit(
            &mut b.caps,
            OP_CAPABILITY,
            &[CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM],
        );
    }

    let mut images_arr_var = None;
    let mut ptr_uc_img2d = 0;
    if has_images {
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
    if has_samplers {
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

    // Gantry VkHost PushConstant RootBlock matching RootSignature layout.
    let mut pc_member_types: Vec<u32> = Vec::new();
    let mut pc_member_offsets: Vec<u32> = Vec::new();
    let mut cbv_sources: HashMap<u32, CbvSource> = HashMap::new();
    let mut srv_sources: HashMap<u32, TableSlot> = HashMap::new();
    let mut sampler_sources: HashMap<u32, SamplerSource> = HashMap::new();

    if let Some(rs) = root_sig {
        let mut at_dwords = 0u32;
        for param in &rs.parameters {
            match param {
                RootParamMeta::Constants { dword_count, .. } => {
                    for _ in 0..*dword_count {
                        pc_member_types.push(ty_u32);
                        pc_member_offsets.push(at_dwords * 4);
                        at_dwords += 1;
                    }
                }
                RootParamMeta::Cbv {
                    shader_register, ..
                } => {
                    at_dwords = at_dwords.next_multiple_of(4);
                    let member_idx = pc_member_types.len();
                    pc_member_types.push(ty_v4u32);
                    pc_member_offsets.push(at_dwords * 4);
                    at_dwords += 4;
                    cbv_sources.insert(*shader_register, CbvSource::RootDescriptor { member_idx });
                }
                RootParamMeta::Srv { .. }
                | RootParamMeta::Uav { .. }
                | RootParamMeta::ResourceHeap
                | RootParamMeta::SamplerHeap => {
                    at_dwords = at_dwords.next_multiple_of(4);
                    pc_member_types.push(ty_v4u32);
                    pc_member_offsets.push(at_dwords * 4);
                    at_dwords += 4;
                }
                RootParamMeta::Table {
                    shader_register,
                    ranges,
                    ..
                } => {
                    if !ranges.is_empty() {
                        at_dwords = at_dwords.next_multiple_of(2);
                        let member_idx = pc_member_types.len();
                        pc_member_types.push(ty_v2u32);
                        pc_member_offsets.push(at_dwords * 4);
                        at_dwords += 2;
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
                                let byte_offset =
                                    cumulative_slots.saturating_add(k).saturating_mul(stride);
                                match r.kind {
                                    DescriptorKind::ConstantBufferView => {
                                        cbv_sources.insert(
                                            base_reg + k,
                                            CbvSource::TableSlot {
                                                member_idx,
                                                byte_offset,
                                            },
                                        );
                                    }
                                    DescriptorKind::ShaderResourceView => {
                                        srv_sources.insert(
                                            base_reg + k,
                                            TableSlot {
                                                member_idx,
                                                byte_offset,
                                            },
                                        );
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
                let cb_src = cbv_sources.get(&op.indices[0]).copied().ok_or(
                    ShaderBridgeError::Unsupported(
                        "constant buffer slot not mapped in root signature",
                    ),
                )?;
                fn get_u32_const(
                    b: &mut SpvBuilder,
                    u32_consts: &mut HashMap<u32, u32>,
                    ty_u32: u32,
                    val: u32,
                ) -> u32 {
                    if let Some(&id) = u32_consts.get(&val) {
                        id
                    } else {
                        let id = b.alloc();
                        SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_u32, id, val]);
                        u32_consts.insert(val, id);
                        id
                    }
                }
                let add_u64_offset = |b: &mut SpvBuilder,
                                      base_uvec2: u32,
                                      offset: u32,
                                      off_const: u32|
                 -> u32 {
                    if offset == 0 {
                        return base_uvec2;
                    }
                    let lo = b.alloc();
                    SpvBuilder::emit(
                        &mut b.body,
                        OP_COMPOSITE_EXTRACT,
                        &[ty_u32, lo, base_uvec2, 0],
                    );
                    let hi = b.alloc();
                    SpvBuilder::emit(
                        &mut b.body,
                        OP_COMPOSITE_EXTRACT,
                        &[ty_u32, hi, base_uvec2, 1],
                    );
                    let sum = b.alloc();
                    SpvBuilder::emit(
                        &mut b.body,
                        OP_I_ADD_CARRY,
                        &[ty_carry_struct, sum, lo, off_const],
                    );
                    let new_lo = b.alloc();
                    SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, new_lo, sum, 0]);
                    let carry = b.alloc();
                    SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, carry, sum, 1]);
                    let new_hi = b.alloc();
                    SpvBuilder::emit(&mut b.body, OP_I_ADD, &[ty_u32, new_hi, hi, carry]);
                    let out = b.alloc();
                    SpvBuilder::emit(
                        &mut b.body,
                        OP_COMPOSITE_CONSTRUCT,
                        &[ty_v2u32, out, new_lo, new_hi],
                    );
                    out
                };

                let vsharp = match cb_src {
                    CbvSource::RootDescriptor { member_idx } => {
                        let m_const = get_u32_const(b, u32_consts, ty_u32, member_idx as u32);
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
                    CbvSource::TableSlot {
                        member_idx,
                        byte_offset,
                    } => {
                        let m_const = get_u32_const(b, u32_consts, ty_u32, member_idx as u32);
                        let off_const = get_u32_const(b, u32_consts, ty_u32, byte_offset);
                        let ptr = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_ACCESS_CHAIN,
                            &[ptr_pc_v2u32, ptr, var_pc, m_const],
                        );
                        let base = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_v2u32, base, ptr]);
                        let slot_addr = add_u64_offset(b, base, byte_offset, off_const);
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
                let cb_lo = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_COMPOSITE_EXTRACT,
                    &[ty_u32, cb_lo, vsharp, 0],
                );
                let cb_hi_raw = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_COMPOSITE_EXTRACT,
                    &[ty_u32, cb_hi_raw, vsharp, 1],
                );
                let mask_const = get_u32_const(b, u32_consts, ty_u32, 0xFFFF);
                let cb_hi = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_BITWISE_AND,
                    &[ty_u32, cb_hi, cb_hi_raw, mask_const],
                );
                let cb_base = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[ty_v2u32, cb_base, cb_lo, cb_hi],
                );
                let elem_byte_offset = op.indices[1].saturating_mul(16);
                let elem_off_const = get_u32_const(b, u32_consts, ty_u32, elem_byte_offset);
                let elem_addr = add_u64_offset(b, cb_base, elem_byte_offset, elem_off_const);
                let elem_ptr = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_BITCAST,
                    &[ptr_psb_v4f32, elem_ptr, elem_addr],
                );
                let v = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_LOAD,
                    &[ty_v4f32, v, elem_ptr, MEM_ACCESS_ALIGNED, 16],
                );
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
                let images_var = images_arr_var
                    .ok_or(ShaderBridgeError::Malformed("undeclared texture in sample"))?;
                let samplers_var = samplers_arr_var
                    .ok_or(ShaderBridgeError::Malformed("undeclared sampler in sample"))?;
                let srv_slot = srv_sources.get(&resource.indices[0]).copied().ok_or(
                    ShaderBridgeError::Unsupported("SRV slot not mapped in root signature"),
                )?;
                let samp_src = sampler_sources.get(&sampler.indices[0]).copied().ok_or(
                    ShaderBridgeError::Unsupported("sampler slot not mapped in root signature"),
                )?;

                fn get_u32(
                    b: &mut SpvBuilder,
                    u32_const_cache: &mut HashMap<u32, u32>,
                    ty_u32: u32,
                    val: u32,
                ) -> u32 {
                    if let Some(&id) = u32_const_cache.get(&val) {
                        id
                    } else {
                        let id = b.alloc();
                        SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_u32, id, val]);
                        u32_const_cache.insert(val, id);
                        id
                    }
                }
                let load_slot_from_table = |b: &mut SpvBuilder,
                                            byte_offset: u32,
                                            m_const: u32,
                                            off_const: u32|
                 -> u32 {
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
                        let lo = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, lo, base, 0]);
                        let hi = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, hi, base, 1]);
                        let sum = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_I_ADD_CARRY,
                            &[ty_carry_struct, sum, lo, off_const],
                        );
                        let new_lo = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_COMPOSITE_EXTRACT,
                            &[ty_u32, new_lo, sum, 0],
                        );
                        let carry = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_COMPOSITE_EXTRACT,
                            &[ty_u32, carry, sum, 1],
                        );
                        let new_hi = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_I_ADD, &[ty_u32, new_hi, hi, carry]);
                        let out = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_COMPOSITE_CONSTRUCT,
                            &[ty_v2u32, out, new_lo, new_hi],
                        );
                        out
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
                    slot
                };

                let t_m = get_u32(
                    &mut b,
                    &mut u32_const_cache,
                    ty_u32,
                    srv_slot.member_idx as u32,
                );
                let t_off = get_u32(&mut b, &mut u32_const_cache, ty_u32, srv_slot.byte_offset);
                let t_slot = load_slot_from_table(&mut b, srv_slot.byte_offset, t_m, t_off);
                let (s_m_idx, s_off_val) = match samp_src {
                    SamplerSource::StaticSampler {
                        member_idx,
                        byte_offset,
                    }
                    | SamplerSource::TableSlot {
                        member_idx,
                        byte_offset,
                    } => (member_idx, byte_offset),
                };
                let s_m = get_u32(&mut b, &mut u32_const_cache, ty_u32, s_m_idx as u32);
                let s_off = get_u32(&mut b, &mut u32_const_cache, ty_u32, s_off_val);
                let s_slot = load_slot_from_table(&mut b, s_off_val, s_m, s_off);

                let img_ptr = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_uc_img2d, img_ptr, images_var, t_slot],
                );
                let img = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_img2d, img, img_ptr]);
                SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[img, DEC_NON_UNIFORM]);

                let samp_ptr = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_uc_sampler, samp_ptr, samplers_var, s_slot],
                );
                let samp = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_sampler, samp, samp_ptr]);
                SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[samp, DEC_NON_UNIFORM]);

                let sampled = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_SAMPLED_IMAGE,
                    &[ty_sampled_img, sampled, img, samp],
                );
                SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[sampled, DEC_NON_UNIFORM]);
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
    Ok(b.finish(use_psb64))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gantry_host_api::pipeline::TableRange;

    fn build_sig(entries: &[(&str, u32, u32, u32, u32, u8)]) -> Vec<u8> {
        let count = entries.len();
        let header_size = 8 + count * 24;
        let mut names = Vec::new();
        let mut offs = Vec::new();
        for &(name, ..) in entries {
            offs.push((header_size + names.len()) as u32);
            names.extend_from_slice(name.as_bytes());
            names.push(0);
        }
        let mut out = Vec::with_capacity(header_size + names.len());
        out.extend_from_slice(&(count as u32).to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        for (i, &(_, sem_idx, sys_val, comp_type, reg, mask)) in entries.iter().enumerate() {
            out.extend_from_slice(&offs[i].to_le_bytes());
            out.extend_from_slice(&sem_idx.to_le_bytes());
            out.extend_from_slice(&sys_val.to_le_bytes());
            out.extend_from_slice(&comp_type.to_le_bytes());
            out.extend_from_slice(&reg.to_le_bytes());
            out.extend_from_slice(&[mask, mask, 0, 0]);
        }
        out.extend_from_slice(&names);
        out
    }

    fn build_container(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let header = 32 + chunks.len() * 4;
        let mut body = Vec::new();
        let mut offsets = Vec::new();
        for &(tag, data) in chunks {
            offsets.push((header + body.len()) as u32);
            body.extend_from_slice(tag);
            body.extend_from_slice(&(data.len() as u32).to_le_bytes());
            body.extend_from_slice(data);
        }
        let total = (header + body.len()) as u32;
        let mut out = Vec::with_capacity(total as usize);
        out.extend_from_slice(b"DXBC");
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&total.to_le_bytes());
        out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
        for off in offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        out.extend_from_slice(&body);
        out
    }

    fn build_shex(stage: u32, major: u32, minor: u32, body: &[u32]) -> Vec<u8> {
        let len = (2 + body.len()) as u32;
        let mut words = Vec::with_capacity(len as usize);
        words.push((stage << 16) | (major << 4) | minor);
        words.push(len);
        words.extend_from_slice(body);
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }

    fn sm_inst(op: u32, flags: u32, operands: &[u32]) -> Vec<u32> {
        let len = 1 + operands.len() as u32;
        let mut out = Vec::with_capacity(len as usize);
        out.push(op | flags | (len << 24));
        out.extend_from_slice(operands);
        out
    }

    fn op_mask(kind: u32, mask: u32, idx: u32) -> [u32; 2] {
        [2 | (mask << 4) | (kind << 12) | (1 << 20), idx]
    }

    fn op_swiz(kind: u32, s: [u32; 4], idx: u32) -> [u32; 2] {
        let sw = s[0] | (s[1] << 2) | (s[2] << 4) | (s[3] << 6);
        [2 | (1 << 2) | (sw << 4) | (kind << 12) | (1 << 20), idx]
    }

    fn extract_push_member_offsets(spv: &[u32]) -> Vec<u32> {
        let mut pc_type_id = None;
        let mut i = 5;
        while i < spv.len() {
            let wc = (spv[i] >> 16) as usize;
            let op = spv[i] & 0xFFFF;
            if wc == 0 || i + wc > spv.len() {
                break;
            }
            if op == u32::from(OP_TYPE_POINTER) && wc >= 4 && spv[i + 2] == SC_PUSH_CONSTANT {
                pc_type_id = Some(spv[i + 3]);
                break;
            }
            i += wc;
        }
        let pc_type_id = pc_type_id.expect("expected PushConstant struct pointer type");
        let mut offsets = Vec::new();
        let mut j = 5;
        while j < spv.len() {
            let wc = (spv[j] >> 16) as usize;
            let op = spv[j] & 0xFFFF;
            if wc == 0 || j + wc > spv.len() {
                break;
            }
            if op == u32::from(OP_MEMBER_DECORATE)
                && wc >= 5
                && spv[j + 1] == pc_type_id
                && spv[j + 3] == DEC_OFFSET
            {
                offsets.push(spv[j + 4]);
            }
            j += wc;
        }
        offsets
    }

    #[test]
    fn multi_range_tables_emit_single_uvec2_with_cumulative_byte_offsets() {
        let isgn = build_sig(&[
            ("SV_Position", 0, 1, 3, 0, 0xF),
            ("TEXCOORD", 0, 0, 3, 1, 0x3),
        ]);
        let osgn = build_sig(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
        let samp_tok =
            |slot: u32| -> [u32; 2] { [2 | (1 << 2) | (0xE4 << 4) | (6 << 12) | (1 << 20), slot] };
        let res_tok =
            |slot: u32| -> [u32; 2] { [2 | (1 << 2) | (0xE4 << 4) | (7 << 12) | (1 << 20), slot] };
        let mut body = Vec::new();
        body.extend(sm_inst(0x5A, 0, &samp_tok(3)));
        body.extend(sm_inst(
            0x58,
            2 << 11,
            &[res_tok(0)[0], res_tok(0)[1], 0x5555],
        ));
        body.extend(sm_inst(0x62, 2 << 11, &op_mask(1, 0x3, 1)));
        body.extend(sm_inst(0x65, 0, &op_mask(2, 0xF, 0)));
        body.extend(sm_inst(
            0x45,
            0,
            &[
                op_mask(2, 0xF, 0)[0],
                op_mask(2, 0xF, 0)[1],
                op_swiz(1, [0, 1, 2, 3], 1)[0],
                op_swiz(1, [0, 1, 2, 3], 1)[1],
                res_tok(0)[0],
                res_tok(0)[1],
                samp_tok(3)[0],
                samp_tok(3)[1],
            ],
        ));
        body.extend(sm_inst(0x3E, 0, &[]));
        let dxbc = build_container(&[
            (b"ISGN", &isgn),
            (b"OSGN", &osgn),
            (b"SHEX", &build_shex(0, 5, 0, &body)),
        ]);

        // Table 0: [CBV:1, UAV:1, SRV:1] -> 1 uvec2 @ offset 0; SRV t0 is at slot 2 -> byte 64.
        // Table 1: [Sampler:2, Sampler:2] -> 1 uvec2 @ offset 8; Sampler s3 is at slot 3 -> byte 48.
        let rs = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![
                        TableRange::new(DescriptorKind::ConstantBufferView, 1),
                        TableRange::new(DescriptorKind::UnorderedAccessView, 1),
                        TableRange::new(DescriptorKind::ShaderResourceView, 1),
                    ],
                },
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![
                        TableRange::new(DescriptorKind::Sampler, 2),
                        TableRange::new(DescriptorKind::Sampler, 2),
                    ],
                },
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 2,
                    ranges: Vec::new(),
                },
            ],
            static_samplers: Vec::new(),
        };
        let spv = compile_dxbc_to_spirv_with_root(&dxbc, ShaderStage::Fragment, Some(&rs))
            .expect("compile multi-range PS");
        assert_eq!(extract_push_member_offsets(&spv), vec![0, 8]);
        let has_const_64 = spv.windows(4).any(|w| (w[0] & 0xFFFF) == 43 && w[3] == 64);
        let has_const_48 = spv.windows(4).any(|w| (w[0] & 0xFFFF) == 43 && w[3] == 48);
        assert!(has_const_64, "expected 64-byte cumulative offset for t0");
        assert!(has_const_48, "expected 48-byte cumulative offset for s3");
    }

    fn make_psv0_mesh(
        info_size: usize,
        group_shared: u32,
        max_verts: u16,
        max_prims: u16,
        stage: u8,
        topology: u8,
        threads: [u32; 3],
    ) -> Vec<u8> {
        let mut buf = vec![0u8; 4 + info_size];
        buf[0..4].copy_from_slice(&(info_size as u32).to_le_bytes());
        if info_size >= 16 {
            buf[4..8].copy_from_slice(&group_shared.to_le_bytes());
            buf[16..18].copy_from_slice(&max_verts.to_le_bytes());
            buf[18..20].copy_from_slice(&max_prims.to_le_bytes());
        }
        if info_size >= 36 {
            buf[4 + 0x18] = stage;
            buf[4 + 0x1A] = 1;
            buf[4 + 0x1B] = topology;
        }
        if info_size >= 48 {
            buf[4 + 0x24..4 + 0x28].copy_from_slice(&threads[0].to_le_bytes());
            buf[4 + 0x28..4 + 0x2C].copy_from_slice(&threads[1].to_le_bytes());
            buf[4 + 0x2C..4 + 0x30].copy_from_slice(&threads[2].to_le_bytes());
        }
        buf
    }

    #[test]
    fn parse_dxbc_psv0_mesh_info_valid_and_fail_closed_cases() {
        let tri = make_psv0_mesh(48, 256, 64, 32, 13, 2, [32, 1, 1]);
        let info = parse_dxbc_psv0_mesh_info(&tri).expect("valid triangle PSV0");
        assert_eq!(info.group_shared_bytes_used, 256);
        assert_eq!(info.max_output_vertices, 64);
        assert_eq!(info.max_output_primitives, 32);
        assert_eq!(info.sig_prim_vectors, 1);
        assert_eq!(info.topology, gfx10_spv::spirv::MeshTopology::Triangles);
        assert_eq!(info.group_size, 32);

        let line = make_psv0_mesh(52, 0, 128, 64, 13, 1, [8, 4, 2]);
        let info_l = parse_dxbc_psv0_mesh_info(&line).expect("valid line PSV0");
        assert_eq!(info_l.topology, gfx10_spv::spirv::MeshTopology::Lines);
        assert_eq!(info_l.group_size, 64);

        // Truncated header / runtime info / v0 / v1.
        assert!(parse_dxbc_psv0_mesh_info(&[0u8; 2]).is_err());
        assert!(parse_dxbc_psv0_mesh_info(&tri[..20]).is_err());
        let v0_only = make_psv0_mesh(24, 0, 3, 1, 13, 2, [1, 1, 1]);
        assert!(parse_dxbc_psv0_mesh_info(&v0_only).is_err());
        let v1_only = make_psv0_mesh(36, 0, 3, 1, 13, 2, [1, 1, 1]);
        assert!(parse_dxbc_psv0_mesh_info(&v1_only).is_err());

        // Wrong stage.
        let wrong_stage = make_psv0_mesh(48, 0, 3, 1, 1, 2, [1, 1, 1]);
        assert!(parse_dxbc_psv0_mesh_info(&wrong_stage).is_err());

        // Unsupported/undefined topologies (0 = undefined, 3 = LastEntry sentinel).
        let undef_topo = make_psv0_mesh(48, 0, 3, 1, 13, 0, [1, 1, 1]);
        assert!(matches!(
            parse_dxbc_psv0_mesh_info(&undef_topo),
            Err(ShaderBridgeError::Unsupported(_))
        ));
        let pts_topo = make_psv0_mesh(48, 0, 3, 1, 13, 3, [1, 1, 1]);
        assert!(matches!(
            parse_dxbc_psv0_mesh_info(&pts_topo),
            Err(ShaderBridgeError::Unsupported(_))
        ));

        // Out-of-range vertex/primitive/threadgroup counts and multiplication overflow.
        for (mv, mp, th) in [
            (0, 1, [1, 1, 1]),
            (257, 1, [1, 1, 1]),
            (3, 0, [1, 1, 1]),
            (3, 257, [1, 1, 1]),
            (3, 1, [0, 1, 1]),
            (3, 1, [257, 1, 1]),
            (3, 1, [16, 17, 1]),
            (3, 1, [u32::MAX, 2, 1]),
        ] {
            let bad = make_psv0_mesh(48, 0, mv, mp, 13, 2, th);
            assert!(
                parse_dxbc_psv0_mesh_info(&bad).is_err(),
                "expected reject for mv={mv} mp={mp} th={th:?}"
            );
        }

        // Container capture of PSV0 chunk.
        let mut container_bytes = Vec::new();
        container_bytes.extend_from_slice(b"DXBC");
        container_bytes.extend_from_slice(&[0u8; 20]);
        let chunk_off = 32 + 4;
        let total = chunk_off + 8 + tri.len();
        container_bytes.extend_from_slice(&(total as u32).to_le_bytes());
        container_bytes.extend_from_slice(&1u32.to_le_bytes());
        container_bytes.extend_from_slice(&(chunk_off as u32).to_le_bytes());
        container_bytes.extend_from_slice(b"PSV0");
        container_bytes.extend_from_slice(&(tri.len() as u32).to_le_bytes());
        container_bytes.extend_from_slice(&tri);
        let parsed = parse_dxbc_container(&container_bytes).expect("parse DXBC with PSV0");
        assert_eq!(parsed.psv0_bytes, Some(tri.as_slice()));
    }
}
