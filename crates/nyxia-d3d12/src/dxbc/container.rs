use crate::shader::ShaderBridgeError;

use super::consts::DXBC_MAGIC;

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
