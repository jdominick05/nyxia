//! Clean-room offline DXIL compatibility scanner and streaming DXBC container carver.
//!
//! This module is pure Rust with zero serialization dependencies (`serde`-free).
//! JSON rendering, filesystem/archive traversal, and optional `spirv-val` execution
//! live in `nyxia-app`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io;

use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::pipeline::TableRange;

use crate::dxbc::parse_dxbc_container;
use crate::dxil::{
    DxilAuditIssue, DxilResourceBinding, collect_dxil_ir_audit_with_desync,
    compile_dxil_to_spirv_with_container, is_supported_dxop, parse_dxil_bitcode_for_audit,
    parse_dxil_program_header_raw,
};
use crate::root_sig::{NyrsRootSignature, RootParamMeta};
use crate::shader::ShaderBridgeError;

/// Schema version for [`DxilScanSummary`].
pub const DXIL_SCAN_SCHEMA_VERSION: u32 = 1;

/// Streaming read chunk size (4 MiB).
pub const SCAN_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Size of the fixed DXBC container header in bytes.
pub const DXBC_HEADER_BYTES: usize = 32;

/// Trailing overlap carried across chunk boundaries so straddling headers stay contiguous.
pub const SCAN_OVERLAP_BYTES: usize = DXBC_HEADER_BYTES - 1;

/// Hard upper bound on a single carved DXBC container (64 MiB).
pub const MAX_DXBC_CONTAINER_BYTES: usize = 64 * 1024 * 1024;

/// Hard upper bound on chunk entries in a carved DXBC container.
pub const MAX_DXBC_CHUNKS: usize = 1024;

/// Maximum binding range count expanded into a synthesized fallback root signature.
pub const MAX_SYNTH_TABLE_COUNT: u32 = 256;

/// Maximum number of entries retained in [`DxilScanSummary::top_blockers`].
pub const MAX_TOP_BLOCKERS: usize = 50;

/// Sentinel 4-byte bitcode payload (`b"NOBC"`, little-endian `0x43424F4E`)
/// present in stripped DXIL containers instead of LLVM `BC\xC0\xDE`.
pub const DXIL_NOBC_MAGIC: [u8; 4] = *b"NOBC";

/// Returns `true` if `opcode` is handled by Nyxia's DXIL → SPIR-V translator.
#[must_use]
pub fn is_supported_dxil_opcode(opcode: u32) -> bool {
    is_supported_dxop(opcode)
}

/// Clean-room canonical DXIL opcode name table sourced from the public DXIL specification.
/// Returns `"unknown"` for unrecognized opcode numbers; callers format both ID and name.
#[must_use]
pub fn dxil_op_name(opcode: u32) -> &'static str {
    match opcode {
        // Temporary / I/O
        0 => "tempRegLoad",
        1 => "tempRegStore",
        2 => "minPrecXRegLoad",
        3 => "minPrecXRegStore",
        4 => "loadInput",
        5 => "storeOutput",
        // Unary math
        6 => "fAbs",
        7 => "saturate",
        8 => "isNaN",
        9 => "isInf",
        10 => "isFinite",
        11 => "isNormal",
        12 => "cos",
        13 => "sin",
        14 => "tan",
        15 => "acos",
        16 => "asin",
        17 => "atan",
        18 => "hcos",
        19 => "hsin",
        20 => "htan",
        21 => "exp",
        22 => "frc",
        23 => "log",
        24 => "sqrt",
        25 => "rsqrt",
        26 => "roundNe",
        27 => "floor",
        28 => "ceil",
        29 => "roundZ",
        30 => "bfrev",
        31 => "countbits",
        32 => "firstbitLo",
        33 => "firstbitHi",
        34 => "firstbitSHi",
        // Binary / ternary math
        35 => "fMax",
        36 => "fMin",
        37 => "iMax",
        38 => "iMin",
        39 => "uMax",
        40 => "uMin",
        41 => "iMul",
        42 => "uMul",
        43 => "uDiv",
        44 => "uAddc",
        45 => "uSubb",
        46 => "fMad",
        47 => "fma",
        48 => "iMad",
        49 => "uMad",
        50 => "msad",
        51 => "ibfe",
        52 => "ubfe",
        53 => "bfi",
        54 => "dot2",
        55 => "dot3",
        56 => "dot4",
        // Resources / textures / buffers
        57 => "createHandle",
        58 => "cbufferLoad",
        59 => "cbufferLoadLegacy",
        60 => "sample",
        61 => "sampleBias",
        62 => "sampleLevel",
        63 => "sampleGrad",
        64 => "sampleCmp",
        65 => "sampleCmpLevelZero",
        66 => "textureLoad",
        67 => "textureStore",
        68 => "bufferLoad",
        69 => "bufferStore",
        70 => "bufferUpdateCounter",
        71 => "checkAccessFullyMapped",
        72 => "getDimensions",
        73 => "textureGather",
        74 => "textureGatherCmp",
        75 => "texture2DMSGetSamplePosition",
        76 => "renderTargetGetSamplePosition",
        77 => "renderTargetGetSampleCount",
        78 => "atomicBinOp",
        79 => "atomicCompareExchange",
        80 => "barrier",
        81 => "calculateLOD",
        82 => "discard",
        // Derivatives
        83 => "derivCoarseX",
        84 => "derivCoarseY",
        85 => "derivFineX",
        86 => "derivFineY",
        // Interpolation / pixel / system values
        87 => "evalSnapped",
        88 => "evalSampleIndex",
        89 => "evalCentroid",
        90 => "sampleIndex",
        91 => "coverage",
        92 => "innerCoverage",
        93 => "threadId",
        94 => "groupId",
        95 => "threadIdInGroup",
        96 => "flattenedThreadIdInGroup",
        // Geometry / tessellation
        97 => "emitStream",
        98 => "cutStream",
        99 => "emitThenCutStream",
        100 => "gsInstanceID",
        101 => "makeDouble",
        102 => "splitDouble",
        103 => "loadOutputControlPoint",
        104 => "loadPatchConstant",
        105 => "domainLocation",
        106 => "storePatchConstant",
        107 => "outputControlPointID",
        108 => "primitiveID",
        109 => "cycleCounterLegacy",
        // Wave / subgroup
        110 => "waveIsFirstLane",
        111 => "waveGetLaneIndex",
        112 => "waveGetLaneCount",
        113 => "waveActiveAnyTrue",
        114 => "waveActiveAllTrue",
        115 => "waveActiveAllEqual",
        116 => "waveActiveBallot",
        117 => "waveReadLaneAt",
        118 => "waveReadLaneFirst",
        119 => "waveActiveOp",
        120 => "waveActiveBit",
        121 => "wavePrefixOp",
        122 => "quadReadLaneAt",
        123 => "quadOp",
        124 => "bitcastI16toF16",
        125 => "bitcastF16toI16",
        126 => "bitcastI32toF32",
        127 => "bitcastF32toI32",
        128 => "bitcastI64toF64",
        129 => "bitcastF64toI64",
        130 => "legacyF32ToF16",
        131 => "legacyF16ToF32",
        132 => "legacyDoubleToFloat",
        133 => "legacyDoubleToSInt32",
        134 => "legacyDoubleToUInt32",
        135 => "waveAllBitCount",
        136 => "wavePrefixBitCount",
        137 => "attributeAtVertex",
        138 => "viewID",
        // Raw buffer / raytracing / misc
        139 => "rawBufferLoad",
        140 => "rawBufferStore",
        141 => "instanceID",
        142 => "instanceIndex",
        143 => "hitKind",
        144 => "rayFlags",
        145 => "dispatchRaysIndex",
        146 => "dispatchRaysDimensions",
        147 => "worldRayOrigin",
        148 => "worldRayDirection",
        149 => "objectRayOrigin",
        150 => "objectRayDirection",
        151 => "objectToWorld",
        152 => "worldToObject",
        153 => "rayTMin",
        154 => "rayTCurrent",
        155 => "ignoreHit",
        156 => "acceptHitAndEndSearch",
        157 => "traceRay",
        158 => "reportHit",
        159 => "callShader",
        160 => "createHandleForLib",
        161 => "primitiveIndex",
        162 => "dot2AddHalf",
        163 => "dot4AddI8Packed",
        164 => "dot4AddU8Packed",
        165 => "waveMatch",
        166 => "waveMultiPrefixOp",
        167 => "waveMultiPrefixBitCount",
        // Mesh / amplification / shading rate / ray query
        168 => "setMeshOutputCounts",
        169 => "emitIndices",
        170 => "getMeshPayload",
        171 => "storeVertexOutput",
        172 => "storePrimitiveOutput",
        173 => "dispatchMesh",
        174 => "writeSamplerFeedback",
        175 => "writeSamplerFeedbackBias",
        176 => "writeSamplerFeedbackLevel",
        177 => "writeSamplerFeedbackGrad",
        178 => "allocateRayQuery",
        179 => "rayQueryTraceRayInline",
        180 => "rayQueryProceed",
        181 => "rayQueryAbort",
        182 => "rayQueryCommitNonOpaqueTriangleHit",
        183 => "rayQueryCommitProceduralPrimitiveHit",
        184 => "rayQueryCommittedStatus",
        185 => "rayQueryCandidateType",
        186 => "rayQueryCandidateObjectToWorld3x4",
        216 => "annotateHandle",
        217 => "createHandleFromBinding",
        218 => "createHandleFromHeap",
        219 => "unpack4x8",
        220 => "pack4x8",
        244 => "barrierByMemoryType",
        245 => "barrierByMemoryHandle",
        246 => "barrierByNodeRecordHandle",
        _ => "unknown",
    }
}

/// Returns `true` if `kind` is a shader kind supported by Nyxia's DXIL runtime.
#[must_use]
pub const fn dxil_shader_kind_supported(kind: u16) -> bool {
    matches!(kind, 0 | 1 | 5)
}

/// Returns the canonical short name for a DXIL program shader kind.
#[must_use]
pub fn dxil_shader_kind_name(kind: u16) -> String {
    match kind {
        0 => "PS".to_string(),
        1 => "VS".to_string(),
        2 => "GS".to_string(),
        3 => "HS".to_string(),
        4 => "DS".to_string(),
        5 => "CS".to_string(),
        6 => "Lib".to_string(),
        7 => "RayGen".to_string(),
        8 => "Intersection".to_string(),
        9 => "AnyHit".to_string(),
        10 => "ClosestHit".to_string(),
        11 => "Miss".to_string(),
        12 => "Callable".to_string(),
        13 => "MS".to_string(),
        14 => "AS".to_string(),
        15 => "Node".to_string(),
        other => format!("Unknown({other})"),
    }
}

/// Canonical LLVM 3.7 bitcode record name for audit diagnostics.
#[must_use]
pub fn llvm_record_name(code: u64, is_module: bool, is_const: bool) -> &'static str {
    if is_module {
        return match code {
            10 => "MODULE_CODE_PURGEVALS",
            _ => "MODULE_CODE_UNKNOWN",
        };
    }
    if is_const {
        return match code {
            5 => "CST_CODE_WIDE_INTEGER",
            _ => "CST_CODE_UNKNOWN",
        };
    }
    match code {
        4 => "FUNC_CODE_INST_GEP_OLD",
        5 => "FUNC_CODE_INST_SELECT",
        6 => "FUNC_CODE_INST_EXTRACTELT",
        7 => "FUNC_CODE_INST_INSERTELT",
        8 => "FUNC_CODE_INST_SHUFFLEVEC",
        9 => "FUNC_CODE_INST_CMP",
        12 => "FUNC_CODE_INST_SWITCH",
        13 => "FUNC_CODE_INST_INVOKE",
        19 => "FUNC_CODE_INST_ALLOCA",
        23 => "FUNC_CODE_INST_VAARG",
        26 => "FUNC_CODE_INST_EXTRACTVAL",
        27 => "FUNC_CODE_INST_INSERTVAL",
        30 => "FUNC_CODE_INST_INBOUNDS_GEP_OLD",
        31 => "FUNC_CODE_INST_INDIRECTBR",
        36 => "FUNC_CODE_INST_FENCE",
        37 => "FUNC_CODE_INST_CMPXCHG_OLD",
        38 => "FUNC_CODE_INST_ATOMICRMW",
        39 => "FUNC_CODE_INST_RESUME",
        40 => "FUNC_CODE_INST_LANDINGPAD_OLD",
        41 => "FUNC_CODE_INST_LOADATOMIC",
        42 => "FUNC_CODE_INST_STOREATOMIC_OLD",
        45 => "FUNC_CODE_INST_STOREATOMIC",
        46 => "FUNC_CODE_INST_CMPXCHG",
        47 => "FUNC_CODE_INST_LANDINGPAD",
        _ => "FUNC_CODE_UNKNOWN",
    }
}

/// Thread-safe positional byte source shared by files, memory slices, and `.szvd` entries.
pub trait PositionalRead {
    /// Total byte length of the source.
    fn len(&self) -> u64;

    /// Returns `true` if the source contains zero bytes.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Read up to `buf.len()` bytes starting at `offset`.
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize>;
}

impl PositionalRead for &[u8] {
    fn len(&self) -> u64 {
        <[u8]>::len(self) as u64
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        if offset >= <[u8]>::len(self) as u64 || buf.is_empty() {
            return Ok(0);
        }
        let start = offset as usize;
        let avail = <[u8]>::len(self) - start;
        let n = avail.min(buf.len());
        buf[..n].copy_from_slice(&self[start..start + n]);
        Ok(n)
    }
}

impl PositionalRead for std::fs::File {
    fn len(&self) -> u64 {
        self.metadata().map_or(0, |m| m.len())
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        pread_some(self, offset, buf)
    }
}

#[cfg(windows)]
fn pread_some(file: &std::fs::File, mut offset: u64, mut buf: &mut [u8]) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    let mut total = 0usize;
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => break,
            Ok(n) => {
                total += n;
                offset = offset.saturating_add(n as u64);
                buf = &mut buf[n..];
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

#[cfg(unix)]
fn pread_some(file: &std::fs::File, mut offset: u64, mut buf: &mut [u8]) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    let mut total = 0usize;
    while !buf.is_empty() {
        match FileExt::read_at(file, buf, offset) {
            Ok(0) => break,
            Ok(n) => {
                total += n;
                offset = offset.saturating_add(n as u64);
                buf = &mut buf[n..];
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

#[cfg(not(any(windows, unix)))]
fn pread_some(_file: &std::fs::File, _offset: u64, _buf: &mut [u8]) -> io::Result<usize> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "positional file read unsupported on this platform",
    ))
}

fn read_exact_positional(
    reader: &dyn PositionalRead,
    mut offset: u64,
    mut dst: &mut [u8],
) -> io::Result<bool> {
    while !dst.is_empty() {
        let n = reader.read_at(offset, dst)?;
        if n == 0 {
            return Ok(false);
        }
        offset = offset.saturating_add(n as u64);
        dst = &mut dst[n..];
    }
    Ok(true)
}

/// Find the first `"DXBC"` magic whose start offset lies in `[start, end_exclusive)`
/// while reading all 4 magic bytes from the full `window` slice.
fn find_dxbc_magic_starting_before(
    window: &[u8],
    start: usize,
    end_exclusive: usize,
) -> Option<usize> {
    let max_start = end_exclusive.min(window.len().saturating_sub(3));
    let mut i = start;
    while i < max_start {
        if window[i] == b'D'
            && window[i + 1] == b'X'
            && window[i + 2] == b'B'
            && window[i + 3] == b'C'
        {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// O(1) pre-validation of the chunk offset table and chunk 0 header before
/// allocating/reading up to `total_size` (64 MiB) for a candidate DXBC container.
fn prevalidate_dxbc_table_remote(
    reader: &dyn PositionalRead,
    abs_off: u64,
    total_size: usize,
    chunk_count: usize,
    scratch: &mut Vec<u8>,
) -> io::Result<bool> {
    let Some(table_len) = chunk_count
        .checked_mul(4)
        .and_then(|n| DXBC_HEADER_BYTES.checked_add(n))
    else {
        return Ok(false);
    };
    if table_len > total_size {
        return Ok(false);
    }
    scratch.resize(table_len, 0);
    if !read_exact_positional(reader, abs_off, &mut scratch[..table_len])? {
        return Ok(false);
    }
    let mut first_off: Option<usize> = None;
    for i in 0..chunk_count {
        let off_pos = DXBC_HEADER_BYTES + i * 4;
        let offset = u32::from_le_bytes([
            scratch[off_pos],
            scratch[off_pos + 1],
            scratch[off_pos + 2],
            scratch[off_pos + 3],
        ]) as usize;
        if offset < table_len {
            return Ok(false);
        }
        let Some(hdr_end) = offset.checked_add(8) else {
            return Ok(false);
        };
        if hdr_end > total_size {
            return Ok(false);
        }
        if first_off.is_none() {
            first_off = Some(offset);
        }
    }
    if let Some(off0) = first_off {
        let mut hdr = [0u8; 8];
        if !read_exact_positional(reader, abs_off.saturating_add(off0 as u64), &mut hdr)? {
            return Ok(false);
        }
        if !hdr[0..4].iter().all(|&b| (0x20..=0x7E).contains(&b)) {
            return Ok(false);
        }
        let size0 = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let Some(payload_end) = off0.checked_add(8).and_then(|e| e.checked_add(size0)) else {
            return Ok(false);
        };
        if payload_end > total_size {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Strictly validate a 32-byte DXBC header before allocating/reading the container body.
/// Returns `Some((total_size, chunk_count))` on success.
#[must_use]
pub fn validate_dxbc_header_strict(header: &[u8], remaining: u64) -> Option<(usize, usize)> {
    if header.len() < DXBC_HEADER_BYTES || &header[0..4] != b"DXBC" {
        return None;
    }
    let total_size = u32::from_le_bytes([header[24], header[25], header[26], header[27]]) as usize;
    let chunk_count = u32::from_le_bytes([header[28], header[29], header[30], header[31]]) as usize;
    if !(DXBC_HEADER_BYTES..=MAX_DXBC_CONTAINER_BYTES).contains(&total_size) {
        return None;
    }
    if (total_size as u64) > remaining {
        return None;
    }
    if chunk_count > MAX_DXBC_CHUNKS {
        return None;
    }
    let table_end = DXBC_HEADER_BYTES.checked_add(chunk_count.checked_mul(4)?)?;
    if table_end > total_size {
        return None;
    }
    Some((total_size, chunk_count))
}

/// Strictly validate a DXBC chunk offset table and every chunk header/payload bound.
#[must_use]
pub fn validate_dxbc_chunk_table_strict(bytes: &[u8], chunk_count: usize) -> bool {
    let total_size = bytes.len();
    let Some(table_end) = chunk_count
        .checked_mul(4)
        .and_then(|n| DXBC_HEADER_BYTES.checked_add(n))
    else {
        return false;
    };
    if table_end > total_size {
        return false;
    }
    for i in 0..chunk_count {
        let off_pos = DXBC_HEADER_BYTES + i * 4;
        let offset = u32::from_le_bytes([
            bytes[off_pos],
            bytes[off_pos + 1],
            bytes[off_pos + 2],
            bytes[off_pos + 3],
        ]) as usize;
        if offset < table_end {
            return false;
        }
        let Some(hdr_end) = offset.checked_add(8) else {
            return false;
        };
        if hdr_end > total_size {
            return false;
        }
        if !bytes[offset..offset + 4]
            .iter()
            .all(|&b| (0x20..=0x7E).contains(&b))
        {
            return false;
        }
        let size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let Some(payload_end) = hdr_end.checked_add(size) else {
            return false;
        };
        if payload_end > total_size {
            return false;
        }
    }
    true
}

/// Synthesize a deterministic fallback [`NyrsRootSignature`] from `dx.resources`
/// and report any compatibility incompatibilities.
///
/// Returns `(root_signature, issues, blocked_compile)` where `blocked_compile` is
/// `true` if an unbounded or oversized range prevented safe compilation.
#[must_use]
pub fn synthesize_root_signature(
    resources: &[DxilResourceBinding],
    uses_resource_heap: bool,
    uses_sampler_heap: bool,
) -> (NyrsRootSignature, Vec<&'static str>, bool) {
    let mut sorted = resources.to_vec();
    sorted.sort_by_key(|r| (r.class, r.space, r.register, r.range_id));

    let mut issues: Vec<&'static str> = Vec::new();
    let mut blocked_compile = false;
    let mut rs = NyrsRootSignature::default();

    let mut saw_unknown_class = false;
    let mut saw_unbounded = false;
    let mut saw_space_collision = false;
    let mut saw_overlap = false;

    // Track accepted bounded ranges per class for collision/overlap detection.
    // Tuple: (space, start_reg, end_reg_exclusive).
    let mut ranges_by_class: [Vec<(u32, u64, u64)>; 4] = Default::default();

    for r in &sorted {
        if r.class > 3 {
            saw_unknown_class = true;
            continue;
        }
        if r.count == 0 || r.count == u32::MAX || r.count > MAX_SYNTH_TABLE_COUNT {
            saw_unbounded = true;
            blocked_compile = true;
            continue;
        }
        let start = u64::from(r.register);
        let end = start.saturating_add(u64::from(r.count));

        let existing = &ranges_by_class[r.class as usize];
        for &(ex_space, ex_start, ex_end) in existing {
            let reg_overlaps = start < ex_end && ex_start < end;
            if !reg_overlaps {
                continue;
            }
            if ex_space == r.space {
                saw_overlap = true;
            } else if matches!(r.class, 0 | 1 | 3) {
                saw_space_collision = true;
            }
        }
        ranges_by_class[r.class as usize].push((r.space, start, end));

        let kind = match r.class {
            0 => DescriptorKind::ShaderResourceView,
            1 => DescriptorKind::UnorderedAccessView,
            2 => DescriptorKind::ConstantBufferView,
            _ => DescriptorKind::Sampler,
        };
        rs.parameters.push(RootParamMeta::Table {
            shader_register: r.register,
            register_space: r.space,
            ranges: vec![TableRange {
                kind,
                count: r.count,
            }],
        });
    }

    if uses_resource_heap {
        rs.parameters.push(RootParamMeta::ResourceHeap);
    }
    if uses_sampler_heap {
        rs.parameters.push(RootParamMeta::SamplerHeap);
    }

    let push_bytes = compute_root_push_constant_bytes(&rs);
    if push_bytes > 128 {
        issues.push("root_block_exceeds_128b");
    }
    if saw_unknown_class {
        issues.push("unknown_resource_class");
    }
    if saw_unbounded {
        issues.push("unbounded_or_oversized_range");
    }
    if saw_space_collision {
        issues.push("register_space_collision");
    }
    if saw_overlap {
        issues.push("overlapping_binding_range");
    }
    issues.sort_unstable();
    issues.dedup();

    (rs, issues, blocked_compile)
}

fn compute_root_push_constant_bytes(rs: &NyrsRootSignature) -> u32 {
    let mut at_dwords = 0u32;
    for param in &rs.parameters {
        match param {
            RootParamMeta::Constants { dword_count, .. } => {
                at_dwords = at_dwords.saturating_add(*dword_count);
            }
            RootParamMeta::Cbv { .. }
            | RootParamMeta::Srv { .. }
            | RootParamMeta::Uav { .. }
            | RootParamMeta::ResourceHeap
            | RootParamMeta::SamplerHeap => {
                at_dwords = at_dwords.next_multiple_of(4).saturating_add(4);
            }
            RootParamMeta::Table { ranges, .. } => {
                at_dwords = at_dwords.next_multiple_of(2);
                at_dwords = at_dwords.saturating_add((ranges.len() as u32).saturating_mul(2));
            }
        }
    }
    if !rs.static_samplers.is_empty() {
        at_dwords = at_dwords.next_multiple_of(2).saturating_add(2);
    }
    at_dwords.saturating_mul(4)
}

fn sanitize_emit_error(err: &ShaderBridgeError) -> &'static str {
    match err {
        ShaderBridgeError::Malformed(msg)
        | ShaderBridgeError::Unsupported(msg)
        | ShaderBridgeError::UnsupportedDxil(msg) => msg,
        ShaderBridgeError::Gfx10Spv(_) => "gfx10_spv_error",
    }
}

/// Unique vs total occurrence counts for a single blocker entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CountPair {
    /// Number of distinct containers (by BLAKE3 digest) exhibiting this entry.
    pub unique: u64,
    /// Total container occurrences (including duplicates) exhibiting this entry.
    pub total: u64,
}

/// Counts of container classifications.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContainerKindCounts {
    /// Containers containing a `DXIL` chunk (SM 6.x).
    pub dxil: u64,
    /// Containers containing `SHEX`/`SHDR` (SM 4/5) without `DXIL`.
    pub dxbc_sm45: u64,
    /// Containers without a shader code chunk.
    pub no_shader_chunk: u64,
}

/// Counts of compile attempts / outcomes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompileOutcomeCounts {
    /// Compiled cleanly to SPIR-V 1.6.
    pub compiled_ok: u64,
    /// Compilation returned an error.
    pub compiled_failed: u64,
    /// Structural bitcode framing error (`ShaderBridgeError::Malformed`).
    pub malformed_bitcode: u64,
    /// Skipped compile because shader kind is unsupported (still audited statically).
    pub skipped_unsupported_header: u64,
    /// Skipped compile because fallback root signature had unbounded/oversized ranges.
    pub skipped_root_sig_blocked: u64,
    /// Skipped compile because DXIL bitcode payload is stripped (`b"NOBC"`).
    pub stripped_nobc: u64,
    /// Subset of `stripped_nobc` whose parent DXBC container also contains a `PRIV` chunk.
    pub stripped_nobc_with_priv: u64,
    /// Skipped compile because container was non-DXIL.
    pub skipped_non_dxil: u64,
}

/// Summary entry for a shader model `(kind, major, minor)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderModelCount {
    /// Canonical short name (`PS`, `VS`, `CS`, `GS`, `HS`, `DS`, `Lib`, `MS`, `AS`, etc.).
    pub kind: String,
    /// Shader model major version.
    pub major: u8,
    /// Shader model minor version.
    pub minor: u8,
    /// Whether Nyxia's DXIL runtime supports this shader kind.
    pub supported: bool,
    /// Unique container count.
    pub unique: u64,
    /// Total container occurrence count.
    pub total: u64,
}

/// Summary entry for an unsupported `dx.op.*` opcode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DxopCount {
    /// Numeric DXIL opcode (`u32::MAX` when dynamic or missing).
    pub opcode: u32,
    /// Canonical opcode name (or `"dynamic_or_missing"` / `"unknown"`).
    pub name: String,
    /// Unique container count.
    pub unique: u64,
    /// Total container occurrence count.
    pub total: u64,
}

/// Summary entry for an unsupported `dx.op.*` variant/constraint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DxopVariantCount {
    /// Numeric DXIL opcode.
    pub opcode: u32,
    /// Canonical opcode name.
    pub name: String,
    /// Sanitized constraint detail key.
    pub detail: String,
    /// Unique container count.
    pub unique: u64,
    /// Total container occurrence count.
    pub total: u64,
}

/// Summary entry for an unsupported LLVM bitcode record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LlvmRecordCount {
    /// LLVM bitcode record code.
    pub record_code: u64,
    /// Canonical record name.
    pub name: String,
    /// Unique container count.
    pub unique: u64,
    /// Total container occurrence count.
    pub total: u64,
}

/// Summary entry keyed by a single static string.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyCount {
    /// Canonical diagnostic key.
    pub key: String,
    /// Unique container count.
    pub unique: u64,
    /// Total container occurrence count.
    pub total: u64,
}

/// Summary entry for an unsupported intrinsic / external symbol / call issue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntrinsicCount {
    /// Declared symbol name (or `<unnamed>`).
    pub symbol: String,
    /// Issue kind (`external_bodyless`, `aliased`, `indirect`, etc.).
    pub kind: String,
    /// Unique container count.
    pub unique: u64,
    /// Total container occurrence count.
    pub total: u64,
}

/// Summary entry keyed by a canonical `reason` string.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReasonCount {
    /// Canonical reason key.
    pub reason: String,
    /// Unique container count.
    pub unique: u64,
    /// Total container occurrence count.
    pub total: u64,
}

/// Merged blocker entry for `top_blockers`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TopBlockerEntry {
    /// Category slug (`dxil_op`, `llvm_record`, `control_flow`, etc.).
    pub category: String,
    /// Formatted blocker key.
    pub key: String,
    /// Unique container count.
    pub unique: u64,
    /// Total container occurrence count.
    pub total: u64,
}

/// Optional `spirv-val` validation summary.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpirvValSummary {
    /// Whether `--spirv-val` was requested.
    pub requested: bool,
    /// Whether `spirv-val` was found on `PATH`.
    pub available: bool,
    /// Unique compiled shaders that passed `spirv-val`.
    pub passed_unique: u64,
    /// Unique compiled shaders that failed `spirv-val`.
    pub failed_unique: u64,
    /// Unique compiled shaders skipped because `spirv-val` was unavailable.
    pub skipped_unique: u64,
    /// Sanitized failure categories.
    pub failure_categories: Vec<ReasonCount>,
}

/// Optional telemetry for stripped `NOBC` -> `XBCH` -> `FSSM` native GFX10.3 shaders.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NobcFssmSummary {
    /// Unique stripped `NOBC` containers whose `XBCH`/`FSSM` payload unpacked cleanly.
    pub unpacked_unique: u64,
    /// Unique unpacked `FSSM` shaders compiled cleanly via `gfx10-spv`.
    pub compiled_ok_unique: u64,
    /// Unique unpacked `FSSM` shaders that failed compilation or lacked required metadata.
    pub compiled_failed_unique: u64,
    /// Unique compiled `FSSM` shaders that passed `spirv-val`.
    pub spirv_val_passed_unique: u64,
    /// Unique compiled `FSSM` shaders that failed `spirv-val`.
    pub spirv_val_failed_unique: u64,
    /// Sanitized unpack, compile, and `spirv-val` failure reasons.
    pub failure_reasons: Vec<ReasonCount>,
}

/// Deterministic, privacy-safe summary produced by [`DxilScanner::finish`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DxilScanSummary {
    /// Fixed schema version (`1`).
    pub schema_version: u32,
    /// Whether scanning stopped early due to `max_containers`.
    pub truncated: bool,
    /// Configured `max_containers` cap, if any.
    pub max_containers: Option<usize>,
    /// Number of input files opened/scanned.
    pub files_scanned: u64,
    /// Number of input files that failed to open or read.
    pub files_failed_io: u64,
    /// Number of rejected `"DXBC"` decoy magic hits.
    pub decoy_magic_hits: u64,
    /// Total validated containers processed (including duplicates).
    pub containers_total: u64,
    /// Unique validated containers processed (by BLAKE3 digest).
    pub containers_unique: u64,
    /// Duplicate containers skipped without re-auditing.
    pub duplicates_skipped: u64,
    /// Unique container classification counts.
    pub container_kinds: ContainerKindCounts,
    /// Total compile outcome counts (including duplicates).
    pub compile_outcomes: CompileOutcomeCounts,
    /// Unique compile outcome counts.
    pub compile_outcomes_unique: CompileOutcomeCounts,
    /// Optional `spirv-val` validation summary.
    pub spirv_val: SpirvValSummary,
    /// Optional telemetry for stripped `NOBC`/`XBCH`/`FSSM` native GFX10.3 shaders.
    pub nobc_fssm: NobcFssmSummary,
    /// Sorted shader model inventory.
    pub shader_models: Vec<ShaderModelCount>,
    /// Sorted shader model inventory for stripped `NOBC` DXIL containers.
    pub stripped_nobc_shader_models: Vec<ShaderModelCount>,
    /// Sorted unsupported `dx.op.*` opcodes.
    pub unsupported_dxops: Vec<DxopCount>,
    /// Sorted unsupported `dx.op.*` variant constraints.
    pub unsupported_dxop_variants: Vec<DxopVariantCount>,
    /// Sorted unsupported LLVM bitcode records.
    pub unsupported_llvm_records: Vec<LlvmRecordCount>,
    /// Sorted unsupported IR-level instruction issues.
    pub unsupported_insts: Vec<KeyCount>,
    /// Sorted unsupported intrinsics / external symbols / call issues.
    pub unsupported_intrinsics: Vec<IntrinsicCount>,
    /// Sorted control-flow failures.
    pub cfg_failures: Vec<ReasonCount>,
    /// Sorted root-signature incompatibilities.
    pub root_sig_issues: Vec<ReasonCount>,
    /// Sorted sanitized emit errors.
    pub emit_errors: Vec<ReasonCount>,
    /// Top merged blockers across all categories.
    pub top_blockers: Vec<TopBlockerEntry>,
}

/// Configuration for [`DxilScanner`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DxilScanOptions {
    /// Stop scanning after at most `N` validated containers (including duplicates).
    pub max_containers: Option<usize>,
    /// Whether `spirv-val` validation was requested.
    pub spirv_val_requested: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CompileOutcomeKind {
    CompiledOk,
    CompiledFailed,
    MalformedBitcode,
    SkippedUnsupportedHeader,
    SkippedRootSigBlocked,
    SkippedStrippedNobc,
    SkippedNonDxil,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum BlockerKey {
    ShaderKind {
        kind: String,
        major: u8,
        minor: u8,
    },
    DxilOp {
        opcode: u32,
        name: String,
    },
    DxilOpVariant {
        opcode: u32,
        name: String,
        detail: String,
    },
    LlvmRecord {
        record_code: u64,
        name: String,
    },
    LlvmInst {
        key: String,
    },
    IntrinsicOrCall {
        symbol: String,
        kind: String,
    },
    CfgFailure {
        reason: String,
    },
    RootSigIssue {
        reason: String,
    },
    EmitError {
        reason: String,
    },
    SpirvVal {
        reason: String,
    },
}

#[derive(Clone, Debug)]
struct CachedScanResult {
    shader_model: Option<(String, u8, u8, bool)>,
    outcome: CompileOutcomeKind,
    has_priv: bool,
    blockers: Vec<BlockerKey>,
    nobc_fssm_failure: Option<String>,
}

/// Stateful, bounded-memory offline DXIL compatibility scanner with BLAKE3 deduplication.
pub struct DxilScanner {
    options: DxilScanOptions,
    spirv_val_available: bool,
    truncated: bool,
    files_scanned: u64,
    files_failed_io: u64,
    decoy_magic_hits: u64,
    containers_total: u64,
    containers_unique: u64,
    duplicates_skipped: u64,
    container_kinds: ContainerKindCounts,
    compile_outcomes: CompileOutcomeCounts,
    compile_outcomes_unique: CompileOutcomeCounts,
    spirv_val_passed_unique: u64,
    spirv_val_failed_unique: u64,
    spirv_val_skipped_unique: u64,
    nobc_fssm_unpacked_unique: u64,
    nobc_fssm_compiled_ok_unique: u64,
    nobc_fssm_compiled_failed_unique: u64,
    nobc_fssm_spirv_val_passed_unique: u64,
    nobc_fssm_spirv_val_failed_unique: u64,
    nobc_fssm_failures: BTreeMap<String, CountPair>,
    shader_models: BTreeMap<(String, u8, u8), (bool, CountPair)>,
    stripped_nobc_shader_models: BTreeMap<(String, u8, u8), (bool, CountPair)>,
    unsupported_dxops: BTreeMap<(u32, String), CountPair>,
    unsupported_dxop_variants: BTreeMap<(u32, String, String), CountPair>,
    unsupported_llvm_records: BTreeMap<(u64, String), CountPair>,
    unsupported_insts: BTreeMap<String, CountPair>,
    unsupported_intrinsics: BTreeMap<(String, String), CountPair>,
    cfg_failures: BTreeMap<String, CountPair>,
    root_sig_issues: BTreeMap<String, CountPair>,
    emit_errors: BTreeMap<String, CountPair>,
    spirv_val_failures: BTreeMap<String, CountPair>,
    seen: HashMap<[u8; 32], CachedScanResult>,
    container_buf: Vec<u8>,
}

impl DxilScanner {
    /// Create a new scanner instance with `options`.
    #[must_use]
    pub fn new(options: DxilScanOptions) -> Self {
        Self {
            options,
            spirv_val_available: false,
            truncated: false,
            files_scanned: 0,
            files_failed_io: 0,
            decoy_magic_hits: 0,
            containers_total: 0,
            containers_unique: 0,
            duplicates_skipped: 0,
            container_kinds: ContainerKindCounts::default(),
            compile_outcomes: CompileOutcomeCounts::default(),
            compile_outcomes_unique: CompileOutcomeCounts::default(),
            spirv_val_passed_unique: 0,
            spirv_val_failed_unique: 0,
            spirv_val_skipped_unique: 0,
            nobc_fssm_unpacked_unique: 0,
            nobc_fssm_compiled_ok_unique: 0,
            nobc_fssm_compiled_failed_unique: 0,
            nobc_fssm_spirv_val_passed_unique: 0,
            nobc_fssm_spirv_val_failed_unique: 0,
            nobc_fssm_failures: BTreeMap::new(),
            shader_models: BTreeMap::new(),
            stripped_nobc_shader_models: BTreeMap::new(),
            unsupported_dxops: BTreeMap::new(),
            unsupported_dxop_variants: BTreeMap::new(),
            unsupported_llvm_records: BTreeMap::new(),
            unsupported_insts: BTreeMap::new(),
            unsupported_intrinsics: BTreeMap::new(),
            cfg_failures: BTreeMap::new(),
            root_sig_issues: BTreeMap::new(),
            emit_errors: BTreeMap::new(),
            spirv_val_failures: BTreeMap::new(),
            seen: HashMap::new(),
            container_buf: Vec::new(),
        }
    }

    /// Record whether `spirv-val` was detected on `PATH`.
    pub fn set_spirv_val_available(&mut self, available: bool) {
        self.spirv_val_available = available;
    }

    /// Returns `true` if `max_containers` has been reached.
    #[must_use]
    pub fn limit_reached(&self) -> bool {
        self.options
            .max_containers
            .is_some_and(|cap| self.containers_total >= cap as u64)
    }

    /// Returns `true` if at least one additional validated container was
    /// encountered after reaching `max_containers`.
    #[must_use]
    pub const fn is_truncated(&self) -> bool {
        self.truncated
    }

    /// Record that one input file was opened for scanning.
    pub fn record_file_scanned(&mut self) {
        self.files_scanned += 1;
    }

    /// Record an input file I/O error.
    pub fn record_file_io_error(&mut self) {
        self.files_failed_io += 1;
    }

    /// Stream-scan a positional byte source for DXBC containers without `spirv-val`.
    pub fn scan_reader(&mut self, reader: &dyn PositionalRead) -> io::Result<()> {
        let mut noop = |_words: &[u32]| None;
        self.scan_reader_with_validator(reader, &mut noop)
    }

    /// Stream-scan a positional byte source for DXBC containers with an optional SPIR-V validator.
    pub fn scan_reader_with_validator<F>(
        &mut self,
        reader: &dyn PositionalRead,
        validate_spirv: &mut F,
    ) -> io::Result<()>
    where
        F: FnMut(&[u32]) -> Option<&'static str>,
    {
        let source_len = reader.len();
        let mut file_offset = 0u64;
        let mut carry: Vec<u8> = Vec::with_capacity(SCAN_OVERLAP_BYTES);
        let mut chunk: Vec<u8> = vec![0u8; SCAN_CHUNK_BYTES];
        let mut window: Vec<u8> = Vec::with_capacity(SCAN_OVERLAP_BYTES + SCAN_CHUNK_BYTES);
        let mut table_scratch: Vec<u8> = Vec::new();

        while file_offset < source_len && !self.truncated {
            let remaining = source_len - file_offset;
            let read_target = remaining.min(SCAN_CHUNK_BYTES as u64) as usize;
            let n = reader.read_at(file_offset, &mut chunk[..read_target])?;
            if n == 0 {
                break;
            }
            let at_eof = file_offset.saturating_add(n as u64) >= source_len;

            window.clear();
            window.extend_from_slice(&carry);
            window.extend_from_slice(&chunk[..n]);
            let window_base = file_offset.saturating_sub(carry.len() as u64);

            // Exact-once byte-offset invariant:
            // - Non-EOF: inspect every candidate start in `[0, window.len() - 31)`.
            //   Every such start has all 32 header bytes contiguous in `window`, and
            //   `carry` saves `window[search_limit..]` (31 bytes), so the next window
            //   starts cleanly at `window_base + search_limit` with zero blind spots
            //   and zero duplicate candidate positions.
            // - EOF: inspect every start where a 4-byte `"DXBC"` magic can begin.
            let search_limit = if at_eof {
                window.len().saturating_sub(3)
            } else {
                window.len().saturating_sub(SCAN_OVERLAP_BYTES)
            };

            let mut pos = 0usize;
            let mut jumped_past_window = false;
            while pos < search_limit {
                let Some(cand) = find_dxbc_magic_starting_before(&window, pos, search_limit) else {
                    break;
                };
                if cand + DXBC_HEADER_BYTES > window.len() {
                    // At EOF with < 32 bytes remaining: count trailing magic as a decoy.
                    self.decoy_magic_hits += 1;
                    pos = cand + 1;
                    continue;
                }
                let abs_off = window_base.saturating_add(cand as u64);
                let rem_from_cand = source_len.saturating_sub(abs_off);
                if let Some((total_size, chunk_count)) = validate_dxbc_header_strict(
                    &window[cand..cand + DXBC_HEADER_BYTES],
                    rem_from_cand,
                ) {
                    let container_end_in_window = cand + total_size;
                    let valid_table = if container_end_in_window <= window.len() {
                        validate_dxbc_chunk_table_strict(
                            &window[cand..container_end_in_window],
                            chunk_count,
                        )
                    } else if prevalidate_dxbc_table_remote(
                        reader,
                        abs_off,
                        total_size,
                        chunk_count,
                        &mut table_scratch,
                    )? {
                        if self.limit_reached() {
                            self.truncated = true;
                            break;
                        }
                        self.container_buf.resize(total_size, 0);
                        if read_exact_positional(
                            reader,
                            abs_off,
                            &mut self.container_buf[..total_size],
                        )? {
                            validate_dxbc_chunk_table_strict(
                                &self.container_buf[..total_size],
                                chunk_count,
                            )
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if valid_table {
                        if self.limit_reached() {
                            self.truncated = true;
                            break;
                        }
                        if container_end_in_window <= window.len() {
                            // Copy out to avoid borrow conflict with &mut self.
                            self.container_buf.resize(total_size, 0);
                            self.container_buf[..total_size]
                                .copy_from_slice(&window[cand..container_end_in_window]);
                        }
                        let container_bytes = std::mem::take(&mut self.container_buf);
                        self.scan_container_with_validator(
                            &container_bytes[..total_size],
                            validate_spirv,
                        );
                        self.container_buf = container_bytes;

                        let next_abs = abs_off.saturating_add(total_size as u64);
                        if next_abs >= file_offset.saturating_add(n as u64) {
                            file_offset = next_abs;
                            carry.clear();
                            jumped_past_window = true;
                            break;
                        }
                        pos = (next_abs - window_base) as usize;
                        continue;
                    }
                }
                // Decoy magic or invalid chunk table: advance by exactly 1 byte.
                self.decoy_magic_hits += 1;
                pos = cand + 1;
            }

            if self.truncated {
                break;
            }

            if !jumped_past_window {
                file_offset = file_offset.saturating_add(n as u64);
                let keep = SCAN_OVERLAP_BYTES.min(window.len());
                carry.clear();
                carry.extend_from_slice(&window[window.len() - keep..]);
            }
        }
        Ok(())
    }

    /// Convenience helper to scan an in-memory byte slice.
    pub fn scan_bytes(&mut self, bytes: &[u8]) {
        let _ = self.scan_reader(&bytes);
    }

    /// Audit one validated DXBC container buffer with BLAKE3 deduplication.
    pub fn scan_container_with_validator<F>(
        &mut self,
        container_bytes: &[u8],
        validate_spirv: &mut F,
    ) where
        F: FnMut(&[u32]) -> Option<&'static str>,
    {
        if self.limit_reached() {
            self.truncated = true;
            return;
        }
        let digest: [u8; 32] = *blake3::hash(container_bytes).as_bytes();
        if let Some(cached) = self.seen.get(&digest).cloned() {
            self.containers_total += 1;
            self.duplicates_skipped += 1;
            bump_outcome(&mut self.compile_outcomes, cached.outcome);
            if cached.has_priv && cached.outcome == CompileOutcomeKind::SkippedStrippedNobc {
                self.compile_outcomes.stripped_nobc_with_priv += 1;
            }
            if let Some((kind, major, minor, supported)) = cached.shader_model {
                let target = if cached.outcome == CompileOutcomeKind::SkippedStrippedNobc {
                    &mut self.stripped_nobc_shader_models
                } else {
                    &mut self.shader_models
                };
                let entry = target
                    .entry((kind, major, minor))
                    .or_insert((supported, CountPair::default()));
                entry.1.total += 1;
            }
            for b in &cached.blockers {
                self.bump_blocker(b, false);
            }
            if let Some(reason) = &cached.nobc_fssm_failure {
                self.nobc_fssm_failures
                    .entry(reason.clone())
                    .or_default()
                    .total += 1;
            }
            return;
        }

        self.containers_total += 1;
        self.containers_unique += 1;

        let mut blocker_set: BTreeSet<BlockerKey> = BTreeSet::new();
        let outcome;

        let Ok(container) = parse_dxbc_container(container_bytes) else {
            self.container_kinds.no_shader_chunk += 1;
            outcome = CompileOutcomeKind::SkippedNonDxil;
            bump_outcome(&mut self.compile_outcomes, outcome);
            bump_outcome(&mut self.compile_outcomes_unique, outcome);
            self.seen.insert(
                digest,
                CachedScanResult {
                    shader_model: None,
                    outcome,
                    has_priv: false,
                    blockers: Vec::new(),
                    nobc_fssm_failure: None,
                },
            );
            return;
        };

        let Some(dxil_bytes) = container.dxil_bytes else {
            if container.shader_bytes.is_some() {
                self.container_kinds.dxbc_sm45 += 1;
            } else {
                self.container_kinds.no_shader_chunk += 1;
            }
            outcome = CompileOutcomeKind::SkippedNonDxil;
            bump_outcome(&mut self.compile_outcomes, outcome);
            bump_outcome(&mut self.compile_outcomes_unique, outcome);
            self.seen.insert(
                digest,
                CachedScanResult {
                    shader_model: None,
                    outcome,
                    has_priv: false,
                    blockers: Vec::new(),
                    nobc_fssm_failure: None,
                },
            );
            return;
        };

        self.container_kinds.dxil += 1;

        let (raw_hdr, bitcode) = match parse_dxil_program_header_raw(dxil_bytes) {
            Ok(pair) => pair,
            Err(e) => {
                blocker_set.insert(BlockerKey::EmitError {
                    reason: sanitize_emit_error(&e).to_string(),
                });
                outcome = CompileOutcomeKind::MalformedBitcode;
                self.finalize_unique_container(digest, None, outcome, false, blocker_set);
                return;
            }
        };

        let kind_name = dxil_shader_kind_name(raw_hdr.kind);
        let kind_supported = dxil_shader_kind_supported(raw_hdr.kind);
        let shader_model = Some((
            kind_name.clone(),
            raw_hdr.major,
            raw_hdr.minor,
            kind_supported,
        ));
        if bitcode == DXIL_NOBC_MAGIC {
            let entry = self
                .stripped_nobc_shader_models
                .entry((kind_name, raw_hdr.major, raw_hdr.minor))
                .or_insert((kind_supported, CountPair::default()));
            entry.1.unique += 1;
            entry.1.total += 1;
            let nobc_fssm_failure = if crate::nobc_fssm::has_xbch_tail(dxil_bytes) {
                match crate::nobc_fssm::unpack_nobc_fssm(dxil_bytes) {
                    Ok(_) => {
                        self.nobc_fssm_unpacked_unique += 1;
                        if let Some(stage) = raw_hdr.stage {
                            match crate::nobc_fssm::compile_nobc_fssm_to_spirv(
                                &container, dxil_bytes, stage, None,
                            ) {
                                Ok(words) => {
                                    self.nobc_fssm_compiled_ok_unique += 1;
                                    if self.options.spirv_val_requested && self.spirv_val_available
                                    {
                                        match validate_spirv(&words) {
                                            None => {
                                                self.nobc_fssm_spirv_val_passed_unique += 1;
                                                None
                                            }
                                            Some(cat) => {
                                                self.nobc_fssm_spirv_val_failed_unique += 1;
                                                Some(format!("spirv_val:{cat}"))
                                            }
                                        }
                                    } else {
                                        None
                                    }
                                }
                                Err(e) => {
                                    self.nobc_fssm_compiled_failed_unique += 1;
                                    Some(sanitize_emit_error(&e).to_string())
                                }
                            }
                        } else {
                            self.nobc_fssm_compiled_failed_unique += 1;
                            Some("NOBC FSSM unsupported shader kind".to_string())
                        }
                    }
                    Err(e) => Some(sanitize_emit_error(&e).to_string()),
                }
            } else {
                None
            };
            outcome = CompileOutcomeKind::SkippedStrippedNobc;
            self.finalize_unique_container_with_fssm(
                digest,
                shader_model,
                outcome,
                container.has_priv,
                blocker_set,
                nobc_fssm_failure,
            );
            return;
        }
        {
            let entry = self
                .shader_models
                .entry((kind_name.clone(), raw_hdr.major, raw_hdr.minor))
                .or_insert((kind_supported, CountPair::default()));
            entry.1.unique += 1;
            entry.1.total += 1;
        }
        if !kind_supported {
            blocker_set.insert(BlockerKey::ShaderKind {
                kind: kind_name,
                major: raw_hdr.major,
                minor: raw_hdr.minor,
            });
        }

        let audit_header = raw_hdr.header_for_audit();
        let (module, parse_issues) = match parse_dxil_bitcode_for_audit(audit_header, bitcode) {
            Ok(pair) => pair,
            Err(e) => {
                blocker_set.insert(BlockerKey::EmitError {
                    reason: sanitize_emit_error(&e).to_string(),
                });
                outcome = CompileOutcomeKind::MalformedBitcode;
                self.finalize_unique_container(digest, shader_model, outcome, false, blocker_set);
                return;
            }
        };

        let mut desynced_funcs: std::collections::HashSet<usize> = std::collections::HashSet::new();
        for issue in parse_issues {
            match issue {
                DxilAuditIssue::UnsupportedModuleRecord { code, .. } => {
                    blocker_set.insert(BlockerKey::LlvmRecord {
                        record_code: code,
                        name: llvm_record_name(code, true, false).to_string(),
                    });
                }
                DxilAuditIssue::UnsupportedConstRecord { code, .. } => {
                    blocker_set.insert(BlockerKey::LlvmRecord {
                        record_code: code,
                        name: llvm_record_name(code, false, true).to_string(),
                    });
                }
                DxilAuditIssue::UnsupportedFuncRecord {
                    code,
                    function_index,
                    may_desync_values,
                    ..
                } => {
                    if may_desync_values {
                        desynced_funcs.insert(function_index);
                    }
                    blocker_set.insert(BlockerKey::LlvmRecord {
                        record_code: code,
                        name: llvm_record_name(code, false, false).to_string(),
                    });
                }
                DxilAuditIssue::UnsupportedAggregateOp { code, .. } => {
                    blocker_set.insert(BlockerKey::LlvmRecord {
                        record_code: code,
                        name: llvm_record_name(code, false, false).to_string(),
                    });
                }
                DxilAuditIssue::UnsupportedAlloca { .. } => {
                    blocker_set.insert(BlockerKey::LlvmRecord {
                        record_code: 19,
                        name: llvm_record_name(19, false, false).to_string(),
                    });
                }
                DxilAuditIssue::UnsupportedTerminator {
                    code,
                    function_index,
                    may_desync_values,
                    ..
                } => {
                    if may_desync_values {
                        desynced_funcs.insert(function_index);
                    }
                    blocker_set.insert(BlockerKey::LlvmRecord {
                        record_code: code,
                        name: llvm_record_name(code, false, false).to_string(),
                    });
                }
            }
        }

        let facts = collect_dxil_ir_audit_with_desync(&module, &desynced_funcs);

        for hit in &facts.unsupported_dxops {
            if hit.dynamic_or_missing {
                blocker_set.insert(BlockerKey::DxilOp {
                    opcode: u32::MAX,
                    name: "dynamic_or_missing".to_string(),
                });
            } else {
                blocker_set.insert(BlockerKey::DxilOp {
                    opcode: hit.opcode,
                    name: dxil_op_name(hit.opcode).to_string(),
                });
            }
        }
        for hit in &facts.unsupported_dxop_variants {
            blocker_set.insert(BlockerKey::DxilOpVariant {
                opcode: hit.opcode,
                name: dxil_op_name(hit.opcode).to_string(),
                detail: hit.detail.to_string(),
            });
        }
        for hit in &facts.unsupported_intrinsics {
            blocker_set.insert(BlockerKey::IntrinsicOrCall {
                symbol: hit.symbol.clone(),
                kind: hit.kind.to_string(),
            });
        }
        for hit in &facts.unsupported_insts {
            blocker_set.insert(BlockerKey::LlvmInst {
                key: hit.key.to_string(),
            });
        }
        for hit in &facts.cfg_failures {
            blocker_set.insert(BlockerKey::CfgFailure {
                reason: hit.reason.to_string(),
            });
        }
        for key in &facts.module_issues {
            blocker_set.insert(BlockerKey::LlvmInst {
                key: (*key).to_string(),
            });
        }

        let (synth_rs, rs_issues, rs_blocked_compile) = synthesize_root_signature(
            &module.resources,
            facts.uses_resource_heap,
            facts.uses_sampler_heap,
        );
        for reason in rs_issues {
            blocker_set.insert(BlockerKey::RootSigIssue {
                reason: reason.to_string(),
            });
        }

        if let Some(stage) = raw_hdr.stage
            && matches!(
                stage,
                gantry_host_api::pipeline::ShaderStage::Vertex
                    | gantry_host_api::pipeline::ShaderStage::Fragment
                    | gantry_host_api::pipeline::ShaderStage::Compute
            )
        {
            if rs_blocked_compile {
                outcome = CompileOutcomeKind::SkippedRootSigBlocked;
            } else {
                match compile_dxil_to_spirv_with_container(
                    &container,
                    dxil_bytes,
                    stage,
                    Some(&synth_rs),
                ) {
                    Ok(compiled) => {
                        outcome = CompileOutcomeKind::CompiledOk;
                        if self.options.spirv_val_requested {
                            if self.spirv_val_available {
                                match validate_spirv(&compiled.words) {
                                    None => self.spirv_val_passed_unique += 1,
                                    Some(cat) => {
                                        self.spirv_val_failed_unique += 1;
                                        blocker_set.insert(BlockerKey::SpirvVal {
                                            reason: cat.to_string(),
                                        });
                                    }
                                }
                            } else {
                                self.spirv_val_skipped_unique += 1;
                            }
                        }
                        drop(compiled);
                    }
                    Err(e) => {
                        outcome = CompileOutcomeKind::CompiledFailed;
                        blocker_set.insert(BlockerKey::EmitError {
                            reason: sanitize_emit_error(&e).to_string(),
                        });
                    }
                }
            }
        } else {
            outcome = CompileOutcomeKind::SkippedUnsupportedHeader;
        }

        self.finalize_unique_container(
            digest,
            shader_model,
            outcome,
            container.has_priv,
            blocker_set,
        );
    }

    fn finalize_unique_container(
        &mut self,
        digest: [u8; 32],
        shader_model: Option<(String, u8, u8, bool)>,
        outcome: CompileOutcomeKind,
        has_priv: bool,
        blocker_set: BTreeSet<BlockerKey>,
    ) {
        self.finalize_unique_container_with_fssm(
            digest,
            shader_model,
            outcome,
            has_priv,
            blocker_set,
            None,
        );
    }

    fn finalize_unique_container_with_fssm(
        &mut self,
        digest: [u8; 32],
        shader_model: Option<(String, u8, u8, bool)>,
        outcome: CompileOutcomeKind,
        has_priv: bool,
        blocker_set: BTreeSet<BlockerKey>,
        nobc_fssm_failure: Option<String>,
    ) {
        bump_outcome(&mut self.compile_outcomes, outcome);
        bump_outcome(&mut self.compile_outcomes_unique, outcome);
        if has_priv && outcome == CompileOutcomeKind::SkippedStrippedNobc {
            self.compile_outcomes.stripped_nobc_with_priv += 1;
            self.compile_outcomes_unique.stripped_nobc_with_priv += 1;
        }
        let blockers: Vec<BlockerKey> = blocker_set.into_iter().collect();
        for b in &blockers {
            self.bump_blocker(b, true);
        }
        if let Some(reason) = &nobc_fssm_failure {
            let pair = self.nobc_fssm_failures.entry(reason.clone()).or_default();
            pair.unique += 1;
            pair.total += 1;
        }
        self.seen.insert(
            digest,
            CachedScanResult {
                shader_model,
                outcome,
                has_priv,
                blockers,
                nobc_fssm_failure,
            },
        );
    }

    fn bump_blocker(&mut self, key: &BlockerKey, is_unique: bool) {
        let pair = match key {
            BlockerKey::ShaderKind { .. } => return, // Tracked in shader_models; added to top_blockers in finish().
            BlockerKey::DxilOp { opcode, name } => self
                .unsupported_dxops
                .entry((*opcode, name.clone()))
                .or_default(),
            BlockerKey::DxilOpVariant {
                opcode,
                name,
                detail,
            } => self
                .unsupported_dxop_variants
                .entry((*opcode, name.clone(), detail.clone()))
                .or_default(),
            BlockerKey::LlvmRecord { record_code, name } => self
                .unsupported_llvm_records
                .entry((*record_code, name.clone()))
                .or_default(),
            BlockerKey::LlvmInst { key } => self.unsupported_insts.entry(key.clone()).or_default(),
            BlockerKey::IntrinsicOrCall { symbol, kind } => self
                .unsupported_intrinsics
                .entry((symbol.clone(), kind.clone()))
                .or_default(),
            BlockerKey::CfgFailure { reason } => {
                self.cfg_failures.entry(reason.clone()).or_default()
            }
            BlockerKey::RootSigIssue { reason } => {
                self.root_sig_issues.entry(reason.clone()).or_default()
            }
            BlockerKey::EmitError { reason } => self.emit_errors.entry(reason.clone()).or_default(),
            BlockerKey::SpirvVal { reason } => {
                self.spirv_val_failures.entry(reason.clone()).or_default()
            }
        };
        if is_unique {
            pair.unique += 1;
        }
        pair.total += 1;
    }

    /// Consume the scanner and produce a deterministically sorted [`DxilScanSummary`].
    #[must_use]
    pub fn finish(self) -> DxilScanSummary {
        let shader_models = sort_shader_models(self.shader_models);
        let stripped_nobc_shader_models = sort_shader_models(self.stripped_nobc_shader_models);

        let mut unsupported_dxops: Vec<DxopCount> = self
            .unsupported_dxops
            .into_iter()
            .map(|((opcode, name), p)| DxopCount {
                opcode,
                name,
                unique: p.unique,
                total: p.total,
            })
            .collect();
        unsupported_dxops.sort_by(|a, b| {
            b.unique
                .cmp(&a.unique)
                .then(b.total.cmp(&a.total))
                .then(a.opcode.cmp(&b.opcode))
        });

        let mut unsupported_dxop_variants: Vec<DxopVariantCount> = self
            .unsupported_dxop_variants
            .into_iter()
            .map(|((opcode, name, detail), p)| DxopVariantCount {
                opcode,
                name,
                detail,
                unique: p.unique,
                total: p.total,
            })
            .collect();
        unsupported_dxop_variants.sort_by(|a, b| {
            b.unique
                .cmp(&a.unique)
                .then(b.total.cmp(&a.total))
                .then(a.opcode.cmp(&b.opcode))
                .then(a.detail.cmp(&b.detail))
        });

        let mut unsupported_llvm_records: Vec<LlvmRecordCount> = self
            .unsupported_llvm_records
            .into_iter()
            .map(|((record_code, name), p)| LlvmRecordCount {
                record_code,
                name,
                unique: p.unique,
                total: p.total,
            })
            .collect();
        unsupported_llvm_records.sort_by(|a, b| {
            b.unique
                .cmp(&a.unique)
                .then(b.total.cmp(&a.total))
                .then(a.record_code.cmp(&b.record_code))
                .then(a.name.cmp(&b.name))
        });

        let mut unsupported_insts: Vec<KeyCount> = self
            .unsupported_insts
            .into_iter()
            .map(|(key, p)| KeyCount {
                key,
                unique: p.unique,
                total: p.total,
            })
            .collect();
        unsupported_insts.sort_by(|a, b| {
            b.unique
                .cmp(&a.unique)
                .then(b.total.cmp(&a.total))
                .then(a.key.cmp(&b.key))
        });

        let mut unsupported_intrinsics: Vec<IntrinsicCount> = self
            .unsupported_intrinsics
            .into_iter()
            .map(|((symbol, kind), p)| IntrinsicCount {
                symbol,
                kind,
                unique: p.unique,
                total: p.total,
            })
            .collect();
        unsupported_intrinsics.sort_by(|a, b| {
            b.unique
                .cmp(&a.unique)
                .then(b.total.cmp(&a.total))
                .then(a.kind.cmp(&b.kind))
                .then(a.symbol.cmp(&b.symbol))
        });

        let mut cfg_failures = sort_reason_counts(self.cfg_failures);
        let mut root_sig_issues = sort_reason_counts(self.root_sig_issues);
        let mut emit_errors = sort_reason_counts(self.emit_errors);
        let mut spirv_val_failure_categories = sort_reason_counts(self.spirv_val_failures);
        let nobc_fssm_failure_reasons = sort_reason_counts(self.nobc_fssm_failures);

        let mut top_blockers: Vec<TopBlockerEntry> = Vec::new();
        for sm in &shader_models {
            if !sm.supported {
                top_blockers.push(TopBlockerEntry {
                    category: "shader_kind".to_string(),
                    key: format!("{} {}.{}", sm.kind, sm.major, sm.minor),
                    unique: sm.unique,
                    total: sm.total,
                });
            }
        }
        for op in &unsupported_dxops {
            let key = if op.opcode == u32::MAX {
                "dx.op.dynamic_or_missing".to_string()
            } else {
                format!("dx.op.{} ({})", op.name, op.opcode)
            };
            top_blockers.push(TopBlockerEntry {
                category: "dxil_op".to_string(),
                key,
                unique: op.unique,
                total: op.total,
            });
        }
        for v in &unsupported_dxop_variants {
            top_blockers.push(TopBlockerEntry {
                category: "dxil_op_variant".to_string(),
                key: format!("dx.op.{} ({}):{}", v.name, v.opcode, v.detail),
                unique: v.unique,
                total: v.total,
            });
        }
        for r in &unsupported_llvm_records {
            top_blockers.push(TopBlockerEntry {
                category: "llvm_record".to_string(),
                key: format!("{} ({})", r.name, r.record_code),
                unique: r.unique,
                total: r.total,
            });
        }
        for i in &unsupported_insts {
            top_blockers.push(TopBlockerEntry {
                category: "llvm_inst".to_string(),
                key: i.key.clone(),
                unique: i.unique,
                total: i.total,
            });
        }
        for intr in &unsupported_intrinsics {
            top_blockers.push(TopBlockerEntry {
                category: "intrinsic_or_call".to_string(),
                key: format!("{}:{}", intr.kind, intr.symbol),
                unique: intr.unique,
                total: intr.total,
            });
        }
        for c in &mut cfg_failures {
            top_blockers.push(TopBlockerEntry {
                category: "control_flow".to_string(),
                key: c.reason.clone(),
                unique: c.unique,
                total: c.total,
            });
        }
        for rs in &mut root_sig_issues {
            top_blockers.push(TopBlockerEntry {
                category: "root_signature".to_string(),
                key: rs.reason.clone(),
                unique: rs.unique,
                total: rs.total,
            });
        }
        for e in &mut emit_errors {
            top_blockers.push(TopBlockerEntry {
                category: "emit_error".to_string(),
                key: e.reason.clone(),
                unique: e.unique,
                total: e.total,
            });
        }
        for sv in &mut spirv_val_failure_categories {
            top_blockers.push(TopBlockerEntry {
                category: "spirv_val".to_string(),
                key: sv.reason.clone(),
                unique: sv.unique,
                total: sv.total,
            });
        }
        top_blockers.sort_by(|a, b| {
            b.unique
                .cmp(&a.unique)
                .then(b.total.cmp(&a.total))
                .then(a.category.cmp(&b.category))
                .then(a.key.cmp(&b.key))
        });
        top_blockers.truncate(MAX_TOP_BLOCKERS);

        DxilScanSummary {
            schema_version: DXIL_SCAN_SCHEMA_VERSION,
            truncated: self.truncated,
            max_containers: self.options.max_containers,
            files_scanned: self.files_scanned,
            files_failed_io: self.files_failed_io,
            decoy_magic_hits: self.decoy_magic_hits,
            containers_total: self.containers_total,
            containers_unique: self.containers_unique,
            duplicates_skipped: self.duplicates_skipped,
            container_kinds: self.container_kinds,
            compile_outcomes: self.compile_outcomes,
            compile_outcomes_unique: self.compile_outcomes_unique,
            spirv_val: SpirvValSummary {
                requested: self.options.spirv_val_requested,
                available: self.spirv_val_available,
                passed_unique: self.spirv_val_passed_unique,
                failed_unique: self.spirv_val_failed_unique,
                skipped_unique: self.spirv_val_skipped_unique,
                failure_categories: spirv_val_failure_categories,
            },
            nobc_fssm: NobcFssmSummary {
                unpacked_unique: self.nobc_fssm_unpacked_unique,
                compiled_ok_unique: self.nobc_fssm_compiled_ok_unique,
                compiled_failed_unique: self.nobc_fssm_compiled_failed_unique,
                spirv_val_passed_unique: self.nobc_fssm_spirv_val_passed_unique,
                spirv_val_failed_unique: self.nobc_fssm_spirv_val_failed_unique,
                failure_reasons: nobc_fssm_failure_reasons,
            },
            shader_models,
            stripped_nobc_shader_models,
            unsupported_dxops,
            unsupported_dxop_variants,
            unsupported_llvm_records,
            unsupported_insts,
            unsupported_intrinsics,
            cfg_failures,
            root_sig_issues,
            emit_errors,
            top_blockers,
        }
    }
}

fn bump_outcome(counts: &mut CompileOutcomeCounts, kind: CompileOutcomeKind) {
    match kind {
        CompileOutcomeKind::CompiledOk => counts.compiled_ok += 1,
        CompileOutcomeKind::CompiledFailed => counts.compiled_failed += 1,
        CompileOutcomeKind::MalformedBitcode => counts.malformed_bitcode += 1,
        CompileOutcomeKind::SkippedUnsupportedHeader => counts.skipped_unsupported_header += 1,
        CompileOutcomeKind::SkippedRootSigBlocked => counts.skipped_root_sig_blocked += 1,
        CompileOutcomeKind::SkippedStrippedNobc => counts.stripped_nobc += 1,
        CompileOutcomeKind::SkippedNonDxil => counts.skipped_non_dxil += 1,
    }
}

fn sort_shader_models(map: BTreeMap<(String, u8, u8), (bool, CountPair)>) -> Vec<ShaderModelCount> {
    let mut models: Vec<ShaderModelCount> = map
        .into_iter()
        .map(|((kind, major, minor), (supported, p))| ShaderModelCount {
            kind,
            major,
            minor,
            supported,
            unique: p.unique,
            total: p.total,
        })
        .collect();
    models.sort_by(|a, b| {
        a.kind
            .cmp(&b.kind)
            .then(a.major.cmp(&b.major))
            .then(a.minor.cmp(&b.minor))
    });
    models
}

fn sort_reason_counts(map: BTreeMap<String, CountPair>) -> Vec<ReasonCount> {
    let mut v: Vec<ReasonCount> = map
        .into_iter()
        .map(|(reason, p)| ReasonCount {
            reason,
            unique: p.unique,
            total: p.total,
        })
        .collect();
    v.sort_by(|a, b| {
        b.unique
            .cmp(&a.unique)
            .then(b.total.cmp(&a.total))
            .then(a.reason.cmp(&b.reason))
    });
    v
}
