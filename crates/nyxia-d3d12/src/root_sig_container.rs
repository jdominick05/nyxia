//! Clean-room parser for standard DirectX Container (`DXBC`) root-signature blobs (`RTS0`).
//!
//! Decodes standalone serialized root signatures and root signatures embedded inside compiled
//! shader containers for root signature versions 1.0, 1.1, and 1.2, reusing
//! [`crate::root_sig::serialize_versioned_root_signature_desc`] so every parameter type,
//! descriptor range, static sampler, shader visibility, and directly-indexed heap flag lowers
//! identically to Nyxia's own serializer.
//!
//! # Public Documentation Sources
//!
//! - LLVM DirectX Container (`DXContainer`) specification
//!   (<https://llvm.org/docs/DirectX/DXContainer.html>) and
//!   `llvm/include/llvm/BinaryFormat/DXContainer.h` (`llvm::dxbc::Header`, `PartHeader`,
//!   `RTS0::v1`, `RTS0::v2`, `RTS0::v3`).
//! - Microsoft Learn Direct3D 12 reference for `D3D12_ROOT_SIGNATURE_DESC`,
//!   `D3D12_ROOT_SIGNATURE_DESC1`, `D3D12_ROOT_SIGNATURE_DESC2`,
//!   `D3D12_VERSIONED_ROOT_SIGNATURE_DESC`, `D3D12_ROOT_PARAMETER`, `D3D12_ROOT_PARAMETER1`,
//!   `D3D12_ROOT_CONSTANTS`, `D3D12_ROOT_DESCRIPTOR`, `D3D12_ROOT_DESCRIPTOR1`,
//!   `D3D12_ROOT_DESCRIPTOR_TABLE`, `D3D12_ROOT_DESCRIPTOR_TABLE1`,
//!   `D3D12_DESCRIPTOR_RANGE`, `D3D12_DESCRIPTOR_RANGE1`, `D3D12_STATIC_SAMPLER_DESC`,
//!   `D3D12_STATIC_SAMPLER_DESC1`, `D3D12_STATIC_BORDER_COLOR`, `D3D12_SHADER_VISIBILITY`,
//!   `D3D12_ROOT_SIGNATURE_FLAGS`, `D3D12_SAMPLER_FLAGS`, and `D3D_ROOT_SIGNATURE_VERSION`.
//! - Public Windows SDK / Microsoft DirectX-Headers `d3d12.h`.

use std::fmt;

use crate::root_sig::{NYRS_MAGIC, NyrsRootSignature, serialize_versioned_root_signature_desc};
use crate::types::{
    D3D_ROOT_SIGNATURE_VERSION_1_0, D3D_ROOT_SIGNATURE_VERSION_1_1, D3D12_DESCRIPTOR_RANGE,
    D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, D3D12_DESCRIPTOR_RANGE1, D3D12_ROOT_CONSTANTS,
    D3D12_ROOT_DESCRIPTOR, D3D12_ROOT_DESCRIPTOR_TABLE, D3D12_ROOT_DESCRIPTOR_TABLE1,
    D3D12_ROOT_DESCRIPTOR1, D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
    D3D12_ROOT_PARAMETER_TYPE_CBV, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
    D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_PARAMETER_UNION,
    D3D12_ROOT_PARAMETER1, D3D12_ROOT_PARAMETER1_UNION, D3D12_ROOT_SIGNATURE_DESC,
    D3D12_ROOT_SIGNATURE_DESC1, D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES,
    D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR, D3D12_STATIC_SAMPLER_DESC,
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC, D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION,
};

/// Four-byte magic prefix of a DirectX Container (`"DXBC"`).
pub const DXBC_CONTAINER_MAGIC: [u8; 4] = *b"DXBC";
/// Four-byte part identifier of a serialized root signature (`"RTS0"`).
pub const RTS0_FOURCC: [u8; 4] = *b"RTS0";
/// `D3D_ROOT_SIGNATURE_VERSION_1_2` (`0x3`, public `d3d12.h`).
pub const D3D_ROOT_SIGNATURE_VERSION_1_2: u32 = 3;
/// `D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND` (`0xffff_ffff`, public `d3d12.h`).
pub const D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND: u32 = u32::MAX;
/// Highest valid `D3D12_SHADER_VISIBILITY` enumerant (`D3D12_SHADER_VISIBILITY_MESH = 7`).
pub const D3D12_SHADER_VISIBILITY_MAX: u32 = 7;
/// `D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK_UINT` (`3`, public `d3d12.h`).
pub const D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK_UINT: u32 = 3;
/// `D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE_UINT` (`4`, public `d3d12.h`).
pub const D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE_UINT: u32 = 4;

const DXBC_HEADER_SIZE: usize = 32;
const DXBC_PART_HEADER_SIZE: usize = 8;
const RTS0_HEADER_SIZE: usize = 24;
const RTS0_PARAM_HEADER_SIZE: usize = 12;
const RTS0_TABLE_HEADER_SIZE: usize = 8;
const RTS0_CONSTANTS_SIZE: usize = 12;
const RTS0_DESCRIPTOR_V1_SIZE: usize = 8;
const RTS0_DESCRIPTOR_V2_SIZE: usize = 12;
const RTS0_RANGE_V1_SIZE: usize = 20;
const RTS0_RANGE_V2_SIZE: usize = 24;
const RTS0_SAMPLER_V1_SIZE: usize = 52;
const RTS0_SAMPLER_V3_SIZE: usize = 56;

const MAX_DXBC_PARTS: usize = 256;
const MAX_DIAG_PART_NAMES: usize = 32;
const MAX_ROOT_PARAMETERS: usize = 1024;
const MAX_RANGES_PER_TABLE: usize = 1024;
const MAX_TOTAL_RANGES: usize = 4096;
const MAX_STATIC_SAMPLERS: usize = 2048;

/// Root-signature version observed in a refused blob header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefusalRootSigVersion {
    /// No root-signature version field was reached before refusal.
    None,
    /// Version dword read from an `NYRS` header.
    Nyrs(u32),
    /// Version dword read from an `RTS0` header (`1` = 1.0, `2` = 1.1, `3` = 1.2, or unknown).
    Rts0(u32),
}

/// Sanitized four-byte DXBC part FourCC for diagnostic logging.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SanitizedFourCc {
    /// Printable ASCII FourCC containing no list-formatting delimiters.
    Ascii([u8; 4]),
    /// Non-printable or delimiter-bearing FourCC bytes.
    Binary,
}

/// Privacy-safe summary of a refused root-signature blob.
///
/// Carries only byte length, the first four bytes when all four are printable ASCII, sanitized
/// DXBC container part names, the parsed root-signature version (if reached), and a static
/// refusal reason token. Contains no addresses, digests, or raw payload bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootSignatureRefusalInfo {
    /// Input blob length in bytes.
    pub byte_len: usize,
    /// First four bytes if `byte_len >= 4` and all four bytes are printable ASCII (`0x20..=0x7E`).
    pub head_ascii: Option<[u8; 4]>,
    /// Sanitized FourCC names of DXBC container parts encountered before refusal (capped at 32).
    pub part_names: Vec<SanitizedFourCc>,
    /// Count of additional container parts omitted beyond the 32-entry diagnostic cap.
    pub omitted_parts: usize,
    /// Root-signature version read from `RTS0` or `NYRS`, if reached.
    pub version: RefusalRootSigVersion,
    /// Static reason token explaining why decoding was refused.
    pub reason: &'static str,
}

/// Error returned when a root-signature blob cannot be decoded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootSignatureDecodeError {
    info: RootSignatureRefusalInfo,
}

impl RootSignatureDecodeError {
    fn new(info: RootSignatureRefusalInfo) -> Self {
        Self { info }
    }

    /// Return the privacy-safe refusal metadata for diagnostic logging.
    #[must_use]
    pub fn refusal_info(&self) -> &RootSignatureRefusalInfo {
        &self.info
    }

    /// Static machine-readable reason why decoding failed.
    #[must_use]
    pub const fn reason(&self) -> &'static str {
        self.info.reason
    }
}

impl fmt::Display for RootSignatureDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.info.reason)
    }
}

impl std::error::Error for RootSignatureDecodeError {}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = bytes.get(offset..end)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_f32_le(bytes: &[u8], offset: usize) -> Option<f32> {
    read_u32_le(bytes, offset).map(f32::from_bits)
}

fn extract_printable_head(bytes: &[u8]) -> Option<[u8; 4]> {
    let head = bytes.get(0..4)?;
    if head.iter().all(|&b| (0x20..=0x7E).contains(&b)) {
        Some([head[0], head[1], head[2], head[3]])
    } else {
        None
    }
}

fn sanitize_part_name(fourcc: [u8; 4]) -> SanitizedFourCc {
    if fourcc
        .iter()
        .all(|&b| (0x20..=0x7E).contains(&b) && !matches!(b, b',' | b'[' | b']'))
    {
        SanitizedFourCc::Ascii(fourcc)
    } else {
        SanitizedFourCc::Binary
    }
}

fn base_refusal(bytes: &[u8], reason: &'static str) -> RootSignatureRefusalInfo {
    RootSignatureRefusalInfo {
        byte_len: bytes.len(),
        head_ascii: extract_printable_head(bytes),
        part_names: Vec::new(),
        omitted_parts: 0,
        version: RefusalRootSigVersion::None,
        reason,
    }
}

fn extract_rts0_part<'a>(
    bytes: &'a [u8],
    diag: &mut RootSignatureRefusalInfo,
) -> Result<&'a [u8], RootSignatureDecodeError> {
    if bytes.get(0..4) != Some(&DXBC_CONTAINER_MAGIC) {
        diag.reason = "unsupported_format";
        return Err(RootSignatureDecodeError::new(diag.clone()));
    }
    if bytes.len() < DXBC_HEADER_SIZE {
        diag.reason = "dxbc_header_truncated";
        return Err(RootSignatureDecodeError::new(diag.clone()));
    }

    let total_size = read_u32_le(bytes, 24).unwrap_or(0) as usize;
    if total_size < DXBC_HEADER_SIZE || total_size > bytes.len() {
        diag.reason = "dxbc_size_invalid";
        return Err(RootSignatureDecodeError::new(diag.clone()));
    }
    let container = &bytes[..total_size];

    let part_count = read_u32_le(container, 28).unwrap_or(0) as usize;
    if part_count > MAX_DXBC_PARTS {
        diag.reason = "dxbc_too_many_parts";
        return Err(RootSignatureDecodeError::new(diag.clone()));
    }
    let Some(table_bytes) = part_count.checked_mul(4) else {
        diag.reason = "dxbc_part_table_truncated";
        return Err(RootSignatureDecodeError::new(diag.clone()));
    };
    let Some(table_end) = DXBC_HEADER_SIZE.checked_add(table_bytes) else {
        diag.reason = "dxbc_part_table_truncated";
        return Err(RootSignatureDecodeError::new(diag.clone()));
    };
    if table_end > container.len() {
        diag.reason = "dxbc_part_table_truncated";
        return Err(RootSignatureDecodeError::new(diag.clone()));
    }

    let mut rts0_slice: Option<&'a [u8]> = None;
    let mut duplicate_rts0 = false;
    let mut part_oob = false;

    for idx in 0..part_count {
        let Some(offset_u32) = read_u32_le(container, DXBC_HEADER_SIZE + idx * 4) else {
            part_oob = true;
            break;
        };
        let offset = offset_u32 as usize;
        if offset < table_end {
            part_oob = true;
            continue;
        }
        let Some(header_end) = offset.checked_add(DXBC_PART_HEADER_SIZE) else {
            part_oob = true;
            continue;
        };
        let Some(part_hdr) = container.get(offset..header_end) else {
            part_oob = true;
            continue;
        };
        let fourcc = [part_hdr[0], part_hdr[1], part_hdr[2], part_hdr[3]];
        if diag.part_names.len() < MAX_DIAG_PART_NAMES {
            diag.part_names.push(sanitize_part_name(fourcc));
        } else {
            diag.omitted_parts = diag.omitted_parts.saturating_add(1);
        }

        let part_size =
            u32::from_le_bytes([part_hdr[4], part_hdr[5], part_hdr[6], part_hdr[7]]) as usize;
        let Some(payload_end) = header_end.checked_add(part_size) else {
            part_oob = true;
            continue;
        };
        let Some(payload) = container.get(header_end..payload_end) else {
            part_oob = true;
            continue;
        };
        if fourcc == RTS0_FOURCC {
            if rts0_slice.is_some() {
                duplicate_rts0 = true;
            } else {
                rts0_slice = Some(payload);
            }
        }
    }

    if part_oob {
        diag.reason = "dxbc_part_out_of_bounds";
        return Err(RootSignatureDecodeError::new(diag.clone()));
    }
    if duplicate_rts0 {
        diag.reason = "duplicate_rts0_part";
        return Err(RootSignatureDecodeError::new(diag.clone()));
    }
    let Some(rts0) = rts0_slice else {
        diag.reason = "missing_rts0_part";
        return Err(RootSignatureDecodeError::new(diag.clone()));
    };
    Ok(rts0)
}

enum ParsedParamPayloadV10 {
    Table(usize),
    Constants(D3D12_ROOT_CONSTANTS),
    Descriptor(D3D12_ROOT_DESCRIPTOR),
}

enum ParsedParamPayloadV11 {
    Table(usize),
    Constants(D3D12_ROOT_CONSTANTS),
    Descriptor(D3D12_ROOT_DESCRIPTOR1),
}

fn parse_static_samplers(
    rts0: &[u8],
    version: u32,
    num_static_samplers: u32,
    static_samplers_offset: u32,
    diag: &mut RootSignatureRefusalInfo,
) -> Result<Vec<D3D12_STATIC_SAMPLER_DESC>, RootSignatureDecodeError> {
    let count = num_static_samplers as usize;
    if count > MAX_STATIC_SAMPLERS {
        diag.reason = "rts0_too_many_static_samplers";
        return Err(RootSignatureDecodeError::new(diag.clone()));
    }
    if count == 0 {
        return Ok(Vec::new());
    }

    let stride = if version == D3D_ROOT_SIGNATURE_VERSION_1_2 {
        RTS0_SAMPLER_V3_SIZE
    } else {
        RTS0_SAMPLER_V1_SIZE
    };
    let start = static_samplers_offset as usize;
    let Some(total_bytes) = count.checked_mul(stride) else {
        diag.reason = "rts0_static_samplers_out_of_bounds";
        return Err(RootSignatureDecodeError::new(diag.clone()));
    };
    let Some(end) = start.checked_add(total_bytes) else {
        diag.reason = "rts0_static_samplers_out_of_bounds";
        return Err(RootSignatureDecodeError::new(diag.clone()));
    };
    if start < RTS0_HEADER_SIZE || end > rts0.len() {
        diag.reason = "rts0_static_samplers_out_of_bounds";
        return Err(RootSignatureDecodeError::new(diag.clone()));
    }

    let mut samplers = Vec::with_capacity(count);
    for idx in 0..count {
        let base = start + idx * stride;
        let (
            Some(filter),
            Some(address_u),
            Some(address_v),
            Some(address_w),
            Some(mip_lod_bias),
            Some(max_anisotropy),
            Some(comparison_func),
            Some(raw_border_color),
            Some(min_lod),
            Some(max_lod),
            Some(shader_register),
            Some(register_space),
            Some(shader_visibility),
        ) = (
            read_u32_le(rts0, base),
            read_u32_le(rts0, base + 4),
            read_u32_le(rts0, base + 8),
            read_u32_le(rts0, base + 12),
            read_f32_le(rts0, base + 16),
            read_u32_le(rts0, base + 20),
            read_u32_le(rts0, base + 24),
            read_u32_le(rts0, base + 28),
            read_f32_le(rts0, base + 32),
            read_f32_le(rts0, base + 36),
            read_u32_le(rts0, base + 40),
            read_u32_le(rts0, base + 44),
            read_u32_le(rts0, base + 48),
        )
        else {
            diag.reason = "rts0_static_samplers_out_of_bounds";
            return Err(RootSignatureDecodeError::new(diag.clone()));
        };

        if shader_visibility > D3D12_SHADER_VISIBILITY_MAX {
            diag.reason = "rts0_unknown_shader_visibility";
            return Err(RootSignatureDecodeError::new(diag.clone()));
        }

        if version == D3D_ROOT_SIGNATURE_VERSION_1_2 {
            let Some(sampler_flags) = read_u32_le(rts0, base + 52) else {
                diag.reason = "rts0_static_samplers_out_of_bounds";
                return Err(RootSignatureDecodeError::new(diag.clone()));
            };
            let known_flags = D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR
                | D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES;
            if (sampler_flags & !known_flags) != 0 {
                diag.reason = "rts0_unknown_static_sampler_flags";
                return Err(RootSignatureDecodeError::new(diag.clone()));
            }
            if (sampler_flags & D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES) != 0 {
                diag.reason = "rts0_unsupported_static_sampler_flags";
                return Err(RootSignatureDecodeError::new(diag.clone()));
            }
            if (sampler_flags & D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR) != 0
                && matches!(raw_border_color, 1 | 2)
            {
                diag.reason = "rts0_invalid_static_border_color";
                return Err(RootSignatureDecodeError::new(diag.clone()));
            }
        }

        let border_color = match raw_border_color {
            0 => 0,
            1 | D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK_UINT => 1,
            2 | D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE_UINT => 2,
            _ => {
                diag.reason = "rts0_invalid_static_border_color";
                return Err(RootSignatureDecodeError::new(diag.clone()));
            }
        };

        samplers.push(D3D12_STATIC_SAMPLER_DESC {
            filter,
            address_u,
            address_v,
            address_w,
            mip_lod_bias,
            max_anisotropy,
            comparison_func,
            border_color,
            min_lod,
            max_lod,
            shader_register,
            register_space,
            shader_visibility,
        });
    }

    Ok(samplers)
}

fn transcode_rts0_v10(
    rts0: &[u8],
    num_parameters: u32,
    parameters_offset: u32,
    samplers: Vec<D3D12_STATIC_SAMPLER_DESC>,
    flags: u32,
    diag: &mut RootSignatureRefusalInfo,
) -> Result<Vec<u8>, RootSignatureDecodeError> {
    let param_count = num_parameters as usize;
    let mut range_storage: Vec<Box<[D3D12_DESCRIPTOR_RANGE]>> = Vec::new();
    let mut parsed_params: Vec<(u32, u32, ParsedParamPayloadV10)> = Vec::with_capacity(param_count);

    if param_count > 0 {
        let params_start = parameters_offset as usize;
        let mut total_ranges = 0usize;
        for idx in 0..param_count {
            let hdr_off = params_start + idx * RTS0_PARAM_HEADER_SIZE;
            let (Some(param_type), Some(shader_visibility), Some(param_off_u32)) = (
                read_u32_le(rts0, hdr_off),
                read_u32_le(rts0, hdr_off + 4),
                read_u32_le(rts0, hdr_off + 8),
            ) else {
                diag.reason = "rts0_parameters_out_of_bounds";
                return Err(RootSignatureDecodeError::new(diag.clone()));
            };
            if shader_visibility > D3D12_SHADER_VISIBILITY_MAX {
                diag.reason = "rts0_unknown_shader_visibility";
                return Err(RootSignatureDecodeError::new(diag.clone()));
            }
            let param_off = param_off_u32 as usize;

            let payload = match param_type {
                D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                    let Some(tbl_end) = param_off.checked_add(RTS0_TABLE_HEADER_SIZE) else {
                        diag.reason = "rts0_parameter_payload_out_of_bounds";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    };
                    if param_off < RTS0_HEADER_SIZE || tbl_end > rts0.len() {
                        diag.reason = "rts0_parameter_payload_out_of_bounds";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    }
                    let (Some(num_ranges_u32), Some(ranges_off_u32)) = (
                        read_u32_le(rts0, param_off),
                        read_u32_le(rts0, param_off + 4),
                    ) else {
                        diag.reason = "rts0_parameter_payload_out_of_bounds";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    };
                    let num_ranges = num_ranges_u32 as usize;
                    if num_ranges > MAX_RANGES_PER_TABLE {
                        diag.reason = "rts0_too_many_descriptor_ranges";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    }
                    let Some(next_total) = total_ranges.checked_add(num_ranges) else {
                        diag.reason = "rts0_too_many_descriptor_ranges";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    };
                    if next_total > MAX_TOTAL_RANGES {
                        diag.reason = "rts0_too_many_descriptor_ranges";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    }
                    total_ranges = next_total;

                    let mut ranges = Vec::with_capacity(num_ranges);
                    if num_ranges > 0 {
                        let ranges_off = ranges_off_u32 as usize;
                        let Some(ranges_bytes) = num_ranges.checked_mul(RTS0_RANGE_V1_SIZE) else {
                            diag.reason = "rts0_descriptor_ranges_out_of_bounds";
                            return Err(RootSignatureDecodeError::new(diag.clone()));
                        };
                        let Some(ranges_end) = ranges_off.checked_add(ranges_bytes) else {
                            diag.reason = "rts0_descriptor_ranges_out_of_bounds";
                            return Err(RootSignatureDecodeError::new(diag.clone()));
                        };
                        if ranges_off < RTS0_HEADER_SIZE || ranges_end > rts0.len() {
                            diag.reason = "rts0_descriptor_ranges_out_of_bounds";
                            return Err(RootSignatureDecodeError::new(diag.clone()));
                        }
                        for r_idx in 0..num_ranges {
                            let ro = ranges_off + r_idx * RTS0_RANGE_V1_SIZE;
                            let (
                                Some(range_type),
                                Some(num_descriptors),
                                Some(base_shader_register),
                                Some(register_space),
                                Some(offset_in_descriptors_from_table_start),
                            ) = (
                                read_u32_le(rts0, ro),
                                read_u32_le(rts0, ro + 4),
                                read_u32_le(rts0, ro + 8),
                                read_u32_le(rts0, ro + 12),
                                read_u32_le(rts0, ro + 16),
                            )
                            else {
                                diag.reason = "rts0_descriptor_ranges_out_of_bounds";
                                return Err(RootSignatureDecodeError::new(diag.clone()));
                            };
                            if range_type > D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER {
                                diag.reason = "rts0_unknown_descriptor_range_type";
                                return Err(RootSignatureDecodeError::new(diag.clone()));
                            }
                            ranges.push(D3D12_DESCRIPTOR_RANGE {
                                range_type,
                                num_descriptors,
                                base_shader_register,
                                register_space,
                                offset_in_descriptors_from_table_start,
                            });
                        }
                    }
                    let storage_idx = range_storage.len();
                    range_storage.push(ranges.into_boxed_slice());
                    ParsedParamPayloadV10::Table(storage_idx)
                }
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
                    let Some(end) = param_off.checked_add(RTS0_CONSTANTS_SIZE) else {
                        diag.reason = "rts0_parameter_payload_out_of_bounds";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    };
                    if param_off < RTS0_HEADER_SIZE || end > rts0.len() {
                        diag.reason = "rts0_parameter_payload_out_of_bounds";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    }
                    let (Some(shader_register), Some(register_space), Some(num_32bit_values)) = (
                        read_u32_le(rts0, param_off),
                        read_u32_le(rts0, param_off + 4),
                        read_u32_le(rts0, param_off + 8),
                    ) else {
                        diag.reason = "rts0_parameter_payload_out_of_bounds";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    };
                    ParsedParamPayloadV10::Constants(D3D12_ROOT_CONSTANTS {
                        shader_register,
                        register_space,
                        num_32bit_values,
                    })
                }
                D3D12_ROOT_PARAMETER_TYPE_CBV
                | D3D12_ROOT_PARAMETER_TYPE_SRV
                | D3D12_ROOT_PARAMETER_TYPE_UAV => {
                    let Some(end) = param_off.checked_add(RTS0_DESCRIPTOR_V1_SIZE) else {
                        diag.reason = "rts0_parameter_payload_out_of_bounds";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    };
                    if param_off < RTS0_HEADER_SIZE || end > rts0.len() {
                        diag.reason = "rts0_parameter_payload_out_of_bounds";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    }
                    let (Some(shader_register), Some(register_space)) = (
                        read_u32_le(rts0, param_off),
                        read_u32_le(rts0, param_off + 4),
                    ) else {
                        diag.reason = "rts0_parameter_payload_out_of_bounds";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    };
                    ParsedParamPayloadV10::Descriptor(D3D12_ROOT_DESCRIPTOR {
                        shader_register,
                        register_space,
                    })
                }
                _ => {
                    diag.reason = "rts0_unknown_parameter_type";
                    return Err(RootSignatureDecodeError::new(diag.clone()));
                }
            };
            parsed_params.push((param_type, shader_visibility, payload));
        }
    }

    let mut params = Vec::with_capacity(parsed_params.len());
    for (param_type, shader_visibility, payload) in parsed_params {
        let u = match payload {
            ParsedParamPayloadV10::Table(storage_idx) => {
                let slice = &range_storage[storage_idx];
                D3D12_ROOT_PARAMETER_UNION {
                    descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE {
                        num_descriptor_ranges: slice.len() as u32,
                        p_descriptor_ranges: if slice.is_empty() {
                            std::ptr::null()
                        } else {
                            slice.as_ptr()
                        },
                    },
                }
            }
            ParsedParamPayloadV10::Constants(constants) => D3D12_ROOT_PARAMETER_UNION { constants },
            ParsedParamPayloadV10::Descriptor(descriptor) => {
                D3D12_ROOT_PARAMETER_UNION { descriptor }
            }
        };
        params.push(D3D12_ROOT_PARAMETER {
            parameter_type: param_type,
            u,
            shader_visibility,
        });
    }

    let desc_1_0 = D3D12_ROOT_SIGNATURE_DESC {
        num_parameters: params.len() as u32,
        p_parameters: if params.is_empty() {
            std::ptr::null()
        } else {
            params.as_ptr()
        },
        num_static_samplers: samplers.len() as u32,
        p_static_samplers: if samplers.is_empty() {
            std::ptr::null()
        } else {
            samplers.as_ptr()
        },
        flags,
    };
    let versioned = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        version: D3D_ROOT_SIGNATURE_VERSION_1_0,
        u: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION { desc_1_0 },
    };

    // SAFETY: `params`, `samplers`, and every boxed range slice in `range_storage` remain
    // immutably alive on the stack for the duration of `serialize_versioned_root_signature_desc`.
    let serialized =
        unsafe { serialize_versioned_root_signature_desc(&versioned) }.map_err(|_| {
            diag.reason = "rts0_serialize_failed";
            RootSignatureDecodeError::new(diag.clone())
        })?;
    drop(params);
    drop(range_storage);
    drop(samplers);
    Ok(serialized)
}

fn transcode_rts0_v11_or_v12(
    rts0: &[u8],
    num_parameters: u32,
    parameters_offset: u32,
    samplers: Vec<D3D12_STATIC_SAMPLER_DESC>,
    flags: u32,
    diag: &mut RootSignatureRefusalInfo,
) -> Result<Vec<u8>, RootSignatureDecodeError> {
    let param_count = num_parameters as usize;
    let mut range_storage: Vec<Box<[D3D12_DESCRIPTOR_RANGE1]>> = Vec::new();
    let mut parsed_params: Vec<(u32, u32, ParsedParamPayloadV11)> = Vec::with_capacity(param_count);

    if param_count > 0 {
        let params_start = parameters_offset as usize;
        let mut total_ranges = 0usize;
        for idx in 0..param_count {
            let hdr_off = params_start + idx * RTS0_PARAM_HEADER_SIZE;
            let (Some(param_type), Some(shader_visibility), Some(param_off_u32)) = (
                read_u32_le(rts0, hdr_off),
                read_u32_le(rts0, hdr_off + 4),
                read_u32_le(rts0, hdr_off + 8),
            ) else {
                diag.reason = "rts0_parameters_out_of_bounds";
                return Err(RootSignatureDecodeError::new(diag.clone()));
            };
            if shader_visibility > D3D12_SHADER_VISIBILITY_MAX {
                diag.reason = "rts0_unknown_shader_visibility";
                return Err(RootSignatureDecodeError::new(diag.clone()));
            }
            let param_off = param_off_u32 as usize;

            let payload = match param_type {
                D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                    let Some(tbl_end) = param_off.checked_add(RTS0_TABLE_HEADER_SIZE) else {
                        diag.reason = "rts0_parameter_payload_out_of_bounds";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    };
                    if param_off < RTS0_HEADER_SIZE || tbl_end > rts0.len() {
                        diag.reason = "rts0_parameter_payload_out_of_bounds";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    }
                    let (Some(num_ranges_u32), Some(ranges_off_u32)) = (
                        read_u32_le(rts0, param_off),
                        read_u32_le(rts0, param_off + 4),
                    ) else {
                        diag.reason = "rts0_parameter_payload_out_of_bounds";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    };
                    let num_ranges = num_ranges_u32 as usize;
                    if num_ranges > MAX_RANGES_PER_TABLE {
                        diag.reason = "rts0_too_many_descriptor_ranges";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    }
                    let Some(next_total) = total_ranges.checked_add(num_ranges) else {
                        diag.reason = "rts0_too_many_descriptor_ranges";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    };
                    if next_total > MAX_TOTAL_RANGES {
                        diag.reason = "rts0_too_many_descriptor_ranges";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    }
                    total_ranges = next_total;

                    let mut ranges = Vec::with_capacity(num_ranges);
                    if num_ranges > 0 {
                        let ranges_off = ranges_off_u32 as usize;
                        let Some(ranges_bytes) = num_ranges.checked_mul(RTS0_RANGE_V2_SIZE) else {
                            diag.reason = "rts0_descriptor_ranges_out_of_bounds";
                            return Err(RootSignatureDecodeError::new(diag.clone()));
                        };
                        let Some(ranges_end) = ranges_off.checked_add(ranges_bytes) else {
                            diag.reason = "rts0_descriptor_ranges_out_of_bounds";
                            return Err(RootSignatureDecodeError::new(diag.clone()));
                        };
                        if ranges_off < RTS0_HEADER_SIZE || ranges_end > rts0.len() {
                            diag.reason = "rts0_descriptor_ranges_out_of_bounds";
                            return Err(RootSignatureDecodeError::new(diag.clone()));
                        }
                        for r_idx in 0..num_ranges {
                            let ro = ranges_off + r_idx * RTS0_RANGE_V2_SIZE;
                            // Per LLVM `DXContainer.h` (`RTS0::v2::DescriptorRange`) and
                            // `D3D12_DESCRIPTOR_RANGE1`: `Flags` sits at +16 and
                            // `OffsetInDescriptorsFromTableStart` sits at +20.
                            let (
                                Some(range_type),
                                Some(num_descriptors),
                                Some(base_shader_register),
                                Some(register_space),
                                Some(range_flags),
                                Some(offset_in_descriptors_from_table_start),
                            ) = (
                                read_u32_le(rts0, ro),
                                read_u32_le(rts0, ro + 4),
                                read_u32_le(rts0, ro + 8),
                                read_u32_le(rts0, ro + 12),
                                read_u32_le(rts0, ro + 16),
                                read_u32_le(rts0, ro + 20),
                            )
                            else {
                                diag.reason = "rts0_descriptor_ranges_out_of_bounds";
                                return Err(RootSignatureDecodeError::new(diag.clone()));
                            };
                            if range_type > D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER {
                                diag.reason = "rts0_unknown_descriptor_range_type";
                                return Err(RootSignatureDecodeError::new(diag.clone()));
                            }
                            ranges.push(D3D12_DESCRIPTOR_RANGE1 {
                                range_type,
                                num_descriptors,
                                base_shader_register,
                                register_space,
                                flags: range_flags,
                                offset_in_descriptors_from_table_start,
                            });
                        }
                    }
                    let storage_idx = range_storage.len();
                    range_storage.push(ranges.into_boxed_slice());
                    ParsedParamPayloadV11::Table(storage_idx)
                }
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
                    let Some(end) = param_off.checked_add(RTS0_CONSTANTS_SIZE) else {
                        diag.reason = "rts0_parameter_payload_out_of_bounds";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    };
                    if param_off < RTS0_HEADER_SIZE || end > rts0.len() {
                        diag.reason = "rts0_parameter_payload_out_of_bounds";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    }
                    let (Some(shader_register), Some(register_space), Some(num_32bit_values)) = (
                        read_u32_le(rts0, param_off),
                        read_u32_le(rts0, param_off + 4),
                        read_u32_le(rts0, param_off + 8),
                    ) else {
                        diag.reason = "rts0_parameter_payload_out_of_bounds";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    };
                    ParsedParamPayloadV11::Constants(D3D12_ROOT_CONSTANTS {
                        shader_register,
                        register_space,
                        num_32bit_values,
                    })
                }
                D3D12_ROOT_PARAMETER_TYPE_CBV
                | D3D12_ROOT_PARAMETER_TYPE_SRV
                | D3D12_ROOT_PARAMETER_TYPE_UAV => {
                    let Some(end) = param_off.checked_add(RTS0_DESCRIPTOR_V2_SIZE) else {
                        diag.reason = "rts0_parameter_payload_out_of_bounds";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    };
                    if param_off < RTS0_HEADER_SIZE || end > rts0.len() {
                        diag.reason = "rts0_parameter_payload_out_of_bounds";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    }
                    let (Some(shader_register), Some(register_space), Some(desc_flags)) = (
                        read_u32_le(rts0, param_off),
                        read_u32_le(rts0, param_off + 4),
                        read_u32_le(rts0, param_off + 8),
                    ) else {
                        diag.reason = "rts0_parameter_payload_out_of_bounds";
                        return Err(RootSignatureDecodeError::new(diag.clone()));
                    };
                    ParsedParamPayloadV11::Descriptor(D3D12_ROOT_DESCRIPTOR1 {
                        shader_register,
                        register_space,
                        flags: desc_flags,
                    })
                }
                _ => {
                    diag.reason = "rts0_unknown_parameter_type";
                    return Err(RootSignatureDecodeError::new(diag.clone()));
                }
            };
            parsed_params.push((param_type, shader_visibility, payload));
        }
    }

    let mut params = Vec::with_capacity(parsed_params.len());
    for (param_type, shader_visibility, payload) in parsed_params {
        let u = match payload {
            ParsedParamPayloadV11::Table(storage_idx) => {
                let slice = &range_storage[storage_idx];
                D3D12_ROOT_PARAMETER1_UNION {
                    descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                        num_descriptor_ranges: slice.len() as u32,
                        p_descriptor_ranges: if slice.is_empty() {
                            std::ptr::null()
                        } else {
                            slice.as_ptr()
                        },
                    },
                }
            }
            ParsedParamPayloadV11::Constants(constants) => {
                D3D12_ROOT_PARAMETER1_UNION { constants }
            }
            ParsedParamPayloadV11::Descriptor(descriptor) => {
                D3D12_ROOT_PARAMETER1_UNION { descriptor }
            }
        };
        params.push(D3D12_ROOT_PARAMETER1 {
            parameter_type: param_type,
            u,
            shader_visibility,
        });
    }

    let desc_1_1 = D3D12_ROOT_SIGNATURE_DESC1 {
        num_parameters: params.len() as u32,
        p_parameters: if params.is_empty() {
            std::ptr::null()
        } else {
            params.as_ptr()
        },
        num_static_samplers: samplers.len() as u32,
        p_static_samplers: if samplers.is_empty() {
            std::ptr::null()
        } else {
            samplers.as_ptr()
        },
        flags,
    };
    let versioned = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        u: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION { desc_1_1 },
    };

    // SAFETY: `params`, `samplers`, and every boxed range slice in `range_storage` remain
    // immutably alive on the stack for the duration of `serialize_versioned_root_signature_desc`.
    let serialized =
        unsafe { serialize_versioned_root_signature_desc(&versioned) }.map_err(|_| {
            diag.reason = "rts0_serialize_failed";
            RootSignatureDecodeError::new(diag.clone())
        })?;
    drop(params);
    drop(range_storage);
    drop(samplers);
    Ok(serialized)
}

/// Parse a standard DirectX Container (`DXBC`) with an `RTS0` part (root signature versions
/// 1.0, 1.1, or 1.2, standalone or alongside shader parts) and transcode it through
/// [`serialize_versioned_root_signature_desc`] into an `NYRS` + `NYRM` wire blob.
pub fn transcode_dxbc_rts0_to_nyrs_blob(bytes: &[u8]) -> Result<Vec<u8>, RootSignatureDecodeError> {
    let mut diag = base_refusal(bytes, "unsupported_format");
    let rts0 = extract_rts0_part(bytes, &mut diag)?;

    if rts0.len() < RTS0_HEADER_SIZE {
        if let Some(v) = read_u32_le(rts0, 0) {
            diag.version = RefusalRootSigVersion::Rts0(v);
        }
        diag.reason = "rts0_header_truncated";
        return Err(RootSignatureDecodeError::new(diag));
    }

    let version = read_u32_le(rts0, 0).unwrap_or(0);
    let num_parameters = read_u32_le(rts0, 4).unwrap_or(0);
    let parameters_offset = read_u32_le(rts0, 8).unwrap_or(0);
    let num_static_samplers = read_u32_le(rts0, 12).unwrap_or(0);
    let static_samplers_offset = read_u32_le(rts0, 16).unwrap_or(0);
    let flags = read_u32_le(rts0, 20).unwrap_or(0);
    diag.version = RefusalRootSigVersion::Rts0(version);

    if version != D3D_ROOT_SIGNATURE_VERSION_1_0
        && version != D3D_ROOT_SIGNATURE_VERSION_1_1
        && version != D3D_ROOT_SIGNATURE_VERSION_1_2
    {
        diag.reason = "unsupported_rts0_version";
        return Err(RootSignatureDecodeError::new(diag));
    }

    let param_count = num_parameters as usize;
    if param_count > MAX_ROOT_PARAMETERS {
        diag.reason = "rts0_too_many_parameters";
        return Err(RootSignatureDecodeError::new(diag));
    }
    if param_count > 0 {
        let params_start = parameters_offset as usize;
        let Some(params_bytes) = param_count.checked_mul(RTS0_PARAM_HEADER_SIZE) else {
            diag.reason = "rts0_parameters_out_of_bounds";
            return Err(RootSignatureDecodeError::new(diag));
        };
        let Some(params_end) = params_start.checked_add(params_bytes) else {
            diag.reason = "rts0_parameters_out_of_bounds";
            return Err(RootSignatureDecodeError::new(diag));
        };
        if params_start < RTS0_HEADER_SIZE || params_end > rts0.len() {
            diag.reason = "rts0_parameters_out_of_bounds";
            return Err(RootSignatureDecodeError::new(diag));
        }
    }

    let samplers = parse_static_samplers(
        rts0,
        version,
        num_static_samplers,
        static_samplers_offset,
        &mut diag,
    )?;

    if version == D3D_ROOT_SIGNATURE_VERSION_1_0 {
        transcode_rts0_v10(
            rts0,
            num_parameters,
            parameters_offset,
            samplers,
            flags,
            &mut diag,
        )
    } else {
        transcode_rts0_v11_or_v12(
            rts0,
            num_parameters,
            parameters_offset,
            samplers,
            flags,
            &mut diag,
        )
    }
}

/// Parse a standard DirectX Container (`DXBC`) with an `RTS0` part into a [`NyrsRootSignature`].
pub fn decode_dxbc_root_signature(
    bytes: &[u8],
) -> Result<NyrsRootSignature, RootSignatureDecodeError> {
    let nyrs_blob = transcode_dxbc_rts0_to_nyrs_blob(bytes)?;
    NyrsRootSignature::decode(&nyrs_blob)
        .ok_or_else(|| RootSignatureDecodeError::new(base_refusal(bytes, "nyrs_decode_failed")))
}

/// Decode either Nyxia's `NYRS` root-signature format or a standard `DXBC` container carrying an
/// `RTS0` part (standalone or inside a shader container).
pub fn decode_root_signature_blob(
    bytes: &[u8],
) -> Result<NyrsRootSignature, RootSignatureDecodeError> {
    if bytes.get(0..4) == Some(&NYRS_MAGIC) {
        if let Some(nyrs) = NyrsRootSignature::decode(bytes) {
            return Ok(nyrs);
        }
        let mut diag = base_refusal(bytes, "nyrs_decode_failed");
        if let Some(v) = read_u32_le(bytes, 4) {
            diag.version = RefusalRootSigVersion::Nyrs(v);
        }
        return Err(RootSignatureDecodeError::new(diag));
    }
    decode_dxbc_root_signature(bytes)
}

/// Decode either Nyxia's `NYRS` (+ optional `NYRM`) format or a standard `DXBC` container
/// carrying an `RTS0` part, returning both the [`NyrsRootSignature`] and per-parameter /
/// per-static-sampler `D3D12_SHADER_VISIBILITY` values.
pub(crate) fn decode_root_signature_blob_with_visibilities(
    bytes: &[u8],
) -> Result<
    (
        NyrsRootSignature,
        crate::root_sig_host::RootSignatureVisibilities,
    ),
    RootSignatureDecodeError,
> {
    if bytes.get(0..4) == Some(&NYRS_MAGIC) {
        let nyrs = decode_root_signature_blob(bytes)?;
        let visibilities = crate::root_sig_host::parse_nyrm_visibilities(bytes, &nyrs);
        return Ok((nyrs, visibilities));
    }
    let nyrs_blob = transcode_dxbc_rts0_to_nyrs_blob(bytes)?;
    let nyrs = NyrsRootSignature::decode(&nyrs_blob)
        .ok_or_else(|| RootSignatureDecodeError::new(base_refusal(bytes, "nyrs_decode_failed")))?;
    let visibilities = crate::root_sig_host::parse_nyrm_visibilities(&nyrs_blob, &nyrs);
    Ok((nyrs, visibilities))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::com::{E_INVALIDARG, IID_ID3D12ROOT_SIGNATURE, S_OK};
    use crate::create_device;
    use crate::root_sig::{ID3D12RootSignature, RootParamMeta};
    use crate::trace::{
        ROOT_SIGNATURE_DECODE_REFUSAL_CAP, emit_root_signature_decode_refusal_with,
        format_root_signature_decode_refusal,
    };
    use crate::types::{
        D3D12_DESCRIPTOR_RANGE_TYPE_CBV, D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
        D3D12_ROOT_SIGNATURE_FLAG_NONE, D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
        D3D12_SAMPLER_FLAG_NONE, D3D12_SHADER_VISIBILITY_ALL,
    };
    use gantry_host_api::HostGpu;
    use gantry_host_api::descriptor::DescriptorKind;
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::TableRange;
    use std::ffi::c_void;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    const D3D12_SHADER_VISIBILITY_VERTEX: u32 = 1;
    const D3D12_SHADER_VISIBILITY_HULL: u32 = 2;
    const D3D12_SHADER_VISIBILITY_DOMAIN: u32 = 3;
    const D3D12_SHADER_VISIBILITY_GEOMETRY: u32 = 4;
    const D3D12_SHADER_VISIBILITY_PIXEL: u32 = 5;
    const D3D12_SHADER_VISIBILITY_AMPLIFICATION: u32 = 6;
    const D3D12_SHADER_VISIBILITY_MESH: u32 = 7;

    /// Build a raw little-endian DXBC container with the given `(fourcc, payload)` parts.
    fn build_dxbc_container(parts: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let header_and_table = DXBC_HEADER_SIZE + parts.len() * 4;
        let mut total_size = header_and_table;
        for &(_, payload) in parts {
            total_size += DXBC_PART_HEADER_SIZE + payload.len();
        }
        let mut out = Vec::with_capacity(total_size);
        out.extend_from_slice(&DXBC_CONTAINER_MAGIC);
        // 16-byte digest (zeroed for clean-room test fixture).
        out.extend_from_slice(&[0u8; 16]);
        // Container version 1.0.
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(total_size as u32).to_le_bytes());
        out.extend_from_slice(&(parts.len() as u32).to_le_bytes());

        let mut next_offset = header_and_table;
        for &(_, payload) in parts {
            out.extend_from_slice(&(next_offset as u32).to_le_bytes());
            next_offset += DXBC_PART_HEADER_SIZE + payload.len();
        }
        for &(fourcc, payload) in parts {
            out.extend_from_slice(fourcc);
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            out.extend_from_slice(payload);
        }
        assert_eq!(out.len(), total_size);
        out
    }

    #[derive(Clone)]
    enum HandParam {
        Constants {
            shader_register: u32,
            register_space: u32,
            num_32bit_values: u32,
            visibility: u32,
        },
        Descriptor {
            param_type: u32,
            shader_register: u32,
            register_space: u32,
            flags: u32,
            visibility: u32,
        },
        Table {
            ranges: Vec<HandRange>,
            visibility: u32,
        },
    }

    #[derive(Clone, Copy)]
    struct HandRange {
        range_type: u32,
        num_descriptors: u32,
        base_shader_register: u32,
        register_space: u32,
        flags: u32,
        offset: u32,
    }

    #[derive(Clone, Copy)]
    struct HandSampler {
        desc: D3D12_STATIC_SAMPLER_DESC,
        flags: u32,
    }

    /// Hand-encode an `RTS0` part payload directly from the LLVM `DXContainer` binary layout.
    fn build_rts0_part(
        version: u32,
        params: &[HandParam],
        samplers: &[HandSampler],
        flags: u32,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        let params_offset = RTS0_HEADER_SIZE as u32;
        // Header placeholder (24 bytes); `static_samplers_offset` patched below.
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&(params.len() as u32).to_le_bytes());
        out.extend_from_slice(&params_offset.to_le_bytes());
        out.extend_from_slice(&(samplers.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());

        // Parameter header placeholders (12 bytes each).
        let hdr_start = out.len();
        out.resize(hdr_start + params.len() * RTS0_PARAM_HEADER_SIZE, 0);

        for (idx, param) in params.iter().enumerate() {
            let payload_offset = out.len() as u32;
            let (param_type, visibility) = match param {
                HandParam::Constants {
                    shader_register,
                    register_space,
                    num_32bit_values,
                    visibility,
                } => {
                    out.extend_from_slice(&shader_register.to_le_bytes());
                    out.extend_from_slice(&register_space.to_le_bytes());
                    out.extend_from_slice(&num_32bit_values.to_le_bytes());
                    (D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, *visibility)
                }
                HandParam::Descriptor {
                    param_type,
                    shader_register,
                    register_space,
                    flags,
                    visibility,
                } => {
                    out.extend_from_slice(&shader_register.to_le_bytes());
                    out.extend_from_slice(&register_space.to_le_bytes());
                    if version != D3D_ROOT_SIGNATURE_VERSION_1_0 {
                        out.extend_from_slice(&flags.to_le_bytes());
                    }
                    (*param_type, *visibility)
                }
                HandParam::Table { ranges, visibility } => {
                    let ranges_offset = (out.len() + RTS0_TABLE_HEADER_SIZE) as u32;
                    out.extend_from_slice(&(ranges.len() as u32).to_le_bytes());
                    out.extend_from_slice(&ranges_offset.to_le_bytes());
                    for r in ranges {
                        out.extend_from_slice(&r.range_type.to_le_bytes());
                        out.extend_from_slice(&r.num_descriptors.to_le_bytes());
                        out.extend_from_slice(&r.base_shader_register.to_le_bytes());
                        out.extend_from_slice(&r.register_space.to_le_bytes());
                        if version == D3D_ROOT_SIGNATURE_VERSION_1_0 {
                            out.extend_from_slice(&r.offset.to_le_bytes());
                        } else {
                            out.extend_from_slice(&r.flags.to_le_bytes());
                            out.extend_from_slice(&r.offset.to_le_bytes());
                        }
                    }
                    (D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, *visibility)
                }
            };
            let h = hdr_start + idx * RTS0_PARAM_HEADER_SIZE;
            out[h..h + 4].copy_from_slice(&param_type.to_le_bytes());
            out[h + 4..h + 8].copy_from_slice(&visibility.to_le_bytes());
            out[h + 8..h + 12].copy_from_slice(&payload_offset.to_le_bytes());
        }

        let samplers_offset = out.len() as u32;
        out[16..20].copy_from_slice(&samplers_offset.to_le_bytes());
        for s in samplers {
            let d = s.desc;
            out.extend_from_slice(&d.filter.to_le_bytes());
            out.extend_from_slice(&d.address_u.to_le_bytes());
            out.extend_from_slice(&d.address_v.to_le_bytes());
            out.extend_from_slice(&d.address_w.to_le_bytes());
            out.extend_from_slice(&d.mip_lod_bias.to_le_bytes());
            out.extend_from_slice(&d.max_anisotropy.to_le_bytes());
            out.extend_from_slice(&d.comparison_func.to_le_bytes());
            out.extend_from_slice(&d.border_color.to_le_bytes());
            out.extend_from_slice(&d.min_lod.to_le_bytes());
            out.extend_from_slice(&d.max_lod.to_le_bytes());
            out.extend_from_slice(&d.shader_register.to_le_bytes());
            out.extend_from_slice(&d.register_space.to_le_bytes());
            out.extend_from_slice(&d.shader_visibility.to_le_bytes());
            if version == D3D_ROOT_SIGNATURE_VERSION_1_2 {
                out.extend_from_slice(&s.flags.to_le_bytes());
            }
        }
        out
    }

    /// Serialize the same description through Nyxia's own `serialize_versioned_root_signature_desc`.
    fn serialize_via_nyxia(
        version: u32,
        params: &[HandParam],
        samplers: &[HandSampler],
        flags: u32,
    ) -> Vec<u8> {
        let d3d_samplers: Vec<D3D12_STATIC_SAMPLER_DESC> = samplers
            .iter()
            .map(|s| {
                let mut d = s.desc;
                d.border_color = match d.border_color {
                    D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK_UINT => 1,
                    D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE_UINT => 2,
                    other => other,
                };
                d
            })
            .collect();

        if version == D3D_ROOT_SIGNATURE_VERSION_1_0 {
            let mut ranges_storage: Vec<Box<[D3D12_DESCRIPTOR_RANGE]>> = Vec::new();
            let mut d3d_params = Vec::with_capacity(params.len());
            for p in params {
                if let HandParam::Table { ranges, .. } = p {
                    let b: Box<[D3D12_DESCRIPTOR_RANGE]> = ranges
                        .iter()
                        .map(|r| D3D12_DESCRIPTOR_RANGE {
                            range_type: r.range_type,
                            num_descriptors: r.num_descriptors,
                            base_shader_register: r.base_shader_register,
                            register_space: r.register_space,
                            offset_in_descriptors_from_table_start: r.offset,
                        })
                        .collect::<Vec<_>>()
                        .into_boxed_slice();
                    ranges_storage.push(b);
                }
            }
            let mut tbl_idx = 0usize;
            for p in params {
                match p {
                    HandParam::Constants {
                        shader_register,
                        register_space,
                        num_32bit_values,
                        visibility,
                    } => d3d_params.push(D3D12_ROOT_PARAMETER {
                        parameter_type: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                        u: D3D12_ROOT_PARAMETER_UNION {
                            constants: D3D12_ROOT_CONSTANTS {
                                shader_register: *shader_register,
                                register_space: *register_space,
                                num_32bit_values: *num_32bit_values,
                            },
                        },
                        shader_visibility: *visibility,
                    }),
                    HandParam::Descriptor {
                        param_type,
                        shader_register,
                        register_space,
                        visibility,
                        ..
                    } => d3d_params.push(D3D12_ROOT_PARAMETER {
                        parameter_type: *param_type,
                        u: D3D12_ROOT_PARAMETER_UNION {
                            descriptor: D3D12_ROOT_DESCRIPTOR {
                                shader_register: *shader_register,
                                register_space: *register_space,
                            },
                        },
                        shader_visibility: *visibility,
                    }),
                    HandParam::Table { visibility, .. } => {
                        let slice = &ranges_storage[tbl_idx];
                        tbl_idx += 1;
                        d3d_params.push(D3D12_ROOT_PARAMETER {
                            parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                            u: D3D12_ROOT_PARAMETER_UNION {
                                descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE {
                                    num_descriptor_ranges: slice.len() as u32,
                                    p_descriptor_ranges: if slice.is_empty() {
                                        std::ptr::null()
                                    } else {
                                        slice.as_ptr()
                                    },
                                },
                            },
                            shader_visibility: *visibility,
                        });
                    }
                }
            }
            let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
                version: D3D_ROOT_SIGNATURE_VERSION_1_0,
                u: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION {
                    desc_1_0: D3D12_ROOT_SIGNATURE_DESC {
                        num_parameters: d3d_params.len() as u32,
                        p_parameters: if d3d_params.is_empty() {
                            std::ptr::null()
                        } else {
                            d3d_params.as_ptr()
                        },
                        num_static_samplers: d3d_samplers.len() as u32,
                        p_static_samplers: if d3d_samplers.is_empty() {
                            std::ptr::null()
                        } else {
                            d3d_samplers.as_ptr()
                        },
                        flags,
                    },
                },
            };
            let out = unsafe { serialize_versioned_root_signature_desc(&desc) }.expect("serialize");
            drop(d3d_params);
            drop(ranges_storage);
            drop(d3d_samplers);
            out
        } else {
            let mut ranges_storage: Vec<Box<[D3D12_DESCRIPTOR_RANGE1]>> = Vec::new();
            let mut d3d_params = Vec::with_capacity(params.len());
            for p in params {
                if let HandParam::Table { ranges, .. } = p {
                    let b: Box<[D3D12_DESCRIPTOR_RANGE1]> = ranges
                        .iter()
                        .map(|r| D3D12_DESCRIPTOR_RANGE1 {
                            range_type: r.range_type,
                            num_descriptors: r.num_descriptors,
                            base_shader_register: r.base_shader_register,
                            register_space: r.register_space,
                            flags: r.flags,
                            offset_in_descriptors_from_table_start: r.offset,
                        })
                        .collect::<Vec<_>>()
                        .into_boxed_slice();
                    ranges_storage.push(b);
                }
            }
            let mut tbl_idx = 0usize;
            for p in params {
                match p {
                    HandParam::Constants {
                        shader_register,
                        register_space,
                        num_32bit_values,
                        visibility,
                    } => d3d_params.push(D3D12_ROOT_PARAMETER1 {
                        parameter_type: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                        u: D3D12_ROOT_PARAMETER1_UNION {
                            constants: D3D12_ROOT_CONSTANTS {
                                shader_register: *shader_register,
                                register_space: *register_space,
                                num_32bit_values: *num_32bit_values,
                            },
                        },
                        shader_visibility: *visibility,
                    }),
                    HandParam::Descriptor {
                        param_type,
                        shader_register,
                        register_space,
                        flags,
                        visibility,
                    } => d3d_params.push(D3D12_ROOT_PARAMETER1 {
                        parameter_type: *param_type,
                        u: D3D12_ROOT_PARAMETER1_UNION {
                            descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                shader_register: *shader_register,
                                register_space: *register_space,
                                flags: *flags,
                            },
                        },
                        shader_visibility: *visibility,
                    }),
                    HandParam::Table { visibility, .. } => {
                        let slice = &ranges_storage[tbl_idx];
                        tbl_idx += 1;
                        d3d_params.push(D3D12_ROOT_PARAMETER1 {
                            parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                            u: D3D12_ROOT_PARAMETER1_UNION {
                                descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                    num_descriptor_ranges: slice.len() as u32,
                                    p_descriptor_ranges: if slice.is_empty() {
                                        std::ptr::null()
                                    } else {
                                        slice.as_ptr()
                                    },
                                },
                            },
                            shader_visibility: *visibility,
                        });
                    }
                }
            }
            let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
                version: D3D_ROOT_SIGNATURE_VERSION_1_1,
                u: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION {
                    desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                        num_parameters: d3d_params.len() as u32,
                        p_parameters: if d3d_params.is_empty() {
                            std::ptr::null()
                        } else {
                            d3d_params.as_ptr()
                        },
                        num_static_samplers: d3d_samplers.len() as u32,
                        p_static_samplers: if d3d_samplers.is_empty() {
                            std::ptr::null()
                        } else {
                            d3d_samplers.as_ptr()
                        },
                        flags,
                    },
                },
            };
            let out = unsafe { serialize_versioned_root_signature_desc(&desc) }.expect("serialize");
            drop(d3d_params);
            drop(ranges_storage);
            drop(d3d_samplers);
            out
        }
    }

    fn rich_static_samplers() -> Vec<HandSampler> {
        vec![
            HandSampler {
                desc: D3D12_STATIC_SAMPLER_DESC {
                    filter: 0x55, // ANISOTROPIC
                    address_u: 1, // Wrap
                    address_v: 2, // Mirror
                    address_w: 3, // Clamp
                    mip_lod_bias: -0.5,
                    max_anisotropy: 8,
                    comparison_func: 1, // Never (ignored for non-comparison filter)
                    border_color: 1,    // OpaqueBlack
                    min_lod: 0.25,
                    max_lod: 12.0,
                    shader_register: 0,
                    register_space: 0,
                    shader_visibility: D3D12_SHADER_VISIBILITY_PIXEL,
                },
                flags: D3D12_SAMPLER_FLAG_NONE,
            },
            HandSampler {
                desc: D3D12_STATIC_SAMPLER_DESC {
                    filter: 0x95, // COMPARISON_MIN_MAG_MIP_LINEAR
                    address_u: 4, // Border
                    address_v: 5, // MirrorOnce
                    address_w: 4, // Border
                    mip_lod_bias: 1.25,
                    max_anisotropy: 4,  // Normalized to 1 by non-aniso filter
                    comparison_func: 4, // LessEqual
                    border_color: 2,    // OpaqueWhite
                    min_lod: 0.0,
                    max_lod: f32::MAX,
                    shader_register: 3,
                    register_space: 2,
                    shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
                },
                flags: D3D12_SAMPLER_FLAG_NONE,
            },
        ]
    }

    fn all_parameter_types() -> Vec<HandParam> {
        vec![
            HandParam::Constants {
                shader_register: 0,
                register_space: 0,
                num_32bit_values: 4,
                visibility: D3D12_SHADER_VISIBILITY_VERTEX,
            },
            HandParam::Descriptor {
                param_type: D3D12_ROOT_PARAMETER_TYPE_CBV,
                shader_register: 1,
                register_space: 0,
                flags: 0x4, // DATA_STATIC_WHILE_SET_AT_EXECUTE
                visibility: D3D12_SHADER_VISIBILITY_HULL,
            },
            HandParam::Descriptor {
                param_type: D3D12_ROOT_PARAMETER_TYPE_SRV,
                shader_register: 2,
                register_space: 1,
                flags: 0x2, // DATA_VOLATILE
                visibility: D3D12_SHADER_VISIBILITY_DOMAIN,
            },
            HandParam::Descriptor {
                param_type: D3D12_ROOT_PARAMETER_TYPE_UAV,
                shader_register: 3,
                register_space: 2,
                flags: 0x8, // DATA_STATIC
                visibility: D3D12_SHADER_VISIBILITY_GEOMETRY,
            },
            HandParam::Table {
                ranges: vec![
                    HandRange {
                        range_type: D3D12_DESCRIPTOR_RANGE_TYPE_CBV,
                        num_descriptors: 2,
                        base_shader_register: 4,
                        register_space: 0,
                        flags: 0x4,
                        offset: 0,
                    },
                    HandRange {
                        range_type: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                        num_descriptors: 5,
                        base_shader_register: 0,
                        register_space: 0,
                        flags: 0x2,
                        offset: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
                    },
                    HandRange {
                        range_type: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                        num_descriptors: u32::MAX, // unbounded
                        base_shader_register: 1,
                        register_space: 3,
                        flags: 0x1, // DESCRIPTORS_VOLATILE
                        offset: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
                    },
                ],
                visibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
            HandParam::Table {
                ranges: vec![HandRange {
                    range_type: D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
                    num_descriptors: 4,
                    base_shader_register: 1,
                    register_space: 0,
                    flags: 0x0,
                    offset: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
                }],
                visibility: D3D12_SHADER_VISIBILITY_MESH,
            },
        ]
    }

    #[test]
    fn dxbc_rts0_matches_serializer_across_all_versions_and_parameter_types() {
        let versions = [
            D3D_ROOT_SIGNATURE_VERSION_1_0,
            D3D_ROOT_SIGNATURE_VERSION_1_1,
            D3D_ROOT_SIGNATURE_VERSION_1_2,
        ];
        let full_params = all_parameter_types();
        let full_samplers = rich_static_samplers();

        // Test every individual parameter type + combined + heap flags across 1.0, 1.1, and 1.2.
        let cases: Vec<(&str, Vec<HandParam>, Vec<HandSampler>, u32)> = vec![
            (
                "empty",
                Vec::new(),
                Vec::new(),
                D3D12_ROOT_SIGNATURE_FLAG_NONE,
            ),
            (
                "constants_only",
                vec![full_params[0].clone()],
                Vec::new(),
                0x1,
            ),
            ("cbv_only", vec![full_params[1].clone()], Vec::new(), 0x0),
            ("srv_only", vec![full_params[2].clone()], Vec::new(), 0x0),
            ("uav_only", vec![full_params[3].clone()], Vec::new(), 0x0),
            (
                "multi_range_unbounded_table",
                vec![full_params[4].clone()],
                Vec::new(),
                0x0,
            ),
            (
                "sampler_table",
                vec![full_params[5].clone()],
                Vec::new(),
                0x0,
            ),
            (
                "static_samplers_only",
                Vec::new(),
                full_samplers.clone(),
                0x0,
            ),
            (
                "directly_indexed_resource_heap",
                Vec::new(),
                Vec::new(),
                D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
            ),
            (
                "directly_indexed_both_heaps",
                vec![full_params[0].clone()],
                Vec::new(),
                D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
                    | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            ),
            (
                "all_combined",
                full_params.clone(),
                full_samplers.clone(),
                D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
                    | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            ),
        ];

        for &version in &versions {
            for (name, params, samplers, flags) in &cases {
                let rts0 = build_rts0_part(version, params, samplers, *flags);
                let container = build_dxbc_container(&[(&RTS0_FOURCC, &rts0)]);

                let transcoded = transcode_dxbc_rts0_to_nyrs_blob(&container)
                    .unwrap_or_else(|e| panic!("v{version} {name} failed: {e}"));
                let expected_blob = serialize_via_nyxia(version, params, samplers, *flags);
                assert_eq!(
                    transcoded, expected_blob,
                    "v{version} {name}: transcoded NYRS+NYRM blob differed from serializer"
                );

                let decoded = decode_root_signature_blob(&container)
                    .unwrap_or_else(|e| panic!("v{version} {name} decode failed: {e}"));
                let expected = NyrsRootSignature::decode(&expected_blob).expect("decode expected");
                assert_eq!(decoded.parameters, expected.parameters, "v{version} {name}");
                assert_eq!(decoded.encode(), expected.encode(), "v{version} {name}");
            }
        }

        // Verify v1.2 UINT border colors and 56-byte static sampler stride explicitly.
        let v12_samplers = vec![
            HandSampler {
                desc: D3D12_STATIC_SAMPLER_DESC {
                    filter: 0x00,
                    address_u: 4,
                    address_v: 4,
                    address_w: 4,
                    mip_lod_bias: 0.0,
                    max_anisotropy: 1,
                    comparison_func: 1,
                    border_color: D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK_UINT,
                    min_lod: 0.0,
                    max_lod: 4.0,
                    shader_register: 0,
                    register_space: 0,
                    shader_visibility: D3D12_SHADER_VISIBILITY_AMPLIFICATION,
                },
                flags: D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR,
            },
            HandSampler {
                desc: D3D12_STATIC_SAMPLER_DESC {
                    filter: 0x15,
                    address_u: 4,
                    address_v: 4,
                    address_w: 4,
                    mip_lod_bias: 0.5,
                    max_anisotropy: 1,
                    comparison_func: 1,
                    border_color: D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE_UINT,
                    min_lod: 1.0,
                    max_lod: 8.0,
                    shader_register: 1,
                    register_space: 1,
                    shader_visibility: D3D12_SHADER_VISIBILITY_MESH,
                },
                flags: D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR,
            },
        ];
        let rts0_v12 = build_rts0_part(D3D_ROOT_SIGNATURE_VERSION_1_2, &[], &v12_samplers, 0);
        let container_v12 = build_dxbc_container(&[(&RTS0_FOURCC, &rts0_v12)]);
        let decoded_v12 = decode_root_signature_blob(&container_v12).expect("decode v1.2 uint");
        let expected_v12_blob =
            serialize_via_nyxia(D3D_ROOT_SIGNATURE_VERSION_1_2, &[], &v12_samplers, 0);
        let expected_v12 = NyrsRootSignature::decode(&expected_v12_blob).expect("decode expected");
        assert_eq!(decoded_v12.encode(), expected_v12.encode());

        // Empty 24-byte RTS0 with zeroed parameter/sampler offsets must also decode cleanly.
        let mut zero_off_rts0 = vec![0u8; RTS0_HEADER_SIZE];
        zero_off_rts0[0..4].copy_from_slice(&D3D_ROOT_SIGNATURE_VERSION_1_1.to_le_bytes());
        let zero_off_blob = build_dxbc_container(&[(&RTS0_FOURCC, &zero_off_rts0)]);
        let decoded_zero = decode_root_signature_blob(&zero_off_blob).expect("zero-offset empty");
        assert!(decoded_zero.parameters.is_empty());
        assert!(decoded_zero.static_samplers.is_empty());
    }

    #[test]
    fn dxbc_shader_container_with_code_and_rts0_decodes_and_without_rts0_refuses() {
        let params = all_parameter_types();
        let samplers = rich_static_samplers();
        let flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
        let rts0 = build_rts0_part(D3D_ROOT_SIGNATURE_VERSION_1_1, &params, &samplers, flags);

        // Synthetic placeholder shader parts surrounding RTS0.
        let fake_isgn = [0u8; 8];
        let fake_osgn = [0u8; 8];
        let fake_shex = [0x10u8; 32];
        let fake_dxil = [0x42u8; 48];
        let fake_psv0 = [0x01u8; 16];

        let with_shex = build_dxbc_container(&[
            (b"ISGN", &fake_isgn),
            (b"OSGN", &fake_osgn),
            (b"SHEX", &fake_shex),
            (&RTS0_FOURCC, &rts0),
        ]);
        let with_dxil = build_dxbc_container(&[
            (b"RDEF", &fake_isgn),
            (&RTS0_FOURCC, &rts0),
            (b"DXIL", &fake_dxil),
            (b"PSV0", &fake_psv0),
        ]);

        let expected = NyrsRootSignature::decode(&serialize_via_nyxia(
            D3D_ROOT_SIGNATURE_VERSION_1_1,
            &params,
            &samplers,
            flags,
        ))
        .expect("expected");
        assert_eq!(
            decode_root_signature_blob(&with_shex)
                .expect("shex+rts0")
                .encode(),
            expected.encode()
        );
        assert_eq!(
            decode_root_signature_blob(&with_dxil)
                .expect("dxil+rts0")
                .encode(),
            expected.encode()
        );

        // Shader container without RTS0 must be refused with part names intact.
        let without_rts0 = build_dxbc_container(&[
            (b"ISGN", &fake_isgn),
            (b"OSGN", &fake_osgn),
            (b"DXIL", &fake_dxil),
        ]);
        let err = decode_root_signature_blob(&without_rts0).expect_err("must refuse missing RTS0");
        assert_eq!(err.reason(), "missing_rts0_part");
        let info = err.refusal_info();
        assert_eq!(info.byte_len, without_rts0.len());
        assert_eq!(info.head_ascii, Some(DXBC_CONTAINER_MAGIC));
        assert_eq!(
            info.part_names,
            vec![
                SanitizedFourCc::Ascii(*b"ISGN"),
                SanitizedFourCc::Ascii(*b"OSGN"),
                SanitizedFourCc::Ascii(*b"DXIL"),
            ]
        );
        assert_eq!(info.version, RefusalRootSigVersion::None);
    }

    #[test]
    fn truncated_container_and_truncated_rts0_fail_cleanly_at_every_length() {
        let params = all_parameter_types();
        let samplers = rich_static_samplers();
        let flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;

        for version in [
            D3D_ROOT_SIGNATURE_VERSION_1_0,
            D3D_ROOT_SIGNATURE_VERSION_1_1,
            D3D_ROOT_SIGNATURE_VERSION_1_2,
        ] {
            let rts0 = build_rts0_part(version, &params, &samplers, flags);
            let full = build_dxbc_container(&[(&RTS0_FOURCC, &rts0)]);
            assert!(decode_root_signature_blob(&full).is_ok());

            // Truncate outer DXBC container at every byte boundary 0..full.len().
            for len in 0..full.len() {
                assert!(
                    decode_root_signature_blob(&full[..len]).is_err(),
                    "v{version}: truncated container len={len}/{} unexpectedly succeeded",
                    full.len()
                );
            }

            // Truncate inner RTS0 payload at every byte boundary 0..rts0.len() inside a valid DXBC.
            for len in 0..rts0.len() {
                let wrapped = build_dxbc_container(&[(&RTS0_FOURCC, &rts0[..len])]);
                assert!(
                    decode_root_signature_blob(&wrapped).is_err(),
                    "v{version}: truncated RTS0 len={len}/{} unexpectedly succeeded",
                    rts0.len()
                );
            }
        }
    }

    #[test]
    fn random_and_adversarial_blobs_never_panic_or_allocate_wildly() {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        // 256 deterministic pseudo-random slices across lengths 0..=255.
        for len in 0..256usize {
            let mut buf = vec![0u8; len];
            for b in &mut buf {
                *b = (next_u64() & 0xFF) as u8;
            }
            let _ = decode_root_signature_blob(&buf);
            // Also force DXBC and NYRS prefixes to stress deeper parsers.
            if len >= 4 {
                buf[..4].copy_from_slice(&DXBC_CONTAINER_MAGIC);
                let _ = decode_root_signature_blob(&buf);
                buf[..4].copy_from_slice(&NYRS_MAGIC);
                let _ = decode_root_signature_blob(&buf);
            }
        }

        // Huge part count in a small buffer -> refused before allocation.
        let mut huge_parts = vec![0u8; DXBC_HEADER_SIZE];
        huge_parts[..4].copy_from_slice(&DXBC_CONTAINER_MAGIC);
        huge_parts[24..28].copy_from_slice(&(DXBC_HEADER_SIZE as u32).to_le_bytes());
        huge_parts[28..32].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            decode_root_signature_blob(&huge_parts)
                .unwrap_err()
                .reason(),
            "dxbc_too_many_parts"
        );

        // Unknown RTS0 version (0 and 4).
        for bad_ver in [0u32, 4u32, u32::MAX] {
            let rts0 = build_rts0_part(bad_ver, &[], &[], 0);
            let blob = build_dxbc_container(&[(&RTS0_FOURCC, &rts0)]);
            let err = decode_root_signature_blob(&blob).expect_err("bad version");
            assert_eq!(err.reason(), "unsupported_rts0_version");
            assert_eq!(
                err.refusal_info().version,
                RefusalRootSigVersion::Rts0(bad_ver)
            );
        }

        // Unknown parameter type (5).
        let mut bad_param_rts0 = build_rts0_part(
            D3D_ROOT_SIGNATURE_VERSION_1_0,
            &[HandParam::Constants {
                shader_register: 0,
                register_space: 0,
                num_32bit_values: 1,
                visibility: D3D12_SHADER_VISIBILITY_ALL,
            }],
            &[],
            0,
        );
        bad_param_rts0[RTS0_HEADER_SIZE..RTS0_HEADER_SIZE + 4].copy_from_slice(&5u32.to_le_bytes());
        let bad_param_blob = build_dxbc_container(&[(&RTS0_FOURCC, &bad_param_rts0)]);
        assert_eq!(
            decode_root_signature_blob(&bad_param_blob)
                .unwrap_err()
                .reason(),
            "rts0_unknown_parameter_type"
        );

        // Huge parameter count and huge static sampler count inside RTS0 header.
        let mut huge_params_rts0 = vec![0u8; RTS0_HEADER_SIZE];
        huge_params_rts0[0..4].copy_from_slice(&D3D_ROOT_SIGNATURE_VERSION_1_1.to_le_bytes());
        huge_params_rts0[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        huge_params_rts0[8..12].copy_from_slice(&(RTS0_HEADER_SIZE as u32).to_le_bytes());
        let huge_params_blob = build_dxbc_container(&[(&RTS0_FOURCC, &huge_params_rts0)]);
        assert_eq!(
            decode_root_signature_blob(&huge_params_blob)
                .unwrap_err()
                .reason(),
            "rts0_too_many_parameters"
        );

        let mut huge_samplers_rts0 = vec![0u8; RTS0_HEADER_SIZE];
        huge_samplers_rts0[0..4].copy_from_slice(&D3D_ROOT_SIGNATURE_VERSION_1_1.to_le_bytes());
        huge_samplers_rts0[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        huge_samplers_rts0[16..20].copy_from_slice(&(RTS0_HEADER_SIZE as u32).to_le_bytes());
        let huge_samplers_blob = build_dxbc_container(&[(&RTS0_FOURCC, &huge_samplers_rts0)]);
        assert_eq!(
            decode_root_signature_blob(&huge_samplers_blob)
                .unwrap_err()
                .reason(),
            "rts0_too_many_static_samplers"
        );

        // Unsupported v1.2 non-normalized static sampler flag must be refused.
        let non_norm = vec![HandSampler {
            desc: D3D12_STATIC_SAMPLER_DESC::default(),
            flags: D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES,
        }];
        let non_norm_rts0 = build_rts0_part(D3D_ROOT_SIGNATURE_VERSION_1_2, &[], &non_norm, 0);
        let non_norm_blob = build_dxbc_container(&[(&RTS0_FOURCC, &non_norm_rts0)]);
        assert_eq!(
            decode_root_signature_blob(&non_norm_blob)
                .unwrap_err()
                .reason(),
            "rts0_unsupported_static_sampler_flags"
        );

        // Duplicate RTS0 parts must be refused.
        let empty_rts0 = build_rts0_part(D3D_ROOT_SIGNATURE_VERSION_1_0, &[], &[], 0);
        let dup_blob =
            build_dxbc_container(&[(&RTS0_FOURCC, &empty_rts0), (&RTS0_FOURCC, &empty_rts0)]);
        assert_eq!(
            decode_root_signature_blob(&dup_blob).unwrap_err().reason(),
            "duplicate_rts0_part"
        );

        // Aliasing descriptor-table offsets cannot amplify total ranges past MAX_TOTAL_RANGES.
        let mut alias_rts0 = Vec::new();
        let alias_param_count = 5u32;
        let tbl_off =
            (RTS0_HEADER_SIZE + (alias_param_count as usize) * RTS0_PARAM_HEADER_SIZE) as u32;
        let ranges_off = tbl_off + RTS0_TABLE_HEADER_SIZE as u32;
        alias_rts0.extend_from_slice(&D3D_ROOT_SIGNATURE_VERSION_1_0.to_le_bytes());
        alias_rts0.extend_from_slice(&alias_param_count.to_le_bytes());
        alias_rts0.extend_from_slice(&(RTS0_HEADER_SIZE as u32).to_le_bytes());
        alias_rts0.extend_from_slice(&0u32.to_le_bytes());
        alias_rts0.extend_from_slice(&0u32.to_le_bytes());
        alias_rts0.extend_from_slice(&0u32.to_le_bytes());
        for _ in 0..alias_param_count {
            alias_rts0.extend_from_slice(&D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE.to_le_bytes());
            alias_rts0.extend_from_slice(&D3D12_SHADER_VISIBILITY_ALL.to_le_bytes());
            alias_rts0.extend_from_slice(&tbl_off.to_le_bytes());
        }
        alias_rts0.extend_from_slice(&(MAX_RANGES_PER_TABLE as u32).to_le_bytes());
        alias_rts0.extend_from_slice(&ranges_off.to_le_bytes());
        alias_rts0.resize(
            ranges_off as usize + MAX_RANGES_PER_TABLE * RTS0_RANGE_V1_SIZE,
            0,
        );
        let alias_blob = build_dxbc_container(&[(&RTS0_FOURCC, &alias_rts0)]);
        assert_eq!(
            decode_root_signature_blob(&alias_blob)
                .unwrap_err()
                .reason(),
            "rts0_too_many_descriptor_ranges"
        );
    }

    #[test]
    fn refusal_line_formats_printable_or_binary_head_parts_version_and_caps_at_eight() {
        let bin_err = decode_root_signature_blob(&[0x00, 0xFF, 0x10, 0x7F, 0xAA, 0xBB])
            .expect_err("binary blob");
        let bin_line = format_root_signature_decode_refusal(bin_err.refusal_info());
        assert_eq!(
            bin_line,
            "[nyxia-d3d12] create_root_signature_error stage=decode hr=0x80070057 (E_INVALIDARG) len=6 head=binary parts=[] version=none reason=unsupported_format"
        );
        // Only the HRESULT carries `0x`; zero raw payload hex or pointers.
        assert_eq!(bin_line.matches("0x").count(), 1);

        let short_err = decode_root_signature_blob(b"DXB").expect_err("short blob");
        let short_line = format_root_signature_decode_refusal(short_err.refusal_info());
        assert!(short_line.contains("len=3 head=binary"), "{short_line}");

        let bad_ver_rts0 = build_rts0_part(9, &[], &[], 0);
        let bad_ver_blob = build_dxbc_container(&[
            (b"ISGN", &[0u8; 8]),
            (&RTS0_FOURCC, &bad_ver_rts0),
            (&[0x01, 0x02, 0x03, 0x04], &[0u8; 4]),
        ]);
        let bad_ver_err = decode_root_signature_blob(&bad_ver_blob).expect_err("bad ver");
        let bad_ver_line = format_root_signature_decode_refusal(bad_ver_err.refusal_info());
        assert_eq!(
            bad_ver_line,
            format!(
                "[nyxia-d3d12] create_root_signature_error stage=decode hr=0x80070057 (E_INVALIDARG) len={} head=\"DXBC\" parts=[ISGN,RTS0,binary] version=unknown(9) reason=unsupported_rts0_version",
                bad_ver_blob.len()
            )
        );
        assert_eq!(bad_ver_line.matches("0x").count(), 1);
        assert!(!bad_ver_line.contains('\n') && !bad_ver_line.contains('\r'));

        // Verify the process cap helper emits at most 8 lines.
        let budget = AtomicU32::new(0);
        let mut emitted = Vec::new();
        for _ in 0..(ROOT_SIGNATURE_DECODE_REFUSAL_CAP + 5) {
            emit_root_signature_decode_refusal_with(
                &budget,
                ROOT_SIGNATURE_DECODE_REFUSAL_CAP,
                bad_ver_err.refusal_info(),
                |line| emitted.push(line),
            );
        }
        assert_eq!(emitted.len(), 8);
        assert_eq!(ROOT_SIGNATURE_DECODE_REFUSAL_CAP, 8);
        assert_eq!(budget.load(Ordering::Relaxed), 8);
    }

    #[test]
    fn dev_create_root_signature_accepts_dxbc_rts0_on_mock_host_and_refuses_missing_rts0() {
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let dev = create_device(Arc::clone(&host));

        // Build a v1.1 shader container holding ISGN + DXIL + RTS0 (constants, CBV, multi-range
        // descriptor table with OFFSET_APPEND, and static sampler).
        let params = vec![
            HandParam::Constants {
                shader_register: 0,
                register_space: 0,
                num_32bit_values: 4,
                visibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            HandParam::Descriptor {
                param_type: D3D12_ROOT_PARAMETER_TYPE_CBV,
                shader_register: 1,
                register_space: 0,
                flags: 0x4,
                visibility: D3D12_SHADER_VISIBILITY_VERTEX,
            },
            HandParam::Table {
                ranges: vec![
                    HandRange {
                        range_type: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                        num_descriptors: 2,
                        base_shader_register: 0,
                        register_space: 0,
                        flags: 0x2,
                        offset: 0,
                    },
                    HandRange {
                        range_type: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                        num_descriptors: 3,
                        base_shader_register: 0,
                        register_space: 0,
                        flags: 0x2,
                        offset: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
                    },
                ],
                visibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
        ];
        let samplers = vec![HandSampler {
            desc: D3D12_STATIC_SAMPLER_DESC {
                filter: 0x15, // MIN_MAG_MIP_LINEAR (non-anisotropic for MockHost)
                address_u: 1, // Wrap
                address_v: 2, // Mirror
                address_w: 3, // Clamp
                mip_lod_bias: -0.5,
                max_anisotropy: 1,
                comparison_func: 1,
                border_color: 1, // OpaqueBlack
                min_lod: 0.0,
                max_lod: 12.0,
                shader_register: 0,
                register_space: 0,
                shader_visibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
            flags: D3D12_SAMPLER_FLAG_NONE,
        }];
        let flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
        let rts0 = build_rts0_part(D3D_ROOT_SIGNATURE_VERSION_1_1, &params, &samplers, flags);
        let container = build_dxbc_container(&[
            (b"ISGN", &[0u8; 8]),
            (b"DXIL", &[0x55u8; 24]),
            (&RTS0_FOURCC, &rts0),
        ]);

        let expected = NyrsRootSignature::decode(&serialize_via_nyxia(
            D3D_ROOT_SIGNATURE_VERSION_1_1,
            &params,
            &samplers,
            flags,
        ))
        .expect("expected nyrs");

        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            ((*dev.vtbl).create_root_signature)(
                dev.as_void_ptr(),
                0,
                container.as_ptr().cast::<c_void>(),
                container.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!rs_ptr.is_null());

        unsafe {
            let rs = &*(rs_ptr as *const ID3D12RootSignature);
            assert_eq!(
                rs.state.parameters,
                vec![
                    RootParamMeta::Constants {
                        shader_register: 0,
                        register_space: 0,
                        dword_count: 4,
                    },
                    RootParamMeta::Cbv {
                        shader_register: 1,
                        register_space: 0,
                    },
                    RootParamMeta::Table {
                        shader_register: 0,
                        register_space: 0,
                        ranges: vec![
                            TableRange::new(DescriptorKind::ShaderResourceView, 2),
                            TableRange::new(DescriptorKind::UnorderedAccessView, 3),
                        ],
                    },
                ]
            );
            assert_eq!(rs.state.parameters, expected.parameters);
            assert_eq!(
                rs.state.static_samplers.len(),
                expected.static_samplers.len()
            );
            let reconstructed = NyrsRootSignature {
                parameters: rs.state.parameters.clone(),
                static_samplers: rs.state.static_samplers.clone(),
            };
            assert_eq!(reconstructed.encode(), expected.encode());
            ((*rs.vtbl).unknown.release)(rs_ptr);
        }

        // Passing a DXBC shader container with no RTS0 part fails with E_INVALIDARG and null out.
        let no_rts0 = build_dxbc_container(&[(b"ISGN", &[0u8; 8]), (b"DXIL", &[0x55u8; 24])]);
        let mut bad_rs: *mut c_void = 1usize as *mut c_void;
        let hr_bad = unsafe {
            ((*dev.vtbl).create_root_signature)(
                dev.as_void_ptr(),
                0,
                no_rts0.as_ptr().cast::<c_void>(),
                no_rts0.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut bad_rs,
            )
        };
        assert_eq!(hr_bad, E_INVALIDARG);
        assert!(bad_rs.is_null());
    }
}
