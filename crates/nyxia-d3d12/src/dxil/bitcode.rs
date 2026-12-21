use std::collections::HashMap;

use crate::shader::ShaderBridgeError;

use super::audit::DxilAuditIssue;
use super::consts::*;
use super::inline::*;
use super::ir::*;
use super::{DxilProgramHeader, LLVM_BITCODE_MAGIC};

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

pub(super) fn decode_sign_rotated(v: u64) -> i64 {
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
