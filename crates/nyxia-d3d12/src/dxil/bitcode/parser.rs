use std::collections::{HashMap, HashSet};

use crate::dxil::audit::DxilAuditIssue;
use crate::dxil::consts::*;
use crate::dxil::ir::*;
use crate::dxil::{DxilProgramHeader, LLVM_BITCODE_MAGIC};
use crate::shader::ShaderBridgeError;

use super::reader::{
    Abbrev, AbbrevOp, BitReader, BlockFrame, decode_abbrev_record, parse_abbrev_op,
};

pub(super) struct BitcodeParser<'a> {
    pub(super) audit: Option<&'a mut Vec<DxilAuditIssue>>,
    pub(super) stack: Vec<BlockFrame>,
    pub(super) blockinfo_abbrevs: HashMap<u32, Vec<Abbrev>>,
    pub(super) abbrev_width: u32,

    pub(super) types: Vec<LlvmType>,
    pub(super) struct_name_pending: bool,
    pub(super) global_consts: HashMap<usize, LlvmConst>,
    pub(super) global_vars: HashMap<usize, usize>,
    pub(super) global_var_metas: HashMap<usize, GlobalVarMeta>,
    pub(super) aliases: HashMap<usize, usize>,
    pub(super) global_val_types: Vec<usize>,
    pub(super) value_names: HashMap<usize, String>,
    pub(super) functions: Vec<LlvmFunction>,
    pub(super) func_bodies_parsed: Vec<bool>,
    pub(super) module_values_frozen: bool,
    pub(super) metadata_items: Vec<MetadataItem>,
    pub(super) named_metadata: HashMap<String, Vec<usize>>,
    pub(super) pending_md_name: Option<String>,

    pub(super) cur_const_ty: usize,
    pub(super) active_func: Option<LlvmFunction>,
    pub(super) active_func_idx: Option<usize>,
    pub(super) func_next_val: usize,
    pub(super) audit_tainted_vals: HashSet<usize>,
    pub(super) pending_fwd_vals: Vec<(usize, &'static str)>,
    pub(super) pending_switch_conds: Vec<(usize, u32)>,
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
    audit: Option<&mut Vec<DxilAuditIssue>>,
) -> Result<DxilModule, ShaderBridgeError> {
    if bitcode.len() < 4 || bitcode[..4] != LLVM_BITCODE_MAGIC {
        return Err(ShaderBridgeError::Malformed("invalid LLVM bitcode magic"));
    }
    let mut r = BitReader::new(bitcode)?;
    r.bit_pos = 32;

    let mut parser = BitcodeParser::new(audit);
    parser.parse_stream(&mut r)?;
    parser.finalize(header)
}

impl<'a> BitcodeParser<'a> {
    fn new(audit: Option<&'a mut Vec<DxilAuditIssue>>) -> Self {
        Self {
            audit,
            stack: Vec::new(),
            blockinfo_abbrevs: HashMap::new(),
            abbrev_width: 2,
            types: Vec::new(),
            struct_name_pending: false,
            global_consts: HashMap::new(),
            global_vars: HashMap::new(),
            global_var_metas: HashMap::new(),
            aliases: HashMap::new(),
            global_val_types: Vec::new(),
            value_names: HashMap::new(),
            functions: Vec::new(),
            func_bodies_parsed: Vec::new(),
            module_values_frozen: false,
            metadata_items: Vec::new(),
            named_metadata: HashMap::new(),
            pending_md_name: None,
            cur_const_ty: 0,
            active_func: None,
            active_func_idx: None,
            func_next_val: 0,
            audit_tainted_vals: HashSet::new(),
            pending_fwd_vals: Vec::new(),
            pending_switch_conds: Vec::new(),
        }
    }

    fn parse_stream(&mut self, r: &mut BitReader<'_>) -> Result<(), ShaderBridgeError> {
        while r.bit_pos < r.total_bits {
            if let Some(top) = self.stack.last() {
                if r.bit_pos >= top.end_bit {
                    return Err(ShaderBridgeError::Malformed("bitcode block overrun"));
                }
            }
            let abbrev_id = r.read_bits(self.abbrev_width)? as u32;
            match abbrev_id {
                0 => self.handle_end_block(r)?,
                1 => self.handle_enter_subblock(r)?,
                2 => self.handle_define_abbrev(r)?,
                _ => self.dispatch_record(r, abbrev_id)?,
            }
        }
        Ok(())
    }

    fn handle_end_block(&mut self, r: &mut BitReader<'_>) -> Result<(), ShaderBridgeError> {
        // END_BLOCK
        r.align_32()?;
        let frame = self
            .stack
            .pop()
            .ok_or(ShaderBridgeError::Malformed("END_BLOCK at root"))?;
        if frame.block_id == FUNCTION_BLOCK_ID {
            let f = self.active_func.take().ok_or(ShaderBridgeError::Malformed(
                "DXIL function block without body",
            ))?;
            if self.audit.is_none() {
                for (val, err) in self.pending_fwd_vals.drain(..) {
                    if val >= f.val_types.len() {
                        return Err(ShaderBridgeError::Malformed(err));
                    }
                }
                for (cond, width) in self.pending_switch_conds.drain(..) {
                    match f.val_types.get(cond).and_then(|&t| self.types.get(t)) {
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
                self.pending_fwd_vals.clear();
                self.pending_switch_conds.clear();
            }
            let idx = self
                .active_func_idx
                .take()
                .ok_or(ShaderBridgeError::Malformed(
                    "DXIL function block without body",
                ))?;
            if let Some(slot) = self.functions.get_mut(idx) {
                *slot = f;
            } else {
                return Err(ShaderBridgeError::Malformed(
                    "DXIL function block without declaration",
                ));
            }
        }
        self.abbrev_width = frame.abbrev_width;

        Ok(())
    }

    fn handle_enter_subblock(&mut self, r: &mut BitReader<'_>) -> Result<(), ShaderBridgeError> {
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
        let inherited = self
            .blockinfo_abbrevs
            .get(&block_id)
            .cloned()
            .unwrap_or_default();
        if block_id == FUNCTION_BLOCK_ID {
            self.module_values_frozen = true;
            if self.active_func.is_some() {
                return Err(ShaderBridgeError::Malformed("nested DXIL function block"));
            }
            let idx = (0..self.functions.len())
                .find(|&i| !self.functions[i].is_proto && !self.func_bodies_parsed[i])
                .ok_or(ShaderBridgeError::Malformed(
                    "DXIL function block has no matching function declaration",
                ))?;
            let params = match self.types.get(self.functions[idx].ty_id) {
                Some(LlvmType::Function { params, .. }) => params.clone(),
                _ => {
                    return Err(ShaderBridgeError::Malformed(
                        "DXIL function type is invalid",
                    ));
                }
            };
            let mut f = self.functions[idx].clone();
            f.blocks.clear();
            f.consts.clear();
            f.cur_bb = 0;
            f.val_types = self.global_val_types.clone();
            for &p in &params {
                f.val_types.push(p);
            }
            self.func_next_val = f.val_types.len();
            self.audit_tainted_vals.clear();
            self.pending_fwd_vals.clear();
            self.pending_switch_conds.clear();
            self.func_bodies_parsed[idx] = true;
            self.active_func = Some(f);
            self.active_func_idx = Some(idx);
        }
        self.stack.push(BlockFrame {
            block_id,
            abbrev_width: self.abbrev_width,
            end_bit,
            abbrevs: inherited,
            current_setbid: 0,
        });
        self.abbrev_width = new_width;

        Ok(())
    }

    fn handle_define_abbrev(&mut self, r: &mut BitReader<'_>) -> Result<(), ShaderBridgeError> {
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
            let op = parse_abbrev_op(r, false)?;
            if matches!(op, AbbrevOp::Array(_)) {
                i += 2;
            } else {
                i += 1;
            }
            ops.push(op);
        }
        let abbrev = Abbrev { ops };
        let top = self
            .stack
            .last_mut()
            .ok_or(ShaderBridgeError::Malformed("DEFINE_ABBREV at root"))?;
        if top.block_id == BLOCKINFO_BLOCK_ID {
            self.blockinfo_abbrevs
                .entry(top.current_setbid)
                .or_default()
                .push(abbrev);
        } else {
            top.abbrevs.push(abbrev);
        }

        Ok(())
    }

    fn dispatch_record(
        &mut self,
        r: &mut BitReader<'_>,
        abbrev_id: u32,
    ) -> Result<(), ShaderBridgeError> {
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
            let top = self
                .stack
                .last()
                .ok_or(ShaderBridgeError::Malformed("abbrev record at root"))?;
            let idx = (abbrev_id - 4) as usize;
            let abbrev = top
                .abbrevs
                .get(idx)
                .ok_or(ShaderBridgeError::Malformed("undefined abbrev ID"))?;
            decode_abbrev_record(r, abbrev)?
        };

        let cur_block = self.stack.last_mut().map(|f| f.block_id).unwrap_or(0);
        match cur_block {
            BLOCKINFO_BLOCK_ID => self.parse_blockinfo_record(code, &ops),
            MODULE_BLOCK_ID => self.parse_module_record(code, &ops)?,
            TYPE_BLOCK_ID_NEW => self.parse_type_record(code, &ops)?,
            CONSTANTS_BLOCK_ID => self.parse_constant_record(code, ops)?,
            VALUE_SYMTAB_BLOCK_ID => self.parse_symtab_record(code, &ops)?,
            METADATA_BLOCK_ID => self.parse_metadata_record(code, &ops),
            FUNCTION_BLOCK_ID => self.parse_function_record(code, ops)?,
            _ => {}
        }
        Ok(())
    }
}
