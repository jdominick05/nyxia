//! Clean-room synthetic DXIL SM 6.0 tests for 64-bit integer arithmetic, casts,
//! and comparisons lowered purely over 32-bit `uvec2` (issue #191).

use std::collections::HashMap;
use std::io::Write;
use std::process::{Command, Stdio};

use gantry_host_api::pipeline::ShaderStage;
use nyxia_d3d12::dxil::compile_dxil_to_spirv;
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::shader::ShaderBridgeError;

const LLVM_BITCODE_MAGIC: &[u8] = b"BC\xC0\xDE";

// SPIR-V opcodes & constants used in assertions.
const OP_CAPABILITY: u16 = 17;
const OP_EXTENSION: u16 = 10;
const OP_MEMORY_MODEL: u16 = 14;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_STRUCT: u16 = 30;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_STORE: u16 = 62;
const OP_I_ADD_CARRY: u16 = 149;
const OP_I_SUB_BORROW: u16 = 150;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_AND: u16 = 167;
const OP_U_GREATER_THAN: u16 = 172;
const OP_S_GREATER_THAN: u16 = 173;
const OP_U_GREATER_THAN_EQUAL: u16 = 174;
const OP_U_LESS_THAN: u16 = 176;
const OP_S_LESS_THAN: u16 = 177;
const OP_U_LESS_THAN_EQUAL: u16 = 178;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;

const CAP_INT64: u32 = 11;
const CAP_PSB_ADDRESSES: u32 = 5347;
const ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
const MEM_MODEL_GLSL450: u32 = 1;
const MEM_ACCESS_ALIGNED: u32 = 0x2;

// ---------------------------------------------------------------------------
// Minimal pure-Rust LLVM 3.7 bitcode / DXIL / DXBC builder
// ---------------------------------------------------------------------------

struct BitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
    width_stack: Vec<(u32, usize)>,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: LLVM_BITCODE_MAGIC.to_vec(),
            bit_pos: 32,
            width_stack: vec![(2, 0)],
        }
    }

    fn cur_width(&self) -> u32 {
        self.width_stack.last().map_or(2, |w| w.0)
    }

    fn write_bits(&mut self, val: u64, width: u32) {
        for i in 0..width as usize {
            let bp = self.bit_pos + i;
            if bp / 8 >= self.bytes.len() {
                self.bytes.push(0);
            }
            if ((val >> i) & 1) != 0 {
                self.bytes[bp / 8] |= 1 << (bp % 8);
            }
        }
        self.bit_pos += width as usize;
    }

    fn write_vbr(&mut self, mut val: u64, width: u32) {
        let mask = (1u64 << (width - 1)) - 1;
        let cont = 1u64 << (width - 1);
        loop {
            let chunk = val & mask;
            val >>= width - 1;
            if val == 0 {
                self.write_bits(chunk, width);
                break;
            } else {
                self.write_bits(chunk | cont, width);
            }
        }
    }

    fn align_32(&mut self) {
        let rem = self.bit_pos % 32;
        if rem != 0 {
            self.write_bits(0, (32 - rem) as u32);
        }
    }

    fn enter_subblock(&mut self, block_id: u32, new_width: u32) {
        let cw = self.cur_width();
        self.write_bits(1, cw);
        self.write_vbr(u64::from(block_id), 8);
        self.write_vbr(u64::from(new_width), 4);
        self.align_32();
        let size_pos = self.bit_pos;
        self.write_bits(0, 32);
        self.width_stack.push((new_width, size_pos));
    }

    fn end_block(&mut self) {
        let cw = self.cur_width();
        self.write_bits(0, cw);
        self.align_32();
        let (_, size_pos) = self.width_stack.pop().expect("block stack");
        let words = ((self.bit_pos - (size_pos + 32)) / 32) as u32;
        let byte_idx = size_pos / 8;
        self.bytes[byte_idx..byte_idx + 4].copy_from_slice(&words.to_le_bytes());
    }

    fn unabbrev(&mut self, code: u64, ops: &[u64]) {
        let cw = self.cur_width();
        self.write_bits(3, cw);
        self.write_vbr(code, 6);
        self.write_vbr(ops.len() as u64, 6);
        for &op in ops {
            self.write_vbr(op, 6);
        }
    }

    fn unabbrev_str(&mut self, code: u64, prefix: &[u64], s: &str) {
        let mut ops = prefix.to_vec();
        for &b in s.as_bytes() {
            ops.push(u64::from(b));
        }
        self.unabbrev(code, &ops);
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

fn encode_sign_rotated(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else if v == i64::MIN {
        1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn build_dxil_chunk(kind: u16, major: u8, minor: u8, bitcode: &[u8]) -> Vec<u8> {
    let prog_ver = (u32::from(kind) << 16) | (u32::from(major) << 4) | u32::from(minor);
    let bc_padded_len = (bitcode.len() + 3) & !3;
    let total_bytes = 24 + bc_padded_len;
    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&prog_ver.to_le_bytes());
    out.extend_from_slice(&((total_bytes / 4) as u32).to_le_bytes());
    out.extend_from_slice(&0x4C49_5844u32.to_le_bytes()); // "DXIL"
    out.extend_from_slice(&((u32::from(major) << 8) | u32::from(minor)).to_le_bytes());
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&(bitcode.len() as u32).to_le_bytes());
    out.extend_from_slice(bitcode);
    out.resize(total_bytes, 0);
    out
}

fn build_dxbc_container(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header_len = 32 + 4 * chunks.len();
    let mut offsets = Vec::with_capacity(chunks.len());
    let mut cur = header_len;
    for &(_, body) in chunks {
        offsets.push(cur as u32);
        cur += 8 + body.len();
    }
    let mut out = Vec::with_capacity(cur);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(cur as u32).to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    for &(tag, body) in chunks {
        out.extend_from_slice(tag);
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(body);
    }
    out
}

#[derive(Clone)]
enum TypeSpec {
    Void,
    Float,
    Double,
    Int(u32),
    Opaque,
    Pointer(usize),
    Struct(Vec<usize>),
    Function {
        vararg: bool,
        ret: usize,
        params: Vec<usize>,
    },
}

fn emit_type(bw: &mut BitWriter, spec: &TypeSpec) {
    match spec {
        TypeSpec::Void => bw.unabbrev(2, &[]),
        TypeSpec::Float => bw.unabbrev(3, &[]),
        TypeSpec::Double => bw.unabbrev(4, &[]),
        TypeSpec::Int(bits) => bw.unabbrev(7, &[u64::from(*bits)]),
        TypeSpec::Opaque => bw.unabbrev(6, &[]),
        TypeSpec::Pointer(inner) => bw.unabbrev(8, &[*inner as u64, 0]),
        TypeSpec::Struct(fields) => {
            let mut ops = Vec::with_capacity(1 + fields.len());
            ops.push(0);
            for &f in fields {
                ops.push(f as u64);
            }
            bw.unabbrev(18, &ops);
        }
        TypeSpec::Function {
            vararg,
            ret,
            params,
        } => {
            let mut ops = Vec::with_capacity(2 + params.len());
            ops.push(u64::from(*vararg));
            ops.push(*ret as u64);
            for &p in params {
                ops.push(p as u64);
            }
            bw.unabbrev(21, &ops);
        }
    }
}

#[derive(Clone)]
enum ConstSpec {
    Undef { ty: usize },
    Int { ty: usize, val: i64 },
    WideInt { ty: usize, ops: Vec<u64> },
    Float { ty: usize, bits: u32 },
}

#[derive(Clone)]
enum InstSpec {
    BinOp {
        lhs: usize,
        rhs: usize,
        op: u64,
    },
    Cast {
        val: usize,
        ty: usize,
        op: u64,
    },
    Cmp {
        lhs: usize,
        rhs: usize,
        pred: u64,
    },
    Select {
        t_val: usize,
        f_val: usize,
        cond: usize,
    },
    ExtractVal {
        agg: usize,
        idx: u64,
    },
    InsertVal {
        agg: usize,
        val: usize,
        idx: u64,
    },
    Call {
        callee: usize,
        args: Vec<usize>,
        explicit_fn_ty: Option<usize>,
        produces_value: bool,
    },
    RetVoid,
    Br {
        bb: u64,
    },
    BrCond {
        t_bb: u64,
        f_bb: u64,
        cond: usize,
    },
}

struct FunctionBody {
    num_blocks: u64,
    local_consts: Vec<ConstSpec>,
    insts: Vec<InstSpec>,
}

struct BodyBuilder {
    num_blocks: u64,
    local_consts: Vec<ConstSpec>,
    insts: Vec<InstSpec>,
    next_val: usize,
}

impl BodyBuilder {
    fn new(start_val: usize, num_blocks: u64) -> Self {
        Self {
            num_blocks,
            local_consts: Vec::new(),
            insts: Vec::new(),
            next_val: start_val,
        }
    }

    fn binop(&mut self, lhs: usize, rhs: usize, op: u64) -> usize {
        let id = self.next_val;
        self.next_val += 1;
        self.insts.push(InstSpec::BinOp { lhs, rhs, op });
        id
    }

    fn cast(&mut self, val: usize, ty: usize, op: u64) -> usize {
        let id = self.next_val;
        self.next_val += 1;
        self.insts.push(InstSpec::Cast { val, ty, op });
        id
    }

    fn cmp(&mut self, lhs: usize, rhs: usize, pred: u64) -> usize {
        let id = self.next_val;
        self.next_val += 1;
        self.insts.push(InstSpec::Cmp { lhs, rhs, pred });
        id
    }

    fn select(&mut self, t_val: usize, f_val: usize, cond: usize) -> usize {
        let id = self.next_val;
        self.next_val += 1;
        self.insts.push(InstSpec::Select { t_val, f_val, cond });
        id
    }

    fn extractvalue(&mut self, agg: usize, idx: u64) -> usize {
        let id = self.next_val;
        self.next_val += 1;
        self.insts.push(InstSpec::ExtractVal { agg, idx });
        id
    }

    fn insertvalue(&mut self, agg: usize, val: usize, idx: u64) -> usize {
        let id = self.next_val;
        self.next_val += 1;
        self.insts.push(InstSpec::InsertVal { agg, val, idx });
        id
    }

    fn call_val(&mut self, callee: usize, args: &[usize]) -> usize {
        let id = self.next_val;
        self.next_val += 1;
        self.insts.push(InstSpec::Call {
            callee,
            args: args.to_vec(),
            explicit_fn_ty: None,
            produces_value: true,
        });
        id
    }

    fn call_void(&mut self, callee: usize, args: &[usize]) {
        self.insts.push(InstSpec::Call {
            callee,
            args: args.to_vec(),
            explicit_fn_ty: None,
            produces_value: false,
        });
    }

    fn ret_void(&mut self) {
        self.insts.push(InstSpec::RetVoid);
    }

    fn br(&mut self, bb: u64) {
        self.insts.push(InstSpec::Br { bb });
    }

    fn br_cond(&mut self, t_bb: u64, f_bb: u64, cond: usize) {
        self.insts.push(InstSpec::BrCond { t_bb, f_bb, cond });
    }

    fn finish(self) -> FunctionBody {
        FunctionBody {
            num_blocks: self.num_blocks,
            local_consts: self.local_consts,
            insts: self.insts,
        }
    }
}

#[derive(Clone, Copy)]
struct FuncHandle {
    idx: usize,
    val_id: usize,
}

enum ModuleRec {
    Function { ty_id: usize, is_proto: bool },
}

enum MdItem {
    Value { val: usize },
    Str(String),
    Node(Vec<Option<usize>>),
}

struct ModuleBuilder {
    types: Vec<TypeSpec>,
    recs: Vec<ModuleRec>,
    next_module_value: usize,
    module_consts: Vec<ConstSpec>,
    value_names: Vec<(usize, String)>,
    md_items: Vec<MdItem>,
    md_named: Vec<(String, Vec<usize>)>,
    defined: Vec<Option<FunctionBody>>,
}

impl ModuleBuilder {
    fn new() -> Self {
        Self {
            types: Vec::new(),
            recs: Vec::new(),
            next_module_value: 0,
            module_consts: Vec::new(),
            value_names: Vec::new(),
            md_items: Vec::new(),
            md_named: Vec::new(),
            defined: Vec::new(),
        }
    }

    fn add_type(&mut self, spec: TypeSpec) -> usize {
        let id = self.types.len();
        self.types.push(spec);
        id
    }

    fn ty_void(&mut self) -> usize {
        self.add_type(TypeSpec::Void)
    }
    fn ty_f32(&mut self) -> usize {
        self.add_type(TypeSpec::Float)
    }
    fn ty_f64(&mut self) -> usize {
        self.add_type(TypeSpec::Double)
    }
    fn ty_i1(&mut self) -> usize {
        self.add_type(TypeSpec::Int(1))
    }
    fn ty_i8(&mut self) -> usize {
        self.add_type(TypeSpec::Int(8))
    }
    fn ty_i16(&mut self) -> usize {
        self.add_type(TypeSpec::Int(16))
    }
    fn ty_i32(&mut self) -> usize {
        self.add_type(TypeSpec::Int(32))
    }
    fn ty_i64(&mut self) -> usize {
        self.add_type(TypeSpec::Int(64))
    }
    fn ty_i128(&mut self) -> usize {
        self.add_type(TypeSpec::Int(128))
    }
    fn ty_opaque(&mut self) -> usize {
        self.add_type(TypeSpec::Opaque)
    }
    fn ty_ptr(&mut self, inner: usize) -> usize {
        self.add_type(TypeSpec::Pointer(inner))
    }
    fn ty_struct(&mut self, fields: Vec<usize>) -> usize {
        self.add_type(TypeSpec::Struct(fields))
    }
    fn ty_fn(&mut self, ret: usize, params: &[usize]) -> usize {
        self.add_type(TypeSpec::Function {
            vararg: false,
            ret,
            params: params.to_vec(),
        })
    }

    fn module_value_count(&self) -> usize {
        self.next_module_value + self.module_consts.len()
    }

    fn add_function(&mut self, ty_id: usize, is_proto: bool, name: Option<&str>) -> FuncHandle {
        let val_id = self.next_module_value;
        self.next_module_value += 1;
        self.recs.push(ModuleRec::Function { ty_id, is_proto });
        if let Some(name) = name
            && !name.is_empty()
        {
            self.value_names.push((val_id, name.to_string()));
        }
        let idx = self.defined.len();
        self.defined.push(None);
        FuncHandle { idx, val_id }
    }

    fn add_const_i1(&mut self, ty: usize, v: bool) -> usize {
        let id = self.module_value_count();
        self.module_consts.push(ConstSpec::Int {
            ty,
            val: i64::from(v),
        });
        id
    }

    fn add_const_int(&mut self, ty: usize, v: i64) -> usize {
        let id = self.module_value_count();
        self.module_consts.push(ConstSpec::Int { ty, val: v });
        id
    }

    fn add_const_u64(&mut self, ty: usize, v: u64) -> usize {
        self.add_const_int(ty, v as i64)
    }

    fn add_const_wide_int(&mut self, ty: usize, ops: Vec<u64>) -> usize {
        let id = self.module_value_count();
        self.module_consts.push(ConstSpec::WideInt { ty, ops });
        id
    }

    fn add_const_f32(&mut self, ty: usize, v: f32) -> usize {
        let id = self.module_value_count();
        self.module_consts.push(ConstSpec::Float {
            ty,
            bits: v.to_bits(),
        });
        id
    }

    fn add_const_undef(&mut self, ty: usize) -> usize {
        let id = self.module_value_count();
        self.module_consts.push(ConstSpec::Undef { ty });
        id
    }

    fn add_md_val(&mut self, _ty: usize, val: usize) -> usize {
        let id = self.md_items.len();
        self.md_items.push(MdItem::Value { val });
        id
    }

    fn add_md_str(&mut self, s: &str) -> usize {
        let id = self.md_items.len();
        self.md_items.push(MdItem::Str(s.to_string()));
        id
    }

    fn add_md_node(&mut self, ops: Vec<Option<usize>>) -> usize {
        let id = self.md_items.len();
        self.md_items.push(MdItem::Node(ops));
        id
    }

    fn add_named_md(&mut self, name: &str, nodes: Vec<usize>) {
        self.md_named.push((name.to_string(), nodes));
    }

    fn set_entry_metadata(&mut self, i32_ty: usize, entry_val: usize, threadgroup: [u32; 3]) {
        let md_fn = self.add_md_val(0, entry_val);
        let c_tag = self.add_const_int(i32_ty, 4);
        let md_tag = self.add_md_val(i32_ty, c_tag);
        let mut dims = Vec::new();
        for v in threadgroup {
            let c = self.add_const_int(i32_ty, i64::from(v));
            dims.push(Some(self.add_md_val(i32_ty, c)));
        }
        let md_dims = self.add_md_node(dims);
        let md_props = self.add_md_node(vec![Some(md_tag), Some(md_dims)]);
        let md_ep = self.add_md_node(vec![Some(md_fn), None, None, None, Some(md_props)]);
        self.add_named_md("dx.entryPoints", vec![md_ep]);
    }

    fn begin_body(&self, _fh: FuncHandle, num_blocks: u64) -> BodyBuilder {
        BodyBuilder::new(self.module_value_count(), num_blocks)
    }

    fn attach(&mut self, fh: FuncHandle, bb: BodyBuilder) {
        self.defined[fh.idx] = Some(bb.finish());
    }

    fn emit_consts(bw: &mut BitWriter, consts: &[ConstSpec]) {
        if consts.is_empty() {
            return;
        }
        bw.enter_subblock(11, 4);
        let mut cur_ty: Option<usize> = None;
        for c in consts {
            let ty = match *c {
                ConstSpec::Undef { ty }
                | ConstSpec::Int { ty, .. }
                | ConstSpec::WideInt { ty, .. }
                | ConstSpec::Float { ty, .. } => ty,
            };
            if cur_ty != Some(ty) {
                bw.unabbrev(1, &[ty as u64]);
                cur_ty = Some(ty);
            }
            match c {
                ConstSpec::Undef { .. } => bw.unabbrev(3, &[]),
                ConstSpec::Int { val, .. } => bw.unabbrev(4, &[encode_sign_rotated(*val)]),
                ConstSpec::WideInt { ops, .. } => bw.unabbrev(5, ops),
                ConstSpec::Float { bits, .. } => bw.unabbrev(6, &[u64::from(*bits)]),
            }
        }
        bw.end_block();
    }

    fn finish_compute(self) -> Vec<u8> {
        let mut bw = BitWriter::new();
        bw.enter_subblock(8, 4);

        bw.enter_subblock(17, 4);
        for spec in &self.types {
            emit_type(&mut bw, spec);
        }
        bw.end_block();

        for rec in &self.recs {
            match *rec {
                ModuleRec::Function { ty_id, is_proto } => {
                    bw.unabbrev(8, &[ty_id as u64, 0, u64::from(is_proto), 0]);
                }
            }
        }

        Self::emit_consts(&mut bw, &self.module_consts);

        if !self.value_names.is_empty() {
            bw.enter_subblock(14, 4);
            for (vid, name) in &self.value_names {
                bw.unabbrev_str(1, &[*vid as u64], name);
            }
            bw.end_block();
        }

        if !self.md_items.is_empty() || !self.md_named.is_empty() {
            bw.enter_subblock(15, 4);
            for item in &self.md_items {
                match item {
                    MdItem::Value { val } => bw.unabbrev(2, &[1, *val as u64]),
                    MdItem::Str(s) => bw.unabbrev_str(1, &[], s),
                    MdItem::Node(ops) => {
                        let enc: Vec<u64> = ops
                            .iter()
                            .map(|o| o.map_or(0, |id| (id as u64) + 1))
                            .collect();
                        bw.unabbrev(3, &enc);
                    }
                }
            }
            for (name, nodes) in &self.md_named {
                bw.unabbrev_str(4, &[], name);
                let enc: Vec<u64> = nodes.iter().map(|&id| id as u64).collect();
                bw.unabbrev(10, &enc);
            }
            bw.end_block();
        }

        let start_val = self.module_value_count();
        for body in self.defined.into_iter().flatten() {
            bw.enter_subblock(12, 4);
            bw.unabbrev(1, &[body.num_blocks]);
            Self::emit_consts(&mut bw, &body.local_consts);

            let mut cur_val = start_val + body.local_consts.len();
            for inst in &body.insts {
                match inst {
                    InstSpec::BinOp { lhs, rhs, op } => {
                        bw.unabbrev(2, &[(cur_val - *lhs) as u64, (cur_val - *rhs) as u64, *op]);
                        cur_val += 1;
                    }
                    InstSpec::Cast { val, ty, op } => {
                        bw.unabbrev(3, &[(cur_val - *val) as u64, *ty as u64, *op]);
                        cur_val += 1;
                    }
                    InstSpec::Cmp { lhs, rhs, pred } => {
                        bw.unabbrev(
                            28,
                            &[(cur_val - *lhs) as u64, (cur_val - *rhs) as u64, *pred],
                        );
                        cur_val += 1;
                    }
                    InstSpec::Select { t_val, f_val, cond } => {
                        bw.unabbrev(
                            29,
                            &[
                                (cur_val - *t_val) as u64,
                                (cur_val - *f_val) as u64,
                                (cur_val - *cond) as u64,
                            ],
                        );
                        cur_val += 1;
                    }
                    InstSpec::ExtractVal { agg, idx } => {
                        bw.unabbrev(26, &[(cur_val - *agg) as u64, *idx]);
                        cur_val += 1;
                    }
                    InstSpec::InsertVal { agg, val, idx } => {
                        bw.unabbrev(
                            27,
                            &[(cur_val - *agg) as u64, (cur_val - *val) as u64, *idx],
                        );
                        cur_val += 1;
                    }
                    InstSpec::Call {
                        callee,
                        args,
                        explicit_fn_ty,
                        produces_value,
                    } => {
                        let mut ops = vec![0u64, 0u64];
                        if let Some(ft) = explicit_fn_ty {
                            ops[1] |= 1 << 15;
                            ops.push(*ft as u64);
                        }
                        ops.push((cur_val - *callee) as u64);
                        for &a in args {
                            ops.push((cur_val - a) as u64);
                        }
                        bw.unabbrev(34, &ops);
                        if *produces_value {
                            cur_val += 1;
                        }
                    }
                    InstSpec::RetVoid => bw.unabbrev(10, &[]),
                    InstSpec::Br { bb } => bw.unabbrev(11, &[*bb]),
                    InstSpec::BrCond { t_bb, f_bb, cond } => {
                        bw.unabbrev(11, &[*t_bb, *f_bb, (cur_val - *cond) as u64]);
                    }
                }
            }
            bw.end_block();
        }

        bw.end_block();
        let dxil = build_dxil_chunk(5, 6, 0, &bw.finish());
        build_dxbc_container(&[(b"DXIL", &dxil)])
    }
}

// ---------------------------------------------------------------------------
// SPIR-V inspection and validation helpers
// ---------------------------------------------------------------------------

struct SpvInst {
    op: u16,
    ops: Vec<u32>,
}

fn parse_spv(words: &[u32]) -> Vec<SpvInst> {
    assert!(words.len() >= 5);
    assert_eq!(words[0], 0x0723_0203);
    let mut insts = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        assert!(wc >= 1 && i + wc <= words.len());
        insts.push(SpvInst {
            op,
            ops: words[i + 1..i + wc].to_vec(),
        });
        i += wc;
    }
    insts
}

fn decode_spv_str(words: &[u32]) -> String {
    let mut bytes = Vec::new();
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn run_spirv_val(words: &[u32]) {
    let has_val = Command::new("spirv-val")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if !has_val {
        return;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut child = Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn spirv-val");
    child.stdin.take().unwrap().write_all(&bytes).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "spirv-val failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn assert_no_int64(insts: &[SpvInst]) {
    for inst in insts {
        assert!(
            !(inst.op == OP_CAPABILITY && inst.ops.first() == Some(&CAP_INT64)),
            "unexpected OpCapability Int64"
        );
        assert!(
            !(inst.op == OP_TYPE_INT && inst.ops.get(1) == Some(&64)),
            "unexpected OpTypeInt 64"
        );
    }
}

fn compile_and_validate(dxbc: &[u8], rs: Option<&NyrsRootSignature>) -> Vec<SpvInst> {
    let spv = compile_dxil_to_spirv(dxbc, ShaderStage::Compute, rs).expect("compile DXIL");
    let insts = parse_spv(&spv);
    assert_no_int64(&insts);
    run_spirv_val(&spv);
    insts
}

fn count_u32_carry_structs(insts: &[SpvInst]) -> usize {
    let u32_ids: Vec<u32> = insts
        .iter()
        .filter(|i| i.op == OP_TYPE_INT && i.ops.get(1) == Some(&32) && i.ops.get(2) == Some(&0))
        .map(|i| i.ops[0])
        .collect();
    insts
        .iter()
        .filter(|i| {
            i.op == OP_TYPE_STRUCT
                && i.ops.len() == 3
                && u32_ids.contains(&i.ops[1])
                && u32_ids.contains(&i.ops[2])
        })
        .count()
}

fn collect_uvec2_consts(insts: &[SpvInst]) -> Vec<(u32, u32)> {
    let u32_ids: Vec<u32> = insts
        .iter()
        .filter(|i| i.op == OP_TYPE_INT && i.ops.get(1) == Some(&32) && i.ops.get(2) == Some(&0))
        .map(|i| i.ops[0])
        .collect();
    let v2u32_ids: Vec<u32> = insts
        .iter()
        .filter(|i| i.op == OP_TYPE_VECTOR && u32_ids.contains(&i.ops[1]) && i.ops[2] == 2)
        .map(|i| i.ops[0])
        .collect();
    let mut u32_vals: HashMap<u32, u32> = HashMap::new();
    for i in insts {
        if i.op == OP_CONSTANT && u32_ids.contains(&i.ops[0]) && i.ops.len() >= 3 {
            u32_vals.insert(i.ops[1], i.ops[2]);
        }
    }
    insts
        .iter()
        .filter(|i| i.op == OP_CONSTANT_COMPOSITE && v2u32_ids.contains(&i.ops[0]))
        .filter_map(|i| Some((*u32_vals.get(&i.ops[2])?, *u32_vals.get(&i.ops[3])?)))
        .collect()
}

fn u32_const_map(insts: &[SpvInst]) -> HashMap<u32, u32> {
    let u32_ids: Vec<u32> = insts
        .iter()
        .filter(|i| i.op == OP_TYPE_INT && i.ops.get(1) == Some(&32) && i.ops.get(2) == Some(&0))
        .map(|i| i.ops[0])
        .collect();
    let mut map = HashMap::new();
    for i in insts {
        if i.op == OP_CONSTANT && u32_ids.contains(&i.ops[0]) && i.ops.len() >= 3 {
            map.insert(i.ops[1], i.ops[2]);
        }
    }
    map
}

fn expect_unsupported(err: ShaderBridgeError, expected: &str) {
    match err {
        ShaderBridgeError::UnsupportedDxil(msg) => assert_eq!(msg, expected),
        other => panic!("expected UnsupportedDxil({expected:?}), got {other:?}"),
    }
}

fn expect_malformed(err: ShaderBridgeError, expected: &str) {
    match err {
        ShaderBridgeError::Malformed(msg) => assert_eq!(msg, expected),
        other => panic!("expected Malformed({expected:?}), got {other:?}"),
    }
}

fn srv_root_sig(reg: u32) -> NyrsRootSignature {
    let mut rs = NyrsRootSignature::default();
    rs.parameters.push(RootParamMeta::Srv {
        shader_register: reg,
        register_space: 0,
    });
    rs
}

fn attach_srv_md(m: &mut ModuleBuilder, i32_ty: usize, handle_ty: usize, reg: u32) {
    let c0 = m.add_const_int(i32_ty, 0);
    let c1 = m.add_const_int(i32_ty, 1);
    let c_reg = m.add_const_int(i32_ty, i64::from(reg));
    let c_space = m.add_const_int(i32_ty, 0);
    let c_undef = m.add_const_undef(handle_ty);
    let md_c0 = m.add_md_val(i32_ty, c0);
    let md_c1 = m.add_md_val(i32_ty, c1);
    let md_reg = m.add_md_val(i32_ty, c_reg);
    let md_space = m.add_md_val(i32_ty, c_space);
    let md_undef = m.add_md_val(handle_ty, c_undef);
    let md_name = m.add_md_str("srv0");
    let srv_node = m.add_md_node(vec![
        Some(md_c0),
        Some(md_undef),
        Some(md_name),
        Some(md_space),
        Some(md_reg),
        Some(md_c1),
        Some(md_c1),
        None,
        None,
    ]);
    let srv_list = m.add_md_node(vec![Some(srv_node)]);
    let res_root = m.add_md_node(vec![Some(srv_list), None, None, None]);
    m.add_named_md("dx.resources", vec![res_root]);
}

// ---------------------------------------------------------------------------
// 1. Constants & CST_CODE_WIDE_INTEGER
// ---------------------------------------------------------------------------

#[test]
fn i64_constants_and_wide_integer_preserve_all_64_bits() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i64_ty = m.ty_i64();
    let void_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(void_fn, false, Some("main"));

    let c_min = m.add_const_int(i64_ty, i64::MIN);
    let c_neg1 = m.add_const_int(i64_ty, -1);
    let c_neg_big = m.add_const_int(i64_ty, -0x1_0000_0001);
    let c_pos_hi = m.add_const_u64(i64_ty, 0x3A5A_0000_1234_5678);
    // DXC emits <= 64-bit integer constants via CST_CODE_INTEGER; this tests
    // defensive 1-word CST_CODE_WIDE_INTEGER LLVM bitcode reader parity.
    let c_wide = m.add_const_wide_int(i64_ty, vec![encode_sign_rotated(0x1234_5678_9ABC_DEF0)]);

    let mut mb = m.begin_body(main, 1);
    let s1 = mb.binop(c_min, c_neg1, 11); // or
    let s2 = mb.binop(c_neg_big, c_pos_hi, 12); // xor
    let _ = mb.binop(s1, s2, 10); // and
    let _ = mb.binop(c_wide, c_neg1, 10);
    mb.ret_void();
    m.attach(main, mb);

    let insts = compile_and_validate(&m.finish_compute(), None);
    let consts = collect_uvec2_consts(&insts);
    assert!(
        consts.contains(&(0x0000_0000, 0x8000_0000)),
        "missing i64::MIN"
    );
    assert!(
        consts.contains(&(0xFFFF_FFFF, 0xFFFF_FFFF)),
        "missing -1i64"
    );
    assert!(
        consts.contains(&(0xFFFF_FFFF, 0xFFFF_FFFE)),
        "missing -0x1_0000_0001i64"
    );
    assert!(
        consts.contains(&(0x1234_5678, 0x3A5A_0000)),
        "missing high-bit positive i64"
    );
    assert!(
        consts.contains(&(0x9ABC_DEF0, 0x1234_5678)),
        "missing CST_CODE_WIDE_INTEGER i64"
    );
}

// ---------------------------------------------------------------------------
// 2. Casts
// ---------------------------------------------------------------------------

#[test]
fn i64_casts_lower_over_uvec2_and_validate() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i1_ty = m.ty_i1();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let void_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(void_fn, false, Some("main"));

    let c_true = m.add_const_i1(i1_ty, true);
    let c_i32_neg = m.add_const_int(i32_ty, -7);
    let c_i64 = m.add_const_u64(i64_ty, 0x1122_3344_5566_7789);

    let mut mb = m.begin_body(main, 1);
    let z1 = mb.cast(c_true, i64_ty, 1); // zext i1 -> i64
    let z32 = mb.cast(c_i32_neg, i64_ty, 1); // zext i32 -> i64
    let s1 = mb.cast(c_true, i64_ty, 2); // sext i1 -> i64
    let s32 = mb.cast(c_i32_neg, i64_ty, 2); // sext i32 -> i64
    let bc = mb.cast(c_i64, i64_ty, 11); // identity bitcast i64 -> i64
    let t32 = mb.cast(bc, i32_ty, 0); // trunc i64 -> i32
    let t1 = mb.cast(s32, i1_ty, 0); // trunc i64 -> i1
    let sum = mb.binop(z1, z32, 11);
    let sum2 = mb.binop(sum, s1, 12);
    let _ = mb.select(sum2, bc, t1);
    let _ = mb.cast(t32, i64_ty, 1);
    mb.ret_void();
    m.attach(main, mb);

    let insts = compile_and_validate(&m.finish_compute(), None);
    let i32_signed_ids: Vec<u32> = insts
        .iter()
        .filter(|i| i.op == OP_TYPE_INT && i.ops.get(1) == Some(&32) && i.ops.get(2) == Some(&1))
        .map(|i| i.ops[0])
        .collect();
    let u32_map = u32_const_map(&insts);
    assert!(
        insts.iter().any(|i| {
            i.op == OP_SHIFT_RIGHT_ARITHMETIC
                && i32_signed_ids.contains(&i.ops[0])
                && u32_map.get(&i.ops[3]) == Some(&31)
        }),
        "expected sext i32 -> i64 to emit signed OpShiftRightArithmetic by literal 31"
    );
    assert_eq!(count_u32_carry_structs(&insts), 0);
}

// ---------------------------------------------------------------------------
// 3. Binary ops & lazy carry-struct caching without root_sig
// ---------------------------------------------------------------------------

#[test]
fn i64_add_sub_without_root_sig_emits_single_carry_struct() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i64_ty = m.ty_i64();
    let void_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(void_fn, false, Some("main"));

    let c_lo_max = m.add_const_u64(i64_ty, 0x0000_0000_FFFF_FFFF);
    let c_one = m.add_const_u64(i64_ty, 1);
    let c_hi_one = m.add_const_u64(i64_ty, 0x0000_0001_0000_0000);
    let c_zero = m.add_const_u64(i64_ty, 0);

    let mut mb = m.begin_body(main, 1);
    let add_carry = mb.binop(c_lo_max, c_one, 0);
    let sub_borrow = mb.binop(c_hi_one, c_one, 1);
    let sub_wrap = mb.binop(c_zero, c_one, 1);
    let _ = mb.binop(add_carry, sub_borrow, 10);
    let _ = mb.binop(sub_wrap, c_one, 11);
    let _ = mb.binop(add_carry, sub_wrap, 12);
    mb.ret_void();
    m.attach(main, mb);

    let insts = compile_and_validate(&m.finish_compute(), None);
    assert_eq!(count_u32_carry_structs(&insts), 1);
    assert!(insts.iter().any(|i| i.op == OP_I_ADD_CARRY));
    assert!(insts.iter().any(|i| i.op == OP_I_SUB_BORROW));
    assert!(insts.iter().any(|i| i.op == OP_BITWISE_AND));
    assert!(insts.iter().any(|i| i.op == OP_BITWISE_OR));
    assert!(insts.iter().any(|i| i.op == OP_BITWISE_XOR));
}

#[test]
fn i64_shifts_cover_all_boundaries_with_ub_free_counts() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let void_fn = m.ty_fn(void_ty, &[]);
    let tid_fn_ty = m.ty_fn(i32_ty, &[i32_ty, i32_ty]);
    let tid_fn = m.add_function(tid_fn_ty, true, Some("dx.op.threadId.i32"));
    let main = m.add_function(void_fn, false, Some("main"));

    let op_tid = m.add_const_int(i32_ty, 93);
    let c0_i32 = m.add_const_int(i32_ty, 0);
    let c_pos = m.add_const_u64(i64_ty, 0x1234_5678_9ABC_DEF0);
    let c_neg = m.add_const_int(i64_ty, i64::MIN | 0x0055_AA11);
    let shift_consts: Vec<usize> = [0u64, 1, 31, 32, 33, 63]
        .into_iter()
        .map(|s| m.add_const_u64(i64_ty, s))
        .collect();

    let mut mb = m.begin_body(main, 1);
    let tid = mb.call_val(tid_fn.val_id, &[op_tid, c0_i32]);
    let tid64 = mb.cast(tid, i64_ty, 1);
    for &sc in &shift_consts {
        let _ = mb.binop(c_pos, sc, 7); // shl
        let _ = mb.binop(c_pos, sc, 8); // lshr
        let _ = mb.binop(c_neg, sc, 9); // ashr negative
        let _ = mb.binop(c_pos, sc, 9); // ashr positive
    }
    let _ = mb.binop(c_pos, tid64, 7);
    let _ = mb.binop(c_pos, tid64, 8);
    let _ = mb.binop(c_neg, tid64, 9);
    mb.ret_void();
    m.attach(main, mb);

    let insts = compile_and_validate(&m.finish_compute(), None);
    let u32_map = u32_const_map(&insts);
    let shift_ops = [
        OP_SHIFT_LEFT_LOGICAL,
        OP_SHIFT_RIGHT_LOGICAL,
        OP_SHIFT_RIGHT_ARITHMETIC,
    ];
    let mut saw_shift = false;
    for inst in &insts {
        if shift_ops.contains(&inst.op) {
            saw_shift = true;
            if let Some(&val) = u32_map.get(&inst.ops[3]) {
                assert!(val < 32, "shift literal {val} violates [0, 31] UB bound");
            }
        }
    }
    assert!(saw_shift);
}

// ---------------------------------------------------------------------------
// 4. All 10 icmp predicates
// ---------------------------------------------------------------------------

#[test]
fn i64_icmp_all_ten_predicates_enforce_signed_hi_unsigned_lo() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i64_ty = m.ty_i64();
    let void_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(void_fn, false, Some("main"));

    let c_neg2 = m.add_const_int(i64_ty, -2);
    let c_neg1 = m.add_const_int(i64_ty, -1);

    let mut mb = m.begin_body(main, 4);
    let mut last_cmp = 0;
    for pred in 32u64..=41 {
        let cmp = mb.cmp(c_neg2, c_neg1, pred);
        let _ = mb.select(c_neg2, c_neg1, cmp);
        last_cmp = cmp;
    }
    mb.br_cond(1, 2, last_cmp);
    mb.br(3);
    mb.br(3);
    mb.ret_void();
    m.attach(main, mb);

    let insts = compile_and_validate(&m.finish_compute(), None);
    let count = |op: u16| insts.iter().filter(|i| i.op == op).count();
    assert!(count(OP_LOGICAL_AND) >= 9);
    assert!(count(OP_LOGICAL_OR) >= 9);
    // Signed high-word ops for sgt, sge, slt, sle.
    assert!(count(OP_S_GREATER_THAN) >= 2);
    assert!(count(OP_S_LESS_THAN) >= 2);
    // Unsigned low-word ops for ALL 8 ordered predicates (plus unsigned hi-word).
    assert!(count(OP_U_GREATER_THAN) >= 3);
    assert!(count(OP_U_GREATER_THAN_EQUAL) >= 2);
    assert!(count(OP_U_LESS_THAN) >= 3);
    assert!(count(OP_U_LESS_THAN_EQUAL) >= 2);
}

// ---------------------------------------------------------------------------
// 5. Full DXIL pipeline (rawBufferLoad.i64 + zext + add + global_store_dwordx4)
// ---------------------------------------------------------------------------

#[test]
fn i64_full_pipeline_raw_load_arith_global_store_validates() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i1_ty = m.ty_i1();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let opaque_ty = m.ty_opaque();
    let ptr_opaque_ty = m.ty_ptr(opaque_ty);
    let handle_ty = m.ty_struct(vec![ptr_opaque_ty]);
    let raw_ret_i64 = m.ty_struct(vec![i64_ty, i64_ty, i64_ty, i64_ty, i32_ty]);
    let d4_ty = m.ty_struct(vec![i32_ty, i32_ty, i32_ty, i32_ty]);

    let void_fn = m.ty_fn(void_ty, &[]);
    let tid_fn_ty = m.ty_fn(i32_ty, &[i32_ty, i32_ty]);
    let create_h_ty = m.ty_fn(handle_ty, &[i32_ty, i32_ty, i32_ty, i32_ty, i1_ty]);
    let raw_load_ty = m.ty_fn(
        raw_ret_i64,
        &[i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty],
    );
    let gstore_ty = m.ty_fn(void_ty, &[i32_ty, i64_ty, d4_ty, i32_ty, i32_ty]);

    let tid_fn = m.add_function(tid_fn_ty, true, Some("dx.op.threadId.i32"));
    let create_h = m.add_function(create_h_ty, true, Some("dx.op.createHandle"));
    let raw_load = m.add_function(raw_load_ty, true, Some("dx.op.rawBufferLoad.i64"));
    let gstore = m.add_function(
        gstore_ty,
        true,
        Some("xbox.global_store_dwordx4_with_cache"),
    );
    let main = m.add_function(void_fn, false, Some("main"));

    let op_tid = m.add_const_int(i32_ty, 93);
    let op_ch = m.add_const_int(i32_ty, 57);
    let op_raw = m.add_const_int(i32_ty, 139);
    let c0_i32 = m.add_const_int(i32_ty, 0);
    let c16_i32 = m.add_const_int(i32_ty, 16);
    let c_mask_1 = m.add_const_int(i32_ty, 1);
    let c_align_8 = m.add_const_int(i32_ty, 8);
    let c_false = m.add_const_i1(i1_ty, false);
    let c_delta = m.add_const_u64(i64_ty, 0x0000_0000_FFFF_FF00);
    let c_undef_d4 = m.add_const_undef(d4_ty);
    let c_cache = m.add_const_int(i32_ty, 0);
    let c_sentinel = m.add_const_int(i32_ty, 0x1234_5678);

    attach_srv_md(&mut m, i32_ty, handle_ty, 0);
    m.set_entry_metadata(i32_ty, main.val_id, [16, 1, 1]);

    let mut mb = m.begin_body(main, 1);
    let tid = mb.call_val(tid_fn.val_id, &[op_tid, c0_i32]);
    let h = mb.call_val(create_h.val_id, &[op_ch, c0_i32, c0_i32, c0_i32, c_false]);
    let loaded = mb.call_val(
        raw_load.val_id,
        &[op_raw, h, c0_i32, c0_i32, c_mask_1, c_align_8],
    );
    let base = mb.extractvalue(loaded, 0);
    let tid_bytes = mb.binop(tid, c16_i32, 2); // mul i32
    let tid64 = mb.cast(tid_bytes, i64_ty, 1); // zext i32 -> i64
    let a1 = mb.binop(base, c_delta, 0); // add i64 imm
    let addr = mb.binop(a1, tid64, 0); // add i64 reg
    let w0 = mb.cast(addr, i32_ty, 0); // trunc i64 -> i32
    let agg0 = mb.insertvalue(c_undef_d4, w0, 0);
    let agg1 = mb.insertvalue(agg0, tid, 1);
    let agg2 = mb.insertvalue(agg1, c_sentinel, 2);
    let agg3 = mb.insertvalue(agg2, c0_i32, 3);
    mb.call_void(gstore.val_id, &[c0_i32, addr, agg3, c_cache, c_cache]);
    mb.ret_void();
    m.attach(main, mb);

    let rs = srv_root_sig(0);
    let insts = compile_and_validate(&m.finish_compute(), Some(&rs));

    assert!(
        insts
            .iter()
            .any(|i| i.op == OP_CAPABILITY && i.ops == [CAP_PSB_ADDRESSES])
    );
    assert!(insts.iter().any(
        |i| i.op == OP_EXTENSION && decode_spv_str(&i.ops) == "SPV_KHR_physical_storage_buffer"
    ));
    assert!(insts.iter().any(|i| i.op == OP_MEMORY_MODEL
        && i.ops == [ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64, MEM_MODEL_GLSL450]));
    assert_eq!(count_u32_carry_structs(&insts), 1);
    let aligned_stores = insts
        .iter()
        .filter(|i| {
            i.op == OP_STORE
                && i.ops.get(2) == Some(&MEM_ACCESS_ALIGNED)
                && i.ops.get(3) == Some(&4)
        })
        .count();
    assert_eq!(aligned_stores, 4);
}

// ---------------------------------------------------------------------------
// 6. Negative refusal matrix
// ---------------------------------------------------------------------------

#[test]
fn unsupported_i64_binops_casts_cmps_and_wide_ints_are_refused() {
    // Unsupported BinOp opcodes on i64: mul(2), udiv(3), sdiv(4), urem(5), srem(6).
    for op in [2u64, 3, 4, 5, 6] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i64_ty = m.ty_i64();
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let a = m.add_const_int(i64_ty, 5);
        let b = m.add_const_int(i64_ty, 3);
        let mut mb = m.begin_body(main, 1);
        mb.binop(a, b, op);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported 64-bit integer operation in DXIL");
    }

    // Mixed-width BinOp (i64, i32).
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let a = m.add_const_int(i64_ty, 5);
        let b = m.add_const_int(i32_ty, 3);
        let mut mb = m.begin_body(main, 1);
        mb.binop(a, b, 0);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported 64-bit integer operation in DXIL");
    }

    // Unsupported casts involving i64.
    for &(cast_op, target_kind) in &[
        (3u64, "i64_from_f32"), // fptoui f32 -> i64
        (4, "i64_from_f32"),    // fptosi f32 -> i64
        (5, "f32_from_i64"),    // uitofp i64 -> f32
        (6, "f32_from_i64"),    // sitofp i64 -> f32
        (9, "i64_from_f32"),    // ptrtoint
        (10, "f32_from_i64"),   // inttoptr
        (11, "f64_from_i64"),   // bitcast i64 -> f64
        (1, "i64_from_i8"),     // zext i8 -> i64
        (2, "i64_from_i16"),    // sext i16 -> i64
        (0, "i8_from_i64"),     // trunc i64 -> i8
    ] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i8_ty = m.ty_i8();
        let i16_ty = m.ty_i16();
        let i64_ty = m.ty_i64();
        let f32_ty = m.ty_f32();
        let f64_ty = m.ty_f64();
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let (src, dst) = match target_kind {
            "i64_from_f32" => (m.add_const_f32(f32_ty, 1.0), i64_ty),
            "f32_from_i64" => (m.add_const_int(i64_ty, 1), f32_ty),
            "f64_from_i64" => (m.add_const_int(i64_ty, 1), f64_ty),
            "i64_from_i8" => (m.add_const_int(i8_ty, 1), i64_ty),
            "i64_from_i16" => (m.add_const_int(i16_ty, 1), i64_ty),
            "i8_from_i64" => (m.add_const_int(i64_ty, 1), i8_ty),
            _ => unreachable!(),
        };
        let mut mb = m.begin_body(main, 1);
        mb.cast(src, dst, cast_op);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported 64-bit integer cast in DXIL");
    }

    // Unsupported icmp predicate (42) and fcmp (1) on i64.
    for pred in [42u64, 1] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i64_ty = m.ty_i64();
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let a = m.add_const_int(i64_ty, 1);
        let b = m.add_const_int(i64_ty, 2);
        let mut mb = m.begin_body(main, 1);
        mb.cmp(a, b, pred);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported 64-bit integer comparison in DXIL");
    }

    // Mixed-width Cmp (i64, i32).
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let a = m.add_const_int(i64_ty, 1);
        let b = m.add_const_int(i32_ty, 2);
        let mut mb = m.begin_body(main, 1);
        mb.cmp(a, b, 32);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported 64-bit integer comparison in DXIL");
    }

    // Truncated CST_CODE_WIDE_INTEGER (0 operands).
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i64_ty = m.ty_i64();
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let _ = m.add_const_wide_int(i64_ty, vec![]);
        let mut mb = m.begin_body(main, 1);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_malformed(err, "truncated DXIL WIDE_INTEGER constant");
    }

    // Multi-word CST_CODE_WIDE_INTEGER (2 operands).
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i64_ty = m.ty_i64();
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let _ = m.add_const_wide_int(i64_ty, vec![2, 4]);
        let mut mb = m.begin_body(main, 1);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported wide integer constant in DXIL");
    }

    // 1-word CST_CODE_WIDE_INTEGER with > 64-bit type (i128).
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i128_ty = m.ty_i128();
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let _ = m.add_const_wide_int(i128_ty, vec![2]);
        let mut mb = m.begin_body(main, 1);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported wide integer constant in DXIL");
    }
}
