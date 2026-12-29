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
    Array(usize, u64),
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
        TypeSpec::Array(elem, len) => bw.unabbrev(11, &[*len, *elem as u64]),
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
    Alloca {
        ptr_ty: usize,
        size_ty: usize,
        size_val: usize,
        align: u64,
    },
    Gep {
        pointee_ty: usize,
        ptr: usize,
        indices: Vec<usize>,
    },
    Load {
        ptr: usize,
        ty: usize,
    },
    Store {
        ptr: usize,
        val: usize,
    },
    Phi {
        ty: usize,
        incoming: Vec<(usize, u64)>,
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

    fn alloca(&mut self, ptr_ty: usize, size_ty: usize, size_val: usize) -> usize {
        let id = self.next_val;
        self.next_val += 1;
        self.insts.push(InstSpec::Alloca {
            ptr_ty,
            size_ty,
            size_val,
            align: 0,
        });
        id
    }

    fn gep(&mut self, pointee_ty: usize, ptr: usize, indices: &[usize]) -> usize {
        let id = self.next_val;
        self.next_val += 1;
        self.insts.push(InstSpec::Gep {
            pointee_ty,
            ptr,
            indices: indices.to_vec(),
        });
        id
    }

    fn load(&mut self, ptr: usize, ty: usize) -> usize {
        let id = self.next_val;
        self.next_val += 1;
        self.insts.push(InstSpec::Load { ptr, ty });
        id
    }

    fn store(&mut self, ptr: usize, val: usize) {
        self.insts.push(InstSpec::Store { ptr, val });
    }

    fn phi(&mut self, ty: usize, incoming: &[(usize, u64)]) -> usize {
        let id = self.next_val;
        self.next_val += 1;
        self.insts.push(InstSpec::Phi {
            ty,
            incoming: incoming.to_vec(),
        });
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
    Function {
        ty_id: usize,
        is_proto: bool,
    },
    GlobalVar {
        ty_id: usize,
        addrspace: u64,
        init_plus_1: u64,
    },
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
    fn ty_array(&mut self, elem: usize, len: u64) -> usize {
        self.add_type(TypeSpec::Array(elem, len))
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

    fn add_global_var(&mut self, ptr_ty: usize, addrspace: u64, init_plus_1: u64) -> usize {
        let val_id = self.next_module_value;
        self.next_module_value += 1;
        self.recs.push(ModuleRec::GlobalVar {
            ty_id: ptr_ty,
            addrspace,
            init_plus_1,
        });
        val_id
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
                ModuleRec::GlobalVar {
                    ty_id,
                    addrspace,
                    init_plus_1,
                } => {
                    // flags bit0=isConst(0), bit1=explicitTy(0), bits2..=addrspace
                    bw.unabbrev(7, &[ty_id as u64, addrspace << 2, init_plus_1, 0, 0, 0]);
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
                    InstSpec::Alloca {
                        ptr_ty,
                        size_ty,
                        size_val,
                        align,
                    } => {
                        bw.unabbrev(
                            19,
                            &[*ptr_ty as u64, *size_ty as u64, *size_val as u64, *align],
                        );
                        cur_val += 1;
                    }
                    InstSpec::Gep {
                        pointee_ty,
                        ptr,
                        indices,
                    } => {
                        let mut ops = Vec::with_capacity(3 + indices.len());
                        ops.push(1); // inbounds
                        ops.push(*pointee_ty as u64);
                        ops.push((cur_val - *ptr) as u64);
                        for &idx in indices {
                            ops.push((cur_val - idx) as u64);
                        }
                        bw.unabbrev(43, &ops);
                        cur_val += 1;
                    }
                    InstSpec::Load { ptr, ty } => {
                        bw.unabbrev(20, &[(cur_val - *ptr) as u64, *ty as u64, 0, 0]);
                        cur_val += 1;
                    }
                    InstSpec::Store { ptr, val } => {
                        bw.unabbrev(
                            44,
                            &[(cur_val - *ptr) as u64, (cur_val - *val) as u64, 0, 0],
                        );
                    }
                    InstSpec::Phi { ty, incoming } => {
                        let mut ops = Vec::with_capacity(1 + incoming.len() * 2);
                        ops.push(*ty as u64);
                        for &(v, bb) in incoming {
                            let rel = (cur_val as i64) - (v as i64);
                            ops.push(encode_sign_rotated(rel));
                            ops.push(bb);
                        }
                        bw.unabbrev(16, &ops);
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
    let main_id = insts.iter().find(|i| i.op == 15).expect("entry point").ops[1];
    let aligned_stores = insts
        .iter()
        .skip_while(|i| !(i.op == 54 && i.ops[1] == main_id))
        .take_while(|i| i.op != 56)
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
    // Unsupported BinOp opcodes on i64: udiv(3), sdiv(4), urem(5), srem(6).
    for op in [3u64, 4, 5, 6] {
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

// ===========================================================================
// Issue #233: CbvSource::Buffer.i64, dynamic regIndex, i64 mul,
// alloca/TGSM i64 load/store, dx.op.{firstbitHi, uMin/uMax/iMin/iMax,
// waveActiveOp, waveActiveBit}.i64, scalar Select/Phi, and live E2E.
// ===========================================================================

const OP_U_MUL_EXTENDED: u16 = 151;
const OP_SELECT: u16 = 169;
const OP_PHI: u16 = 245;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;

const DXOP_FIRSTBIT_HI: u32 = 33;
const DXOP_IMAX: u32 = 37;
const DXOP_IMIN: u32 = 38;
const DXOP_UMAX: u32 = 39;
const DXOP_UMIN: u32 = 40;
const DXOP_CREATE_HANDLE: u32 = 57;
const DXOP_CBUFFER_LOAD_LEGACY: u32 = 59;
const DXOP_BARRIER: u32 = 80;
const DXOP_THREAD_ID_IN_GROUP: u32 = 95;
const DXOP_FLATTENED_THREAD_ID_IN_GROUP: u32 = 96;
const DXOP_WAVE_ACTIVE_OP: u32 = 119;
const DXOP_WAVE_ACTIVE_BIT: u32 = 120;
const DXOP_RAW_BUFFER_STORE: u32 = 140;

fn audit_dxbc_summary(dxbc: &[u8]) -> nyxia_d3d12::dxil_scan::DxilScanSummary {
    let mut scanner = nyxia_d3d12::dxil_scan::DxilScanner::new(
        nyxia_d3d12::dxil_scan::DxilScanOptions::default(),
    );
    scanner.scan_bytes(dxbc);
    scanner.finish()
}

fn attach_cbv_uav_md(
    m: &mut ModuleBuilder,
    i32_ty: usize,
    handle_ty: usize,
    with_cbv: bool,
    with_uav: bool,
) {
    let c0 = m.add_const_int(i32_ty, 0);
    let c1 = m.add_const_int(i32_ty, 1);
    let c_undef = m.add_const_undef(handle_ty);
    let md_c0 = m.add_md_val(i32_ty, c0);
    let md_c1 = m.add_md_val(i32_ty, c1);
    let md_undef = m.add_md_val(handle_ty, c_undef);

    let uav_list = if with_uav {
        let name = m.add_md_str("uav0");
        let node = m.add_md_node(vec![
            Some(md_c0),
            Some(md_undef),
            Some(name),
            Some(md_c0),
            Some(md_c0),
            Some(md_c1),
            Some(md_c1),
            Some(md_c0),
            Some(md_c0),
            Some(md_c0),
            None,
        ]);
        Some(m.add_md_node(vec![Some(node)]))
    } else {
        None
    };

    let cbv_list = if with_cbv {
        let name = m.add_md_str("cb0");
        let node = m.add_md_node(vec![
            Some(md_c0),
            Some(md_undef),
            Some(name),
            Some(md_c0),
            Some(md_c0),
            Some(md_c1),
            Some(md_c0),
            None,
        ]);
        Some(m.add_md_node(vec![Some(node)]))
    } else {
        None
    };

    let root = m.add_md_node(vec![None, uav_list, cbv_list, None]);
    m.add_named_md("dx.resources", vec![root]);
}

fn cbv0_root_sig() -> NyrsRootSignature {
    let mut rs = NyrsRootSignature::default();
    rs.parameters.push(RootParamMeta::Cbv {
        shader_register: 0,
        register_space: 0,
    });
    rs
}

fn cbv0_uav0_root_sig() -> NyrsRootSignature {
    let mut rs = NyrsRootSignature::default();
    rs.parameters.push(RootParamMeta::Cbv {
        shader_register: 0,
        register_space: 0,
    });
    rs.parameters.push(RootParamMeta::Uav {
        shader_register: 0,
        register_space: 0,
    });
    rs
}

// ---------------------------------------------------------------------------
// 8. CbvSource::Buffer.i64, dynamic regIndex, and suffix fail-closed tests
// ---------------------------------------------------------------------------

#[test]
fn cbv_buffer_i64_static_and_dynamic_reg_index_and_suffix_refusals() {
    let rs = cbv0_root_sig();

    // Positive: .i64 with static regIndex=0, static regIndex=2, and dynamic regIndex.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i1_ty = m.ty_i1();
        let i8_ty = m.ty_i8();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let handle_ty = m.ty_opaque();
        let cb_ret_i64 = m.ty_struct(vec![i64_ty, i64_ty]);
        let ch_fn = m.ty_fn(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i1_ty]);
        let tid_fn = m.ty_fn(i32_ty, &[i32_ty, i32_ty]);
        let cb_fn = m.ty_fn(cb_ret_i64, &[i32_ty, handle_ty, i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);

        let fn_ch = m.add_function(ch_fn, true, Some("dx.op.createHandle"));
        let fn_tid = m.add_function(tid_fn, true, Some("dx.op.threadIdInGroup.i32"));
        let fn_cb = m.add_function(cb_fn, true, Some("dx.op.cbufferLoadLegacy.i64"));
        let main = m.add_function(void_fn, false, Some("main"));

        let c_op_ch = m.add_const_int(i32_ty, i64::from(DXOP_CREATE_HANDLE));
        let c_op_tid = m.add_const_int(i32_ty, i64::from(DXOP_THREAD_ID_IN_GROUP));
        let c_op_cb = m.add_const_int(i32_ty, i64::from(DXOP_CBUFFER_LOAD_LEGACY));
        let c_cls_cbv = m.add_const_int(i8_ty, 2);
        let c_i1_0 = m.add_const_i1(i1_ty, false);
        let c_0 = m.add_const_int(i32_ty, 0);
        let c_2 = m.add_const_int(i32_ty, 2);
        attach_cbv_uav_md(&mut m, i32_ty, handle_ty, true, false);
        m.set_entry_metadata(i32_ty, main.val_id, [8, 1, 1]);

        let mut mb = m.begin_body(main, 1);
        let h = mb.call_val(fn_ch.val_id, &[c_op_ch, c_cls_cbv, c_0, c_0, c_i1_0]);
        let dyn_idx = mb.call_val(fn_tid.val_id, &[c_op_tid, c_0]);
        let r0 = mb.call_val(fn_cb.val_id, &[c_op_cb, h, c_0]);
        let r2 = mb.call_val(fn_cb.val_id, &[c_op_cb, h, c_2]);
        let rd = mb.call_val(fn_cb.val_id, &[c_op_cb, h, dyn_idx]);
        let v0 = mb.extractvalue(r0, 0);
        let v1 = mb.extractvalue(r2, 1);
        let v2 = mb.extractvalue(rd, 0);
        let s0 = mb.binop(v0, v1, 0);
        let _ = mb.binop(s0, v2, 0);
        mb.ret_void();
        m.attach(main, mb);

        let dxbc = m.finish_compute();
        let insts = compile_and_validate(&dxbc, Some(&rs));
        assert!(
            insts.iter().any(|i| i.op == OP_SHIFT_LEFT_LOGICAL),
            "expected dynamic regIndex shift-left by 4"
        );
        assert!(
            insts.iter().any(|i| i.op == OP_SHIFT_RIGHT_LOGICAL),
            "expected dynamic regIndex shift-right by 28"
        );
        assert!(
            insts.iter().any(|i| i.op == OP_I_ADD_CARRY),
            "expected 64-bit carry add for CBV offset"
        );
        let summary = audit_dxbc_summary(&dxbc);
        assert!(
            !summary
                .unsupported_dxop_variants
                .iter()
                .any(|v| v.opcode == DXOP_CBUFFER_LOAD_LEGACY),
            "audit should accept cbufferLoadLegacy.i64, got {:?}",
            summary.unsupported_dxop_variants
        );
    }

    // Positive: .f32 and .i32 with dynamic regIndex.
    for (suffix, is_f32) in [("f32", true), ("i32", false)] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i1_ty = m.ty_i1();
        let i8_ty = m.ty_i8();
        let i32_ty = m.ty_i32();
        let f32_ty = m.ty_f32();
        let handle_ty = m.ty_opaque();
        let elem = if is_f32 { f32_ty } else { i32_ty };
        let cb_ret = m.ty_struct(vec![elem, elem, elem, elem]);
        let ch_fn = m.ty_fn(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i1_ty]);
        let tid_fn = m.ty_fn(i32_ty, &[i32_ty, i32_ty]);
        let cb_fn = m.ty_fn(cb_ret, &[i32_ty, handle_ty, i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);

        let fn_ch = m.add_function(ch_fn, true, Some("dx.op.createHandle"));
        let fn_tid = m.add_function(tid_fn, true, Some("dx.op.threadIdInGroup.i32"));
        let fn_cb = m.add_function(
            cb_fn,
            true,
            Some(&format!("dx.op.cbufferLoadLegacy.{suffix}")),
        );
        let main = m.add_function(void_fn, false, Some("main"));

        let c_op_ch = m.add_const_int(i32_ty, i64::from(DXOP_CREATE_HANDLE));
        let c_op_tid = m.add_const_int(i32_ty, i64::from(DXOP_THREAD_ID_IN_GROUP));
        let c_op_cb = m.add_const_int(i32_ty, i64::from(DXOP_CBUFFER_LOAD_LEGACY));
        let c_cls_cbv = m.add_const_int(i8_ty, 2);
        let c_i1_0 = m.add_const_i1(i1_ty, false);
        let c_0 = m.add_const_int(i32_ty, 0);
        attach_cbv_uav_md(&mut m, i32_ty, handle_ty, true, false);
        m.set_entry_metadata(i32_ty, main.val_id, [8, 1, 1]);

        let mut mb = m.begin_body(main, 1);
        let h = mb.call_val(fn_ch.val_id, &[c_op_ch, c_cls_cbv, c_0, c_0, c_i1_0]);
        let dyn_idx = mb.call_val(fn_tid.val_id, &[c_op_tid, c_0]);
        let r = mb.call_val(fn_cb.val_id, &[c_op_cb, h, dyn_idx]);
        let _ = mb.extractvalue(r, 3);
        mb.ret_void();
        m.attach(main, mb);
        compile_and_validate(&m.finish_compute(), Some(&rs));
    }

    // Negative: unsupported suffixes (.f16, .i16, .f64) fail closed in both emitter and audit.
    for suffix in ["f16", "i16", "f64"] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i1_ty = m.ty_i1();
        let i8_ty = m.ty_i8();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let handle_ty = m.ty_opaque();
        let cb_ret = m.ty_struct(vec![i64_ty, i64_ty]);
        let ch_fn = m.ty_fn(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i1_ty]);
        let cb_fn = m.ty_fn(cb_ret, &[i32_ty, handle_ty, i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);

        let fn_ch = m.add_function(ch_fn, true, Some("dx.op.createHandle"));
        let fn_cb = m.add_function(
            cb_fn,
            true,
            Some(&format!("dx.op.cbufferLoadLegacy.{suffix}")),
        );
        let main = m.add_function(void_fn, false, Some("main"));

        let c_op_ch = m.add_const_int(i32_ty, i64::from(DXOP_CREATE_HANDLE));
        let c_op_cb = m.add_const_int(i32_ty, i64::from(DXOP_CBUFFER_LOAD_LEGACY));
        let c_cls_cbv = m.add_const_int(i8_ty, 2);
        let c_i1_0 = m.add_const_i1(i1_ty, false);
        let c_0 = m.add_const_int(i32_ty, 0);
        attach_cbv_uav_md(&mut m, i32_ty, handle_ty, true, false);
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);

        let mut mb = m.begin_body(main, 1);
        let h = mb.call_val(fn_ch.val_id, &[c_op_ch, c_cls_cbv, c_0, c_0, c_i1_0]);
        let _ = mb.call_val(fn_cb.val_id, &[c_op_cb, h, c_0]);
        mb.ret_void();
        m.attach(main, mb);

        let dxbc = m.finish_compute();
        let err = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, Some(&rs)).unwrap_err();
        expect_unsupported(err, "unsupported cbufferLoadLegacy element type in DXIL");
        let summary = audit_dxbc_summary(&dxbc);
        assert!(
            summary.unsupported_dxop_variants.iter().any(
                |v| v.opcode == DXOP_CBUFFER_LOAD_LEGACY && v.detail == "unsupported_elem_type"
            ),
            "audit should flag .{suffix}, got {:?}",
            summary.unsupported_dxop_variants
        );
    }

    // Negative: malformed .i64 return struct (4x i64 instead of 2x i64).
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i1_ty = m.ty_i1();
        let i8_ty = m.ty_i8();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let handle_ty = m.ty_opaque();
        let bad_ret = m.ty_struct(vec![i64_ty, i64_ty, i64_ty, i64_ty]);
        let ch_fn = m.ty_fn(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i1_ty]);
        let cb_fn = m.ty_fn(bad_ret, &[i32_ty, handle_ty, i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);

        let fn_ch = m.add_function(ch_fn, true, Some("dx.op.createHandle"));
        let fn_cb = m.add_function(cb_fn, true, Some("dx.op.cbufferLoadLegacy.i64"));
        let main = m.add_function(void_fn, false, Some("main"));

        let c_op_ch = m.add_const_int(i32_ty, i64::from(DXOP_CREATE_HANDLE));
        let c_op_cb = m.add_const_int(i32_ty, i64::from(DXOP_CBUFFER_LOAD_LEGACY));
        let c_cls_cbv = m.add_const_int(i8_ty, 2);
        let c_i1_0 = m.add_const_i1(i1_ty, false);
        let c_0 = m.add_const_int(i32_ty, 0);
        attach_cbv_uav_md(&mut m, i32_ty, handle_ty, true, false);
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);

        let mut mb = m.begin_body(main, 1);
        let h = mb.call_val(fn_ch.val_id, &[c_op_ch, c_cls_cbv, c_0, c_0, c_i1_0]);
        let _ = mb.call_val(fn_cb.val_id, &[c_op_cb, h, c_0]);
        mb.ret_void();
        m.attach(main, mb);
        let err = compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, Some(&rs))
            .unwrap_err();
        expect_malformed(err, "cbufferLoadLegacy.i64 result type mismatch");
    }
}

// ---------------------------------------------------------------------------
// 9. i64 Mul via OpUMulExtended + audit sync
// ---------------------------------------------------------------------------

#[test]
fn i64_mul_lowers_with_umul_extended_and_audit_accepts() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i64_ty = m.ty_i64();
    let void_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(void_fn, false, Some("main"));
    let a = m.add_const_u64(i64_ty, 0x0000_0001_0000_0003);
    let b = m.add_const_u64(i64_ty, 0x0000_0001_0000_0005);

    let mut mb = m.begin_body(main, 1);
    let _ = mb.binop(a, b, 2); // mul i64
    mb.ret_void();
    m.attach(main, mb);

    let dxbc = m.finish_compute();
    let insts = compile_and_validate(&dxbc, None);
    assert!(
        insts.iter().any(|i| i.op == OP_U_MUL_EXTENDED),
        "expected OpUMulExtended for i64 mul"
    );
    let summary = audit_dxbc_summary(&dxbc);
    assert!(
        !summary
            .unsupported_insts
            .iter()
            .any(|k| k.key == "binop_unsupported_i64"),
        "audit should accept i64 mul, got {:?}",
        summary.unsupported_insts
    );
}

// ---------------------------------------------------------------------------
// 10. i64 Alloca & TGSM Load/Store (scalar + array) + audit sync + refusals
// ---------------------------------------------------------------------------

#[test]
fn i64_alloca_and_tgsm_scalar_and_array_load_store() {
    // Positive: scalar + array Alloca and scalar + array TGSM load/store.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let ptr_i64 = m.ty_ptr(i64_ty);
        let arr_i64 = m.ty_array(i64_ty, 4);
        let ptr_arr_i64 = m.ty_ptr(arr_i64);
        let void_fn = m.ty_fn(void_ty, &[]);

        let gv_scalar = m.add_global_var(ptr_i64, 3, 0);
        let gv_arr = m.add_global_var(ptr_arr_i64, 3, 0);
        let main = m.add_function(void_fn, false, Some("main"));

        let c_0 = m.add_const_int(i32_ty, 0);
        let c_1 = m.add_const_int(i32_ty, 1);
        let c_2 = m.add_const_int(i32_ty, 2);
        let c_val = m.add_const_u64(i64_ty, 0xDEAD_BEEF_CAFE_BABE);

        let mut mb = m.begin_body(main, 1);
        let a_scalar = mb.alloca(ptr_i64, i32_ty, c_1);
        mb.store(a_scalar, c_val);
        let v_as = mb.load(a_scalar, i64_ty);

        let a_arr = mb.alloca(ptr_arr_i64, i32_ty, c_1);
        let a_ep = mb.gep(arr_i64, a_arr, &[c_0, c_2]);
        mb.store(a_ep, v_as);
        let v_aa = mb.load(a_ep, i64_ty);

        mb.store(gv_scalar, v_aa);
        let v_gs = mb.load(gv_scalar, i64_ty);

        let g_ep = mb.gep(arr_i64, gv_arr, &[c_0, c_1]);
        mb.store(g_ep, v_gs);
        let v_ga = mb.load(g_ep, i64_ty);
        let _ = mb.binop(v_ga, c_val, 0);
        mb.ret_void();
        m.attach(main, mb);

        let dxbc = m.finish_compute();
        let _ = compile_and_validate(&dxbc, None);
        let summary = audit_dxbc_summary(&dxbc);
        assert!(
            !summary
                .unsupported_insts
                .iter()
                .any(|k| k.key == "load_i64" || k.key == "store_i64"),
            "audit should accept alloca/TGSM i64 load/store, got {:?}",
            summary.unsupported_insts
        );
    }

    // Negative: addrspace(5) global i64 load & store refused and flagged by audit.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i64_ty = m.ty_i64();
        let ptr_i64 = m.ty_ptr(i64_ty);
        let void_fn = m.ty_fn(void_ty, &[]);
        let gv = m.add_global_var(ptr_i64, 5, 0);
        let main = m.add_function(void_fn, false, Some("main"));
        let c_val = m.add_const_u64(i64_ty, 42);
        let mut mb = m.begin_body(main, 1);
        let _ = mb.load(gv, i64_ty);
        mb.store(gv, c_val);
        mb.ret_void();
        m.attach(main, mb);

        let dxbc = m.finish_compute();
        let err = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported global address space in DXIL");
        let summary = audit_dxbc_summary(&dxbc);
        assert!(
            summary
                .unsupported_insts
                .iter()
                .any(|k| k.key == "load_i64"),
            "expected load_i64 audit hit, got {:?}",
            summary.unsupported_insts
        );
        assert!(
            summary
                .unsupported_insts
                .iter()
                .any(|k| k.key == "store_i64"),
            "expected store_i64 audit hit, got {:?}",
            summary.unsupported_insts
        );
    }

    // Negative: direct load from TGSM [4 x i64] array without GEP refused.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i64_ty = m.ty_i64();
        let arr_i64 = m.ty_array(i64_ty, 4);
        let ptr_arr = m.ty_ptr(arr_i64);
        let void_fn = m.ty_fn(void_ty, &[]);
        let gv = m.add_global_var(ptr_arr, 3, 0);
        let main = m.add_function(void_fn, false, Some("main"));
        let mut mb = m.begin_body(main, 1);
        let _ = mb.load(gv, i64_ty);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported aggregate load from TGSM array in DXIL");
    }

    // Negative: mismatched load i32 from alloca i64 refused.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let ptr_i64 = m.ty_ptr(i64_ty);
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let c_1 = m.add_const_int(i32_ty, 1);
        let mut mb = m.begin_body(main, 1);
        let a = mb.alloca(ptr_i64, i32_ty, c_1);
        let _ = mb.load(a, i32_ty);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_malformed(err, "mismatched pointer load type in DXIL");
    }
}

// ---------------------------------------------------------------------------
// 11. i64 dx.op.{firstbitHi, iMax, iMin, uMax, uMin, waveActiveOp, waveActiveBit}
// ---------------------------------------------------------------------------

#[test]
fn i64_dxops_firstbit_hi_minmax_wave_active_and_audit_sync() {
    // Positive: all supported i64 dx.op intrinsics validate cleanly with zero Int64 cap.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i8_ty = m.ty_i8();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let fb_fn = m.ty_fn(i32_ty, &[i32_ty, i64_ty]);
        let mm_fn = m.ty_fn(i64_ty, &[i32_ty, i64_ty, i64_ty]);
        let wa_fn = m.ty_fn(i64_ty, &[i32_ty, i64_ty, i8_ty, i8_ty]);
        let wb_fn = m.ty_fn(i64_ty, &[i32_ty, i64_ty, i8_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);

        let fn_fb = m.add_function(fb_fn, true, Some("dx.op.firstbitHi.i64"));
        let fn_imax = m.add_function(mm_fn, true, Some("dx.op.iMax.i64"));
        let fn_imin = m.add_function(mm_fn, true, Some("dx.op.iMin.i64"));
        let fn_umax = m.add_function(mm_fn, true, Some("dx.op.uMax.i64"));
        let fn_umin = m.add_function(mm_fn, true, Some("dx.op.uMin.i64"));
        let fn_wa = m.add_function(wa_fn, true, Some("dx.op.waveActiveOp.i64"));
        let fn_wb = m.add_function(wb_fn, true, Some("dx.op.waveActiveBit.i64"));
        let main = m.add_function(void_fn, false, Some("main"));

        let c_fb = m.add_const_int(i32_ty, i64::from(DXOP_FIRSTBIT_HI));
        let c_imax = m.add_const_int(i32_ty, i64::from(DXOP_IMAX));
        let c_imin = m.add_const_int(i32_ty, i64::from(DXOP_IMIN));
        let c_umax = m.add_const_int(i32_ty, i64::from(DXOP_UMAX));
        let c_umin = m.add_const_int(i32_ty, i64::from(DXOP_UMIN));
        let c_wa = m.add_const_int(i32_ty, i64::from(DXOP_WAVE_ACTIVE_OP));
        let c_wb = m.add_const_int(i32_ty, i64::from(DXOP_WAVE_ACTIVE_BIT));
        let k0 = m.add_const_int(i8_ty, 0);
        let k1 = m.add_const_int(i8_ty, 1);
        let k2 = m.add_const_int(i8_ty, 2);
        let k3 = m.add_const_int(i8_ty, 3);
        let a = m.add_const_u64(i64_ty, 0x0000_0001_0000_0005);
        let b = m.add_const_u64(i64_ty, 0xFFFF_FFFF_FFFF_FFFE);

        let mut mb = m.begin_body(main, 1);
        let _ = mb.call_val(fn_fb.val_id, &[c_fb, a]);
        let _ = mb.call_val(fn_imax.val_id, &[c_imax, a, b]);
        let _ = mb.call_val(fn_imin.val_id, &[c_imin, a, b]);
        let _ = mb.call_val(fn_umax.val_id, &[c_umax, a, b]);
        let _ = mb.call_val(fn_umin.val_id, &[c_umin, a, b]);
        for (opk, sopk) in [(k0, k0), (k1, k0), (k2, k0), (k2, k1), (k3, k0), (k3, k1)] {
            let _ = mb.call_val(fn_wa.val_id, &[c_wa, a, opk, sopk]);
        }
        for opk in [k0, k1, k2] {
            let _ = mb.call_val(fn_wb.val_id, &[c_wb, a, opk]);
        }
        mb.ret_void();
        m.attach(main, mb);

        let dxbc = m.finish_compute();
        let insts = compile_and_validate(&dxbc, None);
        assert!(insts.iter().any(|i| i.op == OP_GROUP_NON_UNIFORM_SHUFFLE));
        assert!(
            insts
                .iter()
                .any(|i| i.op == OP_GROUP_NON_UNIFORM_BITWISE_AND)
        );
        assert!(
            insts
                .iter()
                .any(|i| i.op == OP_GROUP_NON_UNIFORM_BITWISE_OR)
        );
        assert!(
            insts
                .iter()
                .any(|i| i.op == OP_GROUP_NON_UNIFORM_BITWISE_XOR)
        );
        let summary = audit_dxbc_summary(&dxbc);
        assert!(
            summary.unsupported_dxop_variants.is_empty(),
            "audit should accept all i64 dx.op variants, got {:?}",
            summary.unsupported_dxop_variants
        );
    }

    // Negative: firstbitHi(i64) -> i64 rejected & flagged.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let fb_fn = m.ty_fn(i64_ty, &[i32_ty, i64_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);
        let fn_fb = m.add_function(fb_fn, true, Some("dx.op.firstbitHi.i64"));
        let main = m.add_function(void_fn, false, Some("main"));
        let c_fb = m.add_const_int(i32_ty, i64::from(DXOP_FIRSTBIT_HI));
        let a = m.add_const_u64(i64_ty, 1);
        let mut mb = m.begin_body(main, 1);
        let _ = mb.call_val(fn_fb.val_id, &[c_fb, a]);
        mb.ret_void();
        m.attach(main, mb);
        let dxbc = m.finish_compute();
        assert!(compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None).is_err());
        let summary = audit_dxbc_summary(&dxbc);
        assert!(
            summary
                .unsupported_dxop_variants
                .iter()
                .any(|v| v.opcode == DXOP_FIRSTBIT_HI && v.detail == "i64_operand_or_result")
        );
    }

    // Negative: mixed uMin(i64, i32) -> i64 rejected & flagged.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let mm_fn = m.ty_fn(i64_ty, &[i32_ty, i64_ty, i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);
        let fn_mm = m.add_function(mm_fn, true, Some("dx.op.uMin.i64"));
        let main = m.add_function(void_fn, false, Some("main"));
        let c_op = m.add_const_int(i32_ty, i64::from(DXOP_UMIN));
        let a = m.add_const_u64(i64_ty, 1);
        let b = m.add_const_int(i32_ty, 2);
        let mut mb = m.begin_body(main, 1);
        let _ = mb.call_val(fn_mm.val_id, &[c_op, a, b]);
        mb.ret_void();
        m.attach(main, mb);
        let dxbc = m.finish_compute();
        assert!(compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None).is_err());
        let summary = audit_dxbc_summary(&dxbc);
        assert!(
            summary
                .unsupported_dxop_variants
                .iter()
                .any(|v| v.opcode == DXOP_UMIN && v.detail == "i64_operand_or_result")
        );
    }

    // Negative: waveActiveOp.i64 opKind=4, sopKind=2, and waveActiveBit.i64 opKind=3.
    for (opcode, name, op_kind, sop_kind, detail) in [
        (
            DXOP_WAVE_ACTIVE_OP,
            "dx.op.waveActiveOp.i64",
            4i64,
            Some(0i64),
            "op_kind_gt_3",
        ),
        (
            DXOP_WAVE_ACTIVE_OP,
            "dx.op.waveActiveOp.i64",
            2,
            Some(2),
            "sop_kind_gt_1",
        ),
        (
            DXOP_WAVE_ACTIVE_BIT,
            "dx.op.waveActiveBit.i64",
            3,
            None,
            "op_kind_gt_2",
        ),
    ] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i8_ty = m.ty_i8();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let fn_ty = if sop_kind.is_some() {
            m.ty_fn(i64_ty, &[i32_ty, i64_ty, i8_ty, i8_ty])
        } else {
            m.ty_fn(i64_ty, &[i32_ty, i64_ty, i8_ty])
        };
        let void_fn = m.ty_fn(void_ty, &[]);
        let callee = m.add_function(fn_ty, true, Some(name));
        let main = m.add_function(void_fn, false, Some("main"));
        let c_op = m.add_const_int(i32_ty, i64::from(opcode));
        let a = m.add_const_u64(i64_ty, 1);
        let c_k = m.add_const_int(i8_ty, op_kind);
        let c_sk = sop_kind.map(|s| m.add_const_int(i8_ty, s));
        let mut mb = m.begin_body(main, 1);
        if let Some(sk) = c_sk {
            let _ = mb.call_val(callee.val_id, &[c_op, a, c_k, sk]);
        } else {
            let _ = mb.call_val(callee.val_id, &[c_op, a, c_k]);
        }
        mb.ret_void();
        m.attach(main, mb);
        let dxbc = m.finish_compute();
        assert!(matches!(
            compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None),
            Err(ShaderBridgeError::UnsupportedDxil(_))
        ));
        let summary = audit_dxbc_summary(&dxbc);
        assert!(
            summary
                .unsupported_dxop_variants
                .iter()
                .any(|v| v.opcode == opcode && v.detail == detail),
            "expected ({opcode}, {detail}), got {:?}",
            summary.unsupported_dxop_variants
        );
    }

    // Negative: waveActiveOp.i64 with non-constant opKind rejected & flagged.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i8_ty = m.ty_i8();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let tid_fn = m.ty_fn(i32_ty, &[i32_ty, i32_ty]);
        let wa_fn = m.ty_fn(i64_ty, &[i32_ty, i64_ty, i8_ty, i8_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);
        let fn_tid = m.add_function(tid_fn, true, Some("dx.op.threadIdInGroup.i32"));
        let fn_wa = m.add_function(wa_fn, true, Some("dx.op.waveActiveOp.i64"));
        let main = m.add_function(void_fn, false, Some("main"));
        let c_tid = m.add_const_int(i32_ty, i64::from(DXOP_THREAD_ID_IN_GROUP));
        let c_wa = m.add_const_int(i32_ty, i64::from(DXOP_WAVE_ACTIVE_OP));
        let c_0 = m.add_const_int(i32_ty, 0);
        let k0 = m.add_const_int(i8_ty, 0);
        let a = m.add_const_u64(i64_ty, 7);
        let mut mb = m.begin_body(main, 1);
        let t = mb.call_val(fn_tid.val_id, &[c_tid, c_0]);
        let t8 = mb.cast(t, i8_ty, 0); // trunc i32 -> i8
        let _ = mb.call_val(fn_wa.val_id, &[c_wa, a, t8, k0]);
        mb.ret_void();
        m.attach(main, mb);
        let dxbc = m.finish_compute();
        assert!(compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None).is_err());
        let summary = audit_dxbc_summary(&dxbc);
        assert!(
            summary
                .unsupported_dxop_variants
                .iter()
                .any(|v| v.opcode == DXOP_WAVE_ACTIVE_OP && v.detail == "non_const_op_kind"),
            "expected non_const_op_kind, got {:?}",
            summary.unsupported_dxop_variants
        );
    }
}

// ---------------------------------------------------------------------------
// 12. Select & Phi of i64 emit scalar u32 OpSelects (SPIR-V 1.3+ safe)
// ---------------------------------------------------------------------------

#[test]
fn i64_select_and_phi_use_scalar_u32_selects() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i1_ty = m.ty_i1();
    let i64_ty = m.ty_i64();
    let void_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(void_fn, false, Some("main"));
    let c_true = m.add_const_i1(i1_ty, true);
    let a = m.add_const_u64(i64_ty, 0x0102_0304_0506_0708);
    let b = m.add_const_u64(i64_ty, 0x1112_1314_1516_1718);

    let mut mb = m.begin_body(main, 4);
    let sel = mb.select(a, b, c_true);
    mb.br_cond(1, 2, c_true);
    // bb 1
    let v1 = mb.binop(sel, a, 0);
    mb.br(3);
    // bb 2
    let v2 = mb.binop(sel, b, 1);
    mb.br(3);
    // bb 3
    let _p = mb.phi(i64_ty, &[(v1, 1), (v2, 2)]);
    mb.ret_void();
    m.attach(main, mb);

    let insts = compile_and_validate(&m.finish_compute(), None);
    let u32_ty_id = insts
        .iter()
        .find(|i| i.op == OP_TYPE_INT && i.ops.get(1) == Some(&32) && i.ops.get(2) == Some(&0))
        .expect("u32 type")
        .ops[0];
    let v2u32_ty_id = insts
        .iter()
        .find(|i| {
            i.op == OP_TYPE_VECTOR && i.ops.get(1) == Some(&u32_ty_id) && i.ops.get(2) == Some(&2)
        })
        .expect("v2u32 type")
        .ops[0];
    let selects: Vec<_> = insts.iter().filter(|i| i.op == OP_SELECT).collect();
    assert_eq!(
        selects.len(),
        2,
        "expected 2 scalar u32 OpSelects for i64 select"
    );
    assert!(
        selects.iter().all(|s| s.ops[0] == u32_ty_id),
        "OpSelect result types must be scalar u32, never v2u32"
    );
    assert!(
        insts
            .iter()
            .any(|i| i.op == OP_PHI && i.ops[0] == v2u32_ty_id),
        "expected v2u32 OpPhi"
    );
}

// ---------------------------------------------------------------------------
// 13. Live Vulkan 1.3 Compute E2E Readback Test
// ---------------------------------------------------------------------------

#[test]
#[ignore = "requires Vulkan 1.3 ICD"]
fn dxil_i64_complete_vk_e2e() {
    use std::ffi::c_void;
    use std::sync::Arc;

    use gantry_host::context::{Context, validation_errors};
    use gantry_host::vkhost::VkHost;
    use gantry_host_api::HostGpu;
    use nyxia_d3d12::com::{
        IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12COMMAND_QUEUE, IID_ID3D12FENCE,
        IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12PIPELINE_STATE, IID_ID3D12RESOURCE,
        IID_ID3D12ROOT_SIGNATURE, IUnknownVtbl, S_OK,
    };
    use nyxia_d3d12::create_device;
    use nyxia_d3d12::types::{
        D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_QUEUE_DESC,
        D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE,
        D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
        D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_DESC, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_SHADER_BYTECODE,
    };

    unsafe fn com_release(ptr: *mut c_void) {
        let vt = unsafe { &*(*(ptr as *const *const IUnknownVtbl)) };
        unsafe { (vt.release)(ptr) };
    }

    const LANES: usize = 8;
    // 29 u64 slots per lane = 58 u32 dwords per lane.
    const U64S_PER_LANE: usize = 29;
    const UAV_BYTES: u64 = (LANES * U64S_PER_LANE * 8) as u64;
    // 4 CBV rows x 2 u64s per row = 64 bytes (256-byte aligned).
    const CBV_BYTES: u64 = 256;

    let cbv_rows: [[u64; 2]; 4] = [
        [0x0000_0001_0000_0003, 0x0000_0001_0000_0005],
        [0x0000_0002_0000_0007, 0x0000_0003_0000_000B],
        [0x1111_2222_3333_4444, 0x5555_6666_7777_8888],
        [0xFFFF_FFFF_FFFF_FFF0, 0x0000_0000_0000_0010],
    ];

    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i1_ty = m.ty_i1();
    let i8_ty = m.ty_i8();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let ptr_i64 = m.ty_ptr(i64_ty);
    let arr2_i64 = m.ty_array(i64_ty, 2);
    let ptr_arr2_i64 = m.ty_ptr(arr2_i64);
    let arr8_i64 = m.ty_array(i64_ty, LANES as u64);
    let ptr_arr8_i64 = m.ty_ptr(arr8_i64);
    let handle_ty = m.ty_opaque();
    let cb_ret_i64 = m.ty_struct(vec![i64_ty, i64_ty]);

    let ch_fn = m.ty_fn(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i1_ty]);
    let cb_fn = m.ty_fn(cb_ret_i64, &[i32_ty, handle_ty, i32_ty]);
    let tid_fn = m.ty_fn(i32_ty, &[i32_ty]);
    let bar_fn = m.ty_fn(void_ty, &[i32_ty, i32_ty]);
    let fb_fn = m.ty_fn(i32_ty, &[i32_ty, i64_ty]);
    let mm_fn = m.ty_fn(i64_ty, &[i32_ty, i64_ty, i64_ty]);
    let wa_fn = m.ty_fn(i64_ty, &[i32_ty, i64_ty, i8_ty, i8_ty]);
    let wb_fn = m.ty_fn(i64_ty, &[i32_ty, i64_ty, i8_ty]);
    let st_fn = m.ty_fn(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty, i32_ty,
        ],
    );
    let void_fn = m.ty_fn(void_ty, &[]);

    let gv_tgsm = m.add_global_var(ptr_arr8_i64, 3, 0);
    let fn_ch = m.add_function(ch_fn, true, Some("dx.op.createHandle"));
    let fn_cb = m.add_function(cb_fn, true, Some("dx.op.cbufferLoadLegacy.i64"));
    let fn_tid = m.add_function(tid_fn, true, Some("dx.op.flattenedThreadIdInGroup"));
    let fn_bar = m.add_function(bar_fn, true, Some("dx.op.barrier"));
    let fn_fb = m.add_function(fb_fn, true, Some("dx.op.firstbitHi.i64"));
    let fn_imax = m.add_function(mm_fn, true, Some("dx.op.iMax.i64"));
    let fn_imin = m.add_function(mm_fn, true, Some("dx.op.iMin.i64"));
    let fn_umax = m.add_function(mm_fn, true, Some("dx.op.uMax.i64"));
    let fn_umin = m.add_function(mm_fn, true, Some("dx.op.uMin.i64"));
    let fn_wa = m.add_function(wa_fn, true, Some("dx.op.waveActiveOp.i64"));
    let fn_wb = m.add_function(wb_fn, true, Some("dx.op.waveActiveBit.i64"));
    let fn_st = m.add_function(st_fn, true, Some("dx.op.rawBufferStore.i32"));
    let main = m.add_function(void_fn, false, Some("main"));

    let c_op_ch = m.add_const_int(i32_ty, i64::from(DXOP_CREATE_HANDLE));
    let c_op_cb = m.add_const_int(i32_ty, i64::from(DXOP_CBUFFER_LOAD_LEGACY));
    let c_op_tid = m.add_const_int(i32_ty, i64::from(DXOP_FLATTENED_THREAD_ID_IN_GROUP));
    let c_op_bar = m.add_const_int(i32_ty, i64::from(DXOP_BARRIER));
    let c_op_fb = m.add_const_int(i32_ty, i64::from(DXOP_FIRSTBIT_HI));
    let c_op_imax = m.add_const_int(i32_ty, i64::from(DXOP_IMAX));
    let c_op_imin = m.add_const_int(i32_ty, i64::from(DXOP_IMIN));
    let c_op_umax = m.add_const_int(i32_ty, i64::from(DXOP_UMAX));
    let c_op_umin = m.add_const_int(i32_ty, i64::from(DXOP_UMIN));
    let c_op_wa = m.add_const_int(i32_ty, i64::from(DXOP_WAVE_ACTIVE_OP));
    let c_op_wb = m.add_const_int(i32_ty, i64::from(DXOP_WAVE_ACTIVE_BIT));
    let c_op_st = m.add_const_int(i32_ty, i64::from(DXOP_RAW_BUFFER_STORE));

    let c_cls_uav = m.add_const_int(i8_ty, 1);
    let c_cls_cbv = m.add_const_int(i8_ty, 2);
    let c_mask_3 = m.add_const_int(i8_ty, 3);
    let c_i1_0 = m.add_const_i1(i1_ty, false);
    let k0 = m.add_const_int(i8_ty, 0);
    let k1 = m.add_const_int(i8_ty, 1);
    let k2 = m.add_const_int(i8_ty, 2);
    let k3 = m.add_const_int(i8_ty, 3);

    let c_0 = m.add_const_int(i32_ty, 0);
    let c_1 = m.add_const_int(i32_ty, 1);
    let c_3 = m.add_const_int(i32_ty, 3);
    let c_4 = m.add_const_int(i32_ty, 4);
    let c_stride = m.add_const_int(i32_ty, (U64S_PER_LANE * 8) as i64);
    let c_undef_i32 = m.add_const_undef(i32_ty);

    let c_i64_0 = m.add_const_u64(i64_ty, 0);
    let c_i64_1 = m.add_const_u64(i64_ty, 1);
    let c_i64_32 = m.add_const_u64(i64_ty, 32);
    let c_i64_msb = m.add_const_u64(i64_ty, 0x8000_0000_0000_0000);
    let c_i64_bit32 = m.add_const_u64(i64_ty, 1u64 << 32);
    let c_i64_bit31 = m.add_const_u64(i64_ty, 0x8000_0000);
    let c_i64_neg5 = m.add_const_int(i64_ty, -5);
    let c_i64_pos7 = m.add_const_int(i64_ty, 7);
    let c_i64_hi_same_a = m.add_const_u64(i64_ty, 0xFFFF_FFFF_0000_0002);
    let c_i64_hi_same_b = m.add_const_u64(i64_ty, 0xFFFF_FFFF_0000_0009);
    let c_i64_bit_pat = m.add_const_u64(i64_ty, 0x0000_00F0_0000_000F);

    let slot_offs: Vec<usize> = (0..U64S_PER_LANE)
        .map(|i| m.add_const_int(i32_ty, (i * 8) as i64))
        .collect();

    attach_cbv_uav_md(&mut m, i32_ty, handle_ty, true, true);
    m.set_entry_metadata(i32_ty, main.val_id, [LANES as u32, 1, 1]);

    let mut mb = m.begin_body(main, 4);
    // bb 0
    let cbv = mb.call_val(fn_ch.val_id, &[c_op_ch, c_cls_cbv, c_0, c_0, c_i1_0]);
    let uav = mb.call_val(fn_ch.val_id, &[c_op_ch, c_cls_uav, c_0, c_0, c_i1_0]);
    let tid = mb.call_val(fn_tid.val_id, &[c_op_tid]);
    let base = mb.binop(tid, c_stride, 2); // tid * stride

    // Static regIndex=0
    let cb0 = mb.call_val(fn_cb.val_id, &[c_op_cb, cbv, c_0]);
    let cb0_x = mb.extractvalue(cb0, 0);
    let cb0_y = mb.extractvalue(cb0, 1);
    // Dynamic regIndex = tid & 3
    let dyn_row = mb.binop(tid, c_3, 10);
    let cbd = mb.call_val(fn_cb.val_id, &[c_op_cb, cbv, dyn_row]);
    let cbd_x = mb.extractvalue(cbd, 0);
    let cbd_y = mb.extractvalue(cbd, 1);

    // i64 mul (across 32-bit boundary)
    let mul0 = mb.binop(cb0_x, cb0_y, 2);
    let muld = mb.binop(cbd_x, cbd_y, 2);

    // Private alloca scalar + [2 x i64] array
    let a_sc = mb.alloca(ptr_i64, i32_ty, c_1);
    mb.store(a_sc, mul0);
    let alloca_sc_val = mb.load(a_sc, i64_ty);

    let a_ar = mb.alloca(ptr_arr2_i64, i32_ty, c_1);
    let a_ep = mb.gep(arr2_i64, a_ar, &[c_0, c_1]);
    mb.store(a_ep, muld);
    let alloca_ar_val = mb.load(a_ep, i64_ty);

    // TGSM [8 x i64]: each lane stores (tid64 + 100), barrier, loads neighbor (tid ^ 1).
    let tid64 = mb.cast(tid, i64_ty, 1); // zext i32 -> i64
    let tgsm_ep_me = mb.gep(arr8_i64, gv_tgsm, &[c_0, tid]);
    let tgsm_my_val = mb.binop(muld, tid64, 0);
    mb.store(tgsm_ep_me, tgsm_my_val);
    mb.call_void(fn_bar.val_id, &[c_op_bar, c_1]);
    let nbr = mb.binop(tid, c_1, 12); // tid ^ 1
    let tgsm_ep_nbr = mb.gep(arr8_i64, gv_tgsm, &[c_0, nbr]);
    let tgsm_nbr_val = mb.load(tgsm_ep_nbr, i64_ty);

    // firstbitHi.i64 edge cases (zext to i64 for uniform slot storage).
    let r_fb_0 = mb.call_val(fn_fb.val_id, &[c_op_fb, c_i64_0]);
    let r_fb_msb = mb.call_val(fn_fb.val_id, &[c_op_fb, c_i64_msb]);
    let r_fb_b32 = mb.call_val(fn_fb.val_id, &[c_op_fb, c_i64_bit32]);
    let r_fb_b31 = mb.call_val(fn_fb.val_id, &[c_op_fb, c_i64_bit31]);
    let r_fb_1 = mb.call_val(fn_fb.val_id, &[c_op_fb, c_i64_1]);
    let fb_0 = mb.cast(r_fb_0, i64_ty, 1);
    let fb_msb = mb.cast(r_fb_msb, i64_ty, 1);
    let fb_b32 = mb.cast(r_fb_b32, i64_ty, 1);
    let fb_b31 = mb.cast(r_fb_b31, i64_ty, 1);
    let fb_1 = mb.cast(r_fb_1, i64_ty, 1);

    // uMin/uMax/iMin/iMax on i64
    let umin_v = mb.call_val(fn_umin.val_id, &[c_op_umin, c_i64_neg5, c_i64_pos7]);
    let umax_v = mb.call_val(fn_umax.val_id, &[c_op_umax, c_i64_neg5, c_i64_pos7]);
    let imin_v = mb.call_val(fn_imin.val_id, &[c_op_imin, c_i64_neg5, c_i64_pos7]);
    let imax_v = mb.call_val(fn_imax.val_id, &[c_op_imax, c_i64_neg5, c_i64_pos7]);
    let imin_tie = mb.call_val(
        fn_imin.val_id,
        &[c_op_imin, c_i64_hi_same_a, c_i64_hi_same_b],
    );

    // waveActiveOp.i64 across all 8 lanes (lane value = tid64 + 1, signed value = (tid - 3) as i64).
    let lane_p1 = mb.binop(tid64, c_i64_1, 0);
    let signed_v = mb.binop(lane_p1, c_i64_neg5, 0); // tid - 4 => [-4, -3, -2, -1, 0, 1, 2, 3]
    let wa_sum = mb.call_val(fn_wa.val_id, &[c_op_wa, lane_p1, k0, k1]);
    let wa_prod = mb.call_val(fn_wa.val_id, &[c_op_wa, lane_p1, k1, k1]);
    let wa_umin = mb.call_val(fn_wa.val_id, &[c_op_wa, signed_v, k2, k1]);
    let wa_smin = mb.call_val(fn_wa.val_id, &[c_op_wa, signed_v, k2, k0]);
    let wa_umax = mb.call_val(fn_wa.val_id, &[c_op_wa, signed_v, k3, k1]);
    let wa_smax = mb.call_val(fn_wa.val_id, &[c_op_wa, signed_v, k3, k0]);

    // waveActiveBit.i64 across all 8 lanes.
    let bit_v = mb.binop(c_i64_bit_pat, tid64, 12); // xor tid64
    let wb_and = mb.call_val(fn_wb.val_id, &[c_op_wb, bit_v, k0]);
    let wb_or = mb.call_val(fn_wb.val_id, &[c_op_wb, bit_v, k1]);
    let wb_xor = mb.call_val(fn_wb.val_id, &[c_op_wb, bit_v, k2]);

    // Select & Phi on i64
    let is_odd_i32 = mb.binop(tid, c_1, 10);
    let is_odd = mb.cmp(is_odd_i32, c_0, 33); // icmp ne
    let sel_v = mb.select(cb0_x, cb0_y, is_odd);
    mb.br_cond(1, 2, is_odd);

    // bb 1 (odd)
    let p_odd = mb.binop(sel_v, c_i64_1, 0);
    mb.br(3);

    // bb 2 (even)
    let p_even = mb.binop(sel_v, c_i64_neg5, 0);
    mb.br(3);

    // bb 3 (merge & store all 29 u64 slots)
    let phi_v = mb.phi(i64_ty, &[(p_odd, 1), (p_even, 2)]);
    let results = [
        cb0_x,
        cb0_y,
        cbd_x,
        cbd_y,
        mul0,
        alloca_sc_val,
        alloca_ar_val,
        tgsm_nbr_val,
        fb_0,
        fb_msb,
        fb_b32,
        fb_b31,
        fb_1,
        umin_v,
        umax_v,
        imin_v,
        imax_v,
        imin_tie,
        wa_sum,
        wa_prod,
        wa_umin,
        wa_smin,
        wa_umax,
        wa_smax,
        wb_and,
        wb_or,
        wb_xor,
        sel_v,
        phi_v,
    ];
    for (slot, &val) in results.iter().enumerate() {
        let lo = mb.cast(val, i32_ty, 0);
        let hi64 = mb.binop(val, c_i64_32, 8);
        let hi = mb.cast(hi64, i32_ty, 0);
        let off = mb.binop(base, slot_offs[slot], 0);
        mb.call_void(
            fn_st.val_id,
            &[
                c_op_st,
                uav,
                off,
                c_undef_i32,
                lo,
                hi,
                c_undef_i32,
                c_undef_i32,
                c_mask_3,
                c_4,
            ],
        );
    }
    mb.ret_void();
    m.attach(main, mb);

    let cs_dxbc = m.finish_compute();
    let nyrs_meta = cbv0_uav0_root_sig();
    let _ = compile_and_validate(&cs_dxbc, Some(&nyrs_meta));

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let _adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));
    unsafe {
        let dvt = &*dev.vtbl;
        let device_ptr = dev.as_void_ptr();

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_queue)(
                device_ptr,
                &D3D12_COMMAND_QUEUE_DESC {
                    ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    ..Default::default()
                },
                &IID_ID3D12COMMAND_QUEUE,
                &mut queue_ptr
            ),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                device_ptr,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                device_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr
            ),
            S_OK
        );
        let mut fence_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_fence)(
                device_ptr,
                0,
                D3D12_FENCE_FLAG_NONE,
                &IID_ID3D12FENCE,
                &mut fence_ptr
            ),
            S_OK
        );

        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);
        let mut cbv_ptr: *mut c_void = std::ptr::null_mut();
        let mut uav_ptr: *mut c_void = std::ptr::null_mut();
        let mut rb_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                device_ptr,
                &upload_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(CBV_BYTES, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut cbv_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                device_ptr,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(UAV_BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut uav_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                device_ptr,
                &readback_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(UAV_BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut rb_ptr
            ),
            S_OK
        );

        let cbv_vt = &*(*(cbv_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut cbv_mapped: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (cbv_vt.map)(cbv_ptr, 0, std::ptr::null(), &mut cbv_mapped),
            S_OK
        );
        let cbv_u64 = std::slice::from_raw_parts_mut(cbv_mapped as *mut u64, 8);
        for (row, vals) in cbv_rows.iter().enumerate() {
            cbv_u64[row * 2] = vals[0];
            cbv_u64[row * 2 + 1] = vals[1];
        }
        (cbv_vt.unmap)(cbv_ptr, 0, std::ptr::null());

        let cbv_va = (cbv_vt.get_gpu_virtual_address)(cbv_ptr);
        let uav_vt = &*(*(uav_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let uav_va = (uav_vt.get_gpu_virtual_address)(uav_ptr);

        let nyrs = nyrs_meta.encode();
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                device_ptr,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr
            ),
            S_OK
        );
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: cs_dxbc.as_ptr() as *const c_void,
                byte_length: cs_dxbc.len(),
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_compute_pipeline_state)(
                device_ptr,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_ptr
            ),
            S_OK
        );

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (cl_vt.set_compute_root_constant_buffer_view)(cl_ptr, 0, cbv_va);
        (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, 1, uav_va);
        (cl_vt.dispatch)(cl_ptr, 1, 1, 1);

        let barrier = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, barrier.as_ptr());
        (cl_vt.copy_resource)(cl_ptr, rb_ptr, uav_ptr);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        let rb_vt = &*(*(rb_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut mapped: *mut c_void = std::ptr::null_mut();
        assert_eq!((rb_vt.map)(rb_ptr, 0, std::ptr::null(), &mut mapped), S_OK);
        let got = std::slice::from_raw_parts(mapped as *const u64, LANES * U64S_PER_LANE);

        let exp_wa_sum: u64 = (1..=8u64).sum();
        let exp_wa_prod: u64 = (1..=8u64).product();
        let signed_vals: Vec<i64> = (0..8i64).map(|t| t - 4).collect();
        let exp_wa_umin = signed_vals.iter().map(|&v| v as u64).min().unwrap();
        let exp_wa_smin = *signed_vals.iter().min().unwrap() as u64;
        let exp_wa_umax = signed_vals.iter().map(|&v| v as u64).max().unwrap();
        let exp_wa_smax = *signed_vals.iter().max().unwrap() as u64;
        let bit_vals: Vec<u64> = (0..8u64).map(|t| 0x0000_00F0_0000_000F ^ t).collect();
        let exp_wb_and = bit_vals.iter().fold(u64::MAX, |a, &b| a & b);
        let exp_wb_or = bit_vals.iter().fold(0u64, |a, &b| a | b);
        let exp_wb_xor = bit_vals.iter().fold(0u64, |a, &b| a ^ b);

        for lane in 0..LANES {
            let row = lane & 3;
            let nbr = lane ^ 1;
            let nbr_row = nbr & 3;
            let mul0 = cbv_rows[0][0].wrapping_mul(cbv_rows[0][1]);
            let muld = cbv_rows[row][0].wrapping_mul(cbv_rows[row][1]);
            let nbr_tgsm = cbv_rows[nbr_row][0]
                .wrapping_mul(cbv_rows[nbr_row][1])
                .wrapping_add(nbr as u64);
            let exp_sel = if (lane & 1) != 0 {
                cbv_rows[0][0]
            } else {
                cbv_rows[0][1]
            };
            let exp_phi = if (lane & 1) != 0 {
                exp_sel.wrapping_add(1)
            } else {
                exp_sel.wrapping_add((-5i64) as u64)
            };
            let exp: [u64; U64S_PER_LANE] = [
                cbv_rows[0][0],
                cbv_rows[0][1],
                cbv_rows[row][0],
                cbv_rows[row][1],
                mul0,
                mul0,
                muld,
                nbr_tgsm,
                u32::MAX as u64, // firstbitHi(0) == -1 (zext i32 -> i64)
                0,               // firstbitHi(1<<63) == 0
                31,              // firstbitHi(1<<32) == 31
                32,              // firstbitHi(1<<31) == 32
                63,              // firstbitHi(1) == 63
                7,               // uMin(-5, 7)
                (-5i64) as u64,  // uMax(-5, 7)
                (-5i64) as u64,  // iMin(-5, 7)
                7,               // iMax(-5, 7)
                0xFFFF_FFFF_0000_0002,
                exp_wa_sum,
                exp_wa_prod,
                exp_wa_umin,
                exp_wa_smin,
                exp_wa_umax,
                exp_wa_smax,
                exp_wb_and,
                exp_wb_or,
                exp_wb_xor,
                exp_sel,
                exp_phi,
            ];
            for slot in 0..U64S_PER_LANE {
                assert_eq!(
                    got[lane * U64S_PER_LANE + slot],
                    exp[slot],
                    "lane {lane} slot {slot}: got {:#018x}, exp {:#018x}",
                    got[lane * U64S_PER_LANE + slot],
                    exp[slot]
                );
            }
        }
        (rb_vt.unmap)(rb_ptr, 0, std::ptr::null());

        com_release(pso_ptr);
        com_release(rs_ptr);
        com_release(rb_ptr);
        com_release(uav_ptr);
        com_release(cbv_ptr);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
    }

    assert_eq!(
        validation_errors() - baseline,
        0,
        "expected 0 Vulkan validation errors"
    );
}
