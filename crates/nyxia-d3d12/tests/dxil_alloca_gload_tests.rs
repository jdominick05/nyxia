#![allow(dead_code)]

//! Clean-room synthetic LLVM 3.7 bitcode tests for:
//! - `FUNC_CODE_INST_ALLOCA` (19) parsing, validation, helper inlining, and `Function` hoisting
//! - Zero-`OpBitcast` 32-bit pointer type punning on `alloca`, `Private`, and `Workgroup` pointers
//! - Declaration-only Xbox global-load intrinsics (`dword`, `dwordx2`, `dwordx3`, `dwordx4`)
//! - Full interop chain with `rawBufferLoad.i64`, `add i64`, `extractvalue`, `FMin`/`FMax`,
//!   `atomicBinOp.i32` (raw UAV), and `rawBufferStore.i32` (masks `1`, `7`, `15`)
//!
//! All bitcode is hand-built in pure Rust from public LLVM 3.7 / DXIL / SPIR-V 1.6
//! specifications. No external compiler, fixture bytes, or title data is used.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::process::{Command, Stdio};

use gantry_host_api::pipeline::ShaderStage;
use nyxia_d3d12::dxbc::{DXBC_MAGIC, compile_dxbc_to_spirv_with_root};
use nyxia_d3d12::dxil::{DXIL_MAGIC, LLVM_BITCODE_MAGIC};
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::shader::{SPIRV_MAGIC, ShaderBridgeError};

const LOAD_DWORD: &str = "xbox.global_load_dword_with_cache";
const LOAD_DWORDX2: &str = "xbox.global_load_dwordx2_with_cache";
const LOAD_DWORDX3: &str = "xbox.global_load_dwordx3_with_cache";
const LOAD_DWORDX4: &str = "xbox.global_load_dwordx4_with_cache";

const ALLOCA_EXPLICIT_TY_BIT: u64 = 1 << 6;
const ALLOCA_INALLOCA_BIT: u64 = 1 << 5;
// Bit 7 is reserved/unset in LLVM 3.7 DXIL streams (later assigned in LLVM 3.9+); fail closed.
const ALLOCA_RESERVED_BIT7: u64 = 1 << 7;

// SPIR-V opcodes & constants used in assertions.
const OP_EXTENSION: u16 = 10;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_POINTER: u16 = 32;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_BITCAST: u16 = 124;
const OP_I_ADD_CARRY: u16 = 149;
const OP_LABEL: u16 = 248;

const CAP_INT64: u32 = 11;
const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
const ADDR_MODEL_PSB64: u32 = 5348;
const MEM_MODEL_GLSL450: u32 = 1;
const SC_WORKGROUP: u32 = 4;
const SC_PRIVATE: u32 = 6;
const SC_FUNCTION: u32 = 7;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;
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
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn build_dxil_chunk(kind: u16, major: u8, minor: u8, bitcode: &[u8]) -> Vec<u8> {
    let prog_ver = (u32::from(kind) << 16) | (u32::from(major) << 4) | u32::from(minor);
    let total_bytes = 24 + bitcode.len();
    let size_u32 = total_bytes.div_ceil(4) as u32;
    let mut out = Vec::with_capacity(size_u32 as usize * 4);
    out.extend_from_slice(&prog_ver.to_le_bytes());
    out.extend_from_slice(&size_u32.to_le_bytes());
    out.extend_from_slice(&DXIL_MAGIC.to_le_bytes());
    out.extend_from_slice(&0x0001_0000u32.to_le_bytes());
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&(bitcode.len() as u32).to_le_bytes());
    out.extend_from_slice(bitcode);
    while out.len() % 4 != 0 {
        out.push(0);
    }
    out
}

fn build_dxbc_container(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header_size = 32 + chunks.len() * 4;
    let mut offsets = Vec::with_capacity(chunks.len());
    let mut cursor = header_size;
    for (_, payload) in chunks {
        offsets.push(cursor as u32);
        cursor += 8 + payload.len();
    }
    let mut out = Vec::with_capacity(cursor);
    out.extend_from_slice(&DXBC_MAGIC);
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(cursor as u32).to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    for (fourcc, payload) in chunks {
        out.extend_from_slice(*fourcc);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
    }
    out
}

#[derive(Clone, Debug)]
enum TypeSpec {
    Void,
    Half,
    Float,
    Double,
    Int(u32),
    Opaque,
    Pointer(usize),
    Array(usize, u64),
    Vector(usize),
    Struct(Vec<usize>),
    Function {
        vararg: bool,
        ret: usize,
        params: Vec<usize>,
    },
}

#[derive(Clone, Debug)]
enum ConstSpec {
    Null,
    Undef,
    Int(i64),
    Float(u32),
    Aggregate(Vec<usize>),
    Data(Vec<u64>),
}

#[derive(Clone, Debug)]
enum ModuleRec {
    GlobalVar {
        ty_id: usize,
        flags: u64,
        init_const_ordinal: Option<usize>,
    },
    Function {
        ty_id: usize,
        is_proto: bool,
    },
}

#[derive(Clone, Debug)]
enum MdItem {
    Str(String),
    Value(usize),
    Node(Vec<Option<usize>>),
}

#[derive(Clone, Copy, Debug)]
struct FuncHandle {
    val_id: usize,
    defined_index: Option<usize>,
    ty_id: usize,
}

struct FunctionBody {
    base_val: usize,
    nv: usize,
    blocks: usize,
    local_consts: Vec<(usize, ConstSpec)>,
    records: Vec<(u64, Vec<u64>)>,
}

impl FunctionBody {
    fn new(base_val: usize, param_count: usize, blocks: usize) -> Self {
        Self {
            base_val,
            nv: base_val + param_count,
            blocks,
            local_consts: Vec::new(),
            records: Vec::new(),
        }
    }

    fn param(&self, index: usize) -> usize {
        self.base_val + index
    }

    fn rel(&self, target: usize) -> u64 {
        assert!(
            target <= self.nv,
            "relative operand target {target} exceeds next value {}",
            self.nv
        );
        (self.nv - target) as u64
    }

    fn local_const(&mut self, ty: usize, spec: ConstSpec) -> usize {
        assert!(
            self.records.is_empty(),
            "local constants must be declared before instructions"
        );
        let id = self.nv;
        self.nv += 1;
        self.local_consts.push((ty, spec));
        id
    }

    fn raw(&mut self, code: u64, ops: &[u64]) {
        self.records.push((code, ops.to_vec()));
    }

    fn raw_with_result(&mut self, code: u64, ops: &[u64]) -> usize {
        let id = self.nv;
        self.nv += 1;
        self.records.push((code, ops.to_vec()));
        id
    }

    /// LLVM 3.7 `FUNC_CODE_INST_ALLOCA`: `[inst_ty_id, size_ty_id, abs_size_val_id, align_flags]`.
    fn alloca(
        &mut self,
        inst_ty_id: usize,
        size_ty_id: usize,
        abs_size_val_id: usize,
        align_flags: u64,
    ) -> usize {
        let ops = [
            inst_ty_id as u64,
            size_ty_id as u64,
            abs_size_val_id as u64,
            align_flags,
        ];
        self.raw_with_result(19, &ops)
    }

    fn call(
        &mut self,
        callee: usize,
        args: &[usize],
        has_result: bool,
        explicit_fnty: Option<usize>,
    ) -> Option<usize> {
        let mut ops = vec![0u64];
        if let Some(fid) = explicit_fnty {
            ops.push(0x8000);
            ops.push(fid as u64);
        } else {
            ops.push(0);
        }
        ops.push(self.rel(callee));
        for &arg in args {
            ops.push(self.rel(arg));
        }
        self.records.push((34, ops));
        if has_result {
            let id = self.nv;
            self.nv += 1;
            Some(id)
        } else {
            None
        }
    }

    fn binop(&mut self, lhs: usize, rhs: usize, opcode: u64) -> usize {
        let ops = vec![self.rel(lhs), self.rel(rhs), opcode];
        self.raw_with_result(2, &ops)
    }

    fn cast(&mut self, val: usize, ty: usize, opcode: u64) -> usize {
        let ops = vec![self.rel(val), ty as u64, opcode];
        self.raw_with_result(3, &ops)
    }

    fn extractval(&mut self, agg: usize, indices: &[usize]) -> usize {
        let mut ops = vec![self.rel(agg)];
        for &idx in indices {
            ops.push(idx as u64);
        }
        self.raw_with_result(26, &ops)
    }

    fn gep(&mut self, pointee_ty: usize, ptr: usize, indices: &[usize]) -> usize {
        let mut ops = vec![0, pointee_ty as u64, self.rel(ptr)];
        for &idx in indices {
            ops.push(self.rel(idx));
        }
        self.raw_with_result(43, &ops)
    }

    fn load(&mut self, ptr: usize, ty: usize) -> usize {
        let ops = vec![self.rel(ptr), ty as u64, 0, 0];
        self.raw_with_result(20, &ops)
    }

    fn store(&mut self, ptr: usize, val: usize) {
        let ops = vec![self.rel(ptr), self.rel(val), 0, 0];
        self.records.push((44, ops));
    }

    fn ret_void(&mut self) {
        self.records.push((10, Vec::new()));
    }

    fn ret_val(&mut self, ty: usize, val: usize) {
        self.records.push((10, vec![ty as u64, self.rel(val)]));
    }
}

struct ModuleBuilder {
    types: Vec<TypeSpec>,
    recs: Vec<ModuleRec>,
    next_module_value: usize,
    module_consts: Vec<(usize, ConstSpec)>,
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
    fn ty_half(&mut self) -> usize {
        self.add_type(TypeSpec::Half)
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
    fn ty_opaque(&mut self) -> usize {
        self.add_type(TypeSpec::Opaque)
    }
    fn ty_ptr(&mut self, inner: usize) -> usize {
        self.add_type(TypeSpec::Pointer(inner))
    }
    fn ty_array(&mut self, elem: usize, count: u64) -> usize {
        self.add_type(TypeSpec::Array(elem, count))
    }
    fn ty_vector(&mut self, elem: usize) -> usize {
        self.add_type(TypeSpec::Vector(elem))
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
    fn ty_fn_vararg(&mut self, ret: usize, params: &[usize]) -> usize {
        self.add_type(TypeSpec::Function {
            vararg: true,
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
        let defined_index = if is_proto {
            None
        } else {
            let idx = self.defined.len();
            self.defined.push(None);
            Some(idx)
        };
        FuncHandle {
            val_id,
            defined_index,
            ty_id,
        }
    }

    fn add_global_var(
        &mut self,
        ty_id: usize,
        flags: u64,
        init_const_ordinal: Option<usize>,
    ) -> usize {
        let val_id = self.next_module_value;
        self.next_module_value += 1;
        self.recs.push(ModuleRec::GlobalVar {
            ty_id,
            flags,
            init_const_ordinal,
        });
        val_id
    }

    fn add_const(&mut self, ty: usize, spec: ConstSpec) -> usize {
        let id = self.next_module_value + self.module_consts.len();
        self.module_consts.push((ty, spec));
        id
    }

    fn begin_body(&self, handle: FuncHandle, blocks: usize) -> FunctionBody {
        let params = match self.types.get(handle.ty_id) {
            Some(TypeSpec::Function { params, .. }) => params.len(),
            _ => panic!("function handle must reference a function type"),
        };
        FunctionBody::new(self.module_value_count(), params, blocks)
    }

    fn attach(&mut self, handle: FuncHandle, body: FunctionBody) {
        let idx = handle
            .defined_index
            .expect("function body requires a defined function");
        self.defined[idx] = Some(body);
    }

    fn md_string(&mut self, s: &str) -> usize {
        let id = self.md_items.len();
        self.md_items.push(MdItem::Str(s.to_string()));
        id
    }

    fn md_value(&mut self, vid: usize) -> usize {
        let id = self.md_items.len();
        self.md_items.push(MdItem::Value(vid));
        id
    }

    fn md_node(&mut self, elems: Vec<Option<usize>>) -> usize {
        let id = self.md_items.len();
        self.md_items.push(MdItem::Node(elems));
        id
    }

    fn md_named(&mut self, name: &str, ids: Vec<usize>) {
        self.md_named.push((name.to_string(), ids));
    }

    fn set_entry_metadata(&mut self, i32_ty: usize, entry_val: usize, threadgroup: [u32; 3]) {
        let md_fn = self.md_value(entry_val);
        let c_tag = self.add_const(i32_ty, ConstSpec::Int(4));
        let md_tag = self.md_value(c_tag);
        let mut dims = Vec::new();
        for v in threadgroup {
            let c = self.add_const(i32_ty, ConstSpec::Int(v as i64));
            dims.push(Some(self.md_value(c)));
        }
        let md_dims = self.md_node(dims);
        let md_props = self.md_node(vec![Some(md_tag), Some(md_dims)]);
        let md_ep = self.md_node(vec![Some(md_fn), None, None, None, Some(md_props)]);
        self.md_named("dx.entryPoints", vec![md_ep]);
    }

    /// `(class, name, range_id, space, register, count, kind)`.
    fn set_resources_metadata(
        &mut self,
        i32_ty: usize,
        resources: &[(usize, &str, u32, u32, u32, u32, u32)],
    ) {
        let mut class_lists: [Vec<usize>; 4] = Default::default();
        for &(class, name, range_id, space, register, count, kind) in resources {
            let c_range = self.add_const(i32_ty, ConstSpec::Int(range_id as i64));
            let md_range = self.md_value(c_range);
            let md_name = self.md_string(name);
            let c_space = self.add_const(i32_ty, ConstSpec::Int(space as i64));
            let md_space = self.md_value(c_space);
            let c_register = self.add_const(i32_ty, ConstSpec::Int(register as i64));
            let md_register = self.md_value(c_register);
            let c_count = self.add_const(i32_ty, ConstSpec::Int(count as i64));
            let md_count = self.md_value(c_count);
            let c_kind = self.add_const(i32_ty, ConstSpec::Int(kind as i64));
            let md_kind = self.md_value(c_kind);
            let entry = self.md_node(vec![
                Some(md_range),
                None,
                Some(md_name),
                Some(md_space),
                Some(md_register),
                Some(md_count),
                Some(md_kind),
            ]);
            class_lists[class].push(entry);
        }
        let mut classes_md = Vec::new();
        for list in &class_lists {
            if list.is_empty() {
                classes_md.push(None);
            } else {
                let items: Vec<Option<usize>> = list.iter().map(|&e| Some(e)).collect();
                classes_md.push(Some(self.md_node(items)));
            }
        }
        let root = self.md_node(classes_md);
        self.md_named("dx.resources", vec![root]);
    }

    fn finish(self) -> Vec<u8> {
        let mut bw = BitWriter::new();
        bw.enter_subblock(8, 4);

        bw.enter_subblock(17, 4);
        for spec in &self.types {
            emit_type(&mut bw, spec);
        }
        bw.end_block();

        for rec in &self.recs {
            match rec {
                ModuleRec::Function { ty_id, is_proto } => {
                    bw.unabbrev(8, &[*ty_id as u64, 0, u64::from(u8::from(*is_proto)), 0]);
                }
                ModuleRec::GlobalVar {
                    ty_id,
                    flags,
                    init_const_ordinal,
                } => {
                    let init_enc = match init_const_ordinal {
                        Some(ord) => (self.next_module_value + *ord + 1) as u64,
                        None => 0,
                    };
                    bw.unabbrev(7, &[*ty_id as u64, *flags, init_enc, 0, 0, 0]);
                }
            }
        }

        if !self.module_consts.is_empty() {
            bw.enter_subblock(11, 4);
            for (ty, spec) in &self.module_consts {
                bw.unabbrev(1, &[*ty as u64]);
                emit_const(&mut bw, spec);
            }
            bw.end_block();
        }

        if !self.value_names.is_empty() {
            bw.enter_subblock(14, 4);
            for (vid, name) in &self.value_names {
                bw.unabbrev_str(1, &[*vid as u64], name);
            }
            bw.end_block();
        }

        if !self.md_items.is_empty() {
            bw.enter_subblock(15, 4);
            for item in &self.md_items {
                match item {
                    MdItem::Str(s) => {
                        let bytes: Vec<u64> = s.bytes().map(u64::from).collect();
                        bw.unabbrev(1, &bytes);
                    }
                    MdItem::Value(vid) => {
                        bw.unabbrev(2, &[1, *vid as u64]);
                    }
                    MdItem::Node(elems) => {
                        let ops: Vec<u64> = elems
                            .iter()
                            .map(|&e| match e {
                                Some(idx) => idx as u64 + 1,
                                None => 0,
                            })
                            .collect();
                        bw.unabbrev(3, &ops);
                    }
                }
            }
            for (name, ids) in &self.md_named {
                bw.unabbrev_str(4, &[], name);
                let ops: Vec<u64> = ids.iter().map(|&id| id as u64).collect();
                bw.unabbrev(10, &ops);
            }
            bw.end_block();
        }

        for slot in self.defined.iter().flatten() {
            emit_function_block(&mut bw, slot);
        }

        bw.end_block();
        bw.finish()
    }

    fn finish_compute(self) -> Vec<u8> {
        let bitcode = self.finish();
        let dxil = build_dxil_chunk(5, 6, 0, &bitcode);
        build_dxbc_container(&[(b"DXIL", &dxil)])
    }
}

fn emit_type(bw: &mut BitWriter, spec: &TypeSpec) {
    match spec {
        TypeSpec::Void => bw.unabbrev(2, &[]),
        TypeSpec::Half => bw.unabbrev(10, &[]),
        TypeSpec::Float => bw.unabbrev(3, &[]),
        TypeSpec::Double => bw.unabbrev(4, &[]),
        TypeSpec::Int(bits) => bw.unabbrev(7, &[u64::from(*bits)]),
        TypeSpec::Opaque => bw.unabbrev(6, &[]),
        TypeSpec::Pointer(inner) => bw.unabbrev(8, &[*inner as u64]),
        TypeSpec::Array(elem, count) => bw.unabbrev(11, &[*count, *elem as u64]),
        TypeSpec::Vector(elem) => bw.unabbrev(12, &[4, *elem as u64]),
        TypeSpec::Struct(fields) => {
            let mut ops = vec![0u64];
            ops.extend(fields.iter().map(|&f| f as u64));
            bw.unabbrev(18, &ops);
        }
        TypeSpec::Function {
            vararg,
            ret,
            params,
        } => {
            let mut ops = vec![u64::from(u8::from(*vararg)), *ret as u64];
            ops.extend(params.iter().map(|&p| p as u64));
            bw.unabbrev(21, &ops);
        }
    }
}

fn emit_const(bw: &mut BitWriter, spec: &ConstSpec) {
    match spec {
        ConstSpec::Null => bw.unabbrev(2, &[]),
        ConstSpec::Undef => bw.unabbrev(3, &[]),
        ConstSpec::Int(v) => bw.unabbrev(4, &[encode_sign_rotated(*v)]),
        ConstSpec::Float(bits) => bw.unabbrev(6, &[u64::from(*bits)]),
        ConstSpec::Aggregate(ids) => {
            let ops: Vec<u64> = ids.iter().map(|&id| id as u64).collect();
            bw.unabbrev(7, &ops);
        }
        ConstSpec::Data(words) => bw.unabbrev(22, words),
    }
}

fn emit_function_block(bw: &mut BitWriter, body: &FunctionBody) {
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[body.blocks as u64]);
    if !body.local_consts.is_empty() {
        bw.enter_subblock(11, 4);
        for (ty, spec) in &body.local_consts {
            bw.unabbrev(1, &[*ty as u64]);
            emit_const(bw, spec);
        }
        bw.end_block();
    }
    for (code, ops) in &body.records {
        bw.unabbrev(*code, ops);
    }
    bw.end_block();
}

// ---------------------------------------------------------------------------
// SPIR-V inspection & spirv-val helpers
// ---------------------------------------------------------------------------

struct SpvInst<'a> {
    op: u16,
    ops: &'a [u32],
}

fn iter_spv(words: &[u32]) -> Vec<SpvInst<'_>> {
    assert!(words.len() >= 5, "SPIR-V too short");
    assert_eq!(words[0], SPIRV_MAGIC, "bad SPIR-V magic");
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let header = words[i];
        let wc = (header >> 16) as usize;
        let op = (header & 0xFFFF) as u16;
        assert!(
            wc >= 1 && i + wc <= words.len(),
            "malformed SPIR-V word count"
        );
        out.push(SpvInst {
            op,
            ops: &words[i + 1..i + wc],
        });
        i += wc;
    }
    out
}

/// Instructions belonging to the `"main"` `OpEntryPoint` function (excluding any shared `DontInline`
/// helper functions such as `#934`'s VA->BDA binary-search helper).
fn iter_main_spv(words: &[u32]) -> Vec<SpvInst<'_>> {
    let insts = iter_spv(words);
    let main_id = insts
        .iter()
        .find(|i| i.op == 15 && i.ops.len() >= 3 && decode_spv_str(&i.ops[2..]) == "main")
        .map(|i| i.ops[1])
        .expect("main entry point");
    let mut in_main = false;
    let mut out = Vec::new();
    for inst in insts {
        if inst.op == 54 && inst.ops.get(1) == Some(&main_id) {
            in_main = true;
        }
        if in_main {
            let done = inst.op == 56;
            out.push(inst);
            if done {
                break;
            }
        }
    }
    out
}

fn decode_spv_str(words: &[u32]) -> String {
    let mut bytes = Vec::new();
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8(bytes).expect("utf8 spv str");
            }
            bytes.push(b);
        }
    }
    String::from_utf8(bytes).expect("utf8 spv str")
}

fn compile_compute(
    dxbc: &[u8],
    root_sig: Option<&NyrsRootSignature>,
) -> Result<Vec<u32>, ShaderBridgeError> {
    compile_dxbc_to_spirv_with_root(dxbc, ShaderStage::Compute, root_sig)
}

fn validate_with_spirv_val(words: &[u32]) {
    let has_tool = matches!(
        Command::new("spirv-val").arg("--version").output(),
        Ok(o) if o.status.success()
    );
    if !has_tool {
        return;
    }
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let mut child = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn spirv-val");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(&bytes)
        .expect("write spv");
    let out = child.wait_with_output().expect("wait spirv-val");
    assert!(
        out.status.success(),
        "spirv-val failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn ptr_storage_classes(words: &[u32]) -> HashMap<u32, u32> {
    let mut map = HashMap::new();
    for inst in iter_spv(words) {
        if inst.op == OP_TYPE_POINTER && inst.ops.len() == 3 {
            map.insert(inst.ops[0], inst.ops[1]);
        }
    }
    map
}

fn assert_no_int64(words: &[u32]) {
    for inst in iter_spv(words) {
        if inst.op == OP_CAPABILITY && inst.ops.first() == Some(&CAP_INT64) {
            panic!("SPIR-V must not declare OpCapability Int64");
        }
        if inst.op == OP_TYPE_INT && inst.ops.get(1) == Some(&64) {
            panic!("SPIR-V must not declare OpTypeInt 64");
        }
    }
}

fn assert_no_local_ptr_bitcast(words: &[u32]) {
    let ptrs = ptr_storage_classes(words);
    for inst in iter_spv(words) {
        if inst.op == OP_BITCAST {
            let res_ty = inst.ops[0];
            if let Some(&sc) = ptrs.get(&res_ty) {
                assert!(
                    sc != SC_FUNCTION && sc != SC_PRIVATE && sc != SC_WORKGROUP,
                    "SPIR-V must not emit OpBitcast on Function/Private/Workgroup pointer (storage class {sc})"
                );
            }
        }
    }
}

fn assert_psb64_triple(words: &[u32]) {
    let insts = iter_spv(words);
    assert!(
        insts
            .iter()
            .any(|i| i.op == OP_CAPABILITY && i.ops == [CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES]),
        "missing OpCapability PhysicalStorageBufferAddresses"
    );
    assert!(
        insts.iter().any(|i| {
            i.op == OP_EXTENSION && decode_spv_str(i.ops) == "SPV_KHR_physical_storage_buffer"
        }),
        "missing OpExtension SPV_KHR_physical_storage_buffer"
    );
    assert!(
        insts
            .iter()
            .any(|i| i.op == OP_MEMORY_MODEL && i.ops == [ADDR_MODEL_PSB64, MEM_MODEL_GLSL450]),
        "missing OpMemoryModel PhysicalStorageBuffer64 GLSL450"
    );
}

fn assert_common_invariants(words: &[u32]) {
    assert_no_int64(words);
    assert_no_local_ptr_bitcast(words);
    validate_with_spirv_val(words);
}

/// Returns the list of `OpVariable ... Function` result IDs and verifies they sit
/// strictly right after the entry block's `OpLabel` and never appear in `OpEntryPoint`.
fn assert_fn_vars_hoisted(words: &[u32]) -> Vec<u32> {
    let insts = iter_spv(words);
    let mut fn_var_ids = Vec::new();
    let mut in_fn = false;
    let mut seen_entry_label = false;
    let mut past_var_prefix = false;
    for inst in &insts {
        match inst.op {
            OP_FUNCTION => {
                in_fn = true;
                seen_entry_label = false;
                past_var_prefix = false;
            }
            OP_FUNCTION_END => {
                in_fn = false;
            }
            OP_LABEL if in_fn && !seen_entry_label => {
                seen_entry_label = true;
            }
            OP_VARIABLE if in_fn && inst.ops.get(2) == Some(&SC_FUNCTION) => {
                assert!(
                    seen_entry_label && !past_var_prefix,
                    "Function OpVariable must sit strictly between entry OpLabel and first non-OpVariable"
                );
                fn_var_ids.push(inst.ops[1]);
            }
            _ if in_fn && seen_entry_label => {
                past_var_prefix = true;
            }
            _ => {}
        }
    }
    let fn_var_set: HashSet<u32> = fn_var_ids.iter().copied().collect();
    for inst in &insts {
        if inst.op == OP_ENTRY_POINT {
            // ops[0] = exec_model, ops[1] = entry_fn, ops[2..] = nul-terminated name then iface IDs.
            let mut idx = 2usize;
            while idx < inst.ops.len() {
                let bytes = inst.ops[idx].to_le_bytes();
                idx += 1;
                if bytes.contains(&0) {
                    break;
                }
            }
            for &iface_id in &inst.ops[idx..] {
                assert!(
                    !fn_var_set.contains(&iface_id),
                    "Function OpVariable %{iface_id} must not appear in OpEntryPoint interface"
                );
            }
        }
    }
    fn_var_ids
}

fn expect_unsupported(err: ShaderBridgeError, needle: &str) {
    match err {
        ShaderBridgeError::UnsupportedDxil(msg) => {
            assert!(
                msg.contains(needle),
                "expected UnsupportedDxil containing {needle:?}, got {msg:?}"
            );
        }
        other => panic!("expected UnsupportedDxil({needle:?}), got {other:?}"),
    }
}

fn expect_malformed(err: ShaderBridgeError, needle: &str) {
    match err {
        ShaderBridgeError::Malformed(msg) => {
            assert!(
                msg.contains(needle),
                "expected Malformed containing {needle:?}, got {msg:?}"
            );
        }
        other => panic!("expected Malformed({needle:?}), got {other:?}"),
    }
}

fn count_bitcasts_to_ty(
    words: &[u32],
    match_ty: impl Fn(u32, &HashMap<u32, u32>) -> bool,
) -> usize {
    let ptrs = ptr_storage_classes(words);
    iter_spv(words)
        .iter()
        .filter(|i| i.op == OP_BITCAST && match_ty(i.ops[0], &ptrs))
        .count()
}

fn scalar_int_tys(words: &[u32]) -> HashMap<u32, (u32, u32)> {
    let mut map = HashMap::new();
    for inst in iter_spv(words) {
        if inst.op == OP_TYPE_INT && inst.ops.len() == 3 {
            map.insert(inst.ops[0], (inst.ops[1], inst.ops[2]));
        }
    }
    map
}

// ---------------------------------------------------------------------------
// Positive tests (1-7)
// ---------------------------------------------------------------------------

#[test]
fn alloca_scalar_explicit_and_legacy_forms_and_abs_size_id() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let f32_ty = m.ty_f32();
    let ptr_i32 = m.ty_ptr(i32_ty);
    let void_fn = m.ty_fn(void_ty, &[]);

    let main = m.add_function(void_fn, false, Some("main"));
    let _c_dummy0 = m.add_const(i32_ty, ConstSpec::Int(99));
    let _c_dummy1 = m.add_const(i32_ty, ConstSpec::Int(77));
    // Place constant `1` at an ID where relative decoding would point to a different slot.
    let c_one = m.add_const(i32_ty, ConstSpec::Int(1));
    let c_val_i = m.add_const(i32_ty, ConstSpec::Int(42));
    let c_val_f = m.add_const(f32_ty, ConstSpec::Float(1.5f32.to_bits()));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);

    let mut mb = m.begin_body(main, 1);
    // Explicit-type scalar f32 (no ptr_f32 declared in type table!).
    let a_f = mb.alloca(f32_ty, i32_ty, c_one, ALLOCA_EXPLICIT_TY_BIT);
    // Legacy pointer-type scalar i32 (explicit_type = 0).
    let a_i = mb.alloca(ptr_i32, i32_ty, c_one, 0);
    mb.store(a_f, c_val_f);
    mb.store(a_i, c_val_i);
    let _lf = mb.load(a_f, f32_ty);
    let _li = mb.load(a_i, i32_ty);
    mb.ret_void();
    m.attach(main, mb);

    let spv = compile_compute(&m.finish_compute(), None).expect("compile");
    assert_common_invariants(&spv);
    let fn_vars = assert_fn_vars_hoisted(&spv);
    assert_eq!(fn_vars.len(), 2, "expected 2 hoisted Function OpVariables");
}

#[test]
fn alloca_array_const_and_dynamic_gep_indices() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let f32_ty = m.ty_f32();
    let arr_f4 = m.ty_array(f32_ty, 4);
    let arr_i4 = m.ty_array(i32_ty, 4);
    let void_fn = m.ty_fn(void_ty, &[]);
    let tid_fn = m.ty_fn(i32_ty, &[i32_ty, i32_ty]);

    let main = m.add_function(void_fn, false, Some("main"));
    let fn_tid = m.add_function(tid_fn, true, Some("dx.op.threadId.i32"));
    let c_op_tid = m.add_const(i32_ty, ConstSpec::Int(93));
    let c_0 = m.add_const(i32_ty, ConstSpec::Int(0));
    let c_1 = m.add_const(i32_ty, ConstSpec::Int(1));
    let c_3 = m.add_const(i32_ty, ConstSpec::Int(3));
    let c_f = m.add_const(f32_ty, ConstSpec::Float(2.25f32.to_bits()));
    m.set_entry_metadata(i32_ty, main.val_id, [16, 1, 1]);

    let mut mb = m.begin_body(main, 1);
    let tid = mb
        .call(fn_tid.val_id, &[c_op_tid, c_0], true, None)
        .unwrap();
    let dyn_idx = mb.binop(tid, c_3, 10); // and i32 tid, 3

    let af = mb.alloca(arr_f4, i32_ty, c_1, ALLOCA_EXPLICIT_TY_BIT);
    let ai = mb.alloca(arr_i4, i32_ty, c_1, ALLOCA_EXPLICIT_TY_BIT);

    let pf_c = mb.gep(arr_f4, af, &[c_0, c_1]);
    let pf_d = mb.gep(arr_f4, af, &[c_0, dyn_idx]);
    mb.store(pf_c, c_f);
    let _vf = mb.load(pf_d, f32_ty);

    let pi_c = mb.gep(arr_i4, ai, &[c_0, c_1]);
    let pi_d = mb.gep(arr_i4, ai, &[c_0, dyn_idx]);
    mb.store(pi_c, tid);
    let _vi = mb.load(pi_d, i32_ty);

    mb.ret_void();
    m.attach(main, mb);

    let spv = compile_compute(&m.finish_compute(), None).expect("compile");
    assert_common_invariants(&spv);
    let fn_vars = assert_fn_vars_hoisted(&spv);
    assert_eq!(fn_vars.len(), 2);
    let ac_count = iter_spv(&spv)
        .iter()
        .filter(|i| i.op == OP_ACCESS_CHAIN)
        .count();
    assert_eq!(ac_count, 4, "expected 4 OpAccessChain instructions");
}

#[test]
fn pointer_bitcast_punning_alloca_private_and_workgroup() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let f32_ty = m.ty_f32();
    let arr_f4 = m.ty_array(f32_ty, 4);
    let arr_i4 = m.ty_array(i32_ty, 4);
    let ptr_f32 = m.ty_ptr(f32_ty);
    let ptr_i32 = m.ty_ptr(i32_ty);
    let ptr_arr_i4 = m.ty_ptr(arr_i4);
    let void_fn = m.ty_fn(void_ty, &[]);

    let main = m.add_function(void_fn, false, Some("main"));
    // Private initialized [4 x float] (addrspace 0, flags = const | explicit_type = 0x3).
    let gv_priv = m.add_global_var(arr_f4, 0x3, Some(0));
    // Workgroup [4 x float] (addrspace 3: flags = (3 << 2) | 0x2 = 14).
    let gv_wg = m.add_global_var(arr_f4, 14, None);

    let _init_priv = m.add_const(
        arr_f4,
        ConstSpec::Data(vec![
            1.0f32.to_bits() as u64,
            2.0f32.to_bits() as u64,
            3.0f32.to_bits() as u64,
            4.0f32.to_bits() as u64,
        ]),
    );
    let c_0 = m.add_const(i32_ty, ConstSpec::Int(0));
    let c_1 = m.add_const(i32_ty, ConstSpec::Int(1));
    let c_bits = m.add_const(i32_ty, ConstSpec::Int(0x3F80_0000));
    let c_f = m.add_const(f32_ty, ConstSpec::Float(3.5f32.to_bits()));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);

    let mut mb = m.begin_body(main, 1);
    // Alloca scalar float* -> i32* (store i32, load f32).
    let af = mb.alloca(f32_ty, i32_ty, c_1, ALLOCA_EXPLICIT_TY_BIT);
    let af_as_i = mb.cast(af, ptr_i32, 11);
    mb.store(af_as_i, c_bits);
    let _pun_f = mb.load(af, f32_ty);

    // Alloca scalar i32* -> float* (store f32, load i32).
    let ai = mb.alloca(i32_ty, i32_ty, c_1, ALLOCA_EXPLICIT_TY_BIT);
    let ai_as_f = mb.cast(ai, ptr_f32, 11);
    mb.store(ai_as_f, c_f);
    let _pun_i = mb.load(ai, i32_ty);

    // Alloca [4 x float]* -> [4 x i32]* and -> i32* (element-0 view).
    let aa = mb.alloca(arr_f4, i32_ty, c_1, ALLOCA_EXPLICIT_TY_BIT);
    let aa_as_ai = mb.cast(aa, ptr_arr_i4, 11);
    let aa_el1 = mb.gep(arr_i4, aa_as_ai, &[c_0, c_1]);
    mb.store(aa_el1, c_bits);
    let aa_el0_i = mb.cast(aa, ptr_i32, 11);
    mb.store(aa_el0_i, c_bits);
    let aa_el0_f = mb.gep(arr_f4, aa, &[c_0, c_0]);
    let _aa_f0 = mb.load(aa_el0_f, f32_ty);

    // Workgroup [4 x float]* -> [4 x i32]* and element GEP pun.
    let wg_as_ai = mb.cast(gv_wg, ptr_arr_i4, 11);
    let wg_i_p = mb.gep(arr_i4, wg_as_ai, &[c_0, c_1]);
    mb.store(wg_i_p, c_bits);
    let wg_f_p = mb.gep(arr_f4, gv_wg, &[c_0, c_1]);
    let _wg_f = mb.load(wg_f_p, f32_ty);
    let wg_elem_as_i = mb.cast(wg_f_p, ptr_i32, 11);
    let _wg_i2 = mb.load(wg_elem_as_i, i32_ty);

    // Private [4 x float]* -> i32* (element-0) and GEP pun.
    let priv_as_i0 = mb.cast(gv_priv, ptr_i32, 11);
    let _priv_i0 = mb.load(priv_as_i0, i32_ty);
    let priv_f_p = mb.gep(arr_f4, gv_priv, &[c_0, c_1]);
    let priv_as_i1 = mb.cast(priv_f_p, ptr_i32, 11);
    let _priv_i1 = mb.load(priv_as_i1, i32_ty);

    mb.ret_void();
    m.attach(main, mb);

    let spv = compile_compute(&m.finish_compute(), None).expect("compile");
    assert_common_invariants(&spv);
    let fn_vars = assert_fn_vars_hoisted(&spv);
    assert_eq!(fn_vars.len(), 3);
}

#[test]
fn alloca_inside_helper_called_twice_hoists_distinct_slots() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let f32_ty = m.ty_f32();
    let ptr_i32 = m.ty_ptr(i32_ty);
    let void_fn = m.ty_fn(void_ty, &[]);
    let helper_fn = m.ty_fn(f32_ty, &[i32_ty]);

    let main = m.add_function(void_fn, false, Some("main"));
    let helper = m.add_function(helper_fn, false, Some("pun_helper"));
    let c_1 = m.add_const(i32_ty, ConstSpec::Int(1));
    let c_a = m.add_const(i32_ty, ConstSpec::Int(0x3F80_0000));
    let c_b = m.add_const(i32_ty, ConstSpec::Int(0x4000_0000));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);

    let mut hb = m.begin_body(helper, 1);
    let x = hb.param(0);
    let slot = hb.alloca(f32_ty, i32_ty, c_1, ALLOCA_EXPLICIT_TY_BIT);
    let slot_i = hb.cast(slot, ptr_i32, 11);
    hb.store(slot_i, x);
    let out = hb.load(slot, f32_ty);
    hb.ret_val(f32_ty, out);
    m.attach(helper, hb);

    let mut mb = m.begin_body(main, 1);
    let r0 = mb.call(helper.val_id, &[c_a], true, None).unwrap();
    let r1 = mb.call(helper.val_id, &[c_b], true, None).unwrap();
    let _sum = mb.binop(r0, r1, 0); // fadd
    mb.ret_void();
    m.attach(main, mb);

    let spv = compile_compute(&m.finish_compute(), None).expect("compile");
    assert_common_invariants(&spv);
    let fn_vars = assert_fn_vars_hoisted(&spv);
    assert_eq!(
        fn_vars.len(),
        2,
        "each inlined call must hoist its own slot"
    );
    assert_ne!(fn_vars[0], fn_vars[1]);
}

#[test]
fn console_global_load_all_widths_without_root_sig() {
    let cases = [
        (LOAD_DWORD, 1usize, 0usize),
        (LOAD_DWORDX2, 2usize, 1usize),
        (LOAD_DWORDX3, 3usize, 2usize),
        (LOAD_DWORDX4, 4usize, 3usize),
    ];
    for (name, count, expected_carries) in cases {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let ret_ty = if count == 1 {
            i32_ty
        } else {
            m.ty_struct(vec![i32_ty; count])
        };
        let void_fn = m.ty_fn(void_ty, &[]);
        let gload_fn = m.ty_fn(ret_ty, &[i32_ty, i64_ty, i32_ty, i32_ty]);

        let main = m.add_function(void_fn, false, Some("main"));
        let fn_gload = m.add_function(gload_fn, true, Some(name));
        let c_0 = m.add_const(i32_ty, ConstSpec::Int(0));
        let c_addr = m.add_const(i64_ty, ConstSpec::Int(0x1_0000_1000));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);

        let mut mb = m.begin_body(main, 1);
        let res = mb
            .call(fn_gload.val_id, &[c_0, c_addr, c_0, c_0], true, None)
            .unwrap();
        if count >= 2 {
            for k in 0..count {
                let _ = mb.extractval(res, &[k]);
            }
        }
        mb.ret_void();
        m.attach(main, mb);

        let spv = compile_compute(&m.finish_compute(), None).expect("compile");
        assert_common_invariants(&spv);
        assert_psb64_triple(&spv);

        let main_insts = iter_main_spv(&spv);
        let int_tys = scalar_int_tys(&spv);
        let ptr_tys: std::collections::HashMap<u32, u32> = iter_spv(&spv)
            .into_iter()
            .filter(|i| i.op == OP_TYPE_POINTER && i.ops.len() == 3)
            .map(|i| (i.ops[0], i.ops[1]))
            .collect();
        let carries = main_insts.iter().filter(|i| i.op == OP_I_ADD_CARRY).count();
        let psb_casts = main_insts
            .iter()
            .filter(|i| {
                i.op == OP_BITCAST && ptr_tys.get(&i.ops[0]) == Some(&SC_PHYSICAL_STORAGE_BUFFER)
            })
            .count();
        let aligned_loads = main_insts
            .iter()
            .filter(|i| {
                i.op == OP_LOAD
                    && i.ops.len() == 5
                    && i.ops[3] == MEM_ACCESS_ALIGNED
                    && i.ops[4] == 4
            })
            .count();
        let i32_casts = main_insts
            .iter()
            .filter(|i| i.op == OP_BITCAST && int_tys.get(&i.ops[0]) == Some(&(32, 1)))
            .count();

        assert_eq!(carries, expected_carries, "{name}: OpIAddCarry count");
        assert_eq!(psb_casts, count, "{name}: ptr_psb_u32 OpBitcast count");
        assert_eq!(aligned_loads, count, "{name}: OpLoad Aligned 4 count");
        assert_eq!(i32_casts, count, "{name}: ty_i32 OpBitcast count");
    }
}

#[test]
fn console_global_load_ignores_opaque_hints_and_helper_enables_psb64() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let void_fn = m.ty_fn(void_ty, &[]);
    let helper_fn = m.ty_fn(i32_ty, &[i64_ty, i32_ty]);
    let gload_fn = m.ty_fn(i32_ty, &[i32_ty, i64_ty, i32_ty, i32_ty]);

    let main = m.add_function(void_fn, false, Some("main"));
    let helper = m.add_function(helper_fn, false, Some("load_helper"));
    let fn_gload = m.add_function(gload_fn, true, Some(LOAD_DWORD));
    let c_sentinel_a = m.add_const(i32_ty, ConstSpec::Int(0x1357_2468));
    let c_sentinel_b = m.add_const(i32_ty, ConstSpec::Int(0x2468_1357));
    let c_undef_i32 = m.add_const(i32_ty, ConstSpec::Undef);
    let c_addr = m.add_const(i64_ty, ConstSpec::Int(0x2_0000_0000));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);

    let mut hb = m.begin_body(helper, 1);
    let addr_p = hb.param(0);
    let hint_p = hb.param(1);
    let val = hb
        .call(
            fn_gload.val_id,
            &[hint_p, addr_p, c_sentinel_b, c_undef_i32],
            true,
            None,
        )
        .unwrap();
    hb.ret_val(i32_ty, val);
    m.attach(helper, hb);

    let mut mb = m.begin_body(main, 1);
    let _ = mb
        .call(helper.val_id, &[c_addr, c_sentinel_a], true, None)
        .unwrap();
    mb.ret_void();
    m.attach(main, mb);

    let spv = compile_compute(&m.finish_compute(), None).expect("compile");
    assert_common_invariants(&spv);
    assert_psb64_triple(&spv);

    // Ensure sentinel hint constants were never materialized into SPIR-V.
    for inst in iter_spv(&spv) {
        if inst.op == OP_CONSTANT && inst.ops.len() == 3 {
            assert_ne!(inst.ops[2], 0x1357_2468);
            assert_ne!(inst.ops[2], 0x2468_1357);
        }
    }
}

#[test]
fn interop_global_load_alloca_pun_fmin_fmax_atomic_raw_store() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i1_ty = m.ty_i1();
    let i8_ty = m.ty_i8();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let f32_ty = m.ty_f32();
    let arr_f4 = m.ty_array(f32_ty, 4);
    let ptr_i32 = m.ty_ptr(i32_ty);
    let handle_ty = m.ty_opaque();
    let res_ret_i64 = m.ty_struct(vec![i64_ty, i64_ty, i64_ty, i64_ty, i32_ty]);
    let struct_x3 = m.ty_struct(vec![i32_ty; 3]);
    let struct_x4 = m.ty_struct(vec![i32_ty; 4]);

    let void_fn = m.ty_fn(void_ty, &[]);
    let ch_fn = m.ty_fn(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i1_ty]);
    let raw_ld_i64_fn = m.ty_fn(
        res_ret_i64,
        &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty],
    );
    let gload3_fn = m.ty_fn(struct_x3, &[i32_ty, i64_ty, i32_ty, i32_ty]);
    let gload4_fn = m.ty_fn(struct_x4, &[i32_ty, i64_ty, i32_ty, i32_ty]);
    let bin_f32_fn = m.ty_fn(f32_ty, &[i32_ty, f32_ty, f32_ty]);
    let atomic_fn = m.ty_fn(
        i32_ty,
        &[i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty],
    );
    let raw_st_fn = m.ty_fn(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty, i32_ty,
        ],
    );

    let main = m.add_function(void_fn, false, Some("main"));
    let fn_ch = m.add_function(ch_fn, true, Some("dx.op.createHandle"));
    let fn_raw_ld = m.add_function(raw_ld_i64_fn, true, Some("dx.op.rawBufferLoad.i64"));
    let fn_gl3 = m.add_function(gload3_fn, true, Some(LOAD_DWORDX3));
    let fn_gl4 = m.add_function(gload4_fn, true, Some(LOAD_DWORDX4));
    let fn_bin_f32 = m.add_function(bin_f32_fn, true, Some("dx.op.binary.f32"));
    let fn_atomic = m.add_function(atomic_fn, true, Some("dx.op.atomicBinOp.i32"));
    let fn_raw_st = m.add_function(raw_st_fn, true, Some("dx.op.rawBufferStore.i32"));

    let c_op_ch = m.add_const(i32_ty, ConstSpec::Int(57));
    let c_op_raw_ld = m.add_const(i32_ty, ConstSpec::Int(139));
    let c_op_fmax = m.add_const(i32_ty, ConstSpec::Int(35));
    let c_op_fmin = m.add_const(i32_ty, ConstSpec::Int(36));
    let c_op_atomic = m.add_const(i32_ty, ConstSpec::Int(78));
    let c_op_raw_st = m.add_const(i32_ty, ConstSpec::Int(140));
    let c_0 = m.add_const(i32_ty, ConstSpec::Int(0));
    let c_1 = m.add_const(i32_ty, ConstSpec::Int(1));
    let c_2 = m.add_const(i32_ty, ConstSpec::Int(2));
    let c_3 = m.add_const(i32_ty, ConstSpec::Int(3));
    let c_4 = m.add_const(i32_ty, ConstSpec::Int(4));
    let c_16 = m.add_const(i32_ty, ConstSpec::Int(16));
    let c_32 = m.add_const(i32_ty, ConstSpec::Int(32));
    let c_undef_i32 = m.add_const(i32_ty, ConstSpec::Undef);
    let c_i8_srv = m.add_const(i8_ty, ConstSpec::Int(0));
    let c_i8_uav = m.add_const(i8_ty, ConstSpec::Int(1));
    let c_i8_mask1 = m.add_const(i8_ty, ConstSpec::Int(1));
    let c_i8_mask3 = m.add_const(i8_ty, ConstSpec::Int(3));
    let c_i8_mask7 = m.add_const(i8_ty, ConstSpec::Int(7));
    let c_i8_mask15 = m.add_const(i8_ty, ConstSpec::Int(15));
    let c_i1_false = m.add_const(i1_ty, ConstSpec::Int(0));
    let c_i64_16 = m.add_const(i64_ty, ConstSpec::Int(16));
    m.set_resources_metadata(
        i32_ty,
        &[(0, "t0", 0, 0, 0, 1, 11), (1, "u0", 0, 0, 0, 1, 11)],
    );
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);

    let mut mb = m.begin_body(main, 1);
    let h_srv = mb
        .call(
            fn_ch.val_id,
            &[c_op_ch, c_i8_srv, c_0, c_0, c_i1_false],
            true,
            None,
        )
        .unwrap();
    let h_uav = mb
        .call(
            fn_ch.val_id,
            &[c_op_ch, c_i8_uav, c_0, c_0, c_i1_false],
            true,
            None,
        )
        .unwrap();
    let ld = mb
        .call(
            fn_raw_ld.val_id,
            &[c_op_raw_ld, h_srv, c_0, c_0, c_i8_mask3, c_4],
            true,
            None,
        )
        .unwrap();
    let base = mb.extractval(ld, &[0]);
    let delta = mb.extractval(ld, &[1]);
    let va4 = mb.binop(base, delta, 0); // add i64
    let va3 = mb.binop(va4, c_i64_16, 0);

    let x4 = mb
        .call(fn_gl4.val_id, &[c_0, va4, c_0, c_0], true, None)
        .unwrap();
    let x3 = mb
        .call(fn_gl3.val_id, &[c_0, va3, c_0, c_0], true, None)
        .unwrap();

    let buf = mb.alloca(arr_f4, i32_ty, c_1, ALLOCA_EXPLICIT_TY_BIT);
    let mut loaded_f = [0usize; 4];
    for (idx, &ci) in [c_0, c_1, c_2, c_3].iter().enumerate() {
        let w = mb.extractval(x4, &[idx]);
        let pf = mb.gep(arr_f4, buf, &[c_0, ci]);
        let pi = mb.cast(pf, ptr_i32, 11);
        mb.store(pi, w);
        loaded_f[idx] = mb.load(pf, f32_ty);
    }
    let min01 = mb
        .call(
            fn_bin_f32.val_id,
            &[c_op_fmin, loaded_f[0], loaded_f[1]],
            true,
            None,
        )
        .unwrap();
    let max23 = mb
        .call(
            fn_bin_f32.val_id,
            &[c_op_fmax, loaded_f[2], loaded_f[3]],
            true,
            None,
        )
        .unwrap();
    let ticket = mb
        .call(
            fn_atomic.val_id,
            &[c_op_atomic, h_uav, c_0, c_32, c_undef_i32, c_undef_i32, c_1],
            true,
            None,
        )
        .unwrap();

    let d0 = mb.extractval(x4, &[0]);
    let d1 = mb.extractval(x4, &[1]);
    let d2 = mb.extractval(x4, &[2]);
    let d3 = mb.extractval(x4, &[3]);
    let e0 = mb.extractval(x3, &[0]);
    let e1 = mb.extractval(x3, &[1]);
    let e2 = mb.extractval(x3, &[2]);

    // mask 15
    mb.call(
        fn_raw_st.val_id,
        &[
            c_op_raw_st,
            h_uav,
            c_0,
            c_undef_i32,
            d0,
            d1,
            d2,
            d3,
            c_i8_mask15,
            c_4,
        ],
        false,
        None,
    );
    // mask 7
    mb.call(
        fn_raw_st.val_id,
        &[
            c_op_raw_st,
            h_uav,
            c_16,
            c_0,
            e0,
            e1,
            e2,
            c_undef_i32,
            c_i8_mask7,
            c_4,
        ],
        false,
        None,
    );
    // mask 1
    let min_bits = mb.cast(min01, i32_ty, 11);
    let max_bits = mb.cast(max23, i32_ty, 11);
    let mm_xor = mb.binop(min_bits, max_bits, 12);
    let out_s = mb.binop(mm_xor, ticket, 12); // xor
    mb.call(
        fn_raw_st.val_id,
        &[
            c_op_raw_st,
            h_uav,
            c_32,
            c_undef_i32,
            out_s,
            c_undef_i32,
            c_undef_i32,
            c_undef_i32,
            c_i8_mask1,
            c_4,
        ],
        false,
        None,
    );

    mb.ret_void();
    m.attach(main, mb);

    let root_sig = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ],
        static_samplers: Vec::new(),
    };
    let spv = compile_compute(&m.finish_compute(), Some(&root_sig)).expect("compile");
    assert_common_invariants(&spv);
    assert_psb64_triple(&spv);
    assert_eq!(assert_fn_vars_hoisted(&spv).len(), 1);
}

// ---------------------------------------------------------------------------
// Negative / fail-closed tests (8-10)
// ---------------------------------------------------------------------------

#[test]
fn alloca_malformed_and_unsupported_records() {
    // Truncated (< 4) and over-long (> 4).
    for (ops, msg) in [
        (&[0u64, 0, 0][..], "truncated DXIL ALLOCA record"),
        (&[0u64, 0, 0, 0, 0][..], "invalid DXIL ALLOCA record"),
    ] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let mut mb = m.begin_body(main, 1);
        mb.raw_with_result(19, ops);
        mb.ret_void();
        m.attach(main, mb);
        expect_malformed(compile_compute(&m.finish_compute(), None).unwrap_err(), msg);
    }

    // Disallowed flags (inalloca bit 5, reserved bit 7, reserved upper bit).
    for flag in [ALLOCA_INALLOCA_BIT, ALLOCA_RESERVED_BIT7, 1 << 8] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let c_1 = m.add_const(i32_ty, ConstSpec::Int(1));
        let mut mb = m.begin_body(main, 1);
        mb.alloca(i32_ty, i32_ty, c_1, ALLOCA_EXPLICIT_TY_BIT | flag);
        mb.ret_void();
        m.attach(main, mb);
        expect_unsupported(
            compile_compute(&m.finish_compute(), None).unwrap_err(),
            "unsupported ALLOCA flags in DXIL",
        );
    }

    // Dynamic / non-unit counts (0, 2, undef, SSA instruction).
    for kind in 0..4 {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let c_0 = m.add_const(i32_ty, ConstSpec::Int(0));
        let c_2 = m.add_const(i32_ty, ConstSpec::Int(2));
        let c_u = m.add_const(i32_ty, ConstSpec::Undef);
        let mut mb = m.begin_body(main, 1);
        let count_id = match kind {
            0 => c_0,
            1 => c_2,
            2 => c_u,
            _ => mb.binop(c_2, c_2, 0),
        };
        mb.alloca(i32_ty, i32_ty, count_id, ALLOCA_EXPLICIT_TY_BIT);
        mb.ret_void();
        m.attach(main, mb);
        expect_unsupported(
            compile_compute(&m.finish_compute(), None).unwrap_err(),
            "dynamic or non-unit ALLOCA count in DXIL",
        );
    }

    // explicit_type = 0 with non-pointer ops[0].
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let c_1 = m.add_const(i32_ty, ConstSpec::Int(1));
        let mut mb = m.begin_body(main, 1);
        mb.alloca(i32_ty, i32_ty, c_1, 0);
        mb.ret_void();
        m.attach(main, mb);
        expect_malformed(
            compile_compute(&m.finish_compute(), None).unwrap_err(),
            "invalid DXIL ALLOCA pointer type",
        );
    }

    // Disallowed element types.
    for selector in 0..9 {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let bad_ty = match selector {
            0 => m.ty_i1(),
            1 => m.ty_i8(),
            2 => m.ty_i16(),
            3 => m.ty_half(),
            4 => m.ty_f64(),
            5 => m.ty_struct(vec![i32_ty]),
            6 => {
                let inner = m.ty_array(i32_ty, 2);
                m.ty_array(inner, 2)
            }
            7 => m.ty_array(i32_ty, 0),
            _ => m.ty_array(i32_ty, 1025),
        };
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let c_1 = m.add_const(i32_ty, ConstSpec::Int(1));
        let mut mb = m.begin_body(main, 1);
        mb.alloca(bad_ty, i32_ty, c_1, ALLOCA_EXPLICIT_TY_BIT);
        mb.ret_void();
        m.attach(main, mb);
        expect_unsupported(
            compile_compute(&m.finish_compute(), None).unwrap_err(),
            "unsupported ALLOCA type in DXIL",
        );
    }
}

#[test]
fn pointer_bitcast_and_alloca_access_refusals() {
    // Disallowed pointer bitcasts and ptrtoint/inttoptr.
    for mode in 0..7 {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let f32_ty = m.ty_f32();
        let i8_ty = m.ty_i8();
        let i64_ty = m.ty_i64();
        let arr_f4 = m.ty_array(f32_ty, 4);
        let arr_f3 = m.ty_array(f32_ty, 3);
        let s_i32 = m.ty_struct(vec![i32_ty]);
        let ptr_i64 = m.ty_ptr(i64_ty);
        let ptr_i8 = m.ty_ptr(i8_ty);
        let ptr_s = m.ty_ptr(s_i32);
        let ptr_arr_f3 = m.ty_ptr(arr_f3);
        let ptr_arr_f4 = m.ty_ptr(arr_f4);
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let c_1 = m.add_const(i32_ty, ConstSpec::Int(1));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let mut mb = m.begin_body(main, 1);
        match mode {
            0 => {
                let p = mb.alloca(f32_ty, i32_ty, c_1, ALLOCA_EXPLICIT_TY_BIT);
                mb.cast(p, ptr_i64, 11);
            }
            1 => {
                let p = mb.alloca(f32_ty, i32_ty, c_1, ALLOCA_EXPLICIT_TY_BIT);
                mb.cast(p, ptr_i8, 11);
            }
            2 => {
                let p = mb.alloca(f32_ty, i32_ty, c_1, ALLOCA_EXPLICIT_TY_BIT);
                mb.cast(p, ptr_s, 11);
            }
            3 => {
                let p = mb.alloca(arr_f4, i32_ty, c_1, ALLOCA_EXPLICIT_TY_BIT);
                mb.cast(p, ptr_arr_f3, 11);
            }
            4 => {
                let p = mb.alloca(f32_ty, i32_ty, c_1, ALLOCA_EXPLICIT_TY_BIT);
                mb.cast(p, ptr_arr_f4, 11);
            }
            5 => {
                let p = mb.alloca(f32_ty, i32_ty, c_1, ALLOCA_EXPLICIT_TY_BIT);
                mb.cast(p, i32_ty, 9); // ptrtoint
            }
            _ => {
                let ptr_f32 = m.ty_ptr(f32_ty);
                mb.cast(c_1, ptr_f32, 10); // inttoptr
            }
        }
        mb.ret_void();
        m.attach(main, mb);
        let expected = if mode >= 5 {
            "unsupported pointer cast in DXIL"
        } else {
            "unsupported pointer bitcast in DXIL"
        };
        expect_unsupported(
            compile_compute(&m.finish_compute(), None).unwrap_err(),
            expected,
        );
    }

    // Whole-array load/store, OOB GEP, 3-index GEP, non-zero first GEP index.
    for mode in 0..5 {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let f32_ty = m.ty_f32();
        let arr_f4 = m.ty_array(f32_ty, 4);
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let c_0 = m.add_const(i32_ty, ConstSpec::Int(0));
        let c_1 = m.add_const(i32_ty, ConstSpec::Int(1));
        let c_4 = m.add_const(i32_ty, ConstSpec::Int(4));
        let c_f = m.add_const(f32_ty, ConstSpec::Float(1.0f32.to_bits()));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let mut mb = m.begin_body(main, 1);
        let a = mb.alloca(arr_f4, i32_ty, c_1, ALLOCA_EXPLICIT_TY_BIT);
        match mode {
            0 => {
                mb.load(a, arr_f4);
            }
            1 => {
                mb.store(a, c_f);
            }
            2 => {
                mb.gep(arr_f4, a, &[c_0, c_4]);
            }
            3 => {
                mb.gep(arr_f4, a, &[c_0, c_0, c_0]);
            }
            _ => {
                mb.gep(arr_f4, a, &[c_1, c_0]);
            }
        }
        mb.ret_void();
        m.attach(main, mb);
        let err = compile_compute(&m.finish_compute(), None).unwrap_err();
        match mode {
            0 => expect_unsupported(err, "unsupported aggregate load from alloca in DXIL"),
            1 => expect_unsupported(err, "unsupported aggregate store to alloca in DXIL"),
            2 => expect_malformed(err, "DXIL GEP index out of range"),
            3 => expect_unsupported(err, "only 2-index GEP"),
            _ => expect_unsupported(err, "non-zero base GEP index"),
        }
    }

    // Store to read-only Private punned pointer.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let f32_ty = m.ty_f32();
        let arr_f4 = m.ty_array(f32_ty, 4);
        let ptr_i32 = m.ty_ptr(i32_ty);
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let gv_priv = m.add_global_var(arr_f4, 0x3, Some(0));
        let _init = m.add_const(arr_f4, ConstSpec::Data(vec![0; 4]));
        let c_0 = m.add_const(i32_ty, ConstSpec::Int(0));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let mut mb = m.begin_body(main, 1);
        let p = mb.cast(gv_priv, ptr_i32, 11);
        mb.store(p, c_0);
        mb.ret_void();
        m.attach(main, mb);
        expect_unsupported(
            compile_compute(&m.finish_compute(), None).unwrap_err(),
            "store to read-only global pointer in DXIL",
        );
    }
}

#[test]
fn console_global_load_signature_and_declaration_refusals() {
    // Defined body.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let void_fn = m.ty_fn(void_ty, &[]);
        let gload_fn = m.ty_fn(i32_ty, &[i32_ty, i64_ty, i32_ty, i32_ty]);
        let main = m.add_function(void_fn, false, Some("main"));
        let fn_gload = m.add_function(gload_fn, false, Some(LOAD_DWORD));
        let c_0 = m.add_const(i32_ty, ConstSpec::Int(0));
        let c_a = m.add_const(i64_ty, ConstSpec::Int(0));
        let mut gb = m.begin_body(fn_gload, 1);
        gb.ret_val(i32_ty, c_0);
        m.attach(fn_gload, gb);
        let mut mb = m.begin_body(main, 1);
        mb.call(fn_gload.val_id, &[c_0, c_a, c_0, c_0], true, None);
        mb.ret_void();
        m.attach(main, mb);
        expect_unsupported(
            compile_compute(&m.finish_compute(), None).unwrap_err(),
            "defined console intrinsic in DXIL",
        );
    }

    // Unknown xbox.* name must not leak callee name.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let unknown_name = "xbox.unknown_op_xyz";
        let fn_u = m.add_function(void_fn, true, Some(unknown_name));
        let mut mb = m.begin_body(main, 1);
        mb.call(fn_u.val_id, &[], false, None);
        mb.ret_void();
        m.attach(main, mb);
        let err = compile_compute(&m.finish_compute(), None).unwrap_err();
        let msg = format!("{err:?}");
        assert!(
            !msg.contains(unknown_name),
            "error leaked unknown callee name: {msg}"
        );
        expect_unsupported(err, "call to function without a body in DXIL");
    }

    // Signature mismatches: arity 3, arity 5, void return, wrong struct len, f32 field,
    // i64 hint, i32 addr, fnty mismatch, vararg.
    for mode in 0..9 {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let f32_ty = m.ty_f32();
        let void_fn = m.ty_fn(void_ty, &[]);
        let (name, gload_ty, explicit_fnty, has_ret) = match mode {
            0 => (
                LOAD_DWORD,
                m.ty_fn(i32_ty, &[i32_ty, i64_ty, i32_ty]),
                None,
                true,
            ),
            1 => (
                LOAD_DWORD,
                m.ty_fn(i32_ty, &[i32_ty, i64_ty, i32_ty, i32_ty, i32_ty]),
                None,
                true,
            ),
            2 => (
                LOAD_DWORD,
                m.ty_fn(void_ty, &[i32_ty, i64_ty, i32_ty, i32_ty]),
                None,
                false,
            ),
            3 => {
                let s2 = m.ty_struct(vec![i32_ty; 2]);
                (
                    LOAD_DWORDX3,
                    m.ty_fn(s2, &[i32_ty, i64_ty, i32_ty, i32_ty]),
                    None,
                    true,
                )
            }
            4 => {
                let sf = m.ty_struct(vec![i32_ty, f32_ty]);
                (
                    LOAD_DWORDX2,
                    m.ty_fn(sf, &[i32_ty, i64_ty, i32_ty, i32_ty]),
                    None,
                    true,
                )
            }
            5 => (
                LOAD_DWORD,
                m.ty_fn(i32_ty, &[i64_ty, i64_ty, i32_ty, i32_ty]),
                None,
                true,
            ),
            6 => (
                LOAD_DWORD,
                m.ty_fn(i32_ty, &[i32_ty, i32_ty, i32_ty, i32_ty]),
                None,
                true,
            ),
            7 => {
                let good = m.ty_fn(i32_ty, &[i32_ty, i64_ty, i32_ty, i32_ty]);
                let bad = m.ty_fn(f32_ty, &[i32_ty, i64_ty, i32_ty, i32_ty]);
                (LOAD_DWORD, good, Some(bad), true)
            }
            _ => (
                LOAD_DWORD,
                m.ty_fn_vararg(i32_ty, &[i32_ty, i64_ty, i32_ty, i32_ty]),
                None,
                true,
            ),
        };
        let main = m.add_function(void_fn, false, Some("main"));
        let fn_gload = m.add_function(gload_ty, true, Some(name));
        let c_0 = m.add_const(i32_ty, ConstSpec::Int(0));
        let c_a = m.add_const(i64_ty, ConstSpec::Int(0));
        let mut mb = m.begin_body(main, 1);
        let args: Vec<usize> = match mode {
            0 => vec![c_0, c_a, c_0],
            1 => vec![c_0, c_a, c_0, c_0, c_0],
            5 => vec![c_a, c_a, c_0, c_0],
            6 => vec![c_0, c_0, c_0, c_0],
            _ => vec![c_0, c_a, c_0, c_0],
        };
        mb.call(fn_gload.val_id, &args, has_ret, explicit_fnty);
        mb.ret_void();
        m.attach(main, mb);
        let expected = if mode == 8 {
            "varargs function call in DXIL"
        } else {
            "unsupported console intrinsic signature in DXIL"
        };
        expect_unsupported(
            compile_compute(&m.finish_compute(), None).unwrap_err(),
            expected,
        );
    }
}
