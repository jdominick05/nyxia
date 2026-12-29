#![allow(dead_code)]

//! Clean-room synthetic LLVM 3.7 bitcode tests for:
//! - `FUNC_CODE_INST_INSERTVAL` (27) and multi-index `FUNC_CODE_INST_EXTRACTVAL` (26)
//! - 64-bit integer (`i64`) scalar representation via `uvec2` (no `OpCapability Int64`)
//! - `dx.op.rawBufferLoad.i64` lowering
//! - Declaration-only Xbox global-store intrinsics (`dword` and `dwordx4`)
//!
//! All bitcode is hand-built in pure Rust from public LLVM 3.7 / DXIL / SPIR-V 1.6
//! specifications. No external compiler, fixture bytes, or title data is used.

use std::collections::HashMap;
use std::io::Write;
use std::process::{Command, Stdio};

use gantry_host_api::pipeline::ShaderStage;
use nyxia_d3d12::dxbc::{DXBC_MAGIC, compile_dxbc_to_spirv_with_root};
use nyxia_d3d12::dxil::{DXIL_MAGIC, LLVM_BITCODE_MAGIC, compile_dxil_to_spirv};
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::shader::{SPIRV_MAGIC, ShaderBridgeError, ShaderCache};

const STORE_DWORD: &str = "xbox.global_store_dword_with_cache";
const STORE_DWORDX4: &str = "xbox.global_store_dwordx4_with_cache";

// SPIR-V opcodes & constants used in assertions.
const OP_CAPABILITY: u16 = 17;
const OP_EXTENSION: u16 = 10;
const OP_MEMORY_MODEL: u16 = 14;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_POINTER: u16 = 32;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_BITCAST: u16 = 124;
const OP_I_ADD_CARRY: u16 = 149;
const OP_SELECT: u16 = 169;
const OP_PHI: u16 = 245;

const CAP_INT64: u32 = 11;
const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
const ADDR_MODEL_PSB64: u32 = 5348;
const MEM_MODEL_GLSL450: u32 = 1;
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
    Float,
    Double,
    Half,
    Label,
    Opaque,
    Metadata,
    Int(u32),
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
    IntRawVbr(u64),
    Float(u32),
    Aggregate(Vec<usize>),
    Data(Vec<u64>),
    CeGep {
        ptr_ty: usize,
        ptr: usize,
        indices: Vec<(usize, usize)>,
    },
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

    fn cmp(&mut self, lhs: usize, rhs: usize, pred: u64) -> usize {
        let ops = vec![self.rel(lhs), self.rel(rhs), pred];
        self.raw_with_result(28, &ops)
    }

    fn select(&mut self, cond: usize, t_val: usize, f_val: usize) -> usize {
        let ops = vec![self.rel(t_val), self.rel(f_val), self.rel(cond)];
        self.raw_with_result(29, &ops)
    }

    fn extractval(&mut self, agg: usize, indices: &[usize]) -> usize {
        let mut ops = vec![self.rel(agg)];
        for &idx in indices {
            ops.push(idx as u64);
        }
        self.raw_with_result(26, &ops)
    }

    fn insertval(&mut self, agg: usize, val: usize, indices: &[usize]) -> usize {
        let mut ops = vec![self.rel(agg), self.rel(val)];
        for &idx in indices {
            ops.push(idx as u64);
        }
        self.raw_with_result(27, &ops)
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

    fn alloca(&mut self, elem_ty: usize, size_ty: usize, size_val: usize) -> usize {
        // FUNC_CODE_INST_ALLOCA (19): [elem_ty, size_ty, size_val, align | (1 << 6)]
        let ops = vec![elem_ty as u64, size_ty as u64, size_val as u64, 1 << 6];
        self.raw_with_result(19, &ops)
    }

    fn phi(&mut self, ty: usize, incoming: &[(usize, usize)]) -> usize {
        let mut ops = vec![ty as u64];
        for &(val, pred) in incoming {
            ops.push(encode_sign_rotated(self.nv as i64 - val as i64));
            ops.push(pred as u64);
        }
        self.raw_with_result(16, &ops)
    }

    fn br(&mut self, dest: usize) {
        self.records.push((11, vec![dest as u64]));
    }

    fn br_cond(&mut self, true_bb: usize, false_bb: usize, cond: usize) {
        self.records
            .push((11, vec![true_bb as u64, false_bb as u64, self.rel(cond)]));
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
    fn ty_f16(&mut self) -> usize {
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
        assert!(
            self.module_consts.is_empty(),
            "module records must be added before module constants"
        );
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
        assert!(
            self.module_consts.is_empty(),
            "module records must be added before module constants"
        );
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

    fn add_const_i64(&mut self, i64_ty: usize, val: i64) -> usize {
        self.add_const(i64_ty, ConstSpec::Int(val))
    }

    fn begin_body(&self, handle: FuncHandle, blocks: usize) -> FunctionBody {
        let idx = handle
            .defined_index
            .expect("function body requires a defined function");
        assert!(
            self.defined[idx].is_none(),
            "function body already attached"
        );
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

    fn set_resources_metadata(
        &mut self,
        i32_ty: usize,
        resources: &[(usize, &str, u32, u32, u32, u32)],
    ) {
        let mut class_lists: [Vec<usize>; 4] = Default::default();
        for &(class, name, range_id, space, register, count) in resources {
            let c_range = self.add_const(i32_ty, ConstSpec::Int(range_id as i64));
            let md_range = self.md_value(c_range);
            let md_name = self.md_string(name);
            let c_space = self.add_const(i32_ty, ConstSpec::Int(space as i64));
            let md_space = self.md_value(c_space);
            let c_register = self.add_const(i32_ty, ConstSpec::Int(register as i64));
            let md_register = self.md_value(c_register);
            let c_count = self.add_const(i32_ty, ConstSpec::Int(count as i64));
            let md_count = self.md_value(c_count);
            let entry = self.md_node(vec![
                Some(md_range),
                None,
                Some(md_name),
                Some(md_space),
                Some(md_register),
                Some(md_count),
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
        bw.enter_subblock(8, 4); // MODULE_BLOCK_ID

        bw.enter_subblock(17, 4); // TYPE_BLOCK_ID_NEW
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
            bw.enter_subblock(11, 4); // CONSTANTS_BLOCK_ID
            for (ty, spec) in &self.module_consts {
                bw.unabbrev(1, &[*ty as u64]); // SETTYPE
                emit_const(&mut bw, spec);
            }
            bw.end_block();
        }

        if !self.value_names.is_empty() {
            bw.enter_subblock(14, 4); // VALUE_SYMTAB_BLOCK_ID
            for (vid, name) in &self.value_names {
                bw.unabbrev_str(1, &[*vid as u64], name);
            }
            bw.end_block();
        }

        if !self.md_items.is_empty() {
            bw.enter_subblock(15, 4); // METADATA_BLOCK_ID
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
        TypeSpec::Float => bw.unabbrev(3, &[]),
        TypeSpec::Double => bw.unabbrev(4, &[]),
        TypeSpec::Half => bw.unabbrev(10, &[]),
        TypeSpec::Label => bw.unabbrev(5, &[]),
        TypeSpec::Opaque => bw.unabbrev(6, &[]),
        TypeSpec::Metadata => bw.unabbrev(16, &[]),
        TypeSpec::Int(bits) => bw.unabbrev(7, &[u64::from(*bits)]),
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
        ConstSpec::IntRawVbr(raw) => bw.unabbrev(4, &[*raw]),
        ConstSpec::Float(bits) => bw.unabbrev(6, &[u64::from(*bits)]),
        ConstSpec::Aggregate(ids) => {
            let ops: Vec<u64> = ids.iter().map(|&id| id as u64).collect();
            bw.unabbrev(7, &ops);
        }
        ConstSpec::Data(words) => bw.unabbrev(22, words),
        ConstSpec::CeGep {
            ptr_ty,
            ptr,
            indices,
        } => {
            let mut ops = vec![*ptr_ty as u64, *ptr as u64];
            for &(ity, ival) in indices {
                ops.push(ity as u64);
                ops.push(ival as u64);
            }
            bw.unabbrev(12, &ops); // CST_CODE_CE_INBOUNDS_GEP
        }
    }
}

fn emit_function_block(bw: &mut BitWriter, body: &FunctionBody) {
    bw.enter_subblock(12, 4); // FUNCTION_BLOCK_ID
    bw.unabbrev(1, &[body.blocks as u64]); // DECLAREBLOCKS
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
// SPIR-V inspection & optional spirv-val helpers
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

/// Instructions inside the `"main"` `OpEntryPoint` function (excluding shared `DontInline` helpers
/// such as `#934`'s VA->BDA binary-search helper).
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

fn count_main_op(words: &[u32], op: u16) -> usize {
    iter_main_spv(words)
        .into_iter()
        .filter(|i| i.op == op)
        .count()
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

fn const_u32_map(words: &[u32]) -> HashMap<u32, u32> {
    let mut map = HashMap::new();
    for inst in iter_spv(words) {
        if inst.op == OP_CONSTANT && inst.ops.len() == 3 {
            map.insert(inst.ops[1], inst.ops[2]);
        }
    }
    map
}

fn const_u64_map(words: &[u32]) -> HashMap<u32, u64> {
    let u32s = const_u32_map(words);
    let mut map = HashMap::new();
    for inst in iter_spv(words) {
        if inst.op == OP_CONSTANT_COMPOSITE && inst.ops.len() == 4 {
            if let (Some(&lo), Some(&hi)) = (u32s.get(&inst.ops[2]), u32s.get(&inst.ops[3])) {
                map.insert(inst.ops[1], u64::from(lo) | (u64::from(hi) << 32));
            }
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

fn assert_psb64_triple(words: &[u32]) {
    let insts = iter_spv(words);
    let has_cap = insts
        .iter()
        .any(|i| i.op == OP_CAPABILITY && i.ops == [CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES]);
    let has_ext = insts.iter().any(|i| {
        i.op == OP_EXTENSION && decode_spv_str(i.ops) == "SPV_KHR_physical_storage_buffer"
    });
    let has_mm = insts
        .iter()
        .any(|i| i.op == OP_MEMORY_MODEL && i.ops == [ADDR_MODEL_PSB64, MEM_MODEL_GLSL450]);
    assert!(
        has_cap,
        "missing OpCapability PhysicalStorageBufferAddresses"
    );
    assert!(
        has_ext,
        "missing OpExtension SPV_KHR_physical_storage_buffer"
    );
    assert!(
        has_mm,
        "missing OpMemoryModel PhysicalStorageBuffer64 GLSL450"
    );
}

fn validate_with_spirv_val(words: &[u32]) {
    let spirv_val = match Command::new("spirv-val").arg("--version").output() {
        Ok(o) if o.status.success() => true,
        _ => false,
    };
    if !spirv_val {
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
        .unwrap()
        .write_all(&bytes)
        .expect("write spirv bytes");
    let out = child.wait_with_output().expect("wait spirv-val");
    assert!(
        out.status.success(),
        "spirv-val failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn compile_ok(dxbc: &[u8], root_sig: Option<&NyrsRootSignature>) -> Vec<u32> {
    let spv = compile_dxil_to_spirv(dxbc, ShaderStage::Compute, root_sig)
        .expect("expected DXIL compilation to succeed");
    assert_no_int64(&spv);
    validate_with_spirv_val(&spv);
    spv
}

fn expect_malformed(err: ShaderBridgeError, expected: &str) {
    match err {
        ShaderBridgeError::Malformed(msg) => assert_eq!(msg, expected),
        other => panic!("expected Malformed({expected:?}), got {other:?}"),
    }
}

fn expect_unsupported(err: ShaderBridgeError, expected: &str) {
    match err {
        ShaderBridgeError::UnsupportedDxil(msg) => assert_eq!(msg, expected),
        other => panic!("expected UnsupportedDxil({expected:?}), got {other:?}"),
    }
}

fn srv_root_sig(register: u32) -> NyrsRootSignature {
    let mut rs = NyrsRootSignature::default();
    rs.parameters.push(RootParamMeta::Srv {
        shader_register: register,
        register_space: 0,
    });
    rs
}

fn store_dword_values(words: &[u32]) -> Vec<u32> {
    let consts = const_u32_map(words);
    let insts = iter_spv(words);
    let mut bitcasts = HashMap::new();
    for i in &insts {
        if i.op == OP_BITCAST && i.ops.len() == 3 {
            bitcasts.insert(i.ops[1], i.ops[2]);
        }
    }
    let resolve_const = |mut id: u32| -> u32 {
        while let Some(&src) = bitcasts.get(&id) {
            id = src;
        }
        *consts.get(&id).expect("stored constant value")
    };
    iter_main_spv(words)
        .into_iter()
        .filter(|i| i.op == OP_STORE)
        .map(|i| {
            assert_eq!(i.ops.len(), 4, "PSB OpStore must have Aligned 4 operands");
            assert_eq!(i.ops[2], MEM_ACCESS_ALIGNED, "OpStore must use Aligned");
            assert_eq!(i.ops[3], 4, "OpStore alignment must be 4");
            resolve_const(i.ops[1])
        })
        .collect()
}

fn count_op(words: &[u32], op: u16) -> usize {
    iter_spv(words).into_iter().filter(|i| i.op == op).count()
}

fn ptr_psb_u32_ids(words: &[u32]) -> Vec<u32> {
    let u32_ty = iter_spv(words)
        .into_iter()
        .find(|i| i.op == OP_TYPE_INT && i.ops.get(1) == Some(&32) && i.ops.get(2) == Some(&0))
        .map(|i| i.ops[0])
        .expect("u32 type");
    iter_spv(words)
        .into_iter()
        .filter(|i| {
            i.op == OP_TYPE_POINTER
                && i.ops.get(1) == Some(&SC_PHYSICAL_STORAGE_BUFFER)
                && i.ops.get(2) == Some(&u32_ty)
        })
        .map(|i| i.ops[0])
        .collect()
}

fn add_raw_load_i64_decl(
    m: &mut ModuleBuilder,
    i32_ty: usize,
    i64_ty: usize,
    i8_ty: usize,
    handle_ty: usize,
) -> (usize, FuncHandle) {
    let res_ty = m.ty_struct(vec![i64_ty, i64_ty, i64_ty, i64_ty, i32_ty]);
    let fn_ty = m.ty_fn(res_ty, &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty]);
    let decl = m.add_function(fn_ty, true, Some("dx.op.rawBufferLoad.i64"));
    (res_ty, decl)
}

// ---------------------------------------------------------------------------
// 1. insertvalue flat struct construction & extractvalue consistency
// ---------------------------------------------------------------------------

#[test]
fn insertval_flat_struct_from_undef_null_and_const_agg() {
    // undef base: build { i32, i32, i32, i32 } via 4 chained insertvalue records.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let s4_ty = m.ty_struct(vec![i32_ty; 4]);
        let store4_ty = m.ty_fn(void_ty, &[i32_ty, i64_ty, s4_ty, i32_ty, i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);
        let store4 = m.add_function(store4_ty, true, Some(STORE_DWORDX4));
        let main = m.add_function(void_fn, false, Some("main"));
        let c_undef = m.add_const(s4_ty, ConstSpec::Undef);
        let c_addr = m.add_const_i64(i64_ty, 0x1000);
        let c_h = m.add_const(i32_ty, ConstSpec::Int(0));
        let c0 = m.add_const(i32_ty, ConstSpec::Int(11));
        let c1 = m.add_const(i32_ty, ConstSpec::Int(22));
        let c2 = m.add_const(i32_ty, ConstSpec::Int(33));
        let c3 = m.add_const(i32_ty, ConstSpec::Int(44));
        let mut mb = m.begin_body(main, 1);
        let a0 = mb.insertval(c_undef, c0, &[0]);
        let a1 = mb.insertval(a0, c1, &[1]);
        let a2 = mb.insertval(a1, c2, &[2]);
        let a3 = mb.insertval(a2, c3, &[3]);
        mb.call(store4.val_id, &[c_h, c_addr, a3, c_h, c_h], false, None);
        mb.ret_void();
        m.attach(main, mb);
        let spv = compile_ok(&m.finish_compute(), None);
        assert_psb64_triple(&spv);
        assert_eq!(store_dword_values(&spv), vec![11, 22, 33, 44]);
    }

    // zeroinitializer (null) base with partial overwrite (indices 1 and 3).
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let s4_ty = m.ty_struct(vec![i32_ty; 4]);
        let store4_ty = m.ty_fn(void_ty, &[i32_ty, i64_ty, s4_ty, i32_ty, i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);
        let store4 = m.add_function(store4_ty, true, Some(STORE_DWORDX4));
        let main = m.add_function(void_fn, false, Some("main"));
        let c_null = m.add_const(s4_ty, ConstSpec::Null);
        let c_addr = m.add_const_i64(i64_ty, 0x2000);
        let c_h = m.add_const(i32_ty, ConstSpec::Int(0));
        let c1 = m.add_const(i32_ty, ConstSpec::Int(77));
        let c3 = m.add_const(i32_ty, ConstSpec::Int(99));
        let mut mb = m.begin_body(main, 1);
        let a1 = mb.insertval(c_null, c1, &[1]);
        let a3 = mb.insertval(a1, c3, &[3]);
        mb.call(store4.val_id, &[c_h, c_addr, a3, c_h, c_h], false, None);
        mb.ret_void();
        m.attach(main, mb);
        let spv = compile_ok(&m.finish_compute(), None);
        assert_eq!(store_dword_values(&spv), vec![0, 77, 0, 99]);
    }

    // CST_CODE_AGGREGATE constant base.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let s4_ty = m.ty_struct(vec![i32_ty; 4]);
        let store4_ty = m.ty_fn(void_ty, &[i32_ty, i64_ty, s4_ty, i32_ty, i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);
        let store4 = m.add_function(store4_ty, true, Some(STORE_DWORDX4));
        let main = m.add_function(void_fn, false, Some("main"));
        let c_addr = m.add_const_i64(i64_ty, 0x3000);
        let c_h = m.add_const(i32_ty, ConstSpec::Int(0));
        let b0 = m.add_const(i32_ty, ConstSpec::Int(1));
        let b1 = m.add_const(i32_ty, ConstSpec::Int(2));
        let b2 = m.add_const(i32_ty, ConstSpec::Int(3));
        let b3 = m.add_const(i32_ty, ConstSpec::Int(4));
        let c_agg = m.add_const(s4_ty, ConstSpec::Aggregate(vec![b0, b1, b2, b3]));
        let c_new = m.add_const(i32_ty, ConstSpec::Int(42));
        let mut mb = m.begin_body(main, 1);
        let updated = mb.insertval(c_agg, c_new, &[2]);
        mb.call(
            store4.val_id,
            &[c_h, c_addr, updated, c_h, c_h],
            false,
            None,
        );
        mb.ret_void();
        m.attach(main, mb);
        let spv = compile_ok(&m.finish_compute(), None);
        assert_eq!(store_dword_values(&spv), vec![1, 2, 42, 4]);
    }
}

#[test]
fn insertval_is_immutable_ssa() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let s2_ty = m.ty_struct(vec![i32_ty, i32_ty]);
    let store1_ty = m.ty_fn(void_ty, &[i32_ty, i64_ty, i32_ty, i32_ty, i32_ty]);
    let void_fn = m.ty_fn(void_ty, &[]);
    let store1 = m.add_function(store1_ty, true, Some(STORE_DWORD));
    let main = m.add_function(void_fn, false, Some("main"));
    let c_undef = m.add_const(s2_ty, ConstSpec::Undef);
    let c_addr = m.add_const_i64(i64_ty, 0x4000);
    let c_h = m.add_const(i32_ty, ConstSpec::Int(0));
    let c_orig = m.add_const(i32_ty, ConstSpec::Int(101));
    let c_other = m.add_const(i32_ty, ConstSpec::Int(202));
    let mut mb = m.begin_body(main, 1);
    let v1 = mb.insertval(c_undef, c_orig, &[0]);
    let v2 = mb.insertval(v1, c_other, &[0]);
    let from_v1 = mb.extractval(v1, &[0]);
    let from_v2 = mb.extractval(v2, &[0]);
    mb.call(
        store1.val_id,
        &[c_h, c_addr, from_v1, c_h, c_h],
        false,
        None,
    );
    mb.call(
        store1.val_id,
        &[c_h, c_addr, from_v2, c_h, c_h],
        false,
        None,
    );
    mb.ret_void();
    m.attach(main, mb);
    let spv = compile_ok(&m.finish_compute(), None);
    assert_eq!(store_dword_values(&spv), vec![101, 202]);
}

// ---------------------------------------------------------------------------
// 2. Nested aggregates, fixed arrays, and forward type words
// ---------------------------------------------------------------------------

#[test]
fn insertval_extractval_nested_struct_and_array() {
    // Nested struct { { i32, i32 }, i32 }
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let inner_ty = m.ty_struct(vec![i32_ty, i32_ty]);
        let outer_ty = m.ty_struct(vec![inner_ty, i32_ty]);
        let store1_ty = m.ty_fn(void_ty, &[i32_ty, i64_ty, i32_ty, i32_ty, i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);
        let store1 = m.add_function(store1_ty, true, Some(STORE_DWORD));
        let main = m.add_function(void_fn, false, Some("main"));
        let c_null = m.add_const(outer_ty, ConstSpec::Null);
        let c_addr = m.add_const_i64(i64_ty, 0x5000);
        let c_h = m.add_const(i32_ty, ConstSpec::Int(0));
        let c_val = m.add_const(i32_ty, ConstSpec::Int(555));
        let mut mb = m.begin_body(main, 1);
        let updated = mb.insertval(c_null, c_val, &[0, 1]);
        let direct = mb.extractval(updated, &[0, 1]);
        let sub = mb.extractval(updated, &[0]);
        let via_sub = mb.extractval(sub, &[1]);
        mb.call(store1.val_id, &[c_h, c_addr, direct, c_h, c_h], false, None);
        mb.call(
            store1.val_id,
            &[c_h, c_addr, via_sub, c_h, c_h],
            false,
            None,
        );
        mb.ret_void();
        m.attach(main, mb);
        let spv = compile_ok(&m.finish_compute(), None);
        assert_eq!(store_dword_values(&spv), vec![555, 555]);
    }

    // Fixed array [4 x i32]
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let arr_ty = m.ty_array(i32_ty, 4);
        let store1_ty = m.ty_fn(void_ty, &[i32_ty, i64_ty, i32_ty, i32_ty, i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);
        let store1 = m.add_function(store1_ty, true, Some(STORE_DWORD));
        let main = m.add_function(void_fn, false, Some("main"));
        let c_undef = m.add_const(arr_ty, ConstSpec::Undef);
        let c_addr = m.add_const_i64(i64_ty, 0x5100);
        let c_h = m.add_const(i32_ty, ConstSpec::Int(0));
        let c0 = m.add_const(i32_ty, ConstSpec::Int(10));
        let c1 = m.add_const(i32_ty, ConstSpec::Int(20));
        let c2 = m.add_const(i32_ty, ConstSpec::Int(30));
        let c3 = m.add_const(i32_ty, ConstSpec::Int(40));
        let mut mb = m.begin_body(main, 1);
        let a0 = mb.insertval(c_undef, c0, &[0]);
        let a1 = mb.insertval(a0, c1, &[1]);
        let a2 = mb.insertval(a1, c2, &[2]);
        let a3 = mb.insertval(a2, c3, &[3]);
        for idx in 0..4 {
            let e = mb.extractval(a3, &[idx]);
            mb.call(store1.val_id, &[c_h, c_addr, e, c_h, c_h], false, None);
        }
        mb.ret_void();
        m.attach(main, mb);
        let spv = compile_ok(&m.finish_compute(), None);
        assert_eq!(store_dword_values(&spv), vec![10, 20, 30, 40]);
    }
}

#[test]
fn insertval_and_extractval_decode_forward_type_words() {
    // Forward reference in INSERTVAL/EXTRACTVAL encodes enc=0 followed by explicit type word.
    // Value numbering and index decoding must stay aligned so the parser does not shift indices.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let s2_ty = m.ty_struct(vec![i32_ty, i32_ty]);
    let void_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(void_fn, false, Some("main"));
    let c_val = m.add_const(i32_ty, ConstSpec::Int(7));
    let mut mb = m.begin_body(main, 1);
    // InsertVal with forward agg (enc=0, agg_ty=s2_ty), backward val (c_val), index=1.
    let rel_val = mb.rel(c_val);
    let _fwd_ins = mb.raw_with_result(27, &[0, s2_ty as u64, rel_val, 1]);
    // ExtractVal with forward agg (enc=0, agg_ty=s2_ty), index=1.
    let _fwd_ext = mb.raw_with_result(26, &[0, s2_ty as u64, 1]);
    mb.ret_void();
    m.attach(main, mb);
    // Reaches emitter, where the unresolved forward SSA value is rejected cleanly
    // (NOT truncated or index-out-of-range!).
    let err = compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None)
        .expect_err("unresolved forward ref");
    expect_malformed(err, "unresolved DXIL SSA value");

    // Bad forward type ID fails cleanly with exact static category.
    let mut m2 = ModuleBuilder::new();
    let void_ty = m2.ty_void();
    let i32_ty = m2.ty_i32();
    let void_fn = m2.ty_fn(void_ty, &[]);
    let main = m2.add_function(void_fn, false, Some("main"));
    let c_val = m2.add_const(i32_ty, ConstSpec::Int(7));
    let mut mb2 = m2.begin_body(main, 1);
    let rel_val = mb2.rel(c_val);
    mb2.raw(27, &[0, 999, rel_val, 0]);
    mb2.ret_void();
    m2.attach(main, mb2);
    let err2 = compile_dxil_to_spirv(&m2.finish_compute(), ShaderStage::Compute, None)
        .expect_err("bad forward type");
    expect_malformed(err2, "invalid DXIL INSERTVAL forward type");
}

// ---------------------------------------------------------------------------
// 3. insertvalue inside an inlined helper
// ---------------------------------------------------------------------------

#[test]
fn insertval_inside_inlined_helper_feeds_dwordx4_store() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let s4_ty = m.ty_struct(vec![i32_ty; 4]);
    let helper_ty = m.ty_fn(s4_ty, &[i32_ty, i32_ty]);
    let store4_ty = m.ty_fn(void_ty, &[i32_ty, i64_ty, s4_ty, i32_ty, i32_ty]);
    let void_fn = m.ty_fn(void_ty, &[]);
    let store4 = m.add_function(store4_ty, true, Some(STORE_DWORDX4));
    let helper = m.add_function(helper_ty, false, Some("build_quad"));
    let main = m.add_function(void_fn, false, Some("main"));
    let c_null = m.add_const(s4_ty, ConstSpec::Null);
    let c_addr = m.add_const_i64(i64_ty, 0x6000);
    let c_h = m.add_const(i32_ty, ConstSpec::Int(0));
    let c_a = m.add_const(i32_ty, ConstSpec::Int(13));
    let c_b = m.add_const(i32_ty, ConstSpec::Int(37));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);

    let mut hb = m.begin_body(helper, 1);
    let p0 = hb.param(0);
    let p1 = hb.param(1);
    let s0 = hb.insertval(c_null, p0, &[0]);
    let s1 = hb.insertval(s0, p1, &[1]);
    let s2 = hb.insertval(s1, p0, &[2]);
    let s3 = hb.insertval(s2, p1, &[3]);
    hb.ret_val(s4_ty, s3);
    m.attach(helper, hb);

    let mut mb = m.begin_body(main, 1);
    let quad = mb.call(helper.val_id, &[c_a, c_b], true, None).unwrap();
    mb.call(store4.val_id, &[c_h, c_addr, quad, c_h, c_h], false, None);
    mb.ret_void();
    m.attach(main, mb);

    let spv = compile_ok(&m.finish_compute(), None);
    assert_psb64_triple(&spv);
    assert_eq!(store_dword_values(&spv), vec![13, 37, 13, 37]);
}

// ---------------------------------------------------------------------------
// 4. 64-bit integer scalar & dx.op.rawBufferLoad.i64
// ---------------------------------------------------------------------------

#[test]
fn raw_buffer_load_i64_full_and_partial_masks_and_alignments() {
    for &(mask, align, expected_loads) in &[
        (0xFu8, 8i64, 8usize),
        (0xFu8, 4i64, 8usize),
        (0xFu8, 0i64, 8usize),
        (0x1u8, 8i64, 2usize),
        (0x5u8, 8i64, 4usize),
    ] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let i8_ty = m.ty_i8();
        let handle_ty = m.ty_opaque();
        let ch_fn_ty = m.ty_fn(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
        let store1_ty = m.ty_fn(void_ty, &[i32_ty, i64_ty, i32_ty, i32_ty, i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);

        let decl_ch = m.add_function(ch_fn_ty, true, Some("dx.op.createHandle"));
        let (_res_ty, decl_load) = add_raw_load_i64_decl(&mut m, i32_ty, i64_ty, i8_ty, handle_ty);
        let store1 = m.add_function(store1_ty, true, Some(STORE_DWORD));
        let main = m.add_function(void_fn, false, Some("main"));

        let c_ch_op = m.add_const(i32_ty, ConstSpec::Int(57));
        let c_srv_cls = m.add_const(i8_ty, ConstSpec::Int(0));
        let c_zero = m.add_const(i32_ty, ConstSpec::Int(0));
        let c_load_op = m.add_const(i32_ty, ConstSpec::Int(139));
        let c_mask = m.add_const(i8_ty, ConstSpec::Int(i64::from(mask)));
        let c_align = m.add_const(i32_ty, ConstSpec::Int(align));
        let c_val = m.add_const(i32_ty, ConstSpec::Int(0x1234));
        m.set_resources_metadata(i32_ty, &[(0, "g_srv", 0, 0, 0, 1)]);

        let mut mb = m.begin_body(main, 1);
        let h = mb
            .call(
                decl_ch.val_id,
                &[c_ch_op, c_srv_cls, c_zero, c_zero, c_zero],
                true,
                None,
            )
            .unwrap();
        let res = mb
            .call(
                decl_load.val_id,
                &[c_load_op, h, c_zero, c_zero, c_mask, c_align],
                true,
                None,
            )
            .unwrap();
        for ch in 0..4 {
            let addr = mb.extractval(res, &[ch]);
            mb.call(
                store1.val_id,
                &[c_zero, addr, c_val, c_zero, c_zero],
                false,
                None,
            );
        }
        mb.ret_void();
        m.attach(main, mb);

        let rs = srv_root_sig(0);
        let spv = compile_ok(&m.finish_compute(), Some(&rs));
        assert_psb64_triple(&spv);
        assert_no_int64(&spv);

        let main_insts = iter_main_spv(&spv);
        let psb_loads: Vec<_> = main_insts
            .iter()
            .filter(|i| i.op == OP_LOAD && i.ops.len() == 5)
            .collect();
        assert_eq!(
            psb_loads.len(),
            expected_loads,
            "mask={mask:#x} align={align}"
        );
        for ld in psb_loads {
            assert_eq!(ld.ops[3], MEM_ACCESS_ALIGNED);
            assert_eq!(ld.ops[4], 4);
        }
        assert!(count_op(&spv, OP_I_ADD_CARRY) >= expected_loads);
        assert!(count_op(&spv, OP_COMPOSITE_CONSTRUCT) >= expected_loads / 2);
        // For partial masks, masked-out channels must reference zero uvec2(0, 0).
        if mask != 0xF {
            let u64s = const_u64_map(&spv);
            assert!(
                u64s.values().any(|&v| v == 0),
                "partial mask must materialize zero uvec2(0, 0)"
            );
        }
    }
}

#[test]
fn i64_constants_above_2_to_60_and_undef_null_preserve_all_64_bits() {
    // 0x6123_4567_89AB_CDEF >= 2^60 exercises the widened VBR6 reader (> 12 chunks).
    let big_addr: u64 = 0x6123_4567_89AB_CDEF;
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let store1_ty = m.ty_fn(void_ty, &[i32_ty, i64_ty, i32_ty, i32_ty, i32_ty]);
    let void_fn = m.ty_fn(void_ty, &[]);
    let store1 = m.add_function(store1_ty, true, Some(STORE_DWORD));
    let main = m.add_function(void_fn, false, Some("main"));
    let c_big = m.add_const_i64(i64_ty, big_addr as i64);
    let c_null = m.add_const(i64_ty, ConstSpec::Null);
    let c_undef = m.add_const(i64_ty, ConstSpec::Undef);
    let c_h = m.add_const(i32_ty, ConstSpec::Int(0));
    let c_v = m.add_const(i32_ty, ConstSpec::Int(1));
    let mut mb = m.begin_body(main, 1);
    mb.call(store1.val_id, &[c_h, c_big, c_v, c_h, c_h], false, None);
    mb.call(store1.val_id, &[c_h, c_null, c_v, c_h, c_h], false, None);
    mb.call(store1.val_id, &[c_h, c_undef, c_v, c_h, c_h], false, None);
    mb.ret_void();
    m.attach(main, mb);
    let spv = compile_ok(&m.finish_compute(), None);
    let u64s = const_u64_map(&spv);
    assert!(
        u64s.values().any(|&v| v == big_addr),
        "expected full 64-bit constant {big_addr:#x} in OpConstantComposite uvec2 table: {u64s:?}"
    );
    assert!(u64s.values().any(|&v| v == 0));
}

#[test]
fn i64_select_phi_and_helper_single_and_multi_return() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i1_ty = m.ty_i1();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let store1_ty = m.ty_fn(void_ty, &[i32_ty, i64_ty, i32_ty, i32_ty, i32_ty]);
    let single_fn_ty = m.ty_fn(i64_ty, &[i64_ty]);
    let multi_fn_ty = m.ty_fn(i64_ty, &[i1_ty, i64_ty, i64_ty]);
    let void_fn = m.ty_fn(void_ty, &[]);

    let store1 = m.add_function(store1_ty, true, Some(STORE_DWORD));
    let id_helper = m.add_function(single_fn_ty, false, Some("pass_i64"));
    let pick_helper = m.add_function(multi_fn_ty, false, Some("pick_i64"));
    let main = m.add_function(void_fn, false, Some("main"));

    let c_true = m.add_const(i1_ty, ConstSpec::Int(1));
    let c_a = m.add_const_i64(i64_ty, 0x0001_0000_0000_1000);
    let c_b = m.add_const_i64(i64_ty, 0x0002_0000_0000_2000);
    let c_h = m.add_const(i32_ty, ConstSpec::Int(0));
    let c_v = m.add_const(i32_ty, ConstSpec::Int(9));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);

    let mut hb1 = m.begin_body(id_helper, 1);
    let p = hb1.param(0);
    hb1.ret_val(i64_ty, p);
    m.attach(id_helper, hb1);

    let mut hb2 = m.begin_body(pick_helper, 3);
    let cond = hb2.param(0);
    let pa = hb2.param(1);
    let pb = hb2.param(2);
    hb2.br_cond(1, 2, cond);
    hb2.ret_val(i64_ty, pa);
    hb2.ret_val(i64_ty, pb);
    m.attach(pick_helper, hb2);

    let mut mb = m.begin_body(main, 1);
    let fwd = mb.call(id_helper.val_id, &[c_a], true, None).unwrap();
    let sel = mb.select(c_true, fwd, c_b);
    let picked = mb
        .call(pick_helper.val_id, &[c_true, sel, c_b], true, None)
        .unwrap();
    mb.call(store1.val_id, &[c_h, picked, c_v, c_h, c_h], false, None);
    mb.ret_void();
    m.attach(main, mb);

    let spv = compile_ok(&m.finish_compute(), None);
    assert_no_int64(&spv);
    assert!(count_op(&spv, OP_SELECT) >= 1);
    assert!(count_op(&spv, OP_PHI) >= 1);
    assert_eq!(store_dword_values(&spv), vec![9]);
}

// ---------------------------------------------------------------------------
// 5. Console global-store intrinsics (ordering, hints, helper, cache parity)
// ---------------------------------------------------------------------------

#[test]
fn console_global_store_dword_and_dwordx4_without_root_sig() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let s4_ty = m.ty_struct(vec![i32_ty; 4]);
    let store1_ty = m.ty_fn(void_ty, &[i32_ty, i64_ty, i32_ty, i32_ty, i32_ty]);
    let store4_ty = m.ty_fn(void_ty, &[i32_ty, i64_ty, s4_ty, i32_ty, i32_ty]);
    let void_fn = m.ty_fn(void_ty, &[]);

    let store1 = m.add_function(store1_ty, true, Some(STORE_DWORD));
    let store4 = m.add_function(store4_ty, true, Some(STORE_DWORDX4));
    let main = m.add_function(void_fn, false, Some("main"));

    let c_addr = m.add_const_i64(i64_ty, 0x0000_0001_FFFF_FFFC);
    let c_h = m.add_const(i32_ty, ConstSpec::Int(0));
    let c_first = m.add_const(i32_ty, ConstSpec::Int(100));
    let c_q0 = m.add_const(i32_ty, ConstSpec::Int(200));
    let c_q1 = m.add_const(i32_ty, ConstSpec::Int(201));
    let c_q2 = m.add_const(i32_ty, ConstSpec::Int(202));
    let c_q3 = m.add_const(i32_ty, ConstSpec::Int(203));
    let c_last = m.add_const(i32_ty, ConstSpec::Int(300));
    let c_quad = m.add_const(s4_ty, ConstSpec::Aggregate(vec![c_q0, c_q1, c_q2, c_q3]));

    let mut mb = m.begin_body(main, 1);
    mb.call(
        store1.val_id,
        &[c_h, c_addr, c_first, c_h, c_h],
        false,
        None,
    );
    mb.call(store4.val_id, &[c_h, c_addr, c_quad, c_h, c_h], false, None);
    mb.call(store1.val_id, &[c_h, c_addr, c_last, c_h, c_h], false, None);
    mb.ret_void();
    m.attach(main, mb);

    let spv = compile_ok(&m.finish_compute(), None);
    assert_psb64_triple(&spv);
    assert_no_int64(&spv);
    // 1 + 4 + 1 stores in exact call order, with 3 OpIAddCarry for +4, +8, +12 in `main`.
    assert_eq!(store_dword_values(&spv), vec![100, 200, 201, 202, 203, 300]);
    assert_eq!(count_main_op(&spv, OP_I_ADD_CARRY), 3);
    let ptr_tys = ptr_psb_u32_ids(&spv);
    let bitcasts = iter_main_spv(&spv)
        .into_iter()
        .filter(|i| i.op == OP_BITCAST && ptr_tys.contains(&i.ops[0]))
        .count();
    assert_eq!(bitcasts, 6);
}

#[test]
fn console_global_store_ignores_opaque_hints_even_runtime_and_undef() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let tid_fn_ty = m.ty_fn(i32_ty, &[i32_ty, i32_ty]);
    let store1_ty = m.ty_fn(void_ty, &[i32_ty, i64_ty, i32_ty, i32_ty, i32_ty]);
    let void_fn = m.ty_fn(void_ty, &[]);

    let decl_tid = m.add_function(tid_fn_ty, true, Some("dx.op.threadId.i32"));
    let store1 = m.add_function(store1_ty, true, Some(STORE_DWORD));
    let main = m.add_function(void_fn, false, Some("main"));

    let c_tid_op = m.add_const(i32_ty, ConstSpec::Int(93));
    let c_zero = m.add_const(i32_ty, ConstSpec::Int(0));
    let c_sentinel = m.add_const(i32_ty, ConstSpec::Int(0x00DE_AD00));
    let c_undef = m.add_const(i32_ty, ConstSpec::Undef);
    let c_addr = m.add_const_i64(i64_ty, 0x8000);
    let c_val = m.add_const(i32_ty, ConstSpec::Int(42));

    let mut mb = m.begin_body(main, 1);
    let tid = mb
        .call(decl_tid.val_id, &[c_tid_op, c_zero], true, None)
        .unwrap();
    mb.call(
        store1.val_id,
        &[c_sentinel, c_addr, c_val, c_undef, tid],
        false,
        None,
    );
    mb.ret_void();
    m.attach(main, mb);

    let spv = compile_ok(&m.finish_compute(), None);
    let consts = const_u32_map(&spv);
    assert!(
        !consts.values().any(|&v| v == 0x00DE_AD00),
        "opaque sentinel hint must emit zero SPIR-V instructions"
    );
    assert_eq!(store_dword_values(&spv), vec![42]);
}

#[test]
fn console_global_store_inside_helper_enables_psb64_and_cache_roundtrip() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let store1_ty = m.ty_fn(void_ty, &[i32_ty, i64_ty, i32_ty, i32_ty, i32_ty]);
    let helper_ty = m.ty_fn(void_ty, &[i64_ty, i32_ty]);
    let void_fn = m.ty_fn(void_ty, &[]);

    let store1 = m.add_function(store1_ty, true, Some(STORE_DWORD));
    let helper = m.add_function(helper_ty, false, Some("emit_store"));
    let main = m.add_function(void_fn, false, Some("main"));

    let c_h = m.add_const(i32_ty, ConstSpec::Int(0));
    let c_addr = m.add_const_i64(i64_ty, 0x9000);
    let c_val = m.add_const(i32_ty, ConstSpec::Int(77));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);

    let mut hb = m.begin_body(helper, 1);
    let p_addr = hb.param(0);
    let p_val = hb.param(1);
    hb.call(store1.val_id, &[c_h, p_addr, p_val, c_h, c_h], false, None);
    hb.ret_void();
    m.attach(helper, hb);

    let mut mb = m.begin_body(main, 1);
    mb.call(helper.val_id, &[c_addr, c_val], false, None);
    mb.ret_void();
    m.attach(main, mb);

    let dxbc = m.finish_compute();
    let spv = compile_ok(&dxbc, None);
    assert_psb64_triple(&spv);
    assert_eq!(store_dword_values(&spv), vec![77]);

    // End-to-end ShaderCache miss/hit parity check with DXBC + root_sig.
    let rs = srv_root_sig(0);
    let cache = ShaderCache::new();
    let direct =
        compile_dxbc_to_spirv_with_root(&dxbc, ShaderStage::Compute, Some(&rs)).expect("direct");
    let first = cache
        .get_or_compile_with_root(&dxbc, ShaderStage::Compute, Some(&rs))
        .expect("cache miss");
    let second = cache
        .get_or_compile_with_root(&dxbc, ShaderStage::Compute, Some(&rs))
        .expect("cache hit");
    assert_eq!(first.as_slice(), direct.as_slice());
    assert_eq!(second.as_slice(), first.as_slice());
}

// ---------------------------------------------------------------------------
// 6. Negative / refusal matrix (Section 6 exact static categories)
// ---------------------------------------------------------------------------

#[test]
fn insertval_and_extractval_refusals() {
    // Truncated INSERTVAL (missing value).
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let s2_ty = m.ty_struct(vec![i32_ty, i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let c_s = m.add_const(s2_ty, ConstSpec::Undef);
        let mut mb = m.begin_body(main, 1);
        let rel = mb.rel(c_s);
        mb.raw(27, &[rel]);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_malformed(err, "truncated DXIL INSERTVAL record");
    }

    // Truncated INSERTVAL (zero indices).
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let s2_ty = m.ty_struct(vec![i32_ty, i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let c_s = m.add_const(s2_ty, ConstSpec::Undef);
        let c_v = m.add_const(i32_ty, ConstSpec::Int(1));
        let mut mb = m.begin_body(main, 1);
        let r_s = mb.rel(c_s);
        let r_v = mb.rel(c_v);
        mb.raw(27, &[r_s, r_v]);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_malformed(err, "truncated DXIL INSERTVAL record");
    }

    // Truncated EXTRACTVAL (zero indices).
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let s2_ty = m.ty_struct(vec![i32_ty, i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let c_s = m.add_const(s2_ty, ConstSpec::Undef);
        let mut mb = m.begin_body(main, 1);
        let r_s = mb.rel(c_s);
        mb.raw(26, &[r_s]);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_malformed(err, "truncated DXIL EXTRACTVAL record");
    }

    // Out-of-range index on flat struct, nested struct, and array.
    for &(use_array, nested, indices, is_insert) in &[
        (false, false, &[2usize][..], true),
        (false, true, &[0usize, 2usize][..], true),
        (true, false, &[4usize][..], false),
    ] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let agg_ty = if use_array {
            m.ty_array(i32_ty, 4)
        } else if nested {
            let inner = m.ty_struct(vec![i32_ty, i32_ty]);
            m.ty_struct(vec![inner, i32_ty])
        } else {
            m.ty_struct(vec![i32_ty, i32_ty])
        };
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let c_s = m.add_const(agg_ty, ConstSpec::Undef);
        let c_v = m.add_const(i32_ty, ConstSpec::Int(1));
        let mut mb = m.begin_body(main, 1);
        if is_insert {
            mb.insertval(c_s, c_v, indices);
        } else {
            mb.extractval(c_s, indices);
        }
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_malformed(
            err,
            if is_insert {
                "DXIL INSERTVAL index out of range"
            } else {
                "DXIL EXTRACTVAL index out of range"
            },
        );
    }

    // Value type mismatch: i64 into i32 field, f32 into i32 field.
    for use_i64 in [true, false] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let bad_ty = if use_i64 { m.ty_i64() } else { m.ty_f32() };
        let s2_ty = m.ty_struct(vec![i32_ty, i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let c_s = m.add_const(s2_ty, ConstSpec::Undef);
        let c_bad = m.add_const(bad_ty, ConstSpec::Null);
        let mut mb = m.begin_body(main, 1);
        mb.insertval(c_s, c_bad, &[0]);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_malformed(err, "DXIL INSERTVAL value type mismatch");
    }

    // Vector root type in INSERTVAL.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let vec_ty = m.ty_vector(i32_ty);
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let c_vec = m.add_const(vec_ty, ConstSpec::Undef);
        let c_v = m.add_const(i32_ty, ConstSpec::Int(1));
        let mut mb = m.begin_body(main, 1);
        mb.insertval(c_vec, c_v, &[0]);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported INSERTVAL aggregate type in DXIL");
    }

    // Nesting depth > 64.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let s1_ty = m.ty_struct(vec![i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let c_s = m.add_const(s1_ty, ConstSpec::Undef);
        let c_v = m.add_const(i32_ty, ConstSpec::Int(1));
        let mut mb = m.begin_body(main, 1);
        let deep = vec![0usize; 65];
        mb.insertval(c_s, c_v, &deep);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "aggregate nesting depth exceeded in DXIL");
    }

    // Huge array undef (> 256 leaves).
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let arr_ty = m.ty_array(i32_ty, 300);
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let c_arr = m.add_const(arr_ty, ConstSpec::Undef);
        let mut mb = m.begin_body(main, 1);
        mb.extractval(c_arr, &[0]);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported aggregate constant in DXIL");
    }
}

#[test]
fn unsupported_i64_ops_and_vbr_overflow_are_refused() {
    // VBR6 integer overflowing 64 bits.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i64_ty = m.ty_i64();
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let mut bw = BitWriter::new();
        bw.enter_subblock(8, 4);
        bw.enter_subblock(17, 4);
        emit_type(&mut bw, &TypeSpec::Void);
        emit_type(&mut bw, &TypeSpec::Int(64));
        emit_type(
            &mut bw,
            &TypeSpec::Function {
                vararg: false,
                ret: void_ty,
                params: vec![],
            },
        );
        bw.end_block();
        bw.unabbrev(8, &[2, 0, 0, 0]);
        bw.enter_subblock(11, 4);
        bw.unabbrev(1, &[i64_ty as u64]);
        // Manual 14-chunk VBR6 with continuation bit set on every chunk => overflow.
        bw.write_bits(3, 4);
        bw.write_vbr(4, 6);
        bw.write_vbr(1, 6);
        for _ in 0..13 {
            bw.write_bits(0x3F, 6);
        }
        bw.write_bits(0x01, 6);
        bw.end_block();
        bw.end_block();
        let dxil = build_dxil_chunk(5, 6, 0, &bw.finish());
        let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
        let err = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None).unwrap_err();
        expect_malformed(err, "VBR integer too wide");
        let _ = main;
    }

    // udiv i64 (unsupported 64-bit integer arithmetic)
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i64_ty = m.ty_i64();
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let c1 = m.add_const_i64(i64_ty, 1);
        let c2 = m.add_const_i64(i64_ty, 2);
        let mut mb = m.begin_body(main, 1);
        mb.binop(c1, c2, 3);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported 64-bit integer operation in DXIL");
    }

    // sitofp i64 to f32 (unsupported 64-bit integer cast)
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let f32_ty = m.ty_f32();
        let i64_ty = m.ty_i64();
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let c1 = m.add_const_i64(i64_ty, 1);
        let mut mb = m.begin_body(main, 1);
        mb.cast(c1, f32_ty, 6);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported 64-bit integer cast in DXIL");
    }

    // unsupported icmp predicate on i64
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i64_ty = m.ty_i64();
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let c1 = m.add_const_i64(i64_ty, 1);
        let c2 = m.add_const_i64(i64_ty, 2);
        let mut mb = m.begin_body(main, 1);
        mb.cmp(c1, c2, 42);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported 64-bit integer comparison in DXIL");
    }

    // BrCond with i64 condition.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i64_ty = m.ty_i64();
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let c1 = m.add_const_i64(i64_ty, 1);
        let mut mb = m.begin_body(main, 4);
        mb.br_cond(1, 2, c1);
        mb.br(3);
        mb.br(3);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported scalar bitcast in DXIL");
    }

    // Unsupported addrspace(5) Load of i64.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i64_ty = m.ty_i64();
        let ptr_ty = m.ty_ptr(i64_ty);
        let void_fn = m.ty_fn(void_ty, &[]);
        // flags: addrspace = 5 (unsupported)
        let gv = m.add_global_var(ptr_ty, 5 << 2, None);
        let main = m.add_function(void_fn, false, Some("main"));
        let mut mb = m.begin_body(main, 1);
        mb.load(gv, i64_ty);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported global address space in DXIL");
    }
}

#[test]
fn unsupported_buffer_suffixes_and_raw_load_i64_validation() {
    let rs = srv_root_sig(0);

    // Unsupported rawBufferLoad.f64, rawBufferStore.i64, bufferLoad.i64.
    for &(name, opcode, expected) in &[
        (
            "dx.op.rawBufferLoad.f64",
            139i64,
            "unsupported rawBufferLoad element type in DXIL",
        ),
        (
            "dx.op.rawBufferStore.f64",
            140i64,
            "unsupported rawBufferStore element type in DXIL",
        ),
        (
            "dx.op.bufferLoad.i64",
            68i64,
            "unsupported bufferLoad element type in DXIL",
        ),
    ] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let i8_ty = m.ty_i8();
        let handle_ty = m.ty_opaque();
        let res_ty = m.ty_struct(vec![i64_ty, i64_ty, i64_ty, i64_ty, i32_ty]);
        let ch_fn_ty = m.ty_fn(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
        let op_fn_ty = if opcode == 140 {
            m.ty_fn(
                void_ty,
                &[
                    i32_ty, handle_ty, i32_ty, i32_ty, i64_ty, i64_ty, i64_ty, i64_ty, i8_ty,
                    i32_ty,
                ],
            )
        } else {
            m.ty_fn(res_ty, &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty])
        };
        let void_fn = m.ty_fn(void_ty, &[]);
        let decl_ch = m.add_function(ch_fn_ty, true, Some("dx.op.createHandle"));
        let decl_op = m.add_function(op_fn_ty, true, Some(name));
        let main = m.add_function(void_fn, false, Some("main"));
        let c_ch_op = m.add_const(i32_ty, ConstSpec::Int(57));
        let c_cls = m.add_const(i8_ty, ConstSpec::Int(0));
        let c_zero = m.add_const(i32_ty, ConstSpec::Int(0));
        let c_op = m.add_const(i32_ty, ConstSpec::Int(opcode));
        let c_z64 = m.add_const_i64(i64_ty, 0);
        let c_mask = m.add_const(i8_ty, ConstSpec::Int(1));
        m.set_resources_metadata(i32_ty, &[(0, "g_srv", 0, 0, 0, 1)]);
        let mut mb = m.begin_body(main, 1);
        let h = mb
            .call(
                decl_ch.val_id,
                &[c_ch_op, c_cls, c_zero, c_zero, c_zero],
                true,
                None,
            )
            .unwrap();
        if opcode == 140 {
            mb.call(
                decl_op.val_id,
                &[
                    c_op, h, c_zero, c_zero, c_z64, c_z64, c_z64, c_z64, c_mask, c_zero,
                ],
                false,
                None,
            );
        } else {
            mb.call(
                decl_op.val_id,
                &[c_op, h, c_zero, c_zero, c_mask, c_zero],
                true,
                None,
            );
        }
        mb.ret_void();
        m.attach(main, mb);
        let err = compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, Some(&rs))
            .unwrap_err();
        expect_unsupported(err, expected);
    }

    // Bad rawBufferLoad.i64 result struct shape.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let i8_ty = m.ty_i8();
        let handle_ty = m.ty_opaque();
        let bad_res_ty = m.ty_struct(vec![i32_ty; 5]);
        let ch_fn_ty = m.ty_fn(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
        let ld_fn_ty = m.ty_fn(
            bad_res_ty,
            &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty],
        );
        let void_fn = m.ty_fn(void_ty, &[]);
        let decl_ch = m.add_function(ch_fn_ty, true, Some("dx.op.createHandle"));
        let decl_ld = m.add_function(ld_fn_ty, true, Some("dx.op.rawBufferLoad.i64"));
        let main = m.add_function(void_fn, false, Some("main"));
        let c_ch_op = m.add_const(i32_ty, ConstSpec::Int(57));
        let c_cls = m.add_const(i8_ty, ConstSpec::Int(0));
        let c_zero = m.add_const(i32_ty, ConstSpec::Int(0));
        let c_ld_op = m.add_const(i32_ty, ConstSpec::Int(139));
        let c_mask = m.add_const(i8_ty, ConstSpec::Int(1));
        m.set_resources_metadata(i32_ty, &[(0, "g_srv", 0, 0, 0, 1)]);
        let mut mb = m.begin_body(main, 1);
        let h = mb
            .call(
                decl_ch.val_id,
                &[c_ch_op, c_cls, c_zero, c_zero, c_zero],
                true,
                None,
            )
            .unwrap();
        mb.call(
            decl_ld.val_id,
            &[c_ld_op, h, c_zero, c_zero, c_mask, c_zero],
            true,
            None,
        );
        mb.ret_void();
        m.attach(main, mb);
        let err = compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, Some(&rs))
            .unwrap_err();
        expect_malformed(err, "rawBufferLoad.i64 result type mismatch");
        let _ = i64_ty;
    }

    // rawBufferLoad.i64 invalid mask (> 0xF) and invalid alignments (2, 6).
    for &(mask, align, expected) in &[
        (0x10i64, 8i64, "unsupported rawBufferLoad.i64 mask in DXIL"),
        (
            0x1i64,
            2i64,
            "unsupported rawBufferLoad.i64 alignment in DXIL",
        ),
        (
            0x1i64,
            6i64,
            "unsupported rawBufferLoad.i64 alignment in DXIL",
        ),
    ] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let i8_ty = m.ty_i8();
        let handle_ty = m.ty_opaque();
        let ch_fn_ty = m.ty_fn(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);
        let decl_ch = m.add_function(ch_fn_ty, true, Some("dx.op.createHandle"));
        let (_res_ty, decl_ld) = add_raw_load_i64_decl(&mut m, i32_ty, i64_ty, i8_ty, handle_ty);
        let main = m.add_function(void_fn, false, Some("main"));
        let c_ch_op = m.add_const(i32_ty, ConstSpec::Int(57));
        let c_cls = m.add_const(i8_ty, ConstSpec::Int(0));
        let c_zero = m.add_const(i32_ty, ConstSpec::Int(0));
        let c_ld_op = m.add_const(i32_ty, ConstSpec::Int(139));
        let c_mask = m.add_const(i8_ty, ConstSpec::Int(mask));
        let c_align = m.add_const(i32_ty, ConstSpec::Int(align));
        m.set_resources_metadata(i32_ty, &[(0, "g_srv", 0, 0, 0, 1)]);
        let mut mb = m.begin_body(main, 1);
        let h = mb
            .call(
                decl_ch.val_id,
                &[c_ch_op, c_cls, c_zero, c_zero, c_zero],
                true,
                None,
            )
            .unwrap();
        mb.call(
            decl_ld.val_id,
            &[c_ld_op, h, c_zero, c_zero, c_mask, c_align],
            true,
            None,
        );
        mb.ret_void();
        m.attach(main, mb);
        let err = compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, Some(&rs))
            .unwrap_err();
        expect_unsupported(err, expected);
    }

    // rawBufferLoad.i64 with non-constant runtime alignment (threadId).
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let i8_ty = m.ty_i8();
        let handle_ty = m.ty_opaque();
        let ch_fn_ty = m.ty_fn(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
        let tid_fn_ty = m.ty_fn(i32_ty, &[i32_ty, i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);
        let decl_ch = m.add_function(ch_fn_ty, true, Some("dx.op.createHandle"));
        let decl_tid = m.add_function(tid_fn_ty, true, Some("dx.op.threadId.i32"));
        let (_res_ty, decl_ld) = add_raw_load_i64_decl(&mut m, i32_ty, i64_ty, i8_ty, handle_ty);
        let main = m.add_function(void_fn, false, Some("main"));
        let c_ch_op = m.add_const(i32_ty, ConstSpec::Int(57));
        let c_tid_op = m.add_const(i32_ty, ConstSpec::Int(93));
        let c_cls = m.add_const(i8_ty, ConstSpec::Int(0));
        let c_zero = m.add_const(i32_ty, ConstSpec::Int(0));
        let c_ld_op = m.add_const(i32_ty, ConstSpec::Int(139));
        let c_mask = m.add_const(i8_ty, ConstSpec::Int(1));
        m.set_resources_metadata(i32_ty, &[(0, "g_srv", 0, 0, 0, 1)]);
        let mut mb = m.begin_body(main, 1);
        let h = mb
            .call(
                decl_ch.val_id,
                &[c_ch_op, c_cls, c_zero, c_zero, c_zero],
                true,
                None,
            )
            .unwrap();
        let dyn_align = mb
            .call(decl_tid.val_id, &[c_tid_op, c_zero], true, None)
            .unwrap();
        mb.call(
            decl_ld.val_id,
            &[c_ld_op, h, c_zero, c_zero, c_mask, dyn_align],
            true,
            None,
        );
        mb.ret_void();
        m.attach(main, mb);
        let err = compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, Some(&rs))
            .unwrap_err();
        expect_unsupported(err, "unsupported rawBufferLoad.i64 alignment in DXIL");
    }

    // dx.op scalar refusal on i64 operand (mixed waveActiveOp: i64 operand -> i32 result).
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let i8_ty = m.ty_i8();
        let wave_fn_ty = m.ty_fn(i32_ty, &[i32_ty, i64_ty, i8_ty, i8_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);
        let decl_wave = m.add_function(wave_fn_ty, true, Some("dx.op.waveActiveOp.i64"));
        let main = m.add_function(void_fn, false, Some("main"));
        let c_op = m.add_const(i32_ty, ConstSpec::Int(119));
        let c_v = m.add_const_i64(i64_ty, 1);
        let c_k = m.add_const(i8_ty, ConstSpec::Int(0));
        let mut mb = m.begin_body(main, 1);
        mb.call(decl_wave.val_id, &[c_op, c_v, c_k, c_k], true, None);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported 64-bit integer dx.op operand in DXIL");
    }
}

#[test]
fn end_to_end_raw_load_i64_plus_insertval_plus_dwordx4_store() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let i8_ty = m.ty_i8();
    let handle_ty = m.ty_opaque();
    let s4_ty = m.ty_struct(vec![i32_ty; 4]);
    let ch_fn_ty = m.ty_fn(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
    let tid_fn_ty = m.ty_fn(i32_ty, &[i32_ty, i32_ty]);
    let store4_ty = m.ty_fn(void_ty, &[i32_ty, i64_ty, s4_ty, i32_ty, i32_ty]);
    let void_fn = m.ty_fn(void_ty, &[]);

    let decl_ch = m.add_function(ch_fn_ty, true, Some("dx.op.createHandle"));
    let decl_tid = m.add_function(tid_fn_ty, true, Some("dx.op.threadId.i32"));
    let (_res_ty, decl_ld) = add_raw_load_i64_decl(&mut m, i32_ty, i64_ty, i8_ty, handle_ty);
    let store4 = m.add_function(store4_ty, true, Some(STORE_DWORDX4));
    let main = m.add_function(void_fn, false, Some("main"));

    let c_ch_op = m.add_const(i32_ty, ConstSpec::Int(57));
    let c_tid_op = m.add_const(i32_ty, ConstSpec::Int(93));
    let c_ld_op = m.add_const(i32_ty, ConstSpec::Int(139));
    let c_cls = m.add_const(i8_ty, ConstSpec::Int(0));
    let c_zero = m.add_const(i32_ty, ConstSpec::Int(0));
    let c_mask = m.add_const(i8_ty, ConstSpec::Int(1));
    let c_align_undef = m.add_const(i32_ty, ConstSpec::Undef);
    let c_undef_s4 = m.add_const(s4_ty, ConstSpec::Undef);
    let c_k1 = m.add_const(i32_ty, ConstSpec::Int(11));
    let c_k2 = m.add_const(i32_ty, ConstSpec::Int(22));
    let c_k3 = m.add_const(i32_ty, ConstSpec::Int(33));
    m.set_resources_metadata(i32_ty, &[(0, "g_srv", 0, 0, 0, 1)]);

    let mut mb = m.begin_body(main, 1);
    let tid = mb
        .call(decl_tid.val_id, &[c_tid_op, c_zero], true, None)
        .unwrap();
    let h = mb
        .call(
            decl_ch.val_id,
            &[c_ch_op, c_cls, c_zero, c_zero, c_zero],
            true,
            None,
        )
        .unwrap();
    let loaded = mb
        .call(
            decl_ld.val_id,
            &[c_ld_op, h, c_zero, c_zero, c_mask, c_align_undef],
            true,
            None,
        )
        .unwrap();
    let addr = mb.extractval(loaded, &[0]);
    let q0 = mb.insertval(c_undef_s4, tid, &[0]);
    let q1 = mb.insertval(q0, c_k1, &[1]);
    let q2 = mb.insertval(q1, c_k2, &[2]);
    let q3 = mb.insertval(q2, c_k3, &[3]);
    mb.call(
        store4.val_id,
        &[c_zero, addr, q3, c_zero, c_zero],
        false,
        None,
    );
    mb.ret_void();
    m.attach(main, mb);

    let rs = srv_root_sig(0);
    let spv = compile_ok(&m.finish_compute(), Some(&rs));
    assert_psb64_triple(&spv);
    assert_no_int64(&spv);
    assert_eq!(count_main_op(&spv, OP_STORE), 4);
    assert_eq!(count_main_op(&spv, OP_I_ADD_CARRY), 3 + 2 + 1); // 3 from dwordx4 + 2 from rawBufferLoad.i64 ch0 + 1 from checked offset add
}

#[test]
fn console_global_store_signature_and_declaration_refusals() {
    // Defined xbox.global_store_dword_with_cache (with body).
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let store1_ty = m.ty_fn(void_ty, &[i32_ty, i64_ty, i32_ty, i32_ty, i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);
        let store1 = m.add_function(store1_ty, false, Some(STORE_DWORD));
        let main = m.add_function(void_fn, false, Some("main"));
        let c_h = m.add_const(i32_ty, ConstSpec::Int(0));
        let c_addr = m.add_const_i64(i64_ty, 0x1000);
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let mut hb = m.begin_body(store1, 1);
        hb.ret_void();
        m.attach(store1, hb);
        let mut mb = m.begin_body(main, 1);
        mb.call(store1.val_id, &[c_h, c_addr, c_h, c_h, c_h], false, None);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "defined console intrinsic in DXIL");
    }

    // Unknown xbox.* declaration without body.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let void_fn = m.ty_fn(void_ty, &[]);
        let bogus = m.add_function(void_fn, true, Some("xbox.other_store_secret_name"));
        let main = m.add_function(void_fn, false, Some("main"));
        let mut mb = m.begin_body(main, 1);
        mb.call(bogus.val_id, &[], false, None);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        let msg = format!("{err:?}");
        assert!(
            !msg.contains("xbox.other_store_secret_name"),
            "error leaked function name: {msg}"
        );
        expect_unsupported(err, "call to function without a body in DXIL");
    }

    // Signature mismatch table: arity 4, arity 6, non-void return, wrong hint type (i64),
    // wrong address type (i32), wrong dwordx4 field count (3), wrong dwordx4 field type (f32).
    for case in [
        "arity4", "arity6", "non_void", "hint_i64", "addr_i32", "dx4_len3", "dx4_f32",
    ] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let f32_ty = m.ty_f32();
        let void_fn = m.ty_fn(void_ty, &[]);
        let (name, fn_ty, arg_kinds, has_ret) = match case {
            "arity4" => (
                STORE_DWORD,
                m.ty_fn(void_ty, &[i32_ty, i64_ty, i32_ty, i32_ty]),
                vec![0, 1, 0, 0],
                false,
            ),
            "arity6" => (
                STORE_DWORD,
                m.ty_fn(void_ty, &[i32_ty, i64_ty, i32_ty, i32_ty, i32_ty, i32_ty]),
                vec![0, 1, 0, 0, 0, 0],
                false,
            ),
            "non_void" => (
                STORE_DWORD,
                m.ty_fn(i32_ty, &[i32_ty, i64_ty, i32_ty, i32_ty, i32_ty]),
                vec![0, 1, 0, 0, 0],
                true,
            ),
            "hint_i64" => (
                STORE_DWORD,
                m.ty_fn(void_ty, &[i64_ty, i64_ty, i32_ty, i32_ty, i32_ty]),
                vec![1, 1, 0, 0, 0],
                false,
            ),
            "addr_i32" => (
                STORE_DWORD,
                m.ty_fn(void_ty, &[i32_ty, i32_ty, i32_ty, i32_ty, i32_ty]),
                vec![0, 0, 0, 0, 0],
                false,
            ),
            "dx4_len3" => {
                let s3 = m.ty_struct(vec![i32_ty; 3]);
                (
                    STORE_DWORDX4,
                    m.ty_fn(void_ty, &[i32_ty, i64_ty, s3, i32_ty, i32_ty]),
                    vec![0, 1, 2, 0, 0],
                    false,
                )
            }
            _ => {
                let s4f = m.ty_struct(vec![f32_ty; 4]);
                (
                    STORE_DWORDX4,
                    m.ty_fn(void_ty, &[i32_ty, i64_ty, s4f, i32_ty, i32_ty]),
                    vec![0, 1, 3, 0, 0],
                    false,
                )
            }
        };
        let store = m.add_function(fn_ty, true, Some(name));
        let main = m.add_function(void_fn, false, Some("main"));
        let c_i32 = m.add_const(i32_ty, ConstSpec::Int(0));
        let c_i64 = m.add_const_i64(i64_ty, 0x1000);
        let c_s3 = {
            let t = m.ty_struct(vec![i32_ty; 3]);
            m.add_const(t, ConstSpec::Null)
        };
        let c_s4f = {
            let t = m.ty_struct(vec![f32_ty; 4]);
            m.add_const(t, ConstSpec::Null)
        };
        let args: Vec<usize> = arg_kinds
            .into_iter()
            .map(|k| match k {
                0 => c_i32,
                1 => c_i64,
                2 => c_s3,
                _ => c_s4f,
            })
            .collect();
        let mut mb = m.begin_body(main, 1);
        mb.call(store.val_id, &args, has_ret, None);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported console intrinsic signature in DXIL");
    }

    // Vararg console global store.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let fn_ty = m.ty_fn_vararg(void_ty, &[i32_ty, i64_ty, i32_ty, i32_ty, i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);
        let store = m.add_function(fn_ty, true, Some(STORE_DWORD));
        let main = m.add_function(void_fn, false, Some("main"));
        let c_i32 = m.add_const(i32_ty, ConstSpec::Int(0));
        let c_i64 = m.add_const_i64(i64_ty, 0x1000);
        let mut mb = m.begin_body(main, 1);
        mb.call(
            store.val_id,
            &[c_i32, c_i64, c_i32, c_i32, c_i32],
            false,
            None,
        );
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "varargs function call in DXIL");
    }

    // Explicit call-site fnty mismatch.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let good_ty = m.ty_fn(void_ty, &[i32_ty, i64_ty, i32_ty, i32_ty, i32_ty]);
        let bad_ty = m.ty_fn(void_ty, &[i32_ty, i32_ty, i32_ty, i32_ty, i32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);
        let store = m.add_function(good_ty, true, Some(STORE_DWORD));
        let main = m.add_function(void_fn, false, Some("main"));
        let c_i32 = m.add_const(i32_ty, ConstSpec::Int(0));
        let c_i64 = m.add_const_i64(i64_ty, 0x1000);
        let mut mb = m.begin_body(main, 1);
        mb.call(
            store.val_id,
            &[c_i32, c_i64, c_i32, c_i32, c_i32],
            false,
            Some(bad_ty),
        );
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported console intrinsic signature in DXIL");
    }
}

// ---------------------------------------------------------------------------
// Issue #242: addrspace(0) private globals (scalars, arrays, mutable stores)
// ---------------------------------------------------------------------------

fn assert_no_forbidden_priv_caps(words: &[u32]) {
    const CAP_FLOAT16: u32 = 9;
    const CAP_INT16: u32 = 22;
    const CAP_INT8: u32 = 39;
    const OP_TYPE_FLOAT: u16 = 22;
    assert_no_int64(words);
    for inst in iter_spv(words) {
        if inst.op == OP_CAPABILITY {
            if let Some(&cap) = inst.ops.first() {
                assert!(
                    cap != CAP_FLOAT16 && cap != CAP_INT16 && cap != CAP_INT8,
                    "SPIR-V must not declare narrow cap {cap}"
                );
            }
        }
        if inst.op == OP_TYPE_INT && matches!(inst.ops.get(1), Some(&8 | &16)) {
            panic!("SPIR-V must not declare narrow OpTypeInt {:?}", inst.ops);
        }
        if inst.op == OP_TYPE_FLOAT && inst.ops.get(1) == Some(&16) {
            panic!("SPIR-V must not declare OpTypeFloat 16");
        }
    }
}

fn compile_priv_ok(dxbc: &[u8], root_sig: Option<&NyrsRootSignature>) -> Vec<u32> {
    let spv = compile_dxil_to_spirv(dxbc, ShaderStage::Compute, root_sig)
        .expect("expected private-global DXIL compilation to succeed");
    assert_no_forbidden_priv_caps(&spv);
    validate_with_spirv_val(&spv);
    spv
}

fn audit_dxbc_summary(dxbc: &[u8]) -> nyxia_d3d12::dxil_scan::DxilScanSummary {
    let mut scanner = nyxia_d3d12::dxil_scan::DxilScanner::new(
        nyxia_d3d12::dxil_scan::DxilScanOptions::default(),
    );
    scanner.scan_bytes(dxbc);
    scanner.finish()
}

fn assert_audit_clean(dxbc: &[u8], label: &str) {
    let summary = audit_dxbc_summary(dxbc);
    assert!(
        summary.unsupported_insts.is_empty(),
        "{label}: expected clean audit, got unsupported_insts={:?}",
        summary.unsupported_insts
    );
}

#[test]
fn private_global_mutable_scalars_all_types() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let f32_ty = m.ty_f32();
    let f16_ty = m.ty_f16();
    let i1_ty = m.ty_i1();
    let i8_ty = m.ty_i8();
    let i16_ty = m.ty_i16();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let void_fn = m.ty_fn(void_ty, &[]);

    // Mutable addrspace(0) explicit-type globals (flags = 0x2: !is_constant | explicit_ty).
    let gv_f32 = m.add_global_var(f32_ty, 0x2, Some(0));
    let gv_f32_z = m.add_global_var(f32_ty, 0x2, None);
    let gv_f16 = m.add_global_var(f16_ty, 0x2, Some(1));
    let gv_i1 = m.add_global_var(i1_ty, 0x2, Some(2));
    let gv_i8 = m.add_global_var(i8_ty, 0x2, Some(3));
    let gv_i16 = m.add_global_var(i16_ty, 0x2, Some(4));
    let gv_i32 = m.add_global_var(i32_ty, 0x2, Some(5));
    let gv_i32_z = m.add_global_var(i32_ty, 0x2, None);
    let gv_i64 = m.add_global_var(i64_ty, 0x2, Some(6));
    let gv_i64_z = m.add_global_var(i64_ty, 0x2, None);

    let main = m.add_function(void_fn, false, Some("main"));
    let _c_f32 = m.add_const(f32_ty, ConstSpec::Float(1.5f32.to_bits())); // 0
    let _c_f16 = m.add_const(f16_ty, ConstSpec::Float(0x3C00)); // 1 (1.0h)
    let _c_i1 = m.add_const(i1_ty, ConstSpec::Int(1)); // 2 (true)
    let _c_i8 = m.add_const(i8_ty, ConstSpec::Int(7)); // 3
    let _c_i16 = m.add_const(i16_ty, ConstSpec::Int(1000)); // 4
    let _c_i32 = m.add_const(i32_ty, ConstSpec::Int(42)); // 5
    let _c_i64 = m.add_const_i64(i64_ty, 0x0000_0002_0000_0003); // 6
    let c_f32_add = m.add_const(f32_ty, ConstSpec::Float(2.0f32.to_bits()));
    let c_i32_add = m.add_const(i32_ty, ConstSpec::Int(5));
    let c_i64_add = m.add_const_i64(i64_ty, 9);
    let c_false = m.add_const(i1_ty, ConstSpec::Int(0));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);

    let mut mb = m.begin_body(main, 1);
    let lf = mb.load(gv_f32, f32_ty);
    let nf = mb.binop(lf, c_f32_add, 0);
    mb.store(gv_f32, nf);
    let lfz = mb.load(gv_f32_z, f32_ty);
    mb.store(gv_f32_z, lfz);

    let lh = mb.load(gv_f16, f16_ty);
    mb.store(gv_f16, lh);

    let lb = mb.load(gv_i1, i1_ty);
    let nb = mb.select(lb, c_false, lb);
    mb.store(gv_i1, nb);

    let l8 = mb.load(gv_i8, i8_ty);
    mb.store(gv_i8, l8);

    let l16 = mb.load(gv_i16, i16_ty);
    mb.store(gv_i16, l16);

    let l32 = mb.load(gv_i32, i32_ty);
    let n32 = mb.binop(l32, c_i32_add, 0);
    mb.store(gv_i32, n32);
    let l32z = mb.load(gv_i32_z, i32_ty);
    mb.store(gv_i32_z, l32z);

    let l64 = mb.load(gv_i64, i64_ty);
    let n64 = mb.binop(l64, c_i64_add, 0);
    mb.store(gv_i64, n64);
    let l64z = mb.load(gv_i64_z, i64_ty);
    mb.store(gv_i64_z, l64z);
    mb.ret_void();
    m.attach(main, mb);

    let dxbc = m.finish_compute();
    let spv = compile_priv_ok(&dxbc, None);
    assert!(iter_spv(&spv).iter().any(|i| i.op == OP_STORE));
    assert!(iter_spv(&spv).iter().any(|i| i.op == OP_LOAD));
    assert_audit_clean(&dxbc, "private_global_mutable_scalars_all_types");
}

#[test]
fn private_global_arrays_1d_and_2d_and_narrow() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let f32_ty = m.ty_f32();
    let f16_ty = m.ty_f16();
    let i1_ty = m.ty_i1();
    let i8_ty = m.ty_i8();
    let i16_ty = m.ty_i16();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let arr_f32 = m.ty_array(f32_ty, 4);
    let arr_f16 = m.ty_array(f16_ty, 4);
    let arr_i1 = m.ty_array(i1_ty, 4);
    let arr_i8 = m.ty_array(i8_ty, 4);
    let arr_i16 = m.ty_array(i16_ty, 4);
    let arr_i32 = m.ty_array(i32_ty, 4);
    let arr_i64 = m.ty_array(i64_ty, 4);
    let arr_2d = m.ty_array(arr_i32, 2);
    let void_fn = m.ty_fn(void_ty, &[]);

    let gv_f32 = m.add_global_var(arr_f32, 0x2, Some(0));
    let gv_f16 = m.add_global_var(arr_f16, 0x2, Some(1));
    let gv_i1 = m.add_global_var(arr_i1, 0x2, Some(2));
    let gv_i8 = m.add_global_var(arr_i8, 0x2, Some(3));
    let gv_i16 = m.add_global_var(arr_i16, 0x2, Some(4));
    let gv_i32 = m.add_global_var(arr_i32, 0x2, Some(5));
    let gv_i64 = m.add_global_var(arr_i64, 0x2, Some(6));
    let gv_null = m.add_global_var(arr_f32, 0x2, Some(7));
    let gv_2d = m.add_global_var(arr_2d, 0x2, Some(10));

    let main = m.add_function(void_fn, false, Some("main"));
    // ord 0..6
    let _ = m.add_const(
        arr_f32,
        ConstSpec::Data(vec![
            1.0f32.to_bits() as u64,
            2.0f32.to_bits() as u64,
            3.0f32.to_bits() as u64,
            4.0f32.to_bits() as u64,
        ]),
    );
    let _ = m.add_const(
        arr_f16,
        ConstSpec::Data(vec![0x3C00, 0x4000, 0x4200, 0x4400]),
    );
    let _ = m.add_const(arr_i1, ConstSpec::Data(vec![1, 0, 1, 0]));
    let _ = m.add_const(arr_i8, ConstSpec::Data(vec![1, 2, 3, 255]));
    let _ = m.add_const(arr_i16, ConstSpec::Data(vec![10, 20, 30, 65535]));
    let _ = m.add_const(arr_i32, ConstSpec::Data(vec![100, 200, 300, 400]));
    let _ = m.add_const(
        arr_i64,
        ConstSpec::Data(vec![
            0x1_0000_0001,
            0x2_0000_0002,
            0x3_0000_0003,
            0x4_0000_0004,
        ]),
    );
    // ord 7
    let _ = m.add_const(arr_f32, ConstSpec::Null);
    // ord 8, 9, 10 (2D aggregate)
    let r0 = m.add_const(arr_i32, ConstSpec::Data(vec![1, 2, 3, 4]));
    let r1 = m.add_const(arr_i32, ConstSpec::Data(vec![5, 6, 7, 8]));
    let _ = m.add_const(arr_2d, ConstSpec::Aggregate(vec![r0, r1]));

    let c_0 = m.add_const(i32_ty, ConstSpec::Int(0));
    let c_1 = m.add_const(i32_ty, ConstSpec::Int(1));
    let c_2 = m.add_const(i32_ty, ConstSpec::Int(2));
    let c_f = m.add_const(f32_ty, ConstSpec::Float(9.5f32.to_bits()));
    let c_i64 = m.add_const_i64(i64_ty, 0xAAAA_BBBB_CCCC_DDDDu64 as i64);
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);

    let mut mb = m.begin_body(main, 1);
    let pf = mb.gep(arr_f32, gv_f32, &[c_0, c_1]);
    let vf = mb.load(pf, f32_ty);
    mb.store(pf, vf);

    let ph = mb.gep(arr_f16, gv_f16, &[c_0, c_2]);
    let vh = mb.load(ph, f16_ty);
    mb.store(ph, vh);

    let pb = mb.gep(arr_i1, gv_i1, &[c_0, c_0]);
    let vb = mb.load(pb, i1_ty);
    mb.store(pb, vb);

    let p8 = mb.gep(arr_i8, gv_i8, &[c_0, c_1]);
    let v8 = mb.load(p8, i8_ty);
    mb.store(p8, v8);

    let p16 = mb.gep(arr_i16, gv_i16, &[c_0, c_2]);
    let v16 = mb.load(p16, i16_ty);
    mb.store(p16, v16);

    let p32 = mb.gep(arr_i32, gv_i32, &[c_0, c_1]);
    let v32 = mb.load(p32, i32_ty);
    mb.store(p32, v32);

    let p64 = mb.gep(arr_i64, gv_i64, &[c_0, c_1]);
    let _v64 = mb.load(p64, i64_ty);
    mb.store(p64, c_i64);

    let pn = mb.gep(arr_f32, gv_null, &[c_0, c_0]);
    mb.store(pn, c_f);
    let _vn = mb.load(pn, f32_ty);

    // 2D access via single 3-index GEP [0, 1, 2]
    let p2d_direct = mb.gep(arr_2d, gv_2d, &[c_0, c_1, c_2]);
    let v2d_d = mb.load(p2d_direct, i32_ty);
    mb.store(p2d_direct, v2d_d);

    // 2D access via chained 2-index GEPs
    let prow = mb.gep(arr_2d, gv_2d, &[c_0, c_0]);
    let pcol = mb.gep(arr_i32, prow, &[c_0, c_1]);
    let v2d_c = mb.load(pcol, i32_ty);
    mb.store(pcol, v2d_c);

    mb.ret_void();
    m.attach(main, mb);

    let dxbc = m.finish_compute();
    let _ = compile_priv_ok(&dxbc, None);
    assert_audit_clean(&dxbc, "private_global_arrays_1d_and_2d_and_narrow");
}

#[test]
fn private_global_chained_geps_and_ce_gep() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let arr_i64 = m.ty_array(i64_ty, 4);
    let ptr_arr_i64 = m.ty_ptr(arr_i64);
    let void_fn = m.ty_fn(void_ty, &[]);

    let gv_arr = m.add_global_var(arr_i64, 0x2, Some(0));
    let gv_scalar = m.add_global_var(i64_ty, 0x2, None);
    let main = m.add_function(void_fn, false, Some("main"));
    let _init = m.add_const(arr_i64, ConstSpec::Data(vec![10, 20, 30, 40]));
    let c_0 = m.add_const(i32_ty, ConstSpec::Int(0));
    let c_1 = m.add_const(i32_ty, ConstSpec::Int(1));
    let c_2 = m.add_const(i32_ty, ConstSpec::Int(2));
    let ptr_i64 = m.ty_ptr(i64_ty);
    let c_ce_gep = m.add_const(
        ptr_i64,
        ConstSpec::CeGep {
            ptr_ty: ptr_arr_i64,
            ptr: gv_arr,
            indices: vec![(i32_ty, c_0), (i32_ty, c_2)],
        },
    );
    let c_val = m.add_const_i64(i64_ty, 99);
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);

    let mut mb = m.begin_body(main, 1);
    // CeGep load + mutable store on addrspace(0) i64 array
    let v_ce = mb.load(c_ce_gep, i64_ty);
    mb.store(c_ce_gep, v_ce);

    // Chained [0] identity GEP on private scalar i64 global
    let s1 = mb.gep(i64_ty, gv_scalar, &[c_0]);
    let s2 = mb.gep(i64_ty, s1, &[c_0]);
    mb.store(s2, c_val);
    let _vs = mb.load(s2, i64_ty);

    // Chained [0] identity GEP on private array element i64
    let e0 = mb.gep(arr_i64, gv_arr, &[c_0, c_1]);
    let e1 = mb.gep(i64_ty, e0, &[c_0]);
    mb.store(e1, c_val);
    let _ve = mb.load(e1, i64_ty);

    // Chained [0] identity GEP on alloca i64 (Pullfrog PR #234 note #2)
    let a = mb.alloca(i64_ty, i32_ty, c_1);
    let a1 = mb.gep(i64_ty, a, &[c_0]);
    let a2 = mb.gep(i64_ty, a1, &[c_0]);
    mb.store(a2, c_val);
    let _va = mb.load(a2, i64_ty);

    mb.ret_void();
    m.attach(main, mb);

    let dxbc = m.finish_compute();
    let _ = compile_priv_ok(&dxbc, None);
    assert_audit_clean(&dxbc, "private_global_chained_geps_and_ce_gep");
}

#[test]
fn private_global_refusals_and_audit_sync() {
    let has_key = |dxbc: &[u8], key: &str| {
        audit_dxbc_summary(dxbc)
            .unsupported_insts
            .iter()
            .any(|k| k.key == key)
    };

    // 1. Store to readonly (is_constant = 1) addrspace(0) scalar global
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let void_fn = m.ty_fn(void_ty, &[]);
        let gv = m.add_global_var(i32_ty, 0x3, Some(0)); // is_constant | explicit_ty
        let main = m.add_function(void_fn, false, Some("main"));
        let c = m.add_const(i32_ty, ConstSpec::Int(5));
        let mut mb = m.begin_body(main, 1);
        mb.store(gv, c);
        mb.ret_void();
        m.attach(main, mb);
        let dxbc = m.finish_compute();
        let err = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "store to read-only global pointer in DXIL");
        assert!(has_key(&dxbc, "store_readonly_private_global"));
    }

    // 2. Load from uninitialized readonly addrspace(0) global
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let f32_ty = m.ty_f32();
        let void_fn = m.ty_fn(void_ty, &[]);
        let gv = m.add_global_var(f32_ty, 0x3, None);
        let main = m.add_function(void_fn, false, Some("main"));
        let mut mb = m.begin_body(main, 1);
        let _ = mb.load(gv, f32_ty);
        mb.ret_void();
        m.attach(main, mb);
        let dxbc = m.finish_compute();
        let err = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "load from uninitialized global in DXIL");
        assert!(has_key(&dxbc, "load_unsupported_addrspace"));
    }

    // 3. Store to addrspace(5) global
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let void_fn = m.ty_fn(void_ty, &[]);
        let gv = m.add_global_var(i32_ty, (5 << 2) | 0x2, None);
        let main = m.add_function(void_fn, false, Some("main"));
        let c = m.add_const(i32_ty, ConstSpec::Int(5));
        let mut mb = m.begin_body(main, 1);
        mb.store(gv, c);
        mb.ret_void();
        m.attach(main, mb);
        let dxbc = m.finish_compute();
        let err = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(
            err,
            "only addrspace(0) private and addrspace(3) TGSM stores are supported in DXIL",
        );
        assert!(has_key(&dxbc, "store_non_tgsm_global"));
    }

    // 4. Direct un-GEP'd load from private [4 x i64] array
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i64_ty = m.ty_i64();
        let arr = m.ty_array(i64_ty, 4);
        let void_fn = m.ty_fn(void_ty, &[]);
        let gv = m.add_global_var(arr, 0x2, None);
        let main = m.add_function(void_fn, false, Some("main"));
        let mut mb = m.begin_body(main, 1);
        let _ = mb.load(gv, i64_ty);
        mb.ret_void();
        m.attach(main, mb);
        let dxbc = m.finish_compute();
        let err = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported aggregate load from global array in DXIL");
        assert!(has_key(&dxbc, "load_i64"));
        assert!(has_key(&dxbc, "load_unsupported_type"));
    }

    // 5. Direct un-GEP'd load/store on TGSM [4 x i64] array (Pullfrog PR #234 note #1)
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i64_ty = m.ty_i64();
        let arr = m.ty_array(i64_ty, 4);
        let void_fn = m.ty_fn(void_ty, &[]);
        let gv = m.add_global_var(arr, (3 << 2) | 0x2, None);
        let main = m.add_function(void_fn, false, Some("main"));
        let c = m.add_const_i64(i64_ty, 7);
        let mut mb = m.begin_body(main, 1);
        let _ = mb.load(gv, i64_ty);
        mb.store(gv, c);
        mb.ret_void();
        m.attach(main, mb);
        let dxbc = m.finish_compute();
        let err = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported aggregate load from TGSM array in DXIL");
        assert!(has_key(&dxbc, "load_i64"));
        assert!(has_key(&dxbc, "store_i64"));
        assert!(has_key(&dxbc, "load_unsupported_type"));
        assert!(has_key(&dxbc, "store_unsupported_type"));
    }

    // 6. Direct un-GEP'd load/store on alloca [4 x i64] array (Pullfrog PR #234 note #1)
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let i64_ty = m.ty_i64();
        let arr = m.ty_array(i64_ty, 4);
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let c_1 = m.add_const(i32_ty, ConstSpec::Int(1));
        let c_7 = m.add_const_i64(i64_ty, 7);
        let mut mb = m.begin_body(main, 1);
        let a = mb.alloca(arr, i32_ty, c_1);
        let _ = mb.load(a, i64_ty);
        mb.store(a, c_7);
        mb.ret_void();
        m.attach(main, mb);
        let dxbc = m.finish_compute();
        let err = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported aggregate load from alloca in DXIL");
        assert!(has_key(&dxbc, "load_i64"));
        assert!(has_key(&dxbc, "store_i64"));
        assert!(has_key(&dxbc, "load_aggregate_from_alloca"));
        assert!(has_key(&dxbc, "store_aggregate_to_alloca"));
    }

    // 7. Unsupported aggregate (struct) private global load & store
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let f32_ty = m.ty_f32();
        let st = m.ty_struct(vec![f32_ty, f32_ty]);
        let void_fn = m.ty_fn(void_ty, &[]);
        let gv = m.add_global_var(st, 0x2, None);
        let main = m.add_function(void_fn, false, Some("main"));
        let c = m.add_const(st, ConstSpec::Null);
        let mut mb = m.begin_body(main, 1);
        let _ = mb.load(gv, st);
        mb.store(gv, c);
        mb.ret_void();
        m.attach(main, mb);
        let dxbc = m.finish_compute();
        let err = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported private global load type in DXIL");
        assert!(has_key(&dxbc, "load_unsupported_type"));
        assert!(has_key(&dxbc, "store_unsupported_type"));
    }

    // 8. Partial GEP depth load on 2D [2 x [4 x i32]] private global
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let row = m.ty_array(i32_ty, 4);
        let mat = m.ty_array(row, 2);
        let void_fn = m.ty_fn(void_ty, &[]);
        let gv = m.add_global_var(mat, 0x2, None);
        let main = m.add_function(void_fn, false, Some("main"));
        let c_0 = m.add_const(i32_ty, ConstSpec::Int(0));
        let mut mb = m.begin_body(main, 1);
        let prow = mb.gep(mat, gv, &[c_0, c_0]);
        let _ = mb.load(prow, i32_ty);
        mb.ret_void();
        m.attach(main, mb);
        let dxbc = m.finish_compute();
        let err = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None).unwrap_err();
        expect_unsupported(err, "unsupported aggregate load from global array in DXIL");
        assert!(has_key(&dxbc, "load_unsupported_type"));
    }
}

#[test]
fn private_global_data_narrow_sign_extension_and_length_mismatch() {
    // Verify CST_CODE_DATA i8/i16 elements sign-extend identically to CST_CODE_INTEGER.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i8_ty = m.ty_i8();
    let i16_ty = m.ty_i16();
    let i32_ty = m.ty_i32();
    let arr_i8 = m.ty_array(i8_ty, 4);
    let arr_i16 = m.ty_array(i16_ty, 4);
    let void_fn = m.ty_fn(void_ty, &[]);

    let gv_i8 = m.add_global_var(arr_i8, 0x2, Some(0));
    let gv_i16 = m.add_global_var(arr_i16, 0x2, Some(1));
    let main = m.add_function(void_fn, false, Some("main"));
    let _ = m.add_const(arr_i8, ConstSpec::Data(vec![0xFF, 0x80, 0x07, 0x7F]));
    let _ = m.add_const(
        arr_i16,
        ConstSpec::Data(vec![0xFFFF, 0x8000, 0x002A, 0x7FFF]),
    );
    let c_0 = m.add_const(i32_ty, ConstSpec::Int(0));
    let c_1 = m.add_const(i32_ty, ConstSpec::Int(1));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);

    let mut mb = m.begin_body(main, 1);
    let p8 = mb.gep(arr_i8, gv_i8, &[c_0, c_1]);
    let _ = mb.load(p8, i8_ty);
    let p16 = mb.gep(arr_i16, gv_i16, &[c_0, c_1]);
    let _ = mb.load(p16, i16_ty);
    mb.ret_void();
    m.attach(main, mb);

    let dxbc = m.finish_compute();
    let spv = compile_priv_ok(&dxbc, None);
    assert_audit_clean(&dxbc, "private_global_data_narrow_sign_extension");

    // Collect signed i32 OpConstant values from the emitted SPIR-V.
    let i32_ty_ids: std::collections::HashSet<u32> = iter_spv(&spv)
        .into_iter()
        .filter(|i| i.op == OP_TYPE_INT && i.ops.get(1) == Some(&32) && i.ops.get(2) == Some(&1))
        .map(|i| i.ops[0])
        .collect();
    let i32_consts: std::collections::HashSet<i32> = iter_spv(&spv)
        .into_iter()
        .filter(|i| i.op == OP_CONSTANT && i32_ty_ids.contains(&i.ops[0]))
        .map(|i| i.ops[2] as i32)
        .collect();
    for expected in [-1i32, -128, 7, 127, -32768, 42, 32767] {
        assert!(
            i32_consts.contains(&expected),
            "expected sign-extended OpConstant {expected}, got {i32_consts:?}"
        );
    }
    for unexpected_zext in [255i32, 128, 65535, 32768] {
        assert!(
            !i32_consts.contains(&unexpected_zext),
            "unexpected zero-extended OpConstant {unexpected_zext} in {i32_consts:?}"
        );
    }

    // Crafted huge array count with short CST_CODE_DATA must fail before allocating `count`.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let huge_arr = m.ty_array(i32_ty, 1_000_000_000);
        let void_fn = m.ty_fn(void_ty, &[]);
        let gv = m.add_global_var(huge_arr, 0x2, Some(0));
        let main = m.add_function(void_fn, false, Some("main"));
        let _ = m.add_const(huge_arr, ConstSpec::Data(vec![1, 2]));
        let c_0 = m.add_const(i32_ty, ConstSpec::Int(0));
        let mut mb = m.begin_body(main, 1);
        let p = mb.gep(huge_arr, gv, &[c_0, c_0]);
        let _ = mb.load(p, i32_ty);
        mb.ret_void();
        m.attach(main, mb);
        let err =
            compile_dxil_to_spirv(&m.finish_compute(), ShaderStage::Compute, None).unwrap_err();
        expect_malformed(err, "global array initializer length mismatch");
    }
}

#[test]
#[ignore = "requires live Vulkan 1.3 GPU"]
fn private_globals_vk_e2e() {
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
        D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_SHADER_BYTECODE,
    };

    unsafe fn com_release(ptr: *mut c_void) {
        let vt = unsafe { &*(*(ptr as *const *const IUnknownVtbl)) };
        unsafe { (vt.release)(ptr) };
    }

    const LANES: usize = 64;
    const SLOTS_PER_LANE: usize = 16;
    const UAV_BYTES: u64 = (LANES * SLOTS_PER_LANE * 4) as u64;

    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let f32_ty = m.ty_f32();
    let f16_ty = m.ty_f16();
    let i1_ty = m.ty_i1();
    let i8_ty = m.ty_i8();
    let i16_ty = m.ty_i16();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let ptr_i8 = m.ty_ptr(i8_ty);
    let handle_ty = m.ty_struct(vec![ptr_i8]);
    let arr_f32 = m.ty_array(f32_ty, 4);
    let arr_i8 = m.ty_array(i8_ty, 4);
    let arr_i16 = m.ty_array(i16_ty, 4);
    let arr_i32 = m.ty_array(i32_ty, 4);
    let arr_i64 = m.ty_array(i64_ty, 4);
    let arr_f16 = m.ty_array(f16_ty, 4);
    let arr_row = m.ty_array(i32_ty, 2);
    let arr_2d = m.ty_array(arr_row, 2);

    let void_fn = m.ty_fn(void_ty, &[]);
    let tid_fn = m.ty_fn(i32_ty, &[i32_ty, i32_ty]);
    let ch_fn = m.ty_fn(handle_ty, &[i32_ty, i8_ty, i32_ty, i1_ty]);
    let store_fn = m.ty_fn(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty,
        ],
    );

    // Globals (all mutable addrspace(0) with explicit type flag 0x2)
    let gv_sf = m.add_global_var(f32_ty, 0x2, Some(0));
    let gv_si = m.add_global_var(i32_ty, 0x2, Some(1));
    let gv_s64 = m.add_global_var(i64_ty, 0x2, Some(2));
    let gv_sb = m.add_global_var(i1_ty, 0x2, Some(3));
    let gv_af = m.add_global_var(arr_f32, 0x2, Some(4));
    let gv_ai = m.add_global_var(arr_i32, 0x2, Some(5));
    let gv_a64 = m.add_global_var(arr_i64, 0x2, Some(6));
    let gv_ah = m.add_global_var(arr_f16, 0x2, Some(7));
    let gv_2d = m.add_global_var(arr_2d, 0x2, Some(10));
    let gv_a8 = m.add_global_var(arr_i8, 0x2, Some(11));
    let gv_a16 = m.add_global_var(arr_i16, 0x2, Some(12));

    let main = m.add_function(void_fn, false, Some("main"));
    let decl_tid = m.add_function(tid_fn, true, Some("dx.op.threadId.i32"));
    let decl_ch = m.add_function(ch_fn, true, Some("dx.op.createHandle"));
    let decl_st = m.add_function(store_fn, true, Some("dx.op.rawBufferStore.i32"));

    // Initializers (ordinals 0..12)
    let _ = m.add_const(f32_ty, ConstSpec::Float(1.5f32.to_bits())); // 0
    let _ = m.add_const(i32_ty, ConstSpec::Int(100)); // 1
    let _ = m.add_const_i64(i64_ty, 0x0000_0001_0000_0010); // 2
    let _ = m.add_const(i1_ty, ConstSpec::Int(1)); // 3 (true)
    let _ = m.add_const(
        arr_f32,
        ConstSpec::Data(vec![
            1.0f32.to_bits() as u64,
            2.0f32.to_bits() as u64,
            3.0f32.to_bits() as u64,
            4.0f32.to_bits() as u64,
        ]),
    ); // 4
    let _ = m.add_const(arr_i32, ConstSpec::Data(vec![10, 20, 30, 40])); // 5
    let _ = m.add_const(
        arr_i64,
        ConstSpec::Data(vec![
            0x1_0000_0001,
            0x2_0000_0002,
            0x3_0000_0003,
            0x4_0000_0004,
        ]),
    ); // 6
    // [1.0h, 2.5h, -0.5h, 4.0h]
    let _ = m.add_const(
        arr_f16,
        ConstSpec::Data(vec![0x3C00, 0x4100, 0xB800, 0x4400]),
    ); // 7
    let r0 = m.add_const(arr_row, ConstSpec::Data(vec![7, 11])); // 8
    let r1 = m.add_const(arr_row, ConstSpec::Data(vec![13, 17])); // 9
    let _ = m.add_const(arr_2d, ConstSpec::Aggregate(vec![r0, r1])); // 10
    // [-1, -128, 7, 127] as i8 in CST_CODE_DATA
    let _ = m.add_const(arr_i8, ConstSpec::Data(vec![0xFF, 0x80, 0x07, 0x7F])); // 11
    // [-1, -32768, 42, 32767] as i16 in CST_CODE_DATA
    let _ = m.add_const(
        arr_i16,
        ConstSpec::Data(vec![0xFFFF, 0x8000, 0x002A, 0x7FFF]),
    ); // 12

    let c_op_tid = m.add_const(i32_ty, ConstSpec::Int(93));
    let c_op_ch = m.add_const(i32_ty, ConstSpec::Int(57));
    let c_op_st = m.add_const(i32_ty, ConstSpec::Int(140));
    let c_uav_class = m.add_const(i8_ty, ConstSpec::Int(1));
    let c_mask_1 = m.add_const(i8_ty, ConstSpec::Int(1));
    let c_0 = m.add_const(i32_ty, ConstSpec::Int(0));
    let c_1 = m.add_const(i32_ty, ConstSpec::Int(1));
    let c_3 = m.add_const(i32_ty, ConstSpec::Int(3));
    let c_32_64 = m.add_const_i64(i64_ty, 32);
    let c_false = m.add_const(i1_ty, ConstSpec::Int(0));
    let c_undef_i32 = m.add_const(i32_ty, ConstSpec::Undef);
    let c_stride_bytes = m.add_const(i32_ty, ConstSpec::Int((SLOTS_PER_LANE * 4) as i64));
    let c_quarter = m.add_const(f32_ty, ConstSpec::Float(0.25f32.to_bits()));
    let c_slot_offsets: Vec<usize> = (0..SLOTS_PER_LANE)
        .map(|s| m.add_const(i32_ty, ConstSpec::Int((s * 4) as i64)))
        .collect();

    m.set_resources_metadata(i32_ty, &[(1, "out_uav", 0, 0, 0, 1)]);
    m.set_entry_metadata(i32_ty, main.val_id, [LANES as u32, 1, 1]);

    let mut mb = m.begin_body(main, 1);
    let tid = mb
        .call(decl_tid.val_id, &[c_op_tid, c_0], true, None)
        .unwrap();
    let tid_f = mb.cast(tid, f32_ty, 5); // UIToFP
    let tid_64 = mb.cast(tid, i64_ty, 1); // ZExt
    let idx = mb.binop(tid, c_3, 10); // & 3
    let tid_p1 = mb.binop(tid, c_1, 0);
    let nbr = mb.binop(tid_p1, c_3, 10); // (tid + 1) & 3
    let row = mb.binop(tid, c_1, 10);
    let tid_shr1 = mb.binop(tid, c_1, 8);
    let col = mb.binop(tid_shr1, c_1, 10); // (tid >> 1) & 1
    let row_flip = mb.binop(row, c_1, 12); // row ^ 1
    let is_odd = mb.cmp(row, c_1, 32); // icmp eq (tid & 1), 1

    // Scalar f32: 1.5 + tid * 0.25
    let sf0 = mb.load(gv_sf, f32_ty);
    let sf_delta = mb.binop(tid_f, c_quarter, 2);
    let sf1 = mb.binop(sf0, sf_delta, 0);
    mb.store(gv_sf, sf1);
    let sf_ld = mb.load(gv_sf, f32_ty);
    let sf_out = mb.cast(sf_ld, i32_ty, 11);

    // Scalar i32: 100 + tid * 3
    let si0 = mb.load(gv_si, i32_ty);
    let si_delta = mb.binop(tid, c_3, 2);
    let si1 = mb.binop(si0, si_delta, 0);
    mb.store(gv_si, si1);
    let si_out = mb.load(gv_si, i32_ty);

    // Scalar i64: 0x1_0000_0010 + tid
    let s64_0 = mb.load(gv_s64, i64_ty);
    let s64_1 = mb.binop(s64_0, tid_64, 0);
    mb.store(gv_s64, s64_1);
    let s64_out = mb.load(gv_s64, i64_ty);
    let s64_lo = mb.cast(s64_out, i32_ty, 0);
    let s64_shr = mb.binop(s64_out, c_32_64, 8);
    let s64_hi = mb.cast(s64_shr, i32_ty, 0);

    // Scalar i1: init true; odd lanes flip to false
    let sb0 = mb.load(gv_sb, i1_ty);
    let sb1 = mb.select(is_odd, c_false, sb0);
    mb.store(gv_sb, sb1);
    let sb_ld = mb.load(gv_sb, i1_ty);
    let sb_out = mb.select(sb_ld, c_1, c_0);

    // 1D f32 array: mutate [idx], read [idx] and unmodified [nbr]
    let p_af = mb.gep(arr_f32, gv_af, &[c_0, idx]);
    let af0 = mb.load(p_af, f32_ty);
    let af1 = mb.binop(af0, tid_f, 0);
    mb.store(p_af, af1);
    let af_ld = mb.load(p_af, f32_ty);
    let af_out = mb.cast(af_ld, i32_ty, 11);
    let p_af_n = mb.gep(arr_f32, gv_af, &[c_0, nbr]);
    let af_n_ld = mb.load(p_af_n, f32_ty);
    let af_n_out = mb.cast(af_n_ld, i32_ty, 11);

    // 1D i32 array: mutate [idx], read [idx] and unmodified [nbr]
    let p_ai = mb.gep(arr_i32, gv_ai, &[c_0, idx]);
    let ai0 = mb.load(p_ai, i32_ty);
    let ai1 = mb.binop(ai0, tid, 0);
    mb.store(p_ai, ai1);
    let ai_out = mb.load(p_ai, i32_ty);
    let p_ai_n = mb.gep(arr_i32, gv_ai, &[c_0, nbr]);
    let ai_n_out = mb.load(p_ai_n, i32_ty);

    // 1D i64 array: mutate [idx], read [idx]
    let p_a64 = mb.gep(arr_i64, gv_a64, &[c_0, idx]);
    let a64_0 = mb.load(p_a64, i64_ty);
    let a64_1 = mb.binop(a64_0, tid_64, 0);
    mb.store(p_a64, a64_1);
    let a64_out = mb.load(p_a64, i64_ty);
    let a64_lo = mb.cast(a64_out, i32_ty, 0);
    let a64_shr = mb.binop(a64_out, c_32_64, 8);
    let a64_hi = mb.cast(a64_shr, i32_ty, 0);

    // 1D f16 array (widened): read [idx]
    let p_ah = mb.gep(arr_f16, gv_ah, &[c_0, idx]);
    let ah_ld = mb.load(p_ah, f16_ty);
    let ah_out = mb.cast(ah_ld, i32_ty, 11);

    // 2D i32 array via chained GEPs: mutate [row, col], read [row, col] and unmodified [row^1, col]
    let p_r = mb.gep(arr_2d, gv_2d, &[c_0, row]);
    let p_rc = mb.gep(arr_row, p_r, &[c_0, col]);
    let rc0 = mb.load(p_rc, i32_ty);
    let rc1 = mb.binop(rc0, tid, 0);
    mb.store(p_rc, rc1);
    let rc_out = mb.load(p_rc, i32_ty);
    let p_rf = mb.gep(arr_2d, gv_2d, &[c_0, row_flip]);
    let p_rfc = mb.gep(arr_row, p_rf, &[c_0, col]);
    let rfc_out = mb.load(p_rfc, i32_ty);

    // 1D i8/i16 arrays (sign-extended CST_CODE_DATA): read [idx]
    let p_a8 = mb.gep(arr_i8, gv_a8, &[c_0, idx]);
    let a8_out = mb.load(p_a8, i8_ty);
    let p_a16 = mb.gep(arr_i16, gv_a16, &[c_0, idx]);
    let a16_out = mb.load(p_a16, i16_ty);

    let handle = mb
        .call(
            decl_ch.val_id,
            &[c_op_ch, c_uav_class, c_0, c_false],
            true,
            None,
        )
        .unwrap();
    let base = mb.binop(tid, c_stride_bytes, 2);
    let outputs = [
        sf_out, si_out, s64_lo, s64_hi, sb_out, af_out, af_n_out, ai_out, ai_n_out, a64_lo, a64_hi,
        ah_out, rc_out, rfc_out, a8_out, a16_out,
    ];
    for (slot, &val) in outputs.iter().enumerate() {
        let off = mb.binop(base, c_slot_offsets[slot], 0);
        mb.call(
            decl_st.val_id,
            &[
                c_op_st,
                handle,
                off,
                c_undef_i32,
                val,
                c_undef_i32,
                c_undef_i32,
                c_undef_i32,
                c_mask_1,
            ],
            false,
            None,
        );
    }
    mb.ret_void();
    m.attach(main, mb);

    let cs_dxbc = m.finish_compute();
    let mut nyrs_meta = NyrsRootSignature::default();
    nyrs_meta.parameters.push(RootParamMeta::Uav {
        shader_register: 0,
        register_space: 0,
    });
    let _ = compile_priv_ok(&cs_dxbc, Some(&nyrs_meta));

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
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

        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);
        let mut uav_ptr: *mut c_void = std::ptr::null_mut();
        let mut rb_ptr: *mut c_void = std::ptr::null_mut();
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
        (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, 0, uav_va);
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
        let got = std::slice::from_raw_parts(mapped as *const u32, LANES * SLOTS_PER_LANE);

        let init_af = [1.0f32, 2.0f32, 3.0f32, 4.0f32];
        let init_ai = [10u32, 20, 30, 40];
        let init_a64 = [
            0x1_0000_0001u64,
            0x2_0000_0002u64,
            0x3_0000_0003u64,
            0x4_0000_0004u64,
        ];
        let init_ah = [1.0f32, 2.5f32, -0.5f32, 4.0f32];
        let init_2d = [[7u32, 11], [13, 17]];
        let init_a8 = [-1i32 as u32, -128i32 as u32, 7, 127];
        let init_a16 = [-1i32 as u32, -32768i32 as u32, 42, 32767];

        for lane in 0..LANES {
            let tid = lane as u32;
            let idx = (tid & 3) as usize;
            let nbr = ((tid + 1) & 3) as usize;
            let row = (tid & 1) as usize;
            let col = ((tid >> 1) & 1) as usize;
            let s64 = 0x0000_0001_0000_0010u64.wrapping_add(u64::from(tid));
            let a64 = init_a64[idx].wrapping_add(u64::from(tid));
            let exp: [u32; SLOTS_PER_LANE] = [
                (1.5f32 + (tid as f32) * 0.25f32).to_bits(),
                100u32.wrapping_add(tid * 3),
                s64 as u32,
                (s64 >> 32) as u32,
                if (tid & 1) == 0 { 1 } else { 0 },
                (init_af[idx] + (tid as f32)).to_bits(),
                init_af[nbr].to_bits(),
                init_ai[idx].wrapping_add(tid),
                init_ai[nbr],
                a64 as u32,
                (a64 >> 32) as u32,
                init_ah[idx].to_bits(),
                init_2d[row][col].wrapping_add(tid),
                init_2d[row ^ 1][col],
                init_a8[idx],
                init_a16[idx],
            ];
            for slot in 0..SLOTS_PER_LANE {
                assert_eq!(
                    got[lane * SLOTS_PER_LANE + slot],
                    exp[slot],
                    "lane {lane} slot {slot}: got {:#010x}, exp {:#010x}",
                    got[lane * SLOTS_PER_LANE + slot],
                    exp[slot]
                );
            }
        }
        (rb_vt.unmap)(rb_ptr, 0, std::ptr::null());

        for p in [
            pso_ptr, rs_ptr, rb_ptr, uav_ptr, fence_ptr, cl_ptr, alloc_ptr, queue_ptr,
        ] {
            com_release(p);
        }
    }

    assert_eq!(
        validation_errors() - baseline,
        0,
        "expected 0 Vulkan validation errors"
    );
}
