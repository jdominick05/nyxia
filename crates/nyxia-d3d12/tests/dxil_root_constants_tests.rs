#![allow(dead_code)]

//! Clean-room synthetic LLVM 3.7 bitcode tests for lowering DXIL
//! `dx.op.cbufferLoadLegacy` from `RootParamMeta::Constants` push constants.
//!
//! Covers:
//! - Multi-row `.i32` and `.f32` constant-index loads with exact push-constant offsets
//! - Non-multiple-of-4 tail zero-fill and OOB row zero-fill with zero OOB accesses
//! - `dword_count == 0` for both constant and dynamic `regIndex`
//! - Dynamic (non-constant SSA) `regIndex` via `OpIEqual` + `OpSelect`
//! - Multi-space CBV disambiguation (`createHandle` and `createHandleFromBinding`)
//!   and mixed `Constants` / `Cbv` / `Table` alignment boundaries
//! - `.i64` loads packed as `uvec2` (zero `Int64` capability), tail-zero half,
//!   fail-closed `UnsupportedDxil` for `.f64`/`.i16`/`.f16`, and `Unsupported` for
//!   unmapped register spaces
//! - End-to-end Vulkan 1.3 compute dispatch with validation enabled (`#[ignore]`)
//!
//! All bitcode is hand-built in pure Rust from public LLVM 3.7 / DXIL / SPIR-V 1.6
//! specifications. No external compiler, fixture bytes, or title data is used.

use std::collections::HashMap;
use std::io::Write;
use std::process::{Command, Stdio};

use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::pipeline::{ShaderStage, TableRange};
use nyxia_d3d12::dxbc::{DXBC_MAGIC, compile_dxbc_to_spirv_with_root};
use nyxia_d3d12::dxil::{DXIL_MAGIC, LLVM_BITCODE_MAGIC};
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::shader::{SPIRV_MAGIC, ShaderBridgeError};

// DXIL opcodes.
const DXOP_CREATE_HANDLE: u32 = 57;
const DXOP_CBUFFER_LOAD_LEGACY: u32 = 59;
const DXOP_THREAD_ID: u32 = 93;
const DXOP_RAW_BUFFER_LOAD: u32 = 139;
const DXOP_RAW_BUFFER_STORE: u32 = 140;
const DXOP_CREATE_HANDLE_FROM_BINDING: u32 = 217;

// LLVM 3.7 binary / cast bitcode opcodes used by synthetic shaders.
const BINOP_LSHR: u64 = 8;
const CAST_TRUNC: u64 = 0;
const CAST_BITCAST: u64 = 11;

// SPIR-V opcodes & constants used in assertions.
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_POINTER: u16 = 32;
const OP_CONSTANT: u16 = 43;
const OP_VARIABLE: u16 = 59;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_BITCAST: u16 = 124;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 170;

const CAP_INT64: u32 = 11;
const SC_PUSH_CONSTANT: u32 = 9;
const DEC_OFFSET: u32 = 35;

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
    Struct(Vec<usize>),
    Function {
        vararg: bool,
        ret: usize,
        params: Vec<usize>,
    },
}

#[derive(Clone, Debug)]
enum ConstSpec {
    Undef,
    Int(i64),
    Aggregate(Vec<usize>),
}

#[derive(Clone, Debug)]
struct FuncDecl {
    ty_id: usize,
    is_proto: bool,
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
    nv: usize,
    blocks: usize,
    local_consts: Vec<(usize, ConstSpec)>,
    records: Vec<(u64, Vec<u64>)>,
}

impl FunctionBody {
    fn new(base_val: usize, param_count: usize, blocks: usize) -> Self {
        Self {
            nv: base_val + param_count,
            blocks,
            local_consts: Vec::new(),
            records: Vec::new(),
        }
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
        let id = self.nv;
        self.nv += 1;
        self.records.push((2, ops));
        id
    }

    fn cast(&mut self, val: usize, ty: usize, opcode: u64) -> usize {
        let ops = vec![self.rel(val), ty as u64, opcode];
        let id = self.nv;
        self.nv += 1;
        self.records.push((3, ops));
        id
    }

    fn extractval(&mut self, agg: usize, index: usize) -> usize {
        let ops = vec![self.rel(agg), index as u64];
        let id = self.nv;
        self.nv += 1;
        self.records.push((26, ops));
        id
    }

    fn ret_void(&mut self) {
        self.records.push((10, Vec::new()));
    }
}

struct ModuleBuilder {
    types: Vec<TypeSpec>,
    funcs: Vec<FuncDecl>,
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
            funcs: Vec::new(),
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
        self.funcs.push(FuncDecl { ty_id, is_proto });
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
    /// Class: 0 = SRV, 1 = UAV, 2 = CBV, 3 = Sampler.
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

        for func in &self.funcs {
            bw.unabbrev(
                8,
                &[func.ty_id as u64, 0, u64::from(u8::from(func.is_proto)), 0],
            );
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
        ConstSpec::Undef => bw.unabbrev(3, &[]),
        ConstSpec::Int(v) => bw.unabbrev(4, &[encode_sign_rotated(*v)]),
        ConstSpec::Aggregate(ids) => {
            let ops: Vec<u64> = ids.iter().map(|&id| id as u64).collect();
            bw.unabbrev(7, &ops);
        }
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

fn assert_valid_no_int64(words: &[u32]) {
    for inst in iter_spv(words) {
        if inst.op == OP_CAPABILITY && inst.ops.first() == Some(&CAP_INT64) {
            panic!("SPIR-V must not declare OpCapability Int64");
        }
    }
    validate_with_spirv_val(words);
}

fn push_constant_var_and_struct(words: &[u32]) -> (u32, u32) {
    let mut ptr_pointee = HashMap::new();
    let mut pc_var = None;
    for inst in iter_spv(words) {
        if inst.op == OP_TYPE_POINTER && inst.ops.len() == 3 {
            ptr_pointee.insert(inst.ops[0], (inst.ops[1], inst.ops[2]));
        } else if inst.op == OP_VARIABLE && inst.ops.len() >= 3 && inst.ops[2] == SC_PUSH_CONSTANT {
            pc_var = Some((inst.ops[1], inst.ops[0]));
        }
    }
    let (var_id, ptr_ty) = pc_var.expect("PushConstant OpVariable not found");
    let (sc, struct_ty) = *ptr_pointee
        .get(&ptr_ty)
        .expect("PushConstant pointer type not found");
    assert_eq!(sc, SC_PUSH_CONSTANT);
    (var_id, struct_ty)
}

fn push_constant_member_offsets(words: &[u32]) -> Vec<u32> {
    let (_, struct_ty) = push_constant_var_and_struct(words);
    let mut pairs = Vec::new();
    for inst in iter_spv(words) {
        if inst.op == OP_MEMBER_DECORATE
            && inst.ops.len() == 4
            && inst.ops[0] == struct_ty
            && inst.ops[2] == DEC_OFFSET
        {
            pairs.push((inst.ops[1], inst.ops[3]));
        }
    }
    pairs.sort_by_key(|&(idx, _)| idx);
    pairs.into_iter().map(|(_, off)| off).collect()
}

fn push_constant_access_members(words: &[u32]) -> Vec<u32> {
    let (var_pc, _) = push_constant_var_and_struct(words);
    let mut int_widths = HashMap::new();
    let mut u32_consts = HashMap::new();
    for inst in iter_spv(words) {
        if inst.op == OP_TYPE_INT && inst.ops.len() == 3 {
            int_widths.insert(inst.ops[0], inst.ops[1]);
        } else if inst.op == OP_CONSTANT
            && inst.ops.len() == 3
            && int_widths.get(&inst.ops[0]) == Some(&32)
        {
            u32_consts.insert(inst.ops[1], inst.ops[2]);
        }
    }
    let mut members = Vec::new();
    for inst in iter_spv(words) {
        if inst.op == OP_ACCESS_CHAIN && inst.ops.len() >= 4 && inst.ops[2] == var_pc {
            let m = *u32_consts
                .get(&inst.ops[3])
                .expect("PushConstant OpAccessChain index must be u32 OpConstant");
            members.push(m);
        }
    }
    members
}

fn count_op(words: &[u32], opcode: u16) -> usize {
    iter_spv(words)
        .into_iter()
        .filter(|i| i.op == opcode)
        .count()
}

fn compile_compute(
    dxbc: &[u8],
    root_sig: Option<&NyrsRootSignature>,
) -> Result<Vec<u32>, ShaderBridgeError> {
    compile_dxbc_to_spirv_with_root(dxbc, ShaderStage::Compute, root_sig)
}

// ---------------------------------------------------------------------------
// Shared DXIL shader-building types
// ---------------------------------------------------------------------------

struct CommonTypes {
    ty_void: usize,
    ty_i1: usize,
    ty_i8: usize,
    ty_i32: usize,
    ty_i64: usize,
    ty_f32: usize,
    ty_handle: usize,
    ty_cb_i32: usize,
    ty_cb_f32: usize,
    ty_cb_i64: usize,
    ty_res_ret_i32: usize,
    ty_bind_props: usize,
    fn_main: FuncHandle,
    fn_create_handle: FuncHandle,
    fn_create_from_binding: FuncHandle,
    fn_cb_i32: FuncHandle,
    fn_cb_f32: FuncHandle,
    fn_cb_i64: FuncHandle,
    fn_raw_load_i32: FuncHandle,
    fn_raw_store_i32: FuncHandle,
    fn_tid: FuncHandle,
}

fn init_common_module(m: &mut ModuleBuilder) -> CommonTypes {
    let ty_void = m.ty_void();
    let ty_i1 = m.ty_i1();
    let ty_i8 = m.ty_i8();
    let ty_i32 = m.ty_i32();
    let ty_i64 = m.ty_i64();
    let ty_f32 = m.ty_f32();
    let ty_handle = m.ty_opaque();
    let ty_cb_i32 = m.ty_struct(vec![ty_i32, ty_i32, ty_i32, ty_i32]);
    let ty_cb_f32 = m.ty_struct(vec![ty_f32, ty_f32, ty_f32, ty_f32]);
    let ty_cb_i64 = m.ty_struct(vec![ty_i64, ty_i64]);
    let ty_res_ret_i32 = m.ty_struct(vec![ty_i32, ty_i32, ty_i32, ty_i32, ty_i32]);
    let ty_bind_props = m.ty_struct(vec![ty_i32, ty_i32, ty_i32, ty_i32]);

    let ty_fn_main = m.ty_fn(ty_void, &[]);
    let ty_fn_ch = m.ty_fn(ty_handle, &[ty_i32, ty_i8, ty_i32, ty_i32, ty_i1]);
    let ty_fn_chfb = m.ty_fn(ty_handle, &[ty_i32, ty_bind_props, ty_i32, ty_i1]);
    let ty_fn_cb_i32 = m.ty_fn(ty_cb_i32, &[ty_i32, ty_handle, ty_i32]);
    let ty_fn_cb_f32 = m.ty_fn(ty_cb_f32, &[ty_i32, ty_handle, ty_i32]);
    let ty_fn_cb_i64 = m.ty_fn(ty_cb_i64, &[ty_i32, ty_handle, ty_i32]);
    let ty_fn_raw_load = m.ty_fn(
        ty_res_ret_i32,
        &[ty_i32, ty_handle, ty_i32, ty_i32, ty_i8, ty_i32],
    );
    let ty_fn_raw_store = m.ty_fn(
        ty_void,
        &[
            ty_i32, ty_handle, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i8, ty_i32,
        ],
    );
    let ty_fn_tid = m.ty_fn(ty_i32, &[ty_i32, ty_i32]);

    let fn_main = m.add_function(ty_fn_main, false, Some("main"));
    let fn_create_handle = m.add_function(ty_fn_ch, true, Some("dx.op.createHandle"));
    let fn_create_from_binding =
        m.add_function(ty_fn_chfb, true, Some("dx.op.createHandleFromBinding"));
    let fn_cb_i32 = m.add_function(ty_fn_cb_i32, true, Some("dx.op.cbufferLoadLegacy.i32"));
    let fn_cb_f32 = m.add_function(ty_fn_cb_f32, true, Some("dx.op.cbufferLoadLegacy.f32"));
    let fn_cb_i64 = m.add_function(ty_fn_cb_i64, true, Some("dx.op.cbufferLoadLegacy.i64"));
    let fn_raw_load_i32 = m.add_function(ty_fn_raw_load, true, Some("dx.op.rawBufferLoad.i32"));
    let fn_raw_store_i32 = m.add_function(ty_fn_raw_store, true, Some("dx.op.rawBufferStore.i32"));
    let fn_tid = m.add_function(ty_fn_tid, true, Some("dx.op.threadId.i32"));

    CommonTypes {
        ty_void,
        ty_i1,
        ty_i8,
        ty_i32,
        ty_i64,
        ty_f32,
        ty_handle,
        ty_cb_i32,
        ty_cb_f32,
        ty_cb_i64,
        ty_res_ret_i32,
        ty_bind_props,
        fn_main,
        fn_create_handle,
        fn_create_from_binding,
        fn_cb_i32,
        fn_cb_f32,
        fn_cb_i64,
        fn_raw_load_i32,
        fn_raw_store_i32,
        fn_tid,
    }
}

fn extract4_i32(b: &mut FunctionBody, cb: usize) -> [usize; 4] {
    [
        b.extractval(cb, 0),
        b.extractval(cb, 1),
        b.extractval(cb, 2),
        b.extractval(cb, 3),
    ]
}

fn extract4_f32_bits(b: &mut FunctionBody, cb: usize, ty_i32: usize) -> [usize; 4] {
    let raw = extract4_i32(b, cb);
    [
        b.cast(raw[0], ty_i32, CAST_BITCAST),
        b.cast(raw[1], ty_i32, CAST_BITCAST),
        b.cast(raw[2], ty_i32, CAST_BITCAST),
        b.cast(raw[3], ty_i32, CAST_BITCAST),
    ]
}

#[allow(clippy::too_many_arguments)]
fn emit_raw_store_vec4(
    b: &mut FunctionBody,
    c: &CommonTypes,
    uav_h: usize,
    op_store: usize,
    byte_off: usize,
    undef_i32: usize,
    mask_15: usize,
    align_4: usize,
    vals: [usize; 4],
) {
    b.call(
        c.fn_raw_store_i32.val_id,
        &[
            op_store, uav_h, byte_off, undef_i32, vals[0], vals[1], vals[2], vals[3], mask_15,
            align_4,
        ],
        false,
        None,
    );
}

// ---------------------------------------------------------------------------
// Test 1: multi-row .i32 and .f32 constant loads + exact push-constant offsets
// ---------------------------------------------------------------------------

#[test]
fn root_constants_multi_row_i32_and_f32_spirv() {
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
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 16,
            },
        ],
        static_samplers: Vec::new(),
    };

    let mut m = ModuleBuilder::new();
    let c = init_common_module(&mut m);
    m.set_resources_metadata(
        c.ty_i32,
        &[
            (0, "t0", 0, 0, 0, 1, 11),
            (1, "u0", 0, 0, 0, 1, 11),
            (2, "b0", 0, 0, 0, 1, 13),
        ],
    );
    m.set_entry_metadata(c.ty_i32, c.fn_main.val_id, [1, 1, 1]);

    let mut b = m.begin_body(c.fn_main, 1);
    let op_ch = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let op_cb = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_CBUFFER_LOAD_LEGACY as i64));
    let op_store = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
    let cls_uav = b.local_const(c.ty_i8, ConstSpec::Int(1));
    let cls_cbv = b.local_const(c.ty_i8, ConstSpec::Int(2));
    let i32_0 = b.local_const(c.ty_i32, ConstSpec::Int(0));
    let i32_1 = b.local_const(c.ty_i32, ConstSpec::Int(1));
    let i32_2 = b.local_const(c.ty_i32, ConstSpec::Int(2));
    let i32_3 = b.local_const(c.ty_i32, ConstSpec::Int(3));
    let i32_4 = b.local_const(c.ty_i32, ConstSpec::Int(4));
    let i32_16 = b.local_const(c.ty_i32, ConstSpec::Int(16));
    let i32_32 = b.local_const(c.ty_i32, ConstSpec::Int(32));
    let i32_48 = b.local_const(c.ty_i32, ConstSpec::Int(48));
    let undef_i32 = b.local_const(c.ty_i32, ConstSpec::Undef);
    let mask_15 = b.local_const(c.ty_i8, ConstSpec::Int(15));
    let i1_0 = b.local_const(c.ty_i1, ConstSpec::Int(0));

    let uav_h = b
        .call(
            c.fn_create_handle.val_id,
            &[op_ch, cls_uav, i32_0, i32_0, i1_0],
            true,
            None,
        )
        .unwrap();
    let cbv_h = b
        .call(
            c.fn_create_handle.val_id,
            &[op_ch, cls_cbv, i32_0, i32_0, i1_0],
            true,
            None,
        )
        .unwrap();

    // Row 0 & Row 1 via .i32; Row 2 & Row 3 via .f32 bitcast to i32.
    for (row, off) in [(i32_0, i32_0), (i32_1, i32_16)] {
        let cb = b
            .call(c.fn_cb_i32.val_id, &[op_cb, cbv_h, row], true, None)
            .unwrap();
        let v0 = b.extractval(cb, 0);
        let v1 = b.extractval(cb, 1);
        let v2 = b.extractval(cb, 2);
        let v3 = b.extractval(cb, 3);
        emit_raw_store_vec4(
            &mut b,
            &c,
            uav_h,
            op_store,
            off,
            undef_i32,
            mask_15,
            i32_4,
            [v0, v1, v2, v3],
        );
    }
    for (row, off) in [(i32_2, i32_32), (i32_3, i32_48)] {
        let cb = b
            .call(c.fn_cb_f32.val_id, &[op_cb, cbv_h, row], true, None)
            .unwrap();
        let vals = extract4_f32_bits(&mut b, cb, c.ty_i32);
        emit_raw_store_vec4(
            &mut b, &c, uav_h, op_store, off, undef_i32, mask_15, i32_4, vals,
        );
    }
    b.ret_void();
    m.attach(c.fn_main, b);

    let dxbc = m.finish_compute();
    let spv = compile_compute(&dxbc, Some(&root_sig)).expect("compile multi-row root constants");
    assert_valid_no_int64(&spv);

    // Srv@0, Uav@16, Constants dwords 0..16 @ 32, 36, ..., 92.
    let mut expected_offsets = vec![0, 16];
    expected_offsets.extend((0..16).map(|i| 32 + i * 4));
    assert_eq!(push_constant_member_offsets(&spv), expected_offsets);

    // Constant regIndex must emit direct OpAccessChain loads with no OpSelect.
    assert_eq!(
        count_op(&spv, OP_SELECT),
        0,
        "constant regIndex must not emit OpSelect"
    );
    let members = push_constant_access_members(&spv);
    let const_members: Vec<u32> = members.into_iter().filter(|&idx| idx >= 2).collect();
    assert_eq!(const_members, (2u32..18u32).collect::<Vec<_>>());
}

// ---------------------------------------------------------------------------
// Test 2: non-multiple-of-4 tail zero-fill, OOB row, and dword_count == 0
// ---------------------------------------------------------------------------

#[test]
fn root_constants_non_multiple_of_4_tail_zero_fill() {
    let build_tail_shader = || {
        let mut m = ModuleBuilder::new();
        let c = init_common_module(&mut m);
        m.set_resources_metadata(
            c.ty_i32,
            &[
                (0, "t0", 0, 0, 0, 1, 11),
                (1, "u0", 0, 0, 0, 1, 11),
                (2, "b0", 0, 0, 0, 1, 13),
            ],
        );
        m.set_entry_metadata(c.ty_i32, c.fn_main.val_id, [1, 1, 1]);

        let mut b = m.begin_body(c.fn_main, 1);
        let op_ch = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
        let op_cb = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_CBUFFER_LOAD_LEGACY as i64));
        let op_store = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
        let cls_uav = b.local_const(c.ty_i8, ConstSpec::Int(1));
        let cls_cbv = b.local_const(c.ty_i8, ConstSpec::Int(2));
        let i32_0 = b.local_const(c.ty_i32, ConstSpec::Int(0));
        let i32_1 = b.local_const(c.ty_i32, ConstSpec::Int(1));
        let i32_2 = b.local_const(c.ty_i32, ConstSpec::Int(2));
        let i32_4 = b.local_const(c.ty_i32, ConstSpec::Int(4));
        let i32_16 = b.local_const(c.ty_i32, ConstSpec::Int(16));
        let i32_32 = b.local_const(c.ty_i32, ConstSpec::Int(32));
        let undef_i32 = b.local_const(c.ty_i32, ConstSpec::Undef);
        let mask_15 = b.local_const(c.ty_i8, ConstSpec::Int(15));
        let i1_0 = b.local_const(c.ty_i1, ConstSpec::Int(0));

        let uav_h = b
            .call(
                c.fn_create_handle.val_id,
                &[op_ch, cls_uav, i32_0, i32_0, i1_0],
                true,
                None,
            )
            .unwrap();
        let cbv_h = b
            .call(
                c.fn_create_handle.val_id,
                &[op_ch, cls_cbv, i32_0, i32_0, i1_0],
                true,
                None,
            )
            .unwrap();

        // Row 0 (dwords 0..3), row 1 (dwords 4..5 + tail zeros), row 2 (all OOB zeros).
        for (row, off) in [(i32_0, i32_0), (i32_1, i32_16), (i32_2, i32_32)] {
            let cb = b
                .call(c.fn_cb_i32.val_id, &[op_cb, cbv_h, row], true, None)
                .unwrap();
            let v0 = b.extractval(cb, 0);
            let v1 = b.extractval(cb, 1);
            let v2 = b.extractval(cb, 2);
            let v3 = b.extractval(cb, 3);
            emit_raw_store_vec4(
                &mut b,
                &c,
                uav_h,
                op_store,
                off,
                undef_i32,
                mask_15,
                i32_4,
                [v0, v1, v2, v3],
            );
        }
        b.ret_void();
        m.attach(c.fn_main, b);
        m.finish_compute()
    };

    let dxbc = build_tail_shader();

    // Case A: dword_count = 6 -> only push-constant members 2..8 may be accessed.
    let rs6 = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 6,
            },
        ],
        static_samplers: Vec::new(),
    };
    let spv6 = compile_compute(&dxbc, Some(&rs6)).expect("compile dword_count=6");
    assert_valid_no_int64(&spv6);
    assert_eq!(
        push_constant_member_offsets(&spv6),
        vec![0, 16, 32, 36, 40, 44, 48, 52]
    );
    let const_members: Vec<u32> = push_constant_access_members(&spv6)
        .into_iter()
        .filter(|&idx| idx >= 2)
        .collect();
    assert_eq!(const_members, vec![2, 3, 4, 5, 6, 7]);

    // Case B: dword_count = 0 -> zero push-constant loads for constants.
    let rs0 = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 0,
            },
        ],
        static_samplers: Vec::new(),
    };
    let spv0 = compile_compute(&dxbc, Some(&rs0)).expect("compile dword_count=0");
    assert_valid_no_int64(&spv0);
    assert_eq!(push_constant_member_offsets(&spv0), vec![0, 16]);
    assert!(
        push_constant_access_members(&spv0)
            .into_iter()
            .all(|idx| idx < 2),
        "dword_count=0 must emit zero constant push-constant accesses"
    );
}

// ---------------------------------------------------------------------------
// Test 3: dynamic regIndex via OpIEqual + OpSelect (including dword_count == 0)
// ---------------------------------------------------------------------------

#[test]
fn root_constants_dynamic_reg_index_spirv() {
    let mut m = ModuleBuilder::new();
    let c = init_common_module(&mut m);
    m.set_resources_metadata(
        c.ty_i32,
        &[
            (0, "t0", 0, 0, 0, 1, 11),
            (1, "u0", 0, 0, 0, 1, 11),
            (2, "b0", 0, 0, 0, 1, 13),
        ],
    );
    m.set_entry_metadata(c.ty_i32, c.fn_main.val_id, [1, 1, 1]);

    let mut b = m.begin_body(c.fn_main, 1);
    let op_ch = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let op_cb = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_CBUFFER_LOAD_LEGACY as i64));
    let op_tid = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_THREAD_ID as i64));
    let op_store = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
    let cls_uav = b.local_const(c.ty_i8, ConstSpec::Int(1));
    let cls_cbv = b.local_const(c.ty_i8, ConstSpec::Int(2));
    let i32_0 = b.local_const(c.ty_i32, ConstSpec::Int(0));
    let i32_4 = b.local_const(c.ty_i32, ConstSpec::Int(4));
    let i32_16 = b.local_const(c.ty_i32, ConstSpec::Int(16));
    let undef_i32 = b.local_const(c.ty_i32, ConstSpec::Undef);
    let mask_15 = b.local_const(c.ty_i8, ConstSpec::Int(15));
    let i1_0 = b.local_const(c.ty_i1, ConstSpec::Int(0));

    let tid = b
        .call(c.fn_tid.val_id, &[op_tid, i32_0], true, None)
        .unwrap();
    let uav_h = b
        .call(
            c.fn_create_handle.val_id,
            &[op_ch, cls_uav, i32_0, i32_0, i1_0],
            true,
            None,
        )
        .unwrap();
    let cbv_h = b
        .call(
            c.fn_create_handle.val_id,
            &[op_ch, cls_cbv, i32_0, i32_0, i1_0],
            true,
            None,
        )
        .unwrap();

    let cb_i = b
        .call(c.fn_cb_i32.val_id, &[op_cb, cbv_h, tid], true, None)
        .unwrap();
    let cb_i_vals = extract4_i32(&mut b, cb_i);
    emit_raw_store_vec4(
        &mut b, &c, uav_h, op_store, i32_0, undef_i32, mask_15, i32_4, cb_i_vals,
    );
    let cb_f = b
        .call(c.fn_cb_f32.val_id, &[op_cb, cbv_h, tid], true, None)
        .unwrap();
    let cb_f_vals = extract4_f32_bits(&mut b, cb_f, c.ty_i32);
    emit_raw_store_vec4(
        &mut b, &c, uav_h, op_store, i32_16, undef_i32, mask_15, i32_4, cb_f_vals,
    );
    b.ret_void();
    m.attach(c.fn_main, b);
    let dxbc = m.finish_compute();

    let rs6 = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 6,
            },
        ],
        static_samplers: Vec::new(),
    };
    let spv = compile_compute(&dxbc, Some(&rs6)).expect("compile dynamic regIndex");
    assert_valid_no_int64(&spv);
    assert!(count_op(&spv, OP_I_EQUAL) >= 2, "expected OpIEqual per row");
    assert!(
        count_op(&spv, OP_SELECT) >= 12,
        "expected OpSelect chain across both loads"
    );
    let const_members: Vec<u32> = push_constant_access_members(&spv)
        .into_iter()
        .filter(|&idx| idx >= 2)
        .collect();
    assert!(
        !const_members.is_empty() && const_members.iter().all(|&idx| (2..8).contains(&idx)),
        "dynamic regIndex accessed out-of-range member: {const_members:?}"
    );

    // Dynamic regIndex with dword_count == 0 must emit zero constant accesses / selects.
    let rs0 = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 0,
            },
        ],
        static_samplers: Vec::new(),
    };
    let spv0 = compile_compute(&dxbc, Some(&rs0)).expect("compile dynamic dword_count=0");
    assert_valid_no_int64(&spv0);
    assert_eq!(count_op(&spv0, OP_SELECT), 0);
    assert!(
        push_constant_access_members(&spv0)
            .into_iter()
            .all(|idx| idx < 2)
    );
}

// ---------------------------------------------------------------------------
// Test 4: multi-space CBV disambiguation, mixed CBV kinds, and unaligned packing
// ---------------------------------------------------------------------------

#[test]
fn root_constants_multi_space_and_mixed_cbv() {
    // Part A: Constants(b0, space=0, 4) + Cbv(b1, space=0) + Constants(b0, space=1, 4) + Uav(u0, 0)
    // Verify createHandle and createHandleFromBinding preserve space with zero collision.
    let root_sig_multi = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            },
            RootParamMeta::Cbv {
                shader_register: 1,
                register_space: 0,
            },
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 1,
                dword_count: 4,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ],
        static_samplers: Vec::new(),
    };

    let mut m = ModuleBuilder::new();
    let c = init_common_module(&mut m);
    m.set_resources_metadata(
        c.ty_i32,
        &[
            (1, "u0", 0, 0, 0, 1, 11),
            (2, "b0_s0", 0, 0, 0, 1, 13),
            (2, "b1_s0", 1, 0, 1, 1, 13),
            (2, "b0_s1", 2, 1, 0, 1, 13),
        ],
    );
    m.set_entry_metadata(c.ty_i32, c.fn_main.val_id, [1, 1, 1]);

    // Global constant ResBind for createHandleFromBinding: { lower=0, upper=0, space=1, class=2 }
    let g_lb = m.add_const(c.ty_i32, ConstSpec::Int(0));
    let g_ub = m.add_const(c.ty_i32, ConstSpec::Int(0));
    let g_sp1 = m.add_const(c.ty_i32, ConstSpec::Int(1));
    let g_cls2 = m.add_const(c.ty_i32, ConstSpec::Int(2));
    let bind_b0_s1 = m.add_const(
        c.ty_bind_props,
        ConstSpec::Aggregate(vec![g_lb, g_ub, g_sp1, g_cls2]),
    );

    let mut b = m.begin_body(c.fn_main, 1);
    let op_ch = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let op_chfb = b.local_const(
        c.ty_i32,
        ConstSpec::Int(DXOP_CREATE_HANDLE_FROM_BINDING as i64),
    );
    let op_cb = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_CBUFFER_LOAD_LEGACY as i64));
    let op_store = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
    let cls_uav = b.local_const(c.ty_i8, ConstSpec::Int(1));
    let cls_cbv = b.local_const(c.ty_i8, ConstSpec::Int(2));
    let i32_0 = b.local_const(c.ty_i32, ConstSpec::Int(0));
    let i32_1 = b.local_const(c.ty_i32, ConstSpec::Int(1));
    let i32_4 = b.local_const(c.ty_i32, ConstSpec::Int(4));
    let i32_16 = b.local_const(c.ty_i32, ConstSpec::Int(16));
    let i32_32 = b.local_const(c.ty_i32, ConstSpec::Int(32));
    let undef_i32 = b.local_const(c.ty_i32, ConstSpec::Undef);
    let mask_15 = b.local_const(c.ty_i8, ConstSpec::Int(15));
    let i1_0 = b.local_const(c.ty_i1, ConstSpec::Int(0));

    let uav_h = b
        .call(
            c.fn_create_handle.val_id,
            &[op_ch, cls_uav, i32_0, i32_0, i1_0],
            true,
            None,
        )
        .unwrap();
    let h_b0_s0 = b
        .call(
            c.fn_create_handle.val_id,
            &[op_ch, cls_cbv, i32_0, i32_0, i1_0],
            true,
            None,
        )
        .unwrap();
    let h_b1_s0 = b
        .call(
            c.fn_create_handle.val_id,
            &[op_ch, cls_cbv, i32_1, i32_1, i1_0],
            true,
            None,
        )
        .unwrap();
    let h_b0_s1 = b
        .call(
            c.fn_create_from_binding.val_id,
            &[op_chfb, bind_b0_s1, i32_0, i1_0],
            true,
            None,
        )
        .unwrap();

    for (h, off) in [(h_b0_s0, i32_0), (h_b1_s0, i32_16), (h_b0_s1, i32_32)] {
        let cb = b
            .call(c.fn_cb_i32.val_id, &[op_cb, h, i32_0], true, None)
            .unwrap();
        let vals = extract4_i32(&mut b, cb);
        emit_raw_store_vec4(
            &mut b, &c, uav_h, op_store, off, undef_i32, mask_15, i32_4, vals,
        );
    }
    b.ret_void();
    m.attach(c.fn_main, b);

    let spv_multi =
        compile_compute(&m.finish_compute(), Some(&root_sig_multi)).expect("compile multi-space");
    assert_valid_no_int64(&spv_multi);
    // b0_s0: members 0..4 @ 0..12; b1_s0: member 4 @ 16 (uvec4);
    // b0_s1: members 5..9 @ 32..44; u0: member 9 @ 48 (uvec4).
    assert_eq!(
        push_constant_member_offsets(&spv_multi),
        vec![0, 4, 8, 12, 16, 32, 36, 40, 44, 48]
    );
    let members = push_constant_access_members(&spv_multi);
    assert_eq!(
        &members[..4],
        &[0, 1, 2, 3],
        "(b0, 0) must load members 0..4"
    );
    assert!(
        members.contains(&4),
        "(b1, 0) must load VA descriptor member 4"
    );
    assert!(
        [5u32, 6, 7, 8].iter().all(|m| members.contains(m)),
        "(b0, 1) must load members 5..9, got {members:?}"
    );

    // Part B: non-4-dword-aligned Constants boundary: Constants(b0, 0, 3) + Constants(b1, 0, 5) + Uav(u0, 0)
    // b1 must start at byte offset 12 (not 16), and u0 at 32.
    let root_sig_unaligned = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 3,
            },
            RootParamMeta::Constants {
                shader_register: 1,
                register_space: 0,
                dword_count: 5,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ],
        static_samplers: Vec::new(),
    };
    let mut m_u = ModuleBuilder::new();
    let cu = init_common_module(&mut m_u);
    m_u.set_resources_metadata(
        cu.ty_i32,
        &[
            (1, "u0", 0, 0, 0, 1, 11),
            (2, "b0", 0, 0, 0, 1, 13),
            (2, "b1", 1, 0, 1, 1, 13),
        ],
    );
    m_u.set_entry_metadata(cu.ty_i32, cu.fn_main.val_id, [1, 1, 1]);
    let mut bu = m_u.begin_body(cu.fn_main, 1);
    let op_ch = bu.local_const(cu.ty_i32, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let op_cb = bu.local_const(cu.ty_i32, ConstSpec::Int(DXOP_CBUFFER_LOAD_LEGACY as i64));
    let op_store = bu.local_const(cu.ty_i32, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
    let cls_uav = bu.local_const(cu.ty_i8, ConstSpec::Int(1));
    let cls_cbv = bu.local_const(cu.ty_i8, ConstSpec::Int(2));
    let i32_0 = bu.local_const(cu.ty_i32, ConstSpec::Int(0));
    let i32_1 = bu.local_const(cu.ty_i32, ConstSpec::Int(1));
    let i32_4 = bu.local_const(cu.ty_i32, ConstSpec::Int(4));
    let i32_16 = bu.local_const(cu.ty_i32, ConstSpec::Int(16));
    let undef_i32 = bu.local_const(cu.ty_i32, ConstSpec::Undef);
    let mask_15 = bu.local_const(cu.ty_i8, ConstSpec::Int(15));
    let i1_0 = bu.local_const(cu.ty_i1, ConstSpec::Int(0));
    let uav_h = bu
        .call(
            cu.fn_create_handle.val_id,
            &[op_ch, cls_uav, i32_0, i32_0, i1_0],
            true,
            None,
        )
        .unwrap();
    let h0 = bu
        .call(
            cu.fn_create_handle.val_id,
            &[op_ch, cls_cbv, i32_0, i32_0, i1_0],
            true,
            None,
        )
        .unwrap();
    let h1 = bu
        .call(
            cu.fn_create_handle.val_id,
            &[op_ch, cls_cbv, i32_1, i32_1, i1_0],
            true,
            None,
        )
        .unwrap();
    for (h, off) in [(h0, i32_0), (h1, i32_16)] {
        let cb = bu
            .call(cu.fn_cb_i32.val_id, &[op_cb, h, i32_0], true, None)
            .unwrap();
        let vals = extract4_i32(&mut bu, cb);
        emit_raw_store_vec4(
            &mut bu, &cu, uav_h, op_store, off, undef_i32, mask_15, i32_4, vals,
        );
    }
    bu.ret_void();
    m_u.attach(cu.fn_main, bu);
    let spv_u = compile_compute(&m_u.finish_compute(), Some(&root_sig_unaligned))
        .expect("compile unaligned Constants packing");
    assert_valid_no_int64(&spv_u);
    assert_eq!(
        push_constant_member_offsets(&spv_u),
        vec![0, 4, 8, 12, 16, 20, 24, 28, 32]
    );
    assert_eq!(
        push_constant_access_members(&spv_u)
            .into_iter()
            .filter(|&idx| idx < 8)
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4, 5, 6]
    );

    // Part C: Table(CBV b0, space=0) followed by Constants(b1, space=0, 4) -> Constants starts at byte 8.
    let root_sig_table = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ConstantBufferView, 1)],
            },
            RootParamMeta::Constants {
                shader_register: 1,
                register_space: 0,
                dword_count: 4,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ],
        static_samplers: Vec::new(),
    };
    let mut m_t = ModuleBuilder::new();
    let ct = init_common_module(&mut m_t);
    m_t.set_resources_metadata(
        ct.ty_i32,
        &[
            (1, "u0", 0, 0, 0, 1, 11),
            (2, "b0", 0, 0, 0, 1, 13),
            (2, "b1", 1, 0, 1, 1, 13),
        ],
    );
    m_t.set_entry_metadata(ct.ty_i32, ct.fn_main.val_id, [1, 1, 1]);
    let mut bt = m_t.begin_body(ct.fn_main, 1);
    let op_ch = bt.local_const(ct.ty_i32, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let op_cb = bt.local_const(ct.ty_i32, ConstSpec::Int(DXOP_CBUFFER_LOAD_LEGACY as i64));
    let op_store = bt.local_const(ct.ty_i32, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
    let cls_uav = bt.local_const(ct.ty_i8, ConstSpec::Int(1));
    let cls_cbv = bt.local_const(ct.ty_i8, ConstSpec::Int(2));
    let i32_0 = bt.local_const(ct.ty_i32, ConstSpec::Int(0));
    let i32_1 = bt.local_const(ct.ty_i32, ConstSpec::Int(1));
    let i32_4 = bt.local_const(ct.ty_i32, ConstSpec::Int(4));
    let i32_16 = bt.local_const(ct.ty_i32, ConstSpec::Int(16));
    let undef_i32 = bt.local_const(ct.ty_i32, ConstSpec::Undef);
    let mask_15 = bt.local_const(ct.ty_i8, ConstSpec::Int(15));
    let i1_0 = bt.local_const(ct.ty_i1, ConstSpec::Int(0));
    let uav_h = bt
        .call(
            ct.fn_create_handle.val_id,
            &[op_ch, cls_uav, i32_0, i32_0, i1_0],
            true,
            None,
        )
        .unwrap();
    let h0 = bt
        .call(
            ct.fn_create_handle.val_id,
            &[op_ch, cls_cbv, i32_0, i32_0, i1_0],
            true,
            None,
        )
        .unwrap();
    let h1 = bt
        .call(
            ct.fn_create_handle.val_id,
            &[op_ch, cls_cbv, i32_1, i32_1, i1_0],
            true,
            None,
        )
        .unwrap();
    for (h, off) in [(h0, i32_0), (h1, i32_16)] {
        let cb = bt
            .call(ct.fn_cb_i32.val_id, &[op_cb, h, i32_0], true, None)
            .unwrap();
        let vals = extract4_i32(&mut bt, cb);
        emit_raw_store_vec4(
            &mut bt, &ct, uav_h, op_store, off, undef_i32, mask_15, i32_4, vals,
        );
    }
    bt.ret_void();
    m_t.attach(ct.fn_main, bt);
    let spv_table = compile_compute(&m_t.finish_compute(), Some(&root_sig_table))
        .expect("compile Table + Constants");
    assert_valid_no_int64(&spv_table);
    // Table(uvec2) @ 0, Constants(4 x u32) @ 8, 12, 16, 20, Uav(uvec4) @ 32.
    assert_eq!(
        push_constant_member_offsets(&spv_table),
        vec![0, 8, 12, 16, 20, 32]
    );
}

// ---------------------------------------------------------------------------
// Test 5: .i64 as uvec2 (zero Int64), fail-closed element types, unmapped space
// ---------------------------------------------------------------------------

#[test]
fn root_constants_i64_and_unsupported_element_types() {
    // Part A: cbufferLoadLegacy.i64 on dword_count=3 (tail zero half + zero second lane).
    let root_sig_i64 = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 3,
            },
        ],
        static_samplers: Vec::new(),
    };
    let mut m = ModuleBuilder::new();
    let c = init_common_module(&mut m);
    m.set_resources_metadata(
        c.ty_i32,
        &[(1, "u0", 0, 0, 0, 1, 11), (2, "b0", 0, 0, 0, 1, 13)],
    );
    m.set_entry_metadata(c.ty_i32, c.fn_main.val_id, [1, 1, 1]);
    let mut b = m.begin_body(c.fn_main, 1);
    let op_ch = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let op_cb = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_CBUFFER_LOAD_LEGACY as i64));
    let op_store = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
    let cls_uav = b.local_const(c.ty_i8, ConstSpec::Int(1));
    let cls_cbv = b.local_const(c.ty_i8, ConstSpec::Int(2));
    let i32_0 = b.local_const(c.ty_i32, ConstSpec::Int(0));
    let i32_4 = b.local_const(c.ty_i32, ConstSpec::Int(4));
    let undef_i32 = b.local_const(c.ty_i32, ConstSpec::Undef);
    let mask_15 = b.local_const(c.ty_i8, ConstSpec::Int(15));
    let i1_0 = b.local_const(c.ty_i1, ConstSpec::Int(0));
    let i64_32 = b.local_const(c.ty_i64, ConstSpec::Int(32));
    let uav_h = b
        .call(
            c.fn_create_handle.val_id,
            &[op_ch, cls_uav, i32_0, i32_0, i1_0],
            true,
            None,
        )
        .unwrap();
    let cbv_h = b
        .call(
            c.fn_create_handle.val_id,
            &[op_ch, cls_cbv, i32_0, i32_0, i1_0],
            true,
            None,
        )
        .unwrap();
    let cb = b
        .call(c.fn_cb_i64.val_id, &[op_cb, cbv_h, i32_0], true, None)
        .unwrap();
    let q0 = b.extractval(cb, 0);
    let q1 = b.extractval(cb, 1);
    let q0_lo = b.cast(q0, c.ty_i32, CAST_TRUNC);
    let q0_sh = b.binop(q0, i64_32, BINOP_LSHR);
    let q0_hi = b.cast(q0_sh, c.ty_i32, CAST_TRUNC);
    let q1_lo = b.cast(q1, c.ty_i32, CAST_TRUNC);
    let q1_sh = b.binop(q1, i64_32, BINOP_LSHR);
    let q1_hi = b.cast(q1_sh, c.ty_i32, CAST_TRUNC);
    emit_raw_store_vec4(
        &mut b,
        &c,
        uav_h,
        op_store,
        i32_0,
        undef_i32,
        mask_15,
        i32_4,
        [q0_lo, q0_hi, q1_lo, q1_hi],
    );
    b.ret_void();
    m.attach(c.fn_main, b);

    let spv_i64 = compile_compute(&m.finish_compute(), Some(&root_sig_i64))
        .expect("compile cbufferLoadLegacy.i64");
    assert_valid_no_int64(&spv_i64);
    assert_eq!(
        push_constant_access_members(&spv_i64)
            .into_iter()
            .filter(|&idx| idx >= 1)
            .collect::<Vec<_>>(),
        vec![1, 2, 3],
        "dword_count=3 must access only push-constant members 1, 2, 3"
    );

    // Part B: .f64, .i16, and .f16 must fail closed with UnsupportedDxil.
    let rs_basic = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 8,
        }],
        static_samplers: Vec::new(),
    };
    for suffix in ["f64", "i16", "f16"] {
        let mut mu = ModuleBuilder::new();
        let ty_void = mu.ty_void();
        let ty_i1 = mu.ty_i1();
        let ty_i8 = mu.ty_i8();
        let ty_i32 = mu.ty_i32();
        let ty_elem = match suffix {
            "f64" => mu.ty_f64(),
            "i16" => mu.ty_i16(),
            _ => mu.ty_half(),
        };
        let ty_handle = mu.ty_opaque();
        let ty_cb = mu.ty_struct(vec![ty_elem, ty_elem, ty_elem, ty_elem]);
        let ty_fn_main = mu.ty_fn(ty_void, &[]);
        let ty_fn_ch = mu.ty_fn(ty_handle, &[ty_i32, ty_i8, ty_i32, ty_i32, ty_i1]);
        let ty_fn_cb = mu.ty_fn(ty_cb, &[ty_i32, ty_handle, ty_i32]);
        let fn_main = mu.add_function(ty_fn_main, false, Some("main"));
        let fn_ch = mu.add_function(ty_fn_ch, true, Some("dx.op.createHandle"));
        let fn_cb = mu.add_function(
            ty_fn_cb,
            true,
            Some(&format!("dx.op.cbufferLoadLegacy.{suffix}")),
        );
        mu.set_resources_metadata(ty_i32, &[(2, "b0", 0, 0, 0, 1, 13)]);
        mu.set_entry_metadata(ty_i32, fn_main.val_id, [1, 1, 1]);
        let mut bu = mu.begin_body(fn_main, 1);
        let op_ch = bu.local_const(ty_i32, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
        let op_cb = bu.local_const(ty_i32, ConstSpec::Int(DXOP_CBUFFER_LOAD_LEGACY as i64));
        let cls_cbv = bu.local_const(ty_i8, ConstSpec::Int(2));
        let i32_0 = bu.local_const(ty_i32, ConstSpec::Int(0));
        let i1_0 = bu.local_const(ty_i1, ConstSpec::Int(0));
        let h = bu
            .call(
                fn_ch.val_id,
                &[op_ch, cls_cbv, i32_0, i32_0, i1_0],
                true,
                None,
            )
            .unwrap();
        let _ = bu.call(fn_cb.val_id, &[op_cb, h, i32_0], true, None);
        bu.ret_void();
        mu.attach(fn_main, bu);
        let err = compile_compute(&mu.finish_compute(), Some(&rs_basic))
            .expect_err("unsupported element type must fail closed");
        assert!(
            matches!(err, ShaderBridgeError::UnsupportedDxil(_)),
            "expected UnsupportedDxil for .{suffix}, got {err:?}"
        );
    }

    // Part C: unmapped (b0, space=2) must fail with Unsupported.
    let mut mm = ModuleBuilder::new();
    let cm = init_common_module(&mut mm);
    mm.set_resources_metadata(cm.ty_i32, &[(2, "b0_s2", 0, 2, 0, 1, 13)]);
    mm.set_entry_metadata(cm.ty_i32, cm.fn_main.val_id, [1, 1, 1]);
    let mut bm = mm.begin_body(cm.fn_main, 1);
    let op_ch = bm.local_const(cm.ty_i32, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let op_cb = bm.local_const(cm.ty_i32, ConstSpec::Int(DXOP_CBUFFER_LOAD_LEGACY as i64));
    let cls_cbv = bm.local_const(cm.ty_i8, ConstSpec::Int(2));
    let i32_0 = bm.local_const(cm.ty_i32, ConstSpec::Int(0));
    let i1_0 = bm.local_const(cm.ty_i1, ConstSpec::Int(0));
    let h = bm
        .call(
            cm.fn_create_handle.val_id,
            &[op_ch, cls_cbv, i32_0, i32_0, i1_0],
            true,
            None,
        )
        .unwrap();
    let _ = bm.call(cm.fn_cb_i32.val_id, &[op_cb, h, i32_0], true, None);
    bm.ret_void();
    mm.attach(cm.fn_main, bm);
    let err = compile_compute(&mm.finish_compute(), Some(&rs_basic))
        .expect_err("unmapped space must fail");
    assert!(
        matches!(err, ShaderBridgeError::Unsupported(_)),
        "expected Unsupported for unmapped (b0, space=2), got {err:?}"
    );
}

// ---------------------------------------------------------------------------
// Test 6: end-to-end Vulkan 1.3 dispatch with validation enabled
// ---------------------------------------------------------------------------

#[test]
#[ignore = "requires Vulkan 1.3 ICD"]
fn root_constants_vk_e2e() {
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
        D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_SHADER_BYTECODE,
    };

    unsafe fn com_release(ptr: *mut c_void) {
        let vt = unsafe { &*(*(ptr as *const *const IUnknownVtbl)) };
        unsafe { (vt.release)(ptr) };
    }

    let nyrs_meta = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 16,
            },
        ],
        static_samplers: Vec::new(),
    };

    // Shader reads rows 0 & 1 via constant .i32, row 2 via constant .f32,
    // and row 3 via dynamic regIndex loaded from SRV t0 (which holds 3).
    let mut m = ModuleBuilder::new();
    let c = init_common_module(&mut m);
    m.set_resources_metadata(
        c.ty_i32,
        &[
            (0, "t0", 0, 0, 0, 1, 11),
            (1, "u0", 0, 0, 0, 1, 11),
            (2, "b0", 0, 0, 0, 1, 13),
        ],
    );
    m.set_entry_metadata(c.ty_i32, c.fn_main.val_id, [1, 1, 1]);

    let mut b = m.begin_body(c.fn_main, 1);
    let op_ch = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let op_cb = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_CBUFFER_LOAD_LEGACY as i64));
    let op_load = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_RAW_BUFFER_LOAD as i64));
    let op_store = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
    let cls_srv = b.local_const(c.ty_i8, ConstSpec::Int(0));
    let cls_uav = b.local_const(c.ty_i8, ConstSpec::Int(1));
    let cls_cbv = b.local_const(c.ty_i8, ConstSpec::Int(2));
    let i32_0 = b.local_const(c.ty_i32, ConstSpec::Int(0));
    let i32_1 = b.local_const(c.ty_i32, ConstSpec::Int(1));
    let i32_2 = b.local_const(c.ty_i32, ConstSpec::Int(2));
    let i32_4 = b.local_const(c.ty_i32, ConstSpec::Int(4));
    let i32_16 = b.local_const(c.ty_i32, ConstSpec::Int(16));
    let i32_32 = b.local_const(c.ty_i32, ConstSpec::Int(32));
    let i32_48 = b.local_const(c.ty_i32, ConstSpec::Int(48));
    let undef_i32 = b.local_const(c.ty_i32, ConstSpec::Undef);
    let mask_1 = b.local_const(c.ty_i8, ConstSpec::Int(1));
    let mask_15 = b.local_const(c.ty_i8, ConstSpec::Int(15));
    let i1_0 = b.local_const(c.ty_i1, ConstSpec::Int(0));

    let srv_h = b
        .call(
            c.fn_create_handle.val_id,
            &[op_ch, cls_srv, i32_0, i32_0, i1_0],
            true,
            None,
        )
        .unwrap();
    let uav_h = b
        .call(
            c.fn_create_handle.val_id,
            &[op_ch, cls_uav, i32_0, i32_0, i1_0],
            true,
            None,
        )
        .unwrap();
    let cbv_h = b
        .call(
            c.fn_create_handle.val_id,
            &[op_ch, cls_cbv, i32_0, i32_0, i1_0],
            true,
            None,
        )
        .unwrap();

    for (row, off) in [(i32_0, i32_0), (i32_1, i32_16)] {
        let cb = b
            .call(c.fn_cb_i32.val_id, &[op_cb, cbv_h, row], true, None)
            .unwrap();
        let vals = extract4_i32(&mut b, cb);
        emit_raw_store_vec4(
            &mut b, &c, uav_h, op_store, off, undef_i32, mask_15, i32_4, vals,
        );
    }
    let cb2 = b
        .call(c.fn_cb_f32.val_id, &[op_cb, cbv_h, i32_2], true, None)
        .unwrap();
    let cb2_vals = extract4_f32_bits(&mut b, cb2, c.ty_i32);
    emit_raw_store_vec4(
        &mut b, &c, uav_h, op_store, i32_32, undef_i32, mask_15, i32_4, cb2_vals,
    );
    let dyn_row_res = b
        .call(
            c.fn_raw_load_i32.val_id,
            &[op_load, srv_h, i32_0, undef_i32, mask_1, i32_4],
            true,
            None,
        )
        .unwrap();
    let dyn_row = b.extractval(dyn_row_res, 0);
    let cb3 = b
        .call(c.fn_cb_i32.val_id, &[op_cb, cbv_h, dyn_row], true, None)
        .unwrap();
    let cb3_vals = extract4_i32(&mut b, cb3);
    emit_raw_store_vec4(
        &mut b, &c, uav_h, op_store, i32_48, undef_i32, mask_15, i32_4, cb3_vals,
    );
    b.ret_void();
    m.attach(c.fn_main, b);

    let cs_dxbc = m.finish_compute();
    let spv = compile_compute(&cs_dxbc, Some(&nyrs_meta)).expect("compile E2E root constants");
    assert_valid_no_int64(&spv);

    let expected: [u32; 16] = [
        0x1122_3344,
        0x5566_7788,
        0x99AA_BBCC,
        0xDDEE_FF00,
        10,
        (-20i32) as u32,
        30,
        0,
        1.5f32.to_bits(),
        (-2.25f32).to_bits(),
        0.0f32.to_bits(),
        std::f32::consts::PI.to_bits(),
        0xCAFE_0001,
        0xCAFE_0002,
        0xCAFE_0003,
        0xCAFE_0004,
    ];
    const UAV_BYTES: u64 = 64;

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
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
                dp,
                0,
                D3D12_FENCE_FLAG_NONE,
                &IID_ID3D12FENCE,
                &mut fence_ptr
            ),
            S_OK
        );

        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        let mut srv_upload_ptr: *mut c_void = std::ptr::null_mut();
        let mut srv_ptr: *mut c_void = std::ptr::null_mut();
        let mut uav_ptr: *mut c_void = std::ptr::null_mut();
        let mut readback_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &upload_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(16, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut srv_upload_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(16, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut srv_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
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
                dp,
                &readback_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(UAV_BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut readback_ptr
            ),
            S_OK
        );

        let up_vt = &*(*(srv_upload_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut up_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (up_vt.map)(srv_upload_ptr, 0, std::ptr::null(), &mut up_map),
            S_OK
        );
        let dyn_row_idx: u32 = 3;
        std::ptr::copy_nonoverlapping(dyn_row_idx.to_le_bytes().as_ptr(), up_map as *mut u8, 4);
        (up_vt.unmap)(srv_upload_ptr, 0, std::ptr::null());

        let srv_vt = &*(*(srv_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let srv_va = (srv_vt.get_gpu_virtual_address)(srv_ptr);
        let uav_vt = &*(*(uav_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let uav_va = (uav_vt.get_gpu_virtual_address)(uav_ptr);

        let nyrs = nyrs_meta.encode();
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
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
                dp,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_ptr
            ),
            S_OK
        );

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        (cl_vt.copy_buffer_region)(cl_ptr, srv_ptr, 0, srv_upload_ptr, 0, 16);
        let b_srv = [D3D12_RESOURCE_BARRIER::transition(
            srv_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_srv.as_ptr());

        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (cl_vt.set_compute_root_shader_resource_view)(cl_ptr, 0, srv_va);
        (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, 1, uav_va);
        (cl_vt.set_compute_root_32bit_constants)(
            cl_ptr,
            2,
            expected.len() as u32,
            expected.as_ptr() as *const c_void,
            0,
        );
        (cl_vt.dispatch)(cl_ptr, 1, 1, 1);

        let b_readback = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_readback.as_ptr());
        (cl_vt.copy_buffer_region)(cl_ptr, readback_ptr, 0, uav_ptr, 0, UAV_BYTES);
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

        let rb_vt = &*(*(readback_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut rb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rb_vt.map)(readback_ptr, 0, std::ptr::null(), &mut rb_map),
            S_OK
        );
        let mut got = [0u32; 16];
        std::ptr::copy_nonoverlapping(
            rb_map as *const u8,
            got.as_mut_ptr() as *mut u8,
            UAV_BYTES as usize,
        );
        (rb_vt.unmap)(readback_ptr, 0, std::ptr::null());

        assert_eq!(got, expected, "readback mismatch for root constants E2E");

        com_release(pso_ptr);
        com_release(rs_ptr);
        com_release(readback_ptr);
        com_release(uav_ptr);
        com_release(srv_ptr);
        com_release(srv_upload_ptr);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!("root_constants_vk_e2e PASS: adapter={adapter_name} | validation_errors={errs}");
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}
