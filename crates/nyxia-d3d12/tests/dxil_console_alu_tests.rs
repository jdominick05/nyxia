#![allow(dead_code)]

//! Clean-room synthetic LLVM 3.7 bitcode tests for lowering the 20 console ALU,
//! bit, packed-f16, wave, and lane (`xbox.*`) DXIL intrinsics in `nyxia-d3d12`.
//!
//! All bitcode is hand-built in pure Rust from public LLVM 3.7 / DXIL / SPIR-V 1.6
//! specifications. No external compiler, fixture bytes, or title data is used.

use std::ffi::c_void;
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::Arc;

use gantry_host::context::{Context, validation_errors};
use gantry_host::vkhost::VkHost;
use gantry_host_api::HostGpu;
use gantry_host_api::pipeline::ShaderStage;
use nyxia_d3d12::com::{
    IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12COMMAND_QUEUE, IID_ID3D12FENCE,
    IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12PIPELINE_STATE, IID_ID3D12RESOURCE,
    IID_ID3D12ROOT_SIGNATURE, IUnknownVtbl, S_OK,
};
use nyxia_d3d12::create_device;
use nyxia_d3d12::dxbc::{DXBC_MAGIC, compile_dxbc_to_spirv_with_root};
use nyxia_d3d12::dxil::{DXIL_MAGIC, LLVM_BITCODE_MAGIC};
use nyxia_d3d12::dxil_scan::{DxilScanOptions, DxilScanSummary, DxilScanner};
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::shader::{SPIRV_MAGIC, ShaderBridgeError};
use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_QUEUE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC,
    D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_SHADER_BYTECODE,
};

// Standard DXIL opcodes used in test harnesses.
const DXOP_CREATE_HANDLE: u32 = 57;
const DXOP_FLATTENED_THREAD_ID_IN_GROUP: u32 = 96;
const DXOP_WAVE_GET_LANE_INDEX: u32 = 111;
const DXOP_WAVE_GET_LANE_COUNT: u32 = 112;
const DXOP_RAW_BUFFER_STORE: u32 = 140;

// LLVM 3.7 binary / cast opcodes.
const BINOP_ADD: u64 = 0;
const BINOP_MUL: u64 = 2;
const BINOP_LSHR: u64 = 8;
const BINOP_AND: u64 = 10;
const BINOP_OR: u64 = 11;
const CAST_TRUNC: u64 = 0;
const CAST_ZEXT: u64 = 1;
const CAST_BITCAST: u64 = 11;

// SPIR-V opcodes & constants used in assertions.
const OP_EXT_INST: u16 = 12;
const OP_ENTRY_POINT: u16 = 15;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_I_ADD: u16 = 128;
const OP_SELECT: u16 = 169;
const OP_U_GREATER_THAN_EQUAL: u16 = 174;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_AND: u16 = 199;
const OP_NOT: u16 = 200;
const OP_BIT_COUNT: u16 = 205;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
const OP_GROUP_NON_UNIFORM_U_MIN: u16 = 354;

const GLSL_FMIN: u32 = 37;
const GLSL_UMIN: u32 = 38;
const GLSL_FMAX: u32 = 40;
const GLSL_UMAX: u32 = 41;

const CAP_FLOAT16: u32 = 9;
const CAP_INT64: u32 = 11;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;

const SC_INPUT: u32 = 1;
const DEC_BUILTIN: u32 = 11;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;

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
            }
            self.write_bits(chunk | cont, width);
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
        (v.wrapping_neg() as u64) << 1 | 1
    }
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x007F_FFFF;
    if exp > 15 {
        sign | 0x7C00
    } else if exp >= -14 {
        sign | (((exp + 15) as u16) << 10) | ((mant >> 13) as u16)
    } else if exp >= -24 {
        let shift = (-14 - exp) as u32;
        sign | (((mant | 0x0080_0000) >> (13 + shift)) as u16)
    } else {
        sign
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
    let mut total = header_size;
    let mut offsets = Vec::with_capacity(chunks.len());
    for (_, data) in chunks {
        offsets.push(total as u32);
        total += 8 + data.len();
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&DXBC_MAGIC);
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    for (fourcc, data) in chunks {
        out.extend_from_slice(*fourcc);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
    out
}

#[derive(Clone, Debug)]
enum TypeSpec {
    Void,
    Half,
    Float,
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
    Float(u32),
    Aggregate(Vec<usize>),
}

struct FuncDecl {
    ty_id: usize,
    is_proto: bool,
}

enum MdItem {
    Str(String),
    Value(usize),
    Node(Vec<Option<usize>>),
}

#[derive(Clone, Copy)]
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
        assert!(target <= self.nv, "bad rel target {target} > {}", self.nv);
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

    fn insertval(&mut self, agg: usize, val: usize, index: usize) -> usize {
        let ops = vec![self.rel(agg), self.rel(val), index as u64];
        let id = self.nv;
        self.nv += 1;
        self.records.push((27, ops));
        id
    }

    fn ret_void(&mut self) {
        self.records.push((10, vec![]));
    }
}

struct ModuleBuilder {
    types: Vec<TypeSpec>,
    funcs: Vec<FuncDecl>,
    defined: Vec<Option<FunctionBody>>,
    next_module_value: usize,
    module_consts: Vec<(usize, ConstSpec)>,
    value_names: Vec<(usize, String)>,
    md_items: Vec<MdItem>,
    md_named: Vec<(String, Vec<usize>)>,
}

impl ModuleBuilder {
    fn new() -> Self {
        Self {
            types: Vec::new(),
            funcs: Vec::new(),
            defined: Vec::new(),
            next_module_value: 0,
            module_consts: Vec::new(),
            value_names: Vec::new(),
            md_items: Vec::new(),
            md_named: Vec::new(),
        }
    }

    fn add_type(&mut self, spec: TypeSpec) -> usize {
        let id = self.types.len();
        self.types.push(spec);
        id
    }

    fn add_fn_type(&mut self, ret: usize, params: &[usize], vararg: bool) -> usize {
        self.add_type(TypeSpec::Function {
            vararg,
            ret,
            params: params.to_vec(),
        })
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
            _ => panic!("not a fn type"),
        };
        FunctionBody::new(
            self.next_module_value + self.module_consts.len(),
            params,
            blocks,
        )
    }

    fn attach(&mut self, handle: FuncHandle, body: FunctionBody) {
        let idx = handle.defined_index.expect("must be defined fn");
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
        let classes_md: Vec<Option<usize>> = class_lists
            .iter()
            .map(|l| {
                if l.is_empty() {
                    None
                } else {
                    Some(self.md_node(l.iter().map(|&e| Some(e)).collect()))
                }
            })
            .collect();
        let root = self.md_node(classes_md);
        self.md_named("dx.resources", vec![root]);
    }

    fn finish_compute(self) -> Vec<u8> {
        let mut bw = BitWriter::new();
        bw.enter_subblock(8, 4);

        bw.enter_subblock(17, 4);
        for spec in &self.types {
            match spec {
                TypeSpec::Void => bw.unabbrev(2, &[]),
                TypeSpec::Half => bw.unabbrev(10, &[]),
                TypeSpec::Float => bw.unabbrev(3, &[]),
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
                    MdItem::Value(vid) => bw.unabbrev(2, &[1, *vid as u64]),
                    MdItem::Node(elems) => {
                        let ops: Vec<u64> = elems
                            .iter()
                            .map(|&e| e.map_or(0, |i| i as u64 + 1))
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
            bw.enter_subblock(12, 4);
            bw.unabbrev(1, &[slot.blocks as u64]);
            if !slot.local_consts.is_empty() {
                bw.enter_subblock(11, 4);
                for (ty, spec) in &slot.local_consts {
                    bw.unabbrev(1, &[*ty as u64]);
                    emit_const(&mut bw, spec);
                }
                bw.end_block();
            }
            for (code, ops) in &slot.records {
                bw.unabbrev(*code, ops);
            }
            bw.end_block();
        }

        bw.end_block();
        let bitcode = bw.finish();
        let dxil = build_dxil_chunk(5, 6, 0, &bitcode);
        build_dxbc_container(&[(b"DXIL", &dxil)])
    }
}

fn emit_const(bw: &mut BitWriter, spec: &ConstSpec) {
    match spec {
        ConstSpec::Undef => bw.unabbrev(3, &[]),
        ConstSpec::Int(v) => bw.unabbrev(4, &[encode_sign_rotated(*v)]),
        ConstSpec::Float(bits) => bw.unabbrev(6, &[u64::from(*bits)]),
        ConstSpec::Aggregate(elems) => {
            let ops: Vec<u64> = elems.iter().map(|&e| e as u64).collect();
            bw.unabbrev(7, &ops);
        }
    }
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
    match Command::new("spirv-val").arg("--version").output() {
        Ok(o) if o.status.success() => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Ok(o) => panic!(
            "spirv-val --version failed (status {}):\n{}",
            o.status,
            String::from_utf8_lossy(&o.stderr)
        ),
        Err(e) => panic!("failed to invoke spirv-val --version: {e}"),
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

fn caps_in(words: &[u32]) -> Vec<u32> {
    iter_spv(words)
        .into_iter()
        .filter(|i| i.op == OP_CAPABILITY)
        .filter_map(|i| i.ops.first().copied())
        .collect()
}

fn assert_clean_caps_and_types(words: &[u32]) {
    let caps = caps_in(words);
    assert!(
        !caps.contains(&CAP_INT64),
        "SPIR-V must not declare OpCapability Int64"
    );
    assert!(
        !caps.contains(&CAP_FLOAT16),
        "SPIR-V must not declare OpCapability Float16"
    );
    for inst in iter_spv(words) {
        if inst.op == OP_TYPE_INT {
            assert_ne!(
                inst.ops.get(1).copied(),
                Some(64),
                "SPIR-V must not declare OpTypeInt 64"
            );
        }
        if inst.op == OP_TYPE_FLOAT {
            assert_ne!(
                inst.ops.get(1).copied(),
                Some(16),
                "SPIR-V must not declare OpTypeFloat 16"
            );
        }
    }
}

fn has_cap(words: &[u32], cap: u32) -> bool {
    caps_in(words).contains(&cap)
}

fn count_op(words: &[u32], op: u16) -> usize {
    iter_spv(words).into_iter().filter(|i| i.op == op).count()
}

fn count_glsl_ext(words: &[u32], ext_inst: u32) -> usize {
    iter_spv(words)
        .into_iter()
        .filter(|i| i.op == OP_EXT_INST && i.ops.get(3) == Some(&ext_inst))
        .count()
}

fn count_builtin_vars(words: &[u32], builtin: u32) -> usize {
    iter_spv(words)
        .into_iter()
        .filter(|i| {
            i.op == OP_DECORATE
                && i.ops.get(1) == Some(&DEC_BUILTIN)
                && i.ops.get(2) == Some(&builtin)
        })
        .count()
}

fn uav0_root_sig() -> NyrsRootSignature {
    NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    }
}

fn compile_cs(bytes: &[u8]) -> Result<Vec<u32>, ShaderBridgeError> {
    compile_dxbc_to_spirv_with_root(bytes, ShaderStage::Compute, Some(&uav0_root_sig()))
}

fn scan_bytes(bytes: &[u8]) -> DxilScanSummary {
    let mut scanner = DxilScanner::new(DxilScanOptions::default());
    scanner.scan_bytes(bytes);
    scanner.finish()
}

// ---------------------------------------------------------------------------
// Common declarations for all 20 console ALU/wave intrinsics
// ---------------------------------------------------------------------------

struct Common {
    ty_void: usize,
    ty_half: usize,
    ty_f32: usize,
    ty_i1: usize,
    ty_i8: usize,
    ty_i32: usize,
    ty_i64: usize,
    ty_handle: usize,
    ty_i32_pair: usize,
    ty_half_pair: usize,
    fn_main: FuncHandle,
    fn_ch: FuncHandle,
    fn_raw_store: FuncHandle,
    fn_tid: FuncHandle,
    fn_wave_idx: FuncHandle,
    fn_wave_cnt: FuncHandle,
    fn_cndmask: FuncHandle,
    fn_bfi: FuncHandle,
    fn_min3_f32: FuncHandle,
    fn_max3_f32: FuncHandle,
    fn_med3_f32: FuncHandle,
    fn_min3_u32: FuncHandle,
    fn_max3_u32: FuncHandle,
    fn_med3_u32: FuncHandle,
    fn_alignbyte: FuncHandle,
    fn_pk_max_f16: FuncHandle,
    fn_pk_min_f16: FuncHandle,
    fn_bcnt1_u64: FuncHandle,
    fn_get_lane_id: FuncHandle,
    fn_lane_swizzle: FuncHandle,
    fn_read_lane: FuncHandle,
    fn_make_uniform_i32: FuncHandle,
    fn_make_uniform_i64: FuncHandle,
    fn_ballot64: FuncHandle,
    fn_mbcnt64: FuncHandle,
    fn_wave_min_u32: FuncHandle,
}

fn init_common(m: &mut ModuleBuilder, threadgroup: [u32; 3]) -> Common {
    let ty_void = m.add_type(TypeSpec::Void);
    let ty_half = m.add_type(TypeSpec::Half);
    let ty_f32 = m.add_type(TypeSpec::Float);
    let ty_i1 = m.add_type(TypeSpec::Int(1));
    let ty_i8 = m.add_type(TypeSpec::Int(8));
    let ty_i32 = m.add_type(TypeSpec::Int(32));
    let ty_i64 = m.add_type(TypeSpec::Int(64));
    let ty_handle = m.add_type(TypeSpec::Opaque);
    let ty_i32_pair = m.add_type(TypeSpec::Struct(vec![ty_i32, ty_i32]));
    let ty_half_pair = m.add_type(TypeSpec::Struct(vec![ty_half, ty_half]));

    let ty_main = m.add_fn_type(ty_void, &[], false);
    let ty_ch = m.add_fn_type(ty_handle, &[ty_i32, ty_i8, ty_i32, ty_i32, ty_i1], false);
    let ty_raw_store = m.add_fn_type(
        ty_void,
        &[
            ty_i32, ty_handle, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i8, ty_i32,
        ],
        false,
    );
    let ty_i32_op0 = m.add_fn_type(ty_i32, &[ty_i32], false);
    let ty_i32_op1 = m.add_fn_type(ty_i32, &[ty_i32, ty_i32], false);
    let ty_i32_op2 = m.add_fn_type(ty_i32, &[ty_i32, ty_i32, ty_i32], false);
    let ty_i32_op3 = m.add_fn_type(ty_i32, &[ty_i32, ty_i32, ty_i32, ty_i32], false);
    let ty_f32_op3 = m.add_fn_type(ty_f32, &[ty_i32, ty_f32, ty_f32, ty_f32], false);
    let ty_cndmask = m.add_fn_type(ty_i32, &[ty_i32, ty_i32_pair, ty_i32_pair], false);
    let ty_pk_f16 = m.add_fn_type(ty_half_pair, &[ty_i32, ty_half_pair, ty_half_pair], false);
    let ty_pair_to_i32 = m.add_fn_type(ty_i32, &[ty_i32, ty_i32_pair], false);
    let ty_i64_op1 = m.add_fn_type(ty_i64, &[ty_i32, ty_i64], false);
    let ty_ballot64 = m.add_fn_type(ty_i32_pair, &[ty_i32, ty_i32], false);

    let fn_main = m.add_function(ty_main, false, Some("main"));
    let fn_ch = m.add_function(ty_ch, true, Some("dx.op.createHandle"));
    let fn_raw_store = m.add_function(ty_raw_store, true, Some("dx.op.rawBufferStore.i32"));
    let fn_tid = m.add_function(ty_i32_op0, true, Some("dx.op.threadId.i32"));
    let fn_wave_idx = m.add_function(ty_i32_op0, true, Some("dx.op.waveGetLaneIndex"));
    let fn_wave_cnt = m.add_function(ty_i32_op0, true, Some("dx.op.waveGetLaneCount"));

    let fn_cndmask = m.add_function(ty_cndmask, true, Some("xbox.V_CNDMASK_B32"));
    let fn_bfi = m.add_function(ty_i32_op3, true, Some("xbox.BFI"));
    let fn_min3_f32 = m.add_function(ty_f32_op3, true, Some("xbox.Min3_F32"));
    let fn_max3_f32 = m.add_function(ty_f32_op3, true, Some("xbox.Max3_F32"));
    let fn_med3_f32 = m.add_function(ty_f32_op3, true, Some("xbox.Med3_F32"));
    let fn_min3_u32 = m.add_function(ty_i32_op3, true, Some("xbox.Min3_U32"));
    let fn_max3_u32 = m.add_function(ty_i32_op3, true, Some("xbox.Max3_U32"));
    let fn_med3_u32 = m.add_function(ty_i32_op3, true, Some("xbox.Med3_U32"));
    let fn_alignbyte = m.add_function(ty_i32_op3, true, Some("xbox.V_ALIGNBYTE_B32"));
    let fn_pk_max_f16 = m.add_function(ty_pk_f16, true, Some("xbox.V_PK_MAX_F16"));
    let fn_pk_min_f16 = m.add_function(ty_pk_f16, true, Some("xbox.V_PK_MIN_F16"));
    let fn_bcnt1_u64 = m.add_function(ty_pair_to_i32, true, Some("xbox.S_BCNT1_U64"));
    let fn_get_lane_id = m.add_function(ty_i32_op0, true, Some("xbox.GetLaneID"));
    let fn_lane_swizzle = m.add_function(ty_i32_op2, true, Some("xbox.LaneSwizzle.i32"));
    let fn_read_lane = m.add_function(ty_i32_op2, true, Some("xbox.ReadLane.i32"));
    let fn_make_uniform_i32 = m.add_function(ty_i32_op1, true, Some("xbox.MakeUniform.i32"));
    let fn_make_uniform_i64 = m.add_function(ty_i64_op1, true, Some("xbox.MakeUniform.i64"));
    let fn_ballot64 = m.add_function(ty_ballot64, true, Some("xbox.Ballot64"));
    let fn_mbcnt64 = m.add_function(ty_pair_to_i32, true, Some("xbox.MBCNT64"));
    let fn_wave_min_u32 = m.add_function(ty_i32_op1, true, Some("xbox.WaveMin_U32"));

    m.set_resources_metadata(ty_i32, &[(1, "u0", 0, 0, 0, 1, 11)]);
    m.set_entry_metadata(ty_i32, fn_main.val_id, threadgroup);

    Common {
        ty_void,
        ty_half,
        ty_f32,
        ty_i1,
        ty_i8,
        ty_i32,
        ty_i64,
        ty_handle,
        ty_i32_pair,
        ty_half_pair,
        fn_main,
        fn_ch,
        fn_raw_store,
        fn_tid,
        fn_wave_idx,
        fn_wave_cnt,
        fn_cndmask,
        fn_bfi,
        fn_min3_f32,
        fn_max3_f32,
        fn_med3_f32,
        fn_min3_u32,
        fn_max3_u32,
        fn_med3_u32,
        fn_alignbyte,
        fn_pk_max_f16,
        fn_pk_min_f16,
        fn_bcnt1_u64,
        fn_get_lane_id,
        fn_lane_swizzle,
        fn_read_lane,
        fn_make_uniform_i32,
        fn_make_uniform_i64,
        fn_ballot64,
        fn_mbcnt64,
        fn_wave_min_u32,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_store_dword(
    b: &mut FunctionBody,
    c: &Common,
    uav: usize,
    op_store: usize,
    byte_off: usize,
    undef: usize,
    mask_1: usize,
    c4: usize,
    val: usize,
) {
    b.call(
        c.fn_raw_store.val_id,
        &[
            op_store, uav, byte_off, undef, val, val, val, val, mask_1, c4,
        ],
        false,
        None,
    );
}

fn build_all_20_dxbc(with_wave_get_lane_index: bool) -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let c = init_common(&mut m, [64, 1, 1]);
    let mut b = m.begin_body(c.fn_main, 1);

    let op_ch = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let op_store = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
    let op_tid = b.local_const(
        c.ty_i32,
        ConstSpec::Int(DXOP_FLATTENED_THREAD_ID_IN_GROUP as i64),
    );
    let op_lane_idx = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_WAVE_GET_LANE_INDEX as i64));
    let op_lane_cnt = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_WAVE_GET_LANE_COUNT as i64));
    let cls_uav = b.local_const(c.ty_i8, ConstSpec::Int(1));
    let i1_0 = b.local_const(c.ty_i1, ConstSpec::Int(0));
    let mask_1 = b.local_const(c.ty_i8, ConstSpec::Int(1));
    let undef_i32 = b.local_const(c.ty_i32, ConstSpec::Undef);
    let undef_pair = b.local_const(c.ty_i32_pair, ConstSpec::Undef);

    let c0 = b.local_const(c.ty_i32, ConstSpec::Int(0));
    let c1 = b.local_const(c.ty_i32, ConstSpec::Int(1));
    let c3 = b.local_const(c.ty_i32, ConstSpec::Int(3));
    let c4 = b.local_const(c.ty_i32, ConstSpec::Int(4));
    let c10 = b.local_const(c.ty_i32, ConstSpec::Int(10));
    let c100 = b.local_const(c.ty_i32, ConstSpec::Int(100));
    let c128 = b.local_const(c.ty_i32, ConstSpec::Int(128));
    let c200 = b.local_const(c.ty_i32, ConstSpec::Int(200));

    let c_mask_lo = b.local_const(c.ty_i32, ConstSpec::Int(0xAAAA_AAAAu32 as i32 as i64));
    let c_mask_hi = b.local_const(c.ty_i32, ConstSpec::Int(0x5555_5555i64));
    let c_bfi_mask = b.local_const(c.ty_i32, ConstSpec::Int(0x00FF_0F0Fi64));
    let c_bfi_src1 = b.local_const(c.ty_i32, ConstSpec::Int(0xABCD_1234u32 as i32 as i64));
    let c_bfi_src2 = b.local_const(c.ty_i32, ConstSpec::Int(0x5555_AAAAi64));

    let f_neg25 = b.local_const(c.ty_f32, ConstSpec::Float((-2.5f32).to_bits()));
    let f_1 = b.local_const(c.ty_f32, ConstSpec::Float(1.0f32.to_bits()));
    let f_05 = b.local_const(c.ty_f32, ConstSpec::Float(0.5f32.to_bits()));

    let u_8000 = b.local_const(c.ty_i32, ConstSpec::Int(0x8000_0000u32 as i32 as i64));
    let u_7fff = b.local_const(c.ty_i32, ConstSpec::Int(0x7FFF_FFFFi64));
    let u_ffff = b.local_const(c.ty_i32, ConstSpec::Int(-1i64));

    let c_hi = b.local_const(c.ty_i32, ConstSpec::Int(0x1122_3344i64));
    let c_lo = b.local_const(c.ty_i32, ConstSpec::Int(0x5566_7788i64));

    let h_1 = b.local_const(c.ty_half, ConstSpec::Float(u32::from(f32_to_f16_bits(1.0))));
    let h_n3 = b.local_const(
        c.ty_half,
        ConstSpec::Float(u32::from(f32_to_f16_bits(-3.0))),
    );
    let h_n2 = b.local_const(
        c.ty_half,
        ConstSpec::Float(u32::from(f32_to_f16_bits(-2.0))),
    );
    let h_05 = b.local_const(c.ty_half, ConstSpec::Float(u32::from(f32_to_f16_bits(0.5))));
    let hp_a = b.local_const(c.ty_half_pair, ConstSpec::Aggregate(vec![h_1, h_n3]));
    let hp_b = b.local_const(c.ty_half_pair, ConstSpec::Aggregate(vec![h_n2, h_05]));

    let c_bcnt_lo = b.local_const(c.ty_i32, ConstSpec::Int(0x0F0F_00FFi64));
    let c_bcnt_hi = b.local_const(c.ty_i32, ConstSpec::Int(0xFFFF_0000u32 as i32 as i64));
    let c_all_ones = b.local_const(c.ty_i32, ConstSpec::Int(-1i64));

    let c_swiz_xor = b.local_const(c.ty_i32, ConstSpec::Int(0x041Fi64));
    let c_swiz_bcast = b.local_const(c.ty_i32, ConstSpec::Int(0x005Ci64));
    let c_hi64_tag = b.local_const(c.ty_i64, ConstSpec::Int(0x1234_0000_0000i64));
    let c_32_i64 = b.local_const(c.ty_i64, ConstSpec::Int(32i64));

    let slot_offs: Vec<usize> = (0..31)
        .map(|s| b.local_const(c.ty_i32, ConstSpec::Int(s * 4)))
        .collect();

    let uav = b
        .call(c.fn_ch.val_id, &[op_ch, cls_uav, c0, c0, i1_0], true, None)
        .unwrap();
    let tid = b.call(c.fn_tid.val_id, &[op_tid], true, None).unwrap();
    let wave_cnt = b
        .call(c.fn_wave_cnt.val_id, &[op_lane_cnt], true, None)
        .unwrap();
    let base_off = b.binop(tid, c128, BINOP_MUL); // 32 dwords * 4 bytes = 128

    let emit_slot = |b: &mut FunctionBody, slot: usize, val: usize| {
        let off = b.binop(base_off, slot_offs[slot], BINOP_ADD);
        emit_store_dword(b, &c, uav, op_store, off, undef_i32, mask_1, c4, val);
    };

    emit_slot(&mut b, 0, wave_cnt);

    let lane_id = b.call(c.fn_get_lane_id.val_id, &[c0], true, None).unwrap();
    emit_slot(&mut b, 1, lane_id);

    // Optional dx.op.waveGetLaneIndex to verify single BuiltIn deduplication.
    if with_wave_get_lane_index {
        let widx = b
            .call(c.fn_wave_idx.val_id, &[op_lane_idx], true, None)
            .unwrap();
        emit_slot(&mut b, 30, widx);
    }

    // 1. V_CNDMASK_B32
    let p_m0 = b.insertval(undef_pair, c_mask_lo, 0);
    let p_mask = b.insertval(p_m0, c_mask_hi, 1);
    let p_s0 = b.insertval(undef_pair, c100, 0);
    let p_src = b.insertval(p_s0, c200, 1);
    let v_cnd = b
        .call(c.fn_cndmask.val_id, &[c0, p_mask, p_src], true, None)
        .unwrap();
    emit_slot(&mut b, 2, v_cnd);

    // 2. BFI
    let v_bfi = b
        .call(
            c.fn_bfi.val_id,
            &[c0, c_bfi_mask, c_bfi_src1, c_bfi_src2],
            true,
            None,
        )
        .unwrap();
    emit_slot(&mut b, 3, v_bfi);

    // 3..5. Min3/Max3/Med3_F32
    let v_min3f = b
        .call(c.fn_min3_f32.val_id, &[c0, f_neg25, f_1, f_05], true, None)
        .unwrap();
    let v_max3f = b
        .call(c.fn_max3_f32.val_id, &[c0, f_neg25, f_1, f_05], true, None)
        .unwrap();
    let v_med3f = b
        .call(c.fn_med3_f32.val_id, &[c0, f_neg25, f_1, f_05], true, None)
        .unwrap();
    let r4 = b.cast(v_min3f, c.ty_i32, CAST_BITCAST);
    let r5 = b.cast(v_max3f, c.ty_i32, CAST_BITCAST);
    let r6 = b.cast(v_med3f, c.ty_i32, CAST_BITCAST);
    emit_slot(&mut b, 4, r4);
    emit_slot(&mut b, 5, r5);
    emit_slot(&mut b, 6, r6);

    // 6..8. Min3/Max3/Med3_U32
    let v_min3u = b
        .call(
            c.fn_min3_u32.val_id,
            &[c0, u_8000, u_7fff, u_ffff],
            true,
            None,
        )
        .unwrap();
    let v_max3u = b
        .call(
            c.fn_max3_u32.val_id,
            &[c0, u_8000, u_7fff, u_ffff],
            true,
            None,
        )
        .unwrap();
    let v_med3u = b
        .call(
            c.fn_med3_u32.val_id,
            &[c0, u_8000, u_7fff, u_ffff],
            true,
            None,
        )
        .unwrap();
    emit_slot(&mut b, 7, v_min3u);
    emit_slot(&mut b, 8, v_max3u);
    emit_slot(&mut b, 9, v_med3u);

    // 9. V_ALIGNBYTE_B32 (sel = 0, 1, 3, 4)
    let v_ab0 = b
        .call(c.fn_alignbyte.val_id, &[c0, c_hi, c_lo, c0], true, None)
        .unwrap();
    let v_ab1 = b
        .call(c.fn_alignbyte.val_id, &[c0, c_hi, c_lo, c1], true, None)
        .unwrap();
    let v_ab3 = b
        .call(c.fn_alignbyte.val_id, &[c0, c_hi, c_lo, c3], true, None)
        .unwrap();
    let v_ab4 = b
        .call(c.fn_alignbyte.val_id, &[c0, c_hi, c_lo, c4], true, None)
        .unwrap();
    emit_slot(&mut b, 10, v_ab0);
    emit_slot(&mut b, 11, v_ab1);
    emit_slot(&mut b, 12, v_ab3);
    emit_slot(&mut b, 13, v_ab4);

    // 10..11. V_PK_MAX_F16 / V_PK_MIN_F16
    let v_pk_max = b
        .call(c.fn_pk_max_f16.val_id, &[c0, hp_a, hp_b], true, None)
        .unwrap();
    let v_pk_min = b
        .call(c.fn_pk_min_f16.val_id, &[c0, hp_a, hp_b], true, None)
        .unwrap();
    let pk_mx0 = b.extractval(v_pk_max, 0);
    let pk_mx1 = b.extractval(v_pk_max, 1);
    let pk_mn0 = b.extractval(v_pk_min, 0);
    let pk_mn1 = b.extractval(v_pk_min, 1);
    let r14 = b.cast(pk_mx0, c.ty_i32, CAST_BITCAST);
    let r15 = b.cast(pk_mx1, c.ty_i32, CAST_BITCAST);
    let r16 = b.cast(pk_mn0, c.ty_i32, CAST_BITCAST);
    let r17 = b.cast(pk_mn1, c.ty_i32, CAST_BITCAST);
    emit_slot(&mut b, 14, r14);
    emit_slot(&mut b, 15, r15);
    emit_slot(&mut b, 16, r16);
    emit_slot(&mut b, 17, r17);

    // 12. S_BCNT1_U64
    let p_bc0 = b.insertval(undef_pair, c_bcnt_lo, 0);
    let p_bc = b.insertval(p_bc0, c_bcnt_hi, 1);
    let v_bcnt = b
        .call(c.fn_bcnt1_u64.val_id, &[c0, p_bc], true, None)
        .unwrap();
    emit_slot(&mut b, 18, v_bcnt);

    // 13. ReadLane.i32 with dynamic lane index (lane + 1) & 3
    let tid_p10 = b.binop(tid, c10, BINOP_ADD);
    let lane_p1 = b.binop(lane_id, c1, BINOP_ADD);
    let dyn_idx = b.binop(lane_p1, c3, BINOP_AND);
    let v_rl = b
        .call(c.fn_read_lane.val_id, &[c0, tid_p10, dyn_idx], true, None)
        .unwrap();
    emit_slot(&mut b, 19, v_rl);

    // 14. MakeUniform.i32
    let tid_p100 = b.binop(tid, c100, BINOP_ADD);
    let v_mu32 = b
        .call(c.fn_make_uniform_i32.val_id, &[c0, tid_p100], true, None)
        .unwrap();
    emit_slot(&mut b, 20, v_mu32);

    // 15. MakeUniform.i64
    let tid_i64 = b.cast(tid_p100, c.ty_i64, CAST_ZEXT);
    let val_i64 = b.binop(tid_i64, c_hi64_tag, BINOP_OR);
    let v_mu64 = b
        .call(c.fn_make_uniform_i64.val_id, &[c0, val_i64], true, None)
        .unwrap();
    let mu64_lo = b.cast(v_mu64, c.ty_i32, CAST_TRUNC);
    let mu64_hi64 = b.binop(v_mu64, c_32_i64, BINOP_LSHR);
    let mu64_hi = b.cast(mu64_hi64, c.ty_i32, CAST_TRUNC);
    emit_slot(&mut b, 21, mu64_lo);
    emit_slot(&mut b, 22, mu64_hi);

    // 16. Ballot64
    let is_odd = b.binop(lane_id, c1, BINOP_AND);
    let v_ballot = b
        .call(c.fn_ballot64.val_id, &[c0, is_odd], true, None)
        .unwrap();
    let bal_lo = b.extractval(v_ballot, 0);
    let bal_hi = b.extractval(v_ballot, 1);
    emit_slot(&mut b, 23, bal_lo);
    emit_slot(&mut b, 24, bal_hi);

    // 17. MBCNT64 (all-ones and odd-lane ballot)
    let p_all0 = b.insertval(undef_pair, c_all_ones, 0);
    let p_all = b.insertval(p_all0, c_all_ones, 1);
    let v_mbcnt_all = b
        .call(c.fn_mbcnt64.val_id, &[c0, p_all], true, None)
        .unwrap();
    let v_mbcnt_odd = b
        .call(c.fn_mbcnt64.val_id, &[c0, v_ballot], true, None)
        .unwrap();
    emit_slot(&mut b, 25, v_mbcnt_all);
    emit_slot(&mut b, 26, v_mbcnt_odd);

    // 18. WaveMin_U32
    let big_tid = b.binop(u_8000, tid, BINOP_ADD);
    let v_wmin = b
        .call(c.fn_wave_min_u32.val_id, &[c0, big_tid], true, None)
        .unwrap();
    emit_slot(&mut b, 27, v_wmin);

    // 19..20. LaneSwizzle.i32 (XOR fast path + general BitMode preserving Wave64 bit 5)
    let v_sw_xor = b
        .call(c.fn_lane_swizzle.val_id, &[c0, tid, c_swiz_xor], true, None)
        .unwrap();
    let v_sw_bcast = b
        .call(
            c.fn_lane_swizzle.val_id,
            &[c0, tid, c_swiz_bcast],
            true,
            None,
        )
        .unwrap();
    emit_slot(&mut b, 28, v_sw_xor);
    emit_slot(&mut b, 29, v_sw_bcast);

    b.ret_void();
    m.attach(c.fn_main, b);
    m.finish_compute()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn console_alu_all_20_compile_validate_and_dedup_builtin() {
    let dxbc = build_all_20_dxbc(true);
    let spv = compile_cs(&dxbc).expect("compile all 20 console ALU/wave intrinsics");

    assert_clean_caps_and_types(&spv);
    assert!(has_cap(&spv, CAP_GROUP_NON_UNIFORM));
    assert!(has_cap(&spv, CAP_GROUP_NON_UNIFORM_ARITHMETIC));
    assert!(has_cap(&spv, CAP_GROUP_NON_UNIFORM_BALLOT));
    assert!(has_cap(&spv, CAP_GROUP_NON_UNIFORM_SHUFFLE));

    // Exactly ONE SubgroupLocalInvocationId variable shared across dx.op.waveGetLaneIndex
    // and xbox.{GetLaneID, V_CNDMASK_B32, MBCNT64, LaneSwizzle.i32}.
    assert_eq!(
        count_builtin_vars(&spv, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID),
        1,
        "expected exactly one SubgroupLocalInvocationId input variable"
    );

    // Verify key instructions emitted.
    assert!(count_op(&spv, OP_NOT) >= 1, "BFI OpNot");
    assert!(
        count_op(&spv, OP_BIT_COUNT) >= 4,
        "S_BCNT1_U64 + MBCNT64 x2 OpBitCount"
    );
    assert!(
        count_op(&spv, OP_U_GREATER_THAN_EQUAL) >= 3,
        "V_CNDMASK_B32 + MBCNT64 x2"
    );
    assert!(
        count_op(&spv, OP_GROUP_NON_UNIFORM_SHUFFLE_XOR) >= 1,
        "LaneSwizzle XOR fast path"
    );
    assert!(
        count_op(&spv, OP_GROUP_NON_UNIFORM_SHUFFLE) >= 2,
        "ReadLane + LaneSwizzle BitMode"
    );
    assert!(
        count_op(&spv, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST) >= 3,
        "MakeUniform i32 + i64(x2)"
    );
    assert!(count_op(&spv, OP_GROUP_NON_UNIFORM_BALLOT) >= 1, "Ballot64");
    assert!(
        count_op(&spv, OP_GROUP_NON_UNIFORM_U_MIN) >= 1,
        "WaveMin_U32"
    );
    assert!(
        count_glsl_ext(&spv, GLSL_FMIN) >= 5,
        "Min3_F32 + Med3_F32 + V_PK_MIN_F16"
    );
    assert!(
        count_glsl_ext(&spv, GLSL_FMAX) >= 5,
        "Max3_F32 + Med3_F32 + V_PK_MAX_F16"
    );
    assert!(count_glsl_ext(&spv, GLSL_UMIN) >= 4, "Min3_U32 + Med3_U32");
    assert!(count_glsl_ext(&spv, GLSL_UMAX) >= 4, "Max3_U32 + Med3_U32");

    // Verify OpEntryPoint interface list contains the single SubgroupLocalInvocationId var.
    let spv_insts = iter_spv(&spv);
    let lane_var_id = spv_insts
        .iter()
        .find(|i| {
            i.op == OP_DECORATE
                && i.ops.get(1) == Some(&DEC_BUILTIN)
                && i.ops.get(2) == Some(&BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID)
        })
        .and_then(|i| i.ops.first().copied())
        .expect("lane var id");
    let ep = spv_insts
        .iter()
        .find(|i| i.op == OP_ENTRY_POINT)
        .expect("OpEntryPoint");
    assert!(
        ep.ops.contains(&lane_var_id),
        "SubgroupLocalInvocationId var must appear in OpEntryPoint interface"
    );

    // Offline audit sync: 0 unsupported intrinsics / call issues.
    let summary = scan_bytes(&dxbc);
    assert_eq!(summary.containers_total, 1);
    assert!(
        summary.unsupported_intrinsics.is_empty(),
        "unexpected unsupported_intrinsics: {:?}",
        summary.unsupported_intrinsics
    );

    validate_with_spirv_val(&spv);
}

#[test]
fn console_alu_fail_closed_negative_matrix() {
    // 1. Defined body on a console ALU intrinsic.
    {
        let mut m = ModuleBuilder::new();
        let ty_void = m.add_type(TypeSpec::Void);
        let ty_i32 = m.add_type(TypeSpec::Int(32));
        let ty_main = m.add_fn_type(ty_void, &[], false);
        let ty_op = m.add_fn_type(ty_i32, &[ty_i32], false);
        let fn_main = m.add_function(ty_main, false, Some("main"));
        let fn_bad = m.add_function(ty_op, false, Some("xbox.GetLaneID"));
        m.set_entry_metadata(ty_i32, fn_main.val_id, [1, 1, 1]);

        let mut bb = m.begin_body(fn_bad, 1);
        let c0 = bb.local_const(ty_i32, ConstSpec::Int(0));
        bb.records.push((10, vec![ty_i32 as u64, bb.rel(c0)])); // ret i32 0
        m.attach(fn_bad, bb);

        let mut bm = m.begin_body(fn_main, 1);
        let c0 = bm.local_const(ty_i32, ConstSpec::Int(0));
        let _ = bm.call(fn_bad.val_id, &[c0], true, None);
        bm.ret_void();
        m.attach(fn_main, bm);

        let err = compile_cs(&m.finish_compute()).expect_err("defined body must fail");
        assert!(matches!(err, ShaderBridgeError::UnsupportedDxil(_)));
    }

    // 2. Varargs declaration -> compile fails closed AND audit reports "varargs".
    {
        let mut m = ModuleBuilder::new();
        let ty_void = m.add_type(TypeSpec::Void);
        let ty_i32 = m.add_type(TypeSpec::Int(32));
        let ty_main = m.add_fn_type(ty_void, &[], false);
        let ty_vararg = m.add_fn_type(ty_i32, &[ty_i32], true);
        let fn_main = m.add_function(ty_main, false, Some("main"));
        let fn_bad = m.add_function(ty_vararg, true, Some("xbox.GetLaneID"));
        m.set_entry_metadata(ty_i32, fn_main.val_id, [1, 1, 1]);

        let mut bm = m.begin_body(fn_main, 1);
        let c0 = bm.local_const(ty_i32, ConstSpec::Int(0));
        let _ = bm.call(fn_bad.val_id, &[c0], true, None);
        bm.ret_void();
        m.attach(fn_main, bm);

        let dxbc = m.finish_compute();
        assert!(matches!(
            compile_cs(&dxbc),
            Err(ShaderBridgeError::UnsupportedDxil(_))
        ));
        let summary = scan_bytes(&dxbc);
        assert!(
            summary
                .unsupported_intrinsics
                .iter()
                .any(|h| h.kind == "varargs"),
            "expected varargs audit issue, got {:?}",
            summary.unsupported_intrinsics
        );
    }

    // 3. Wrong arity / arg type (4-arg BFI without opcode tag / wrong type for S_BCNT1_U64 / Ballot64)
    {
        let mut m = ModuleBuilder::new();
        let ty_void = m.add_type(TypeSpec::Void);
        let ty_i32 = m.add_type(TypeSpec::Int(32));
        let ty_main = m.add_fn_type(ty_void, &[], false);
        let ty_bad = m.add_fn_type(ty_i32, &[ty_i32, ty_i32], false);
        let fn_main = m.add_function(ty_main, false, Some("main"));
        let fn_bad = m.add_function(ty_bad, true, Some("xbox.S_BCNT1_U64"));
        m.set_entry_metadata(ty_i32, fn_main.val_id, [1, 1, 1]);

        let mut bm = m.begin_body(fn_main, 1);
        let c0 = bm.local_const(ty_i32, ConstSpec::Int(0));
        let _ = bm.call(fn_bad.val_id, &[c0, c0], true, None);
        bm.ret_void();
        m.attach(fn_main, bm);

        let dxbc = m.finish_compute();
        assert!(matches!(
            compile_cs(&dxbc),
            Err(ShaderBridgeError::UnsupportedDxil(_))
        ));
        let summary = scan_bytes(&dxbc);
        assert!(
            summary
                .unsupported_intrinsics
                .iter()
                .any(|h| h.kind == "bad_signature"),
            "expected bad_signature audit issue, got {:?}",
            summary.unsupported_intrinsics
        );
    }

    // 4. LaneSwizzle.i32 dynamic pattern -> compile fails closed AND audit reports "dynamic_pattern".
    {
        let mut m = ModuleBuilder::new();
        let c = init_common(&mut m, [1, 1, 1]);
        let mut bm = m.begin_body(c.fn_main, 1);
        let op_tid = bm.local_const(
            c.ty_i32,
            ConstSpec::Int(DXOP_FLATTENED_THREAD_ID_IN_GROUP as i64),
        );
        let c0 = bm.local_const(c.ty_i32, ConstSpec::Int(0));
        let dyn_pat = bm.call(c.fn_tid.val_id, &[op_tid], true, None).unwrap();
        let _ = bm.call(c.fn_lane_swizzle.val_id, &[c0, c0, dyn_pat], true, None);
        bm.ret_void();
        m.attach(c.fn_main, bm);

        let dxbc = m.finish_compute();
        assert!(matches!(
            compile_cs(&dxbc),
            Err(ShaderBridgeError::UnsupportedDxil(_))
        ));
        let summary = scan_bytes(&dxbc);
        assert!(
            summary
                .unsupported_intrinsics
                .iter()
                .any(|h| h.kind == "dynamic_pattern"),
            "expected dynamic_pattern audit issue, got {:?}",
            summary.unsupported_intrinsics
        );
    }

    // 5. LaneSwizzle.i32 extended/out-of-range modes: QuadMode (0x8000), Rotate (0xC001), 0x1_0000, -1.
    for bad_pat in [0x8000i64, 0xC001i64, 0x1_0000i64, -1i64] {
        let mut m = ModuleBuilder::new();
        let c = init_common(&mut m, [1, 1, 1]);
        let mut bm = m.begin_body(c.fn_main, 1);
        let c0 = bm.local_const(c.ty_i32, ConstSpec::Int(0));
        let pat = bm.local_const(c.ty_i32, ConstSpec::Int(bad_pat));
        let _ = bm.call(c.fn_lane_swizzle.val_id, &[c0, c0, pat], true, None);
        bm.ret_void();
        m.attach(c.fn_main, bm);

        let dxbc = m.finish_compute();
        assert!(
            matches!(
                compile_cs(&dxbc),
                Err(ShaderBridgeError::UnsupportedDxil(_))
            ),
            "pattern {bad_pat:#x} must fail closed"
        );
        let summary = scan_bytes(&dxbc);
        assert!(
            summary
                .unsupported_intrinsics
                .iter()
                .any(|h| h.kind == "unsupported_swizzle_mode"),
            "expected unsupported_swizzle_mode audit issue for {bad_pat:#x}, got {:?}",
            summary.unsupported_intrinsics
        );
    }

    // 6. Void return type mismatch.
    {
        let mut m = ModuleBuilder::new();
        let ty_void = m.add_type(TypeSpec::Void);
        let ty_i32 = m.add_type(TypeSpec::Int(32));
        let ty_main = m.add_fn_type(ty_void, &[], false);
        let ty_bad = m.add_fn_type(ty_void, &[ty_i32], false);
        let fn_main = m.add_function(ty_main, false, Some("main"));
        let fn_bad = m.add_function(ty_bad, true, Some("xbox.GetLaneID"));
        m.set_entry_metadata(ty_i32, fn_main.val_id, [1, 1, 1]);

        let mut bm = m.begin_body(fn_main, 1);
        let c0 = bm.local_const(ty_i32, ConstSpec::Int(0));
        let _ = bm.call(fn_bad.val_id, &[c0], false, None);
        bm.ret_void();
        m.attach(fn_main, bm);

        assert!(matches!(
            compile_cs(&m.finish_compute()),
            Err(ShaderBridgeError::UnsupportedDxil(_))
        ));
    }

    // 7. Call-site fnty mismatch.
    {
        let mut m = ModuleBuilder::new();
        let c = init_common(&mut m, [1, 1, 1]);
        let ty_wrong = m.add_fn_type(c.ty_f32, &[c.ty_i32], false);
        let mut bm = m.begin_body(c.fn_main, 1);
        let c0 = bm.local_const(c.ty_i32, ConstSpec::Int(0));
        let _ = bm.call(c.fn_get_lane_id.val_id, &[c0], true, Some(ty_wrong));
        bm.ret_void();
        m.attach(c.fn_main, bm);

        assert!(matches!(
            compile_cs(&m.finish_compute()),
            Err(ShaderBridgeError::UnsupportedDxil(_))
        ));
    }
}

unsafe fn com_release(ptr: *mut c_void) {
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) };
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run locally under heavy.lock with --ignored --nocapture)"]
fn dxil_console_alu_all_20_e2e() {
    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    const LANES: usize = 64;
    const STRIDE_DWORDS: usize = 32;
    const UAV_BYTES: u64 = (LANES * STRIDE_DWORDS * 4) as u64;

    let mut got = vec![0u32; LANES * STRIDE_DWORDS];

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
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        let mut uav_ptr: *mut c_void = std::ptr::null_mut();
        let mut readback_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(UAV_BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_COMMON,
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

        let uav_vt = &*(*(uav_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let uav_va = (uav_vt.get_gpu_virtual_address)(uav_ptr);

        let nyrs = uav0_root_sig().encode();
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

        let cs_dxbc = build_all_20_dxbc(true);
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
        let b_prep = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_prep.as_ptr());
        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, 0, uav_va);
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
        std::ptr::copy_nonoverlapping(
            rb_map as *const u8,
            got.as_mut_ptr() as *mut u8,
            UAV_BYTES as usize,
        );
        (rb_vt.unmap)(readback_ptr, 0, std::ptr::null());

        com_release(pso_ptr);
        com_release(rs_ptr);
        com_release(readback_ptr);
        com_release(uav_ptr);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
    }

    drop(dev);
    drop(host);

    let sg_size = got[0] as usize;
    assert!(
        sg_size >= 4 && sg_size <= 64 && sg_size.is_power_of_two(),
        "unexpected SubgroupSize {sg_size}"
    );
    let odd_full_mask: u64 = 0x5555_5555_AAAA_AAAAu64;
    let active_mask: u64 = if sg_size == 64 {
        u64::MAX
    } else {
        (1u64 << sg_size) - 1
    };
    let exp_ballot_odd: u64 = 0xAAAA_AAAA_AAAA_AAAAu64 & active_mask;

    let bfi_exp = (0x00FF_0F0Fu32 & 0xABCD_1234u32) | (!0x00FF_0F0Fu32 & 0x5555_AAAAu32);

    for tid in 0..LANES {
        let base = tid * STRIDE_DWORDS;
        let row = &got[base..base + STRIDE_DWORDS];
        let lane = tid % sg_size;
        let group_base = tid - lane;

        assert_eq!(row[0] as usize, sg_size, "tid {tid} wave_size");
        assert_eq!(row[1] as usize, lane, "tid {tid} GetLaneID");
        assert_eq!(row[30] as usize, lane, "tid {tid} dx.op.waveGetLaneIndex");

        let cnd_bit = (odd_full_mask >> lane) & 1;
        assert_eq!(
            row[2],
            if cnd_bit != 0 { 200 } else { 100 },
            "tid {tid} V_CNDMASK_B32"
        );
        assert_eq!(row[3], bfi_exp, "tid {tid} BFI");
        assert_eq!(row[4], (-2.5f32).to_bits(), "tid {tid} Min3_F32");
        assert_eq!(row[5], 1.0f32.to_bits(), "tid {tid} Max3_F32");
        assert_eq!(row[6], 0.5f32.to_bits(), "tid {tid} Med3_F32");
        assert_eq!(row[7], 0x7FFF_FFFF, "tid {tid} Min3_U32");
        assert_eq!(row[8], 0xFFFF_FFFF, "tid {tid} Max3_U32");
        assert_eq!(row[9], 0x8000_0000, "tid {tid} Med3_U32");
        assert_eq!(row[10], 0x5566_7788, "tid {tid} V_ALIGNBYTE_B32 sel=0");
        assert_eq!(row[11], 0x4455_6677, "tid {tid} V_ALIGNBYTE_B32 sel=1");
        assert_eq!(row[12], 0x2233_4455, "tid {tid} V_ALIGNBYTE_B32 sel=3");
        assert_eq!(row[13], 0x5566_7788, "tid {tid} V_ALIGNBYTE_B32 sel=4");
        assert_eq!(row[14], 1.0f32.to_bits(), "tid {tid} V_PK_MAX_F16.0");
        assert_eq!(row[15], 0.5f32.to_bits(), "tid {tid} V_PK_MAX_F16.1");
        assert_eq!(row[16], (-2.0f32).to_bits(), "tid {tid} V_PK_MIN_F16.0");
        assert_eq!(row[17], (-3.0f32).to_bits(), "tid {tid} V_PK_MIN_F16.1");
        assert_eq!(row[18], 32, "tid {tid} S_BCNT1_U64");
        assert_eq!(
            row[19] as usize,
            group_base + ((lane + 1) & 3) + 10,
            "tid {tid} ReadLane.i32"
        );
        assert_eq!(
            row[20] as usize,
            group_base + 100,
            "tid {tid} MakeUniform.i32"
        );
        assert_eq!(
            row[21] as usize,
            group_base + 100,
            "tid {tid} MakeUniform.i64.lo"
        );
        assert_eq!(row[22], 0x1234, "tid {tid} MakeUniform.i64.hi");
        assert_eq!(row[23], exp_ballot_odd as u32, "tid {tid} Ballot64.lo");
        assert_eq!(
            row[24],
            (exp_ballot_odd >> 32) as u32,
            "tid {tid} Ballot64.hi"
        );
        assert_eq!(row[25] as usize, lane, "tid {tid} MBCNT64(all)");
        assert_eq!(row[26] as usize, lane / 2, "tid {tid} MBCNT64(odd)");
        assert_eq!(
            row[27],
            0x8000_0000 + group_base as u32,
            "tid {tid} WaveMin_U32"
        );
        assert_eq!(row[28] as usize, tid ^ 1, "tid {tid} LaneSwizzle XOR");
        assert_eq!(
            row[29] as usize,
            (tid & !3) | 2,
            "tid {tid} LaneSwizzle BitMode"
        );
    }

    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "dxil_console_alu_all_20_e2e PASS: adapter={adapter_name} sg_size={sg_size} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}
