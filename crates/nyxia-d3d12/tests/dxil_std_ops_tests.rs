#![allow(dead_code)]

//! Clean-room synthetic LLVM 3.7 bitcode tests for lowering the 13 standard
//! `dx.op.*` intrinsics (Batch 1) and `llvm.copysign.f32` in `nyxia-d3d12`.
//!
//! All bitcode is hand-built in pure Rust from public LLVM 3.7 / DXIL / SPIR-V 1.6
//! specifications. No external compiler, fixture bytes, or title data is used.

use std::io::Write;
use std::process::{Command, Stdio};

use gantry_host_api::pipeline::ShaderStage;
use nyxia_d3d12::dxbc::{DXBC_MAGIC, compile_dxbc_to_spirv_with_root};
use nyxia_d3d12::dxil::{DXIL_MAGIC, LLVM_BITCODE_MAGIC};
use nyxia_d3d12::dxil_scan::{DxilScanOptions, DxilScanSummary, DxilScanner};
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::shader::{SPIRV_MAGIC, ShaderBridgeError};

// Batch-1 DXIL opcodes.
const DXOP_COUNTBITS: u32 = 31;
const DXOP_FIRSTBIT_LO: u32 = 32;
const DXOP_FIRSTBIT_HI: u32 = 33;
const DXOP_FIRSTBIT_SHI: u32 = 34; // intentionally unsupported
const DXOP_IBFE: u32 = 51;
const DXOP_UBFE: u32 = 52;
const DXOP_CREATE_HANDLE: u32 = 57;
const DXOP_FLATTENED_THREAD_ID_IN_GROUP: u32 = 96;
const DXOP_WAVE_IS_FIRST_LANE: u32 = 110;
const DXOP_WAVE_GET_LANE_INDEX: u32 = 111;
const DXOP_WAVE_GET_LANE_COUNT: u32 = 112;
const DXOP_WAVE_ACTIVE_BALLOT: u32 = 116;
const DXOP_WAVE_PREFIX_OP: u32 = 121;
const DXOP_LEGACY_F32_TO_F16: u32 = 130;
const DXOP_LEGACY_F16_TO_F32: u32 = 131;
const DXOP_WAVE_ALL_BIT_COUNT: u32 = 135;
const DXOP_WAVE_PREFIX_BIT_COUNT: u32 = 136;
const DXOP_RAW_BUFFER_STORE: u32 = 140;

// LLVM 3.7 binary / cast / icmp opcodes.
const BINOP_ADD: u64 = 0;
const BINOP_MUL: u64 = 2;
const BINOP_AND: u64 = 10;
const CAST_ZEXT: u64 = 1;
const CAST_UITOFP: u64 = 5;
const CAST_BITCAST: u64 = 11;
const ICMP_EQ: u64 = 32;

// SPIR-V opcodes & constants used in assertions.
const OP_EXT_INST: u16 = 12;
const OP_ENTRY_POINT: u16 = 15;
const OP_CAPABILITY: u16 = 17;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_BITCAST: u16 = 124;
const OP_I_SUB: u16 = 130;
const OP_SELECT: u16 = 169;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_AND: u16 = 199;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_BIT_COUNT: u16 = 205;
const OP_DP_DX: u16 = 207;
const OP_GROUP_NON_UNIFORM_ELECT: u16 = 333;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
const OP_GROUP_NON_UNIFORM_I_MUL: u16 = 351;
const OP_GROUP_NON_UNIFORM_F_MUL: u16 = 352;

const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;
const GLSL_FIND_I_LSB: u32 = 73;
const GLSL_FIND_U_MSB: u32 = 75;

const CAP_FLOAT16: u32 = 9;
const CAP_INT64: u32 = 11;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;

const SC_INPUT: u32 = 1;
const DEC_BUILTIN: u32 = 11;
const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;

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

    fn icmp(&mut self, lhs: usize, rhs: usize, pred: u64) -> usize {
        let ops = vec![self.rel(lhs), self.rel(rhs), pred];
        let id = self.nv;
        self.nv += 1;
        self.records.push((28, ops));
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

    fn finish_stage(self, kind: u16, major: u8, minor: u8) -> Vec<u8> {
        let mut bw = BitWriter::new();
        bw.enter_subblock(8, 4);

        bw.enter_subblock(17, 4);
        for spec in &self.types {
            match spec {
                TypeSpec::Void => bw.unabbrev(2, &[]),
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
        let dxil = build_dxil_chunk(kind, major, minor, &bitcode);
        build_dxbc_container(&[(b"DXIL", &dxil)])
    }

    fn finish_compute(self) -> Vec<u8> {
        self.finish_stage(5, 6, 0)
    }
}

fn emit_const(bw: &mut BitWriter, spec: &ConstSpec) {
    match spec {
        ConstSpec::Undef => bw.unabbrev(3, &[]),
        ConstSpec::Int(v) => bw.unabbrev(4, &[encode_sign_rotated(*v)]),
        ConstSpec::Float(bits) => bw.unabbrev(6, &[u64::from(*bits)]),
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

fn assert_no_cap(words: &[u32], cap: u32) {
    assert!(
        !caps_in(words).contains(&cap),
        "SPIR-V must not declare capability {cap}"
    );
}

fn assert_cap_once(words: &[u32], cap: u32) {
    let n = caps_in(words).into_iter().filter(|&c| c == cap).count();
    assert_eq!(n, 1, "expected capability {cap} exactly once, got {n}");
}

fn has_op(words: &[u32], op: u16) -> bool {
    iter_spv(words).iter().any(|i| i.op == op)
}

fn has_glsl_ext(words: &[u32], ext_inst: u32) -> bool {
    iter_spv(words)
        .iter()
        .any(|i| i.op == OP_EXT_INST && i.ops.get(3) == Some(&ext_inst))
}

fn compile_stage(
    dxbc: &[u8],
    stage: ShaderStage,
    root_sig: Option<&NyrsRootSignature>,
) -> Result<Vec<u32>, ShaderBridgeError> {
    compile_dxbc_to_spirv_with_root(dxbc, stage, root_sig)
}

fn compile_cs(
    dxbc: &[u8],
    root_sig: Option<&NyrsRootSignature>,
) -> Result<Vec<u32>, ShaderBridgeError> {
    compile_stage(dxbc, ShaderStage::Compute, root_sig)
}

fn audit_dxbc(dxbc: &[u8]) -> DxilScanSummary {
    let mut scanner = DxilScanner::new(DxilScanOptions::default());
    scanner.scan_bytes(dxbc);
    scanner.finish()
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

struct CommonTypes {
    ty_void: usize,
    ty_i1: usize,
    ty_i8: usize,
    ty_i32: usize,
    ty_i64: usize,
    ty_f32: usize,
    ty_handle: usize,
    ty_four_i32: usize,
    ty_main: usize,
    fn_main: FuncHandle,
    fn_ch: FuncHandle,
    fn_raw_store_i32: FuncHandle,
    fn_unary_i32: FuncHandle,
    fn_unary_i32_i32: FuncHandle,
    fn_unary_f32: FuncHandle,
    fn_bfe: FuncHandle,
    fn_f32_to_f16: FuncHandle,
    fn_f16_to_f32: FuncHandle,
    fn_tid_flat: FuncHandle,
    fn_lane_idx: FuncHandle,
    fn_lane_cnt: FuncHandle,
    fn_wave_first: FuncHandle,
    fn_wave_ballot: FuncHandle,
    fn_wave_prefix_i32: FuncHandle,
    fn_wave_prefix_f32: FuncHandle,
    fn_wave_bit_cnt: FuncHandle,
    fn_copysign_f32: FuncHandle,
}

fn init_common(m: &mut ModuleBuilder, with_uav0: bool, tg: [u32; 3]) -> CommonTypes {
    let ty_void = m.add_type(TypeSpec::Void);
    let ty_i1 = m.add_type(TypeSpec::Int(1));
    let ty_i8 = m.add_type(TypeSpec::Int(8));
    let ty_i32 = m.add_type(TypeSpec::Int(32));
    let ty_i64 = m.add_type(TypeSpec::Int(64));
    let ty_f32 = m.add_type(TypeSpec::Float);
    let ty_opaque = m.add_type(TypeSpec::Opaque);
    let ty_handle = m.add_type(TypeSpec::Struct(vec![ty_opaque]));
    let ty_four_i32 = m.add_type(TypeSpec::Struct(vec![ty_i32, ty_i32, ty_i32, ty_i32]));

    let ty_main = m.add_fn_type(ty_void, &[], false);
    let ty_ch = m.add_fn_type(ty_handle, &[ty_i32, ty_i8, ty_i32, ty_i32, ty_i1], false);
    let ty_raw_store = m.add_fn_type(
        ty_void,
        &[
            ty_i32, ty_handle, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i8, ty_i32,
        ],
        false,
    );
    let ty_u_i32 = m.add_fn_type(ty_i32, &[ty_i32, ty_i32], false);
    let ty_u_f32 = m.add_fn_type(ty_f32, &[ty_i32, ty_f32], false);
    let ty_bfe = m.add_fn_type(ty_i32, &[ty_i32, ty_i32, ty_i32, ty_i32], false);
    let ty_f32_to_i32 = m.add_fn_type(ty_i32, &[ty_i32, ty_f32], false);
    let ty_i32_to_f32 = m.add_fn_type(ty_f32, &[ty_i32, ty_i32], false);
    let ty_null_i32 = m.add_fn_type(ty_i32, &[ty_i32], false);
    let ty_null_i1 = m.add_fn_type(ty_i1, &[ty_i32], false);
    let ty_ballot = m.add_fn_type(ty_four_i32, &[ty_i32, ty_i1], false);
    let ty_prefix_i32 = m.add_fn_type(ty_i32, &[ty_i32, ty_i32, ty_i8, ty_i8], false);
    let ty_prefix_f32 = m.add_fn_type(ty_f32, &[ty_i32, ty_f32, ty_i8, ty_i8], false);
    let ty_bit_cnt = m.add_fn_type(ty_i32, &[ty_i32, ty_i1], false);
    let ty_copysign = m.add_fn_type(ty_f32, &[ty_f32, ty_f32], false);

    let fn_main = m.add_function(ty_main, false, Some("main"));
    let fn_ch = m.add_function(ty_ch, true, Some("dx.op.createHandle"));
    let fn_raw_store_i32 = m.add_function(ty_raw_store, true, Some("dx.op.rawBufferStore.i32"));
    let fn_unary_i32 = m.add_function(ty_u_i32, true, Some("dx.op.unary.i32"));
    let fn_unary_i32_i32 = m.add_function(ty_u_i32, true, Some("dx.op.unaryBits.i32"));
    let fn_unary_f32 = m.add_function(ty_u_f32, true, Some("dx.op.unary.f32"));
    let fn_bfe = m.add_function(ty_bfe, true, Some("dx.op.tertiary.i32"));
    let fn_f32_to_f16 = m.add_function(ty_f32_to_i32, true, Some("dx.op.legacyF32ToF16.f32"));
    let fn_f16_to_f32 = m.add_function(ty_i32_to_f32, true, Some("dx.op.legacyF16ToF32.f32"));
    let fn_tid_flat = m.add_function(
        ty_null_i32,
        true,
        Some("dx.op.flattenedThreadIdInGroup.i32"),
    );
    let fn_lane_idx = m.add_function(ty_null_i32, true, Some("dx.op.waveGetLaneIndex.i32"));
    let fn_lane_cnt = m.add_function(ty_null_i32, true, Some("dx.op.waveGetLaneCount.i32"));
    let fn_wave_first = m.add_function(ty_null_i1, true, Some("dx.op.waveIsFirstLane.i1"));
    let fn_wave_ballot = m.add_function(ty_ballot, true, Some("dx.op.waveActiveBallot.i1"));
    let fn_wave_prefix_i32 = m.add_function(ty_prefix_i32, true, Some("dx.op.wavePrefixOp.i32"));
    let fn_wave_prefix_f32 = m.add_function(ty_prefix_f32, true, Some("dx.op.wavePrefixOp.f32"));
    let fn_wave_bit_cnt = m.add_function(ty_bit_cnt, true, Some("dx.op.waveAllBitCount.i1"));
    let fn_copysign_f32 = m.add_function(ty_copysign, true, Some("llvm.copysign.f32"));

    if with_uav0 {
        m.set_resources_metadata(ty_i32, &[(1, "u0", 0, 0, 0, 1, 11)]);
    }
    m.set_entry_metadata(ty_i32, fn_main.val_id, tg);

    CommonTypes {
        ty_void,
        ty_i1,
        ty_i8,
        ty_i32,
        ty_i64,
        ty_f32,
        ty_handle,
        ty_four_i32,
        ty_main,
        fn_main,
        fn_ch,
        fn_raw_store_i32,
        fn_unary_i32,
        fn_unary_i32_i32,
        fn_unary_f32,
        fn_bfe,
        fn_f32_to_f16,
        fn_f16_to_f32,
        fn_tid_flat,
        fn_lane_idx,
        fn_lane_cnt,
        fn_wave_first,
        fn_wave_ballot,
        fn_wave_prefix_i32,
        fn_wave_prefix_f32,
        fn_wave_bit_cnt,
        fn_copysign_f32,
    }
}

fn emit_store_dword(
    b: &mut FunctionBody,
    c: &CommonTypes,
    uav_h: usize,
    op_store: usize,
    offset: usize,
    undef_i32: usize,
    mask_1: usize,
    align_4: usize,
    val: usize,
) {
    b.call(
        c.fn_raw_store_i32.val_id,
        &[
            op_store, uav_h, offset, undef_i32, val, undef_i32, undef_i32, undef_i32, mask_1,
            align_4,
        ],
        false,
        None,
    );
}

// ---------------------------------------------------------------------------
// Unit / Translator / spirv-val tests (always run)
// ---------------------------------------------------------------------------

#[test]
fn std_bit_ops_compile_and_validate() {
    let mut m = ModuleBuilder::new();
    let c = init_common(&mut m, true, [1, 1, 1]);
    let mut b = m.begin_body(c.fn_main, 1);

    let op_ch = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let op_store = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
    let op_cb = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_COUNTBITS as i64));
    let op_lo = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_FIRSTBIT_LO as i64));
    let op_hi = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_FIRSTBIT_HI as i64));
    let op_ibfe = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_IBFE as i64));
    let op_ubfe = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_UBFE as i64));
    let cls_uav = b.local_const(c.ty_i8, ConstSpec::Int(1));
    let i1_0 = b.local_const(c.ty_i1, ConstSpec::Int(0));
    let mask_1 = b.local_const(c.ty_i8, ConstSpec::Int(1));
    let undef = b.local_const(c.ty_i32, ConstSpec::Undef);
    let c0 = b.local_const(c.ty_i32, ConstSpec::Int(0));
    let c1 = b.local_const(c.ty_i32, ConstSpec::Int(1));
    let c4 = b.local_const(c.ty_i32, ConstSpec::Int(4));
    let c10 = b.local_const(c.ty_i32, ConstSpec::Int(10));
    let c28 = b.local_const(c.ty_i32, ConstSpec::Int(28));
    let c32 = b.local_const(c.ty_i32, ConstSpec::Int(32));
    let offs: Vec<usize> = (0..8)
        .map(|i| b.local_const(c.ty_i32, ConstSpec::Int(i * 4)))
        .collect();
    let c_hi = b.local_const(c.ty_i32, ConstSpec::Int(0x8000_0000u32 as i64));
    let c_all = b.local_const(c.ty_i32, ConstSpec::Int(0xFFFF_FFFFu32 as i64));

    let uav = b
        .call(c.fn_ch.val_id, &[op_ch, cls_uav, c0, c0, i1_0], true, None)
        .unwrap();
    let r_cb = b
        .call(c.fn_unary_i32_i32.val_id, &[op_cb, c_all], true, None)
        .unwrap();
    let r_lo = b
        .call(c.fn_unary_i32_i32.val_id, &[op_lo, c1], true, None)
        .unwrap();
    let r_hi = b
        .call(c.fn_unary_i32_i32.val_id, &[op_hi, c_hi], true, None)
        .unwrap();
    // Edge cases: width=0, offset=28 width=10, offset=32 width=4.
    let r_i0 = b
        .call(c.fn_bfe.val_id, &[op_ibfe, c0, c4, c_all], true, None)
        .unwrap();
    let r_i1 = b
        .call(c.fn_bfe.val_id, &[op_ibfe, c10, c28, c_hi], true, None)
        .unwrap();
    let r_u0 = b
        .call(c.fn_bfe.val_id, &[op_ubfe, c0, c4, c_all], true, None)
        .unwrap();
    let r_u1 = b
        .call(c.fn_bfe.val_id, &[op_ubfe, c10, c28, c_hi], true, None)
        .unwrap();
    let r_u2 = b
        .call(c.fn_bfe.val_id, &[op_ubfe, c4, c32, c_all], true, None)
        .unwrap();

    for (off, val) in offs
        .into_iter()
        .zip([r_cb, r_lo, r_hi, r_i0, r_i1, r_u0, r_u1, r_u2])
    {
        emit_store_dword(&mut b, &c, uav, op_store, off, undef, mask_1, c4, val);
    }
    b.ret_void();
    m.attach(c.fn_main, b);

    let spv = compile_cs(&m.finish_compute(), Some(&uav0_root_sig())).expect("compile bit ops");
    assert!(has_op(&spv, OP_BIT_COUNT), "expected OpBitCount (205)");
    assert!(!has_op(&spv, OP_DP_DX), "must not emit OpDPdx (207)");
    assert!(has_op(&spv, OP_BIT_FIELD_S_EXTRACT));
    assert!(has_op(&spv, OP_BIT_FIELD_U_EXTRACT));
    assert!(has_glsl_ext(&spv, GLSL_FIND_I_LSB));
    assert!(has_glsl_ext(&spv, GLSL_FIND_U_MSB));
    assert!(has_op(&spv, OP_I_SUB));
    assert!(has_op(&spv, OP_SELECT));
    assert_no_cap(&spv, CAP_INT64);
    validate_with_spirv_val(&spv);
}

#[test]
fn std_fp16_legacy_compile_and_validate() {
    let mut m = ModuleBuilder::new();
    let c = init_common(&mut m, true, [1, 1, 1]);
    let mut b = m.begin_body(c.fn_main, 1);

    let op_ch = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let op_store = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
    let op_to16 = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_LEGACY_F32_TO_F16 as i64));
    let op_to32 = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_LEGACY_F16_TO_F32 as i64));
    let cls_uav = b.local_const(c.ty_i8, ConstSpec::Int(1));
    let i1_0 = b.local_const(c.ty_i1, ConstSpec::Int(0));
    let mask_1 = b.local_const(c.ty_i8, ConstSpec::Int(1));
    let undef = b.local_const(c.ty_i32, ConstSpec::Undef);
    let c0 = b.local_const(c.ty_i32, ConstSpec::Int(0));
    let c4 = b.local_const(c.ty_i32, ConstSpec::Int(4));
    let offs: Vec<usize> = (0..5)
        .map(|i| b.local_const(c.ty_i32, ConstSpec::Int(i * 4)))
        .collect();
    let f_0 = b.local_const(c.ty_f32, ConstSpec::Float(0.0f32.to_bits()));
    let f_n0 = b.local_const(c.ty_f32, ConstSpec::Float((-0.0f32).to_bits()));
    let f_15 = b.local_const(c.ty_f32, ConstSpec::Float(1.5f32.to_bits()));
    let f_max = b.local_const(c.ty_f32, ConstSpec::Float(65504.0f32.to_bits()));

    let uav = b
        .call(c.fn_ch.val_id, &[op_ch, cls_uav, c0, c0, i1_0], true, None)
        .unwrap();
    let h0 = b
        .call(c.fn_f32_to_f16.val_id, &[op_to16, f_0], true, None)
        .unwrap();
    let h1 = b
        .call(c.fn_f32_to_f16.val_id, &[op_to16, f_n0], true, None)
        .unwrap();
    let h2 = b
        .call(c.fn_f32_to_f16.val_id, &[op_to16, f_15], true, None)
        .unwrap();
    let h3 = b
        .call(c.fn_f32_to_f16.val_id, &[op_to16, f_max], true, None)
        .unwrap();
    let rt = b
        .call(c.fn_f16_to_f32.val_id, &[op_to32, h2], true, None)
        .unwrap();
    let rt_bits = b.cast(rt, c.ty_i32, CAST_BITCAST);

    for (off, val) in offs.into_iter().zip([h0, h1, h2, h3, rt_bits]) {
        emit_store_dword(&mut b, &c, uav, op_store, off, undef, mask_1, c4, val);
    }
    b.ret_void();
    m.attach(c.fn_main, b);

    let spv = compile_cs(&m.finish_compute(), Some(&uav0_root_sig())).expect("compile fp16 legacy");
    assert!(has_glsl_ext(&spv, GLSL_PACK_HALF_2X16));
    assert!(has_glsl_ext(&spv, GLSL_UNPACK_HALF_2X16));
    assert!(
        iter_spv(&spv)
            .iter()
            .any(|i| i.op == OP_COMPOSITE_EXTRACT && i.ops.get(3) == Some(&0)),
        "expected OpCompositeExtract index 0"
    );
    assert_no_cap(&spv, CAP_FLOAT16);
    assert_no_cap(&spv, CAP_INT64);
    validate_with_spirv_val(&spv);
}

#[test]
fn std_flattened_tid_cs_and_stage_rejection() {
    let build = |kind: u16, stage_uav: bool| -> Vec<u8> {
        let mut m = ModuleBuilder::new();
        let c = init_common(&mut m, stage_uav, [8, 1, 1]);
        let mut b = m.begin_body(c.fn_main, 1);
        let op_tid = b.local_const(
            c.ty_i32,
            ConstSpec::Int(DXOP_FLATTENED_THREAD_ID_IN_GROUP as i64),
        );
        let op_ch = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
        let op_store = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
        let cls_uav = b.local_const(c.ty_i8, ConstSpec::Int(1));
        let i1_0 = b.local_const(c.ty_i1, ConstSpec::Int(0));
        let mask_1 = b.local_const(c.ty_i8, ConstSpec::Int(1));
        let undef = b.local_const(c.ty_i32, ConstSpec::Undef);
        let c0 = b.local_const(c.ty_i32, ConstSpec::Int(0));
        let c4 = b.local_const(c.ty_i32, ConstSpec::Int(4));

        let tid = b.call(c.fn_tid_flat.val_id, &[op_tid], true, None).unwrap();
        if stage_uav {
            let uav = b
                .call(c.fn_ch.val_id, &[op_ch, cls_uav, c0, c0, i1_0], true, None)
                .unwrap();
            emit_store_dword(&mut b, &c, uav, op_store, c0, undef, mask_1, c4, tid);
        }
        b.ret_void();
        m.attach(c.fn_main, b);
        m.finish_stage(kind, 6, 0)
    };

    // Compute succeeds and emits BuiltIn LocalInvocationIndex (29) in OpEntryPoint.
    let spv = compile_cs(&build(5, true), Some(&uav0_root_sig())).expect("CS flattened tid");
    let insts = iter_spv(&spv);
    let builtin_var = insts
        .iter()
        .find(|i| {
            i.op == OP_DECORATE
                && i.ops.get(1) == Some(&DEC_BUILTIN)
                && i.ops.get(2) == Some(&BUILTIN_LOCAL_INVOCATION_INDEX)
        })
        .map(|i| i.ops[0])
        .expect("missing BuiltIn LocalInvocationIndex decoration");
    assert!(
        insts.iter().any(|i| i.op == OP_VARIABLE
            && i.ops.get(1) == Some(&builtin_var)
            && i.ops.get(2) == Some(&SC_INPUT)),
        "expected Input variable for LocalInvocationIndex"
    );
    assert!(
        insts
            .iter()
            .any(|i| i.op == OP_ENTRY_POINT && i.ops.contains(&builtin_var)),
        "LocalInvocationIndex variable must be listed in OpEntryPoint"
    );
    validate_with_spirv_val(&spv);

    // Vertex and Fragment must fail closed.
    let vs_err = compile_stage(&build(1, false), ShaderStage::Vertex, None).unwrap_err();
    assert!(matches!(vs_err, ShaderBridgeError::UnsupportedDxil(_)));
    let ps_err = compile_stage(&build(0, false), ShaderStage::Fragment, None).unwrap_err();
    assert!(matches!(ps_err, ShaderBridgeError::UnsupportedDxil(_)));
}

#[test]
fn std_wave_ops_compile_and_validate() {
    let mut m = ModuleBuilder::new();
    let c = init_common(&mut m, true, [32, 1, 1]);
    let mut b = m.begin_body(c.fn_main, 1);

    let op_ch = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let op_store = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
    let op_tid = b.local_const(
        c.ty_i32,
        ConstSpec::Int(DXOP_FLATTENED_THREAD_ID_IN_GROUP as i64),
    );
    let op_first = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_WAVE_IS_FIRST_LANE as i64));
    let op_ballot = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_WAVE_ACTIVE_BALLOT as i64));
    let op_prefix = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_WAVE_PREFIX_OP as i64));
    let op_all_cnt = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_WAVE_ALL_BIT_COUNT as i64));
    let op_pfx_cnt = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_WAVE_PREFIX_BIT_COUNT as i64));
    let cls_uav = b.local_const(c.ty_i8, ConstSpec::Int(1));
    let i1_0 = b.local_const(c.ty_i1, ConstSpec::Int(0));
    let i8_0 = b.local_const(c.ty_i8, ConstSpec::Int(0));
    let i8_1 = b.local_const(c.ty_i8, ConstSpec::Int(1));
    let mask_1 = b.local_const(c.ty_i8, ConstSpec::Int(1));
    let undef = b.local_const(c.ty_i32, ConstSpec::Undef);
    let c0 = b.local_const(c.ty_i32, ConstSpec::Int(0));
    let c1 = b.local_const(c.ty_i32, ConstSpec::Int(1));
    let c2 = b.local_const(c.ty_i32, ConstSpec::Int(2));
    let c4 = b.local_const(c.ty_i32, ConstSpec::Int(4));
    let f1 = b.local_const(c.ty_f32, ConstSpec::Float(1.0f32.to_bits()));
    let f2 = b.local_const(c.ty_f32, ConstSpec::Float(2.0f32.to_bits()));
    let offs: Vec<usize> = (0..11)
        .map(|i| b.local_const(c.ty_i32, ConstSpec::Int(i * 4)))
        .collect();

    let uav = b
        .call(c.fn_ch.val_id, &[op_ch, cls_uav, c0, c0, i1_0], true, None)
        .unwrap();
    let tid = b.call(c.fn_tid_flat.val_id, &[op_tid], true, None).unwrap();
    let tid_low = b.binop(tid, c1, BINOP_AND);
    let is_even = b.icmp(tid_low, c0, ICMP_EQ);

    let first = b
        .call(c.fn_wave_first.val_id, &[op_first], true, None)
        .unwrap();
    let first_u = b.cast(first, c.ty_i32, CAST_ZEXT);
    let ballot = b
        .call(c.fn_wave_ballot.val_id, &[op_ballot, is_even], true, None)
        .unwrap();
    let b0 = b.extractval(ballot, 0);
    let b1 = b.extractval(ballot, 1);
    let b2 = b.extractval(ballot, 2);
    let b3 = b.extractval(ballot, 3);
    let p_isum = b
        .call(
            c.fn_wave_prefix_i32.val_id,
            &[op_prefix, c1, i8_0, i8_0],
            true,
            None,
        )
        .unwrap();
    let p_iprod = b
        .call(
            c.fn_wave_prefix_i32.val_id,
            &[op_prefix, c2, i8_1, i8_1],
            true,
            None,
        )
        .unwrap();
    let p_fsum = b
        .call(
            c.fn_wave_prefix_f32.val_id,
            &[op_prefix, f1, i8_0, i8_0],
            true,
            None,
        )
        .unwrap();
    let p_fprod = b
        .call(
            c.fn_wave_prefix_f32.val_id,
            &[op_prefix, f2, i8_1, i8_0],
            true,
            None,
        )
        .unwrap();
    let p_fsum_b = b.cast(p_fsum, c.ty_i32, CAST_BITCAST);
    let p_fprod_b = b.cast(p_fprod, c.ty_i32, CAST_BITCAST);
    let all_cnt = b
        .call(c.fn_wave_bit_cnt.val_id, &[op_all_cnt, is_even], true, None)
        .unwrap();
    let pfx_cnt = b
        .call(c.fn_wave_bit_cnt.val_id, &[op_pfx_cnt, is_even], true, None)
        .unwrap();

    let vals = [
        first_u, b0, b1, b2, b3, p_isum, p_iprod, p_fsum_b, p_fprod_b, all_cnt, pfx_cnt,
    ];
    for (off, val) in offs.into_iter().zip(vals) {
        emit_store_dword(&mut b, &c, uav, op_store, off, undef, mask_1, c4, val);
    }
    b.ret_void();
    m.attach(c.fn_main, b);

    let spv = compile_cs(&m.finish_compute(), Some(&uav0_root_sig())).expect("compile wave ops");
    assert_cap_once(&spv, CAP_GROUP_NON_UNIFORM);
    assert_cap_once(&spv, CAP_GROUP_NON_UNIFORM_ARITHMETIC);
    assert_cap_once(&spv, CAP_GROUP_NON_UNIFORM_BALLOT);
    assert!(has_op(&spv, OP_GROUP_NON_UNIFORM_ELECT));
    assert!(has_op(&spv, OP_GROUP_NON_UNIFORM_BALLOT));
    let bc_ops: Vec<u32> = iter_spv(&spv)
        .into_iter()
        .filter(|i| i.op == OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT)
        .filter_map(|i| i.ops.get(3).copied())
        .collect();
    assert!(bc_ops.contains(&0), "expected Reduce (0) ballot bit count");
    assert!(
        bc_ops.contains(&2),
        "expected ExclusiveScan (2) ballot bit count"
    );
    for op in [
        OP_GROUP_NON_UNIFORM_I_ADD,
        OP_GROUP_NON_UNIFORM_F_ADD,
        OP_GROUP_NON_UNIFORM_I_MUL,
        OP_GROUP_NON_UNIFORM_F_MUL,
    ] {
        assert!(
            iter_spv(&spv)
                .iter()
                .any(|i| i.op == op && i.ops.get(3) == Some(&2)),
            "expected opcode {op} with ExclusiveScan (2)"
        );
    }
    validate_with_spirv_val(&spv);
}

#[test]
fn llvm_copysign_f32_compile_and_validate() {
    let mut m = ModuleBuilder::new();
    let c = init_common(&mut m, true, [1, 1, 1]);
    let mut b = m.begin_body(c.fn_main, 1);

    let op_ch = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let op_store = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
    let cls_uav = b.local_const(c.ty_i8, ConstSpec::Int(1));
    let i1_0 = b.local_const(c.ty_i1, ConstSpec::Int(0));
    let mask_1 = b.local_const(c.ty_i8, ConstSpec::Int(1));
    let undef = b.local_const(c.ty_i32, ConstSpec::Undef);
    let c0 = b.local_const(c.ty_i32, ConstSpec::Int(0));
    let c4 = b.local_const(c.ty_i32, ConstSpec::Int(4));
    let c8 = b.local_const(c.ty_i32, ConstSpec::Int(8));
    let c12 = b.local_const(c.ty_i32, ConstSpec::Int(12));
    let f_p35 = b.local_const(c.ty_f32, ConstSpec::Float(3.5f32.to_bits()));
    let f_n1 = b.local_const(c.ty_f32, ConstSpec::Float((-1.0f32).to_bits()));
    let f_p0 = b.local_const(c.ty_f32, ConstSpec::Float(0.0f32.to_bits()));
    let f_n0 = b.local_const(c.ty_f32, ConstSpec::Float((-0.0f32).to_bits()));
    let f_nan = b.local_const(c.ty_f32, ConstSpec::Float(0x7FC1_2345));

    let uav = b
        .call(c.fn_ch.val_id, &[op_ch, cls_uav, c0, c0, i1_0], true, None)
        .unwrap();
    let r0 = b
        .call(c.fn_copysign_f32.val_id, &[f_p35, f_n1], true, None)
        .unwrap();
    let r1 = b
        .call(c.fn_copysign_f32.val_id, &[f_p0, f_n0], true, None)
        .unwrap();
    let r2 = b
        .call(c.fn_copysign_f32.val_id, &[f_n0, f_p0], true, None)
        .unwrap();
    let r3 = b
        .call(c.fn_copysign_f32.val_id, &[f_nan, f_n1], true, None)
        .unwrap();
    for (off, r) in [(c0, r0), (c4, r1), (c8, r2), (c12, r3)] {
        let bits = b.cast(r, c.ty_i32, CAST_BITCAST);
        emit_store_dword(&mut b, &c, uav, op_store, off, undef, mask_1, c4, bits);
    }
    b.ret_void();
    m.attach(c.fn_main, b);

    let spv = compile_cs(&m.finish_compute(), Some(&uav0_root_sig())).expect("compile copysign");
    assert!(has_op(&spv, OP_BITWISE_AND));
    assert!(has_op(&spv, OP_BITWISE_OR));
    assert!(has_op(&spv, OP_BITCAST));
    assert_no_cap(&spv, CAP_FLOAT16);
    assert_no_cap(&spv, CAP_INT64);
    assert_no_cap(&spv, CAP_GROUP_NON_UNIFORM);
    validate_with_spirv_val(&spv);
}

#[test]
fn std_ops_fail_closed_cases() {
    // 1. firstbitSHi (34) remains unsupported.
    {
        let mut m = ModuleBuilder::new();
        let c = init_common(&mut m, false, [1, 1, 1]);
        let mut b = m.begin_body(c.fn_main, 1);
        let op = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_FIRSTBIT_SHI as i64));
        let v = b.local_const(c.ty_i32, ConstSpec::Int(7));
        let _ = b.call(c.fn_unary_i32_i32.val_id, &[op, v], true, None);
        b.ret_void();
        m.attach(c.fn_main, b);
        assert!(matches!(
            compile_cs(&m.finish_compute(), None),
            Err(ShaderBridgeError::UnsupportedDxil(_))
        ));
    }

    // 2. wavePrefixOp with op_kind = 2 fails closed and is flagged by audit.
    {
        let mut m = ModuleBuilder::new();
        let c = init_common(&mut m, false, [8, 1, 1]);
        let mut b = m.begin_body(c.fn_main, 1);
        let op = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_WAVE_PREFIX_OP as i64));
        let v = b.local_const(c.ty_i32, ConstSpec::Int(1));
        let k2 = b.local_const(c.ty_i8, ConstSpec::Int(2));
        let s0 = b.local_const(c.ty_i8, ConstSpec::Int(0));
        let _ = b.call(c.fn_wave_prefix_i32.val_id, &[op, v, k2, s0], true, None);
        b.ret_void();
        m.attach(c.fn_main, b);
        let dxbc = m.finish_compute();
        assert!(matches!(
            compile_cs(&dxbc, None),
            Err(ShaderBridgeError::UnsupportedDxil(_))
        ));
        let audit = audit_dxbc(&dxbc);
        assert!(
            audit
                .unsupported_dxop_variants
                .iter()
                .any(|h| h.opcode == DXOP_WAVE_PREFIX_OP && h.detail == "op_kind_gt_1"),
            "expected op_kind_gt_1 variant hit, got {:?}",
            audit.unsupported_dxop_variants
        );
    }

    // 3. wavePrefixOp with dynamic op_kind fails closed.
    {
        let mut m = ModuleBuilder::new();
        let c = init_common(&mut m, false, [8, 1, 1]);
        let mut b = m.begin_body(c.fn_main, 1);
        let op = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_WAVE_PREFIX_OP as i64));
        let op_tid = b.local_const(
            c.ty_i32,
            ConstSpec::Int(DXOP_FLATTENED_THREAD_ID_IN_GROUP as i64),
        );
        let v = b.local_const(c.ty_i32, ConstSpec::Int(1));
        let s0 = b.local_const(c.ty_i8, ConstSpec::Int(0));
        let tid = b.call(c.fn_tid_flat.val_id, &[op_tid], true, None).unwrap();
        let dyn_k = b.cast(tid, c.ty_i8, 0); // TRUNC to i8
        let _ = b.call(c.fn_wave_prefix_i32.val_id, &[op, v, dyn_k, s0], true, None);
        b.ret_void();
        m.attach(c.fn_main, b);
        assert!(matches!(
            compile_cs(&m.finish_compute(), None),
            Err(ShaderBridgeError::UnsupportedDxil(_))
        ));
    }

    // 4. waveActiveBallot / waveAllBitCount / wavePrefixBitCount with non-Bool (i32) condition fail closed.
    for opcode in [
        DXOP_WAVE_ACTIVE_BALLOT,
        DXOP_WAVE_ALL_BIT_COUNT,
        DXOP_WAVE_PREFIX_BIT_COUNT,
    ] {
        let mut m = ModuleBuilder::new();
        let c = init_common(&mut m, false, [8, 1, 1]);
        let bad_ty = if opcode == DXOP_WAVE_ACTIVE_BALLOT {
            m.add_fn_type(c.ty_four_i32, &[c.ty_i32, c.ty_i32], false)
        } else {
            m.add_fn_type(c.ty_i32, &[c.ty_i32, c.ty_i32], false)
        };
        let bad_fn = m.add_function(bad_ty, true, Some("dx.op.waveBadCond.i32"));
        let mut b = m.begin_body(c.fn_main, 1);
        let op = b.local_const(c.ty_i32, ConstSpec::Int(opcode as i64));
        let c1 = b.local_const(c.ty_i32, ConstSpec::Int(1));
        let _ = b.call(bad_fn.val_id, &[op, c1], true, None);
        b.ret_void();
        m.attach(c.fn_main, b);
        assert!(
            matches!(
                compile_cs(&m.finish_compute(), None),
                Err(ShaderBridgeError::UnsupportedDxil(_))
            ),
            "opcode {opcode} should reject i32 condition"
        );
    }

    // 5. llvm.copysign.f32 bad signature cases: wrong type, wrong arity, varargs, defined body.
    // 5a. Wrong operand type (i32)
    {
        let mut m = ModuleBuilder::new();
        let ty_void = m.add_type(TypeSpec::Void);
        let ty_i32 = m.add_type(TypeSpec::Int(32));
        let ty_main = m.add_fn_type(ty_void, &[], false);
        let ty_bad = m.add_fn_type(ty_i32, &[ty_i32, ty_i32], false);
        let fn_main = m.add_function(ty_main, false, Some("main"));
        let fn_bad = m.add_function(ty_bad, true, Some("llvm.copysign.f32"));
        m.set_entry_metadata(ty_i32, fn_main.val_id, [1, 1, 1]);
        let mut b = m.begin_body(fn_main, 1);
        let c1 = b.local_const(ty_i32, ConstSpec::Int(1));
        let _ = b.call(fn_bad.val_id, &[c1, c1], true, None);
        b.ret_void();
        m.attach(fn_main, b);
        assert!(matches!(
            compile_cs(&m.finish_compute(), None),
            Err(ShaderBridgeError::UnsupportedDxil(_))
        ));
    }
    // 5b. Wrong arity (1 arg)
    {
        let mut m = ModuleBuilder::new();
        let ty_void = m.add_type(TypeSpec::Void);
        let ty_i32 = m.add_type(TypeSpec::Int(32));
        let ty_f32 = m.add_type(TypeSpec::Float);
        let ty_main = m.add_fn_type(ty_void, &[], false);
        let ty_bad = m.add_fn_type(ty_f32, &[ty_f32], false);
        let fn_main = m.add_function(ty_main, false, Some("main"));
        let fn_bad = m.add_function(ty_bad, true, Some("llvm.copysign.f32"));
        m.set_entry_metadata(ty_i32, fn_main.val_id, [1, 1, 1]);
        let mut b = m.begin_body(fn_main, 1);
        let f1 = b.local_const(ty_f32, ConstSpec::Float(1.0f32.to_bits()));
        let _ = b.call(fn_bad.val_id, &[f1], true, None);
        b.ret_void();
        m.attach(fn_main, b);
        assert!(matches!(
            compile_cs(&m.finish_compute(), None),
            Err(ShaderBridgeError::UnsupportedDxil(_))
        ));
    }
    // 5c. Varargs
    {
        let mut m = ModuleBuilder::new();
        let ty_void = m.add_type(TypeSpec::Void);
        let ty_i32 = m.add_type(TypeSpec::Int(32));
        let ty_f32 = m.add_type(TypeSpec::Float);
        let ty_main = m.add_fn_type(ty_void, &[], false);
        let ty_bad = m.add_fn_type(ty_f32, &[ty_f32, ty_f32], true);
        let fn_main = m.add_function(ty_main, false, Some("main"));
        let fn_bad = m.add_function(ty_bad, true, Some("llvm.copysign.f32"));
        m.set_entry_metadata(ty_i32, fn_main.val_id, [1, 1, 1]);
        let mut b = m.begin_body(fn_main, 1);
        let f1 = b.local_const(ty_f32, ConstSpec::Float(1.0f32.to_bits()));
        let _ = b.call(fn_bad.val_id, &[f1, f1], true, None);
        b.ret_void();
        m.attach(fn_main, b);
        assert!(matches!(
            compile_cs(&m.finish_compute(), None),
            Err(ShaderBridgeError::UnsupportedDxil(_))
        ));
    }
    // 5d. Defined body
    {
        let mut m = ModuleBuilder::new();
        let ty_void = m.add_type(TypeSpec::Void);
        let ty_i32 = m.add_type(TypeSpec::Int(32));
        let ty_f32 = m.add_type(TypeSpec::Float);
        let ty_main = m.add_fn_type(ty_void, &[], false);
        let ty_cs = m.add_fn_type(ty_f32, &[ty_f32, ty_f32], false);
        let fn_main = m.add_function(ty_main, false, Some("main"));
        let fn_def = m.add_function(ty_cs, false, Some("llvm.copysign.f32"));
        m.set_entry_metadata(ty_i32, fn_main.val_id, [1, 1, 1]);
        let mut bm = m.begin_body(fn_main, 1);
        let f1 = bm.local_const(ty_f32, ConstSpec::Float(1.0f32.to_bits()));
        let _ = bm.call(fn_def.val_id, &[f1, f1], true, None);
        bm.ret_void();
        m.attach(fn_main, bm);
        let mut bd = m.begin_body(fn_def, 1);
        let f0 = bd.local_const(ty_f32, ConstSpec::Float(0.0f32.to_bits()));
        bd.records.push((10, vec![0, bd.rel(f0)]));
        m.attach(fn_def, bd);
        let err = compile_cs(&m.finish_compute(), None).unwrap_err();
        assert!(
            matches!(
                err,
                ShaderBridgeError::UnsupportedDxil("defined LLVM intrinsic in DXIL")
            ),
            "expected defined LLVM intrinsic error, got {err:?}"
        );
    }

    // 6. i64 operand/result on every Batch-1 op fails closed and is flagged by audit.
    for opcode in [
        DXOP_COUNTBITS,
        DXOP_FIRSTBIT_LO,
        DXOP_FIRSTBIT_HI,
        DXOP_IBFE,
        DXOP_UBFE,
        DXOP_FLATTENED_THREAD_ID_IN_GROUP,
        DXOP_WAVE_IS_FIRST_LANE,
        DXOP_WAVE_ACTIVE_BALLOT,
        DXOP_WAVE_PREFIX_OP,
        DXOP_LEGACY_F32_TO_F16,
        DXOP_LEGACY_F16_TO_F32,
        DXOP_WAVE_ALL_BIT_COUNT,
        DXOP_WAVE_PREFIX_BIT_COUNT,
    ] {
        let mut m = ModuleBuilder::new();
        let c = init_common(&mut m, false, [8, 1, 1]);
        let (bad_ty, mode) = match opcode {
            DXOP_IBFE | DXOP_UBFE => (
                m.add_fn_type(c.ty_i64, &[c.ty_i32, c.ty_i64, c.ty_i64, c.ty_i64], false),
                4,
            ),
            DXOP_WAVE_PREFIX_OP => (
                m.add_fn_type(c.ty_i64, &[c.ty_i32, c.ty_i64, c.ty_i8, c.ty_i8], false),
                3,
            ),
            DXOP_FLATTENED_THREAD_ID_IN_GROUP | DXOP_WAVE_IS_FIRST_LANE => {
                (m.add_fn_type(c.ty_i64, &[c.ty_i32], false), 1)
            }
            _ => (m.add_fn_type(c.ty_i64, &[c.ty_i32, c.ty_i64], false), 2),
        };
        let bad_fn = m.add_function(bad_ty, true, Some("dx.op.unary.i64"));
        let mut b = m.begin_body(c.fn_main, 1);
        let op = b.local_const(c.ty_i32, ConstSpec::Int(opcode as i64));
        let v64 = b.local_const(c.ty_i64, ConstSpec::Int(5));
        let i8_0 = b.local_const(c.ty_i8, ConstSpec::Int(0));
        let call_args: &[usize] = match mode {
            4 => &[op, v64, v64, v64],
            3 => &[op, v64, i8_0, i8_0],
            1 => &[op],
            _ => &[op, v64],
        };
        let _ = b.call(bad_fn.val_id, call_args, true, None);
        b.ret_void();
        m.attach(c.fn_main, b);
        let dxbc = m.finish_compute();
        assert!(
            matches!(
                compile_cs(&dxbc, None),
                Err(ShaderBridgeError::UnsupportedDxil(_))
            ),
            "opcode {opcode} should reject i64 operand/result"
        );
        let audit = audit_dxbc(&dxbc);
        assert!(
            audit
                .unsupported_dxop_variants
                .iter()
                .any(|h| h.opcode == opcode && h.detail == "i64_operand_or_result"),
            "opcode {opcode} audit should flag i64_operand_or_result, got {:?}",
            audit.unsupported_dxop_variants
        );
    }
}

// ---------------------------------------------------------------------------
// Live Vulkan 1.3 Compute E2E Readback Test
// ---------------------------------------------------------------------------

#[test]
#[ignore = "requires Vulkan 1.3 ICD"]
fn std_ops_batch1_vk_e2e() {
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

    const LANES: usize = 8;
    const DWORDS_PER_LANE: usize = 36;
    const TOTAL_DWORDS: usize = LANES * DWORDS_PER_LANE;
    const UAV_BYTES: u64 = (TOTAL_DWORDS * 4) as u64;

    let mut m = ModuleBuilder::new();
    let c = init_common(&mut m, true, [LANES as u32, 1, 1]);
    let mut b = m.begin_body(c.fn_main, 1);

    let op_ch = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let op_store = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
    let op_tid = b.local_const(
        c.ty_i32,
        ConstSpec::Int(DXOP_FLATTENED_THREAD_ID_IN_GROUP as i64),
    );
    let op_lane = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_WAVE_GET_LANE_INDEX as i64));
    let op_lcnt = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_WAVE_GET_LANE_COUNT as i64));
    let op_cb = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_COUNTBITS as i64));
    let op_lo = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_FIRSTBIT_LO as i64));
    let op_hi = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_FIRSTBIT_HI as i64));
    let op_ibfe = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_IBFE as i64));
    let op_ubfe = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_UBFE as i64));
    let op_to16 = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_LEGACY_F32_TO_F16 as i64));
    let op_to32 = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_LEGACY_F16_TO_F32 as i64));
    let op_first = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_WAVE_IS_FIRST_LANE as i64));
    let op_ballot = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_WAVE_ACTIVE_BALLOT as i64));
    let op_prefix = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_WAVE_PREFIX_OP as i64));
    let op_all_cnt = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_WAVE_ALL_BIT_COUNT as i64));
    let op_pfx_cnt = b.local_const(c.ty_i32, ConstSpec::Int(DXOP_WAVE_PREFIX_BIT_COUNT as i64));

    let cls_uav = b.local_const(c.ty_i8, ConstSpec::Int(1));
    let i1_0 = b.local_const(c.ty_i1, ConstSpec::Int(0));
    let i8_0 = b.local_const(c.ty_i8, ConstSpec::Int(0));
    let i8_1 = b.local_const(c.ty_i8, ConstSpec::Int(1));
    let mask_1 = b.local_const(c.ty_i8, ConstSpec::Int(1));
    let undef = b.local_const(c.ty_i32, ConstSpec::Undef);

    let c0 = b.local_const(c.ty_i32, ConstSpec::Int(0));
    let c1 = b.local_const(c.ty_i32, ConstSpec::Int(1));
    let c2 = b.local_const(c.ty_i32, ConstSpec::Int(2));
    let c4 = b.local_const(c.ty_i32, ConstSpec::Int(4));
    let c10 = b.local_const(c.ty_i32, ConstSpec::Int(10));
    let c28 = b.local_const(c.ty_i32, ConstSpec::Int(28));
    let c32 = b.local_const(c.ty_i32, ConstSpec::Int(32));
    let c_stride = b.local_const(c.ty_i32, ConstSpec::Int((DWORDS_PER_LANE * 4) as i64));
    let c_a5 = b.local_const(c.ty_i32, ConstSpec::Int(0xA5A5_5A5Au32 as i64));
    let c_all = b.local_const(c.ty_i32, ConstSpec::Int(0xFFFF_FFFFu32 as i64));
    let c_msb = b.local_const(c.ty_i32, ConstSpec::Int(0x8000_0000u32 as i64));
    let c_b20 = b.local_const(c.ty_i32, ConstSpec::Int(0x0010_0000u32 as i64));
    let c_b4 = b.local_const(c.ty_i32, ConstSpec::Int(0x0000_0010u32 as i64));
    let c_pat = b.local_const(c.ty_i32, ConstSpec::Int(0xF05A_C3A5u32 as i64));
    let c_h3e00 = b.local_const(c.ty_i32, ConstSpec::Int(0x3E00));
    let c_slot_offs: Vec<usize> = (0..DWORDS_PER_LANE)
        .map(|i| b.local_const(c.ty_i32, ConstSpec::Int((i * 4) as i64)))
        .collect();

    let f_15 = b.local_const(c.ty_f32, ConstSpec::Float(1.5f32.to_bits()));
    let f_35 = b.local_const(c.ty_f32, ConstSpec::Float(3.5f32.to_bits()));
    let f_n1 = b.local_const(c.ty_f32, ConstSpec::Float((-1.0f32).to_bits()));
    let f_p0 = b.local_const(c.ty_f32, ConstSpec::Float(0.0f32.to_bits()));
    let f_n0 = b.local_const(c.ty_f32, ConstSpec::Float((-0.0f32).to_bits()));
    let f_1 = b.local_const(c.ty_f32, ConstSpec::Float(1.0f32.to_bits()));
    let f_nan = b.local_const(c.ty_f32, ConstSpec::Float(0x7FC1_2345));

    let uav = b
        .call(c.fn_ch.val_id, &[op_ch, cls_uav, c0, c0, i1_0], true, None)
        .unwrap();
    let tid = b.call(c.fn_tid_flat.val_id, &[op_tid], true, None).unwrap();
    let sub_lane = b
        .call(c.fn_lane_idx.val_id, &[op_lane], true, None)
        .unwrap();
    let sub_size = b
        .call(c.fn_lane_cnt.val_id, &[op_lcnt], true, None)
        .unwrap();
    let base = b.binop(tid, c_stride, BINOP_MUL);

    // countbits
    let cb_0 = b
        .call(c.fn_unary_i32_i32.val_id, &[op_cb, c0], true, None)
        .unwrap();
    let cb_a5 = b
        .call(c.fn_unary_i32_i32.val_id, &[op_cb, c_a5], true, None)
        .unwrap();
    let cb_all = b
        .call(c.fn_unary_i32_i32.val_id, &[op_cb, c_all], true, None)
        .unwrap();

    // firstbitLo
    let lo_0 = b
        .call(c.fn_unary_i32_i32.val_id, &[op_lo, c0], true, None)
        .unwrap();
    let lo_1 = b
        .call(c.fn_unary_i32_i32.val_id, &[op_lo, c1], true, None)
        .unwrap();
    let lo_msb = b
        .call(c.fn_unary_i32_i32.val_id, &[op_lo, c_msb], true, None)
        .unwrap();
    let lo_b20 = b
        .call(c.fn_unary_i32_i32.val_id, &[op_lo, c_b20], true, None)
        .unwrap();

    // firstbitHi (MSB-relative)
    let hi_0 = b
        .call(c.fn_unary_i32_i32.val_id, &[op_hi, c0], true, None)
        .unwrap();
    let hi_msb = b
        .call(c.fn_unary_i32_i32.val_id, &[op_hi, c_msb], true, None)
        .unwrap();
    let hi_1 = b
        .call(c.fn_unary_i32_i32.val_id, &[op_hi, c1], true, None)
        .unwrap();
    let hi_b4 = b
        .call(c.fn_unary_i32_i32.val_id, &[op_hi, c_b4], true, None)
        .unwrap();

    // ibfe / ubfe (DXIL arg order: opcode, width, offset, value)
    let ib_neg = b
        .call(c.fn_bfe.val_id, &[op_ibfe, c4, c4, c_pat], true, None)
        .unwrap();
    let ib_w0 = b
        .call(c.fn_bfe.val_id, &[op_ibfe, c0, c4, c_pat], true, None)
        .unwrap();
    let ib_ovf = b
        .call(c.fn_bfe.val_id, &[op_ibfe, c10, c28, c_pat], true, None)
        .unwrap();
    let ub_pos = b
        .call(c.fn_bfe.val_id, &[op_ubfe, c4, c4, c_pat], true, None)
        .unwrap();
    let ub_w0 = b
        .call(c.fn_bfe.val_id, &[op_ubfe, c0, c4, c_pat], true, None)
        .unwrap();
    let ub_ovf = b
        .call(c.fn_bfe.val_id, &[op_ubfe, c10, c28, c_pat], true, None)
        .unwrap();
    let ub_o32 = b
        .call(c.fn_bfe.val_id, &[op_ubfe, c4, c32, c_pat], true, None)
        .unwrap();

    // legacyF32ToF16 / legacyF16ToF32
    let h_15 = b
        .call(c.fn_f32_to_f16.val_id, &[op_to16, f_15], true, None)
        .unwrap();
    let h_n0 = b
        .call(c.fn_f32_to_f16.val_id, &[op_to16, f_n0], true, None)
        .unwrap();
    let f_rt = b
        .call(c.fn_f16_to_f32.val_id, &[op_to32, c_h3e00], true, None)
        .unwrap();
    let f_rt_b = b.cast(f_rt, c.ty_i32, CAST_BITCAST);

    // llvm.copysign.f32
    let cs0 = b
        .call(c.fn_copysign_f32.val_id, &[f_35, f_n1], true, None)
        .unwrap();
    let cs1 = b
        .call(c.fn_copysign_f32.val_id, &[f_p0, f_n0], true, None)
        .unwrap();
    let cs2 = b
        .call(c.fn_copysign_f32.val_id, &[f_n0, f_p0], true, None)
        .unwrap();
    let cs3 = b
        .call(c.fn_copysign_f32.val_id, &[f_nan, f_n1], true, None)
        .unwrap();
    let cs0_b = b.cast(cs0, c.ty_i32, CAST_BITCAST);
    let cs1_b = b.cast(cs1, c.ty_i32, CAST_BITCAST);
    let cs2_b = b.cast(cs2, c.ty_i32, CAST_BITCAST);
    let cs3_b = b.cast(cs3, c.ty_i32, CAST_BITCAST);

    // wave ops
    let tid_bit = b.binop(tid, c1, BINOP_AND);
    let is_even = b.icmp(tid_bit, c0, ICMP_EQ);
    let is_first = b
        .call(c.fn_wave_first.val_id, &[op_first], true, None)
        .unwrap();
    let is_first_u = b.cast(is_first, c.ty_i32, CAST_ZEXT);
    let ballot = b
        .call(c.fn_wave_ballot.val_id, &[op_ballot, is_even], true, None)
        .unwrap();
    let b0 = b.extractval(ballot, 0);
    let all_cnt = b
        .call(c.fn_wave_bit_cnt.val_id, &[op_all_cnt, is_even], true, None)
        .unwrap();
    let pfx_cnt = b
        .call(c.fn_wave_bit_cnt.val_id, &[op_pfx_cnt, is_even], true, None)
        .unwrap();
    let p_isum = b
        .call(
            c.fn_wave_prefix_i32.val_id,
            &[op_prefix, c1, i8_0, i8_0],
            true,
            None,
        )
        .unwrap();
    let p_iprod = b
        .call(
            c.fn_wave_prefix_i32.val_id,
            &[op_prefix, c2, i8_1, i8_1],
            true,
            None,
        )
        .unwrap();
    let p_fsum = b
        .call(
            c.fn_wave_prefix_f32.val_id,
            &[op_prefix, f_1, i8_0, i8_0],
            true,
            None,
        )
        .unwrap();
    let p_fsum_b = b.cast(p_fsum, c.ty_i32, CAST_BITCAST);

    let outputs = [
        tid, sub_lane, sub_size, cb_0, cb_a5, cb_all, lo_0, lo_1, lo_msb, lo_b20, hi_0, hi_msb,
        hi_1, hi_b4, ib_neg, ib_w0, ib_ovf, ub_pos, ub_w0, ub_ovf, ub_o32, h_15, h_n0, f_rt_b,
        cs0_b, cs1_b, cs2_b, cs3_b, is_first_u, b0, all_cnt, pfx_cnt, p_isum, p_iprod, p_fsum_b,
    ];
    for (slot, val) in outputs.into_iter().enumerate() {
        let off = b.binop(base, c_slot_offs[slot], BINOP_ADD);
        emit_store_dword(&mut b, &c, uav, op_store, off, undef, mask_1, c4, val);
    }
    b.ret_void();
    m.attach(c.fn_main, b);

    let nyrs_meta = uav0_root_sig();
    let cs_dxbc = m.finish_compute();
    let spv = compile_cs(&cs_dxbc, Some(&nyrs_meta)).expect("compile E2E");
    validate_with_spirv_val(&spv);

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    let mut got = [0u32; TOTAL_DWORDS];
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
    let errs = validation_errors().saturating_sub(baseline);
    println!("std_ops_batch1_vk_e2e: adapter={adapter_name} | validation_errors={errs}");
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");

    // Group lanes by subgroup so assertions hold for any Vulkan subgroupSize (4, 8, 16, 32, 64).
    let lane_slice = |i: usize| &got[i * DWORDS_PER_LANE..(i + 1) * DWORDS_PER_LANE];
    let sub_size = lane_slice(0)[2];
    assert!(sub_size >= 1, "invalid subgroup size {sub_size}");

    // Pattern 0xF05A_C3A5:
    // - bits [7:4] = 0xA (1010b) -> ibfe = -6 (0xFFFF_FFFA), ubfe = 10
    // - bits [31:28] = 0xF (1111b) -> ibfe(10, 28) = -1 (0xFFFF_FFFF), ubfe(10, 28) = 15
    // - offset 32 masked to 0, width 4 -> bits [3:0] = 5
    for lane in 0..LANES {
        let r = lane_slice(lane);
        let sub_lane = r[1];
        assert_eq!(r[0], lane as u32, "lane {lane} flattenedThreadIdInGroup");
        assert_eq!(r[2], sub_size, "lane {lane} waveGetLaneCount");
        assert_eq!(r[3], 0, "lane {lane} countbits(0)");
        assert_eq!(r[4], 16, "lane {lane} countbits(0xA5A5_5A5A)");
        assert_eq!(r[5], 32, "lane {lane} countbits(0xFFFF_FFFF)");
        assert_eq!(r[6], u32::MAX, "lane {lane} firstbitLo(0)");
        assert_eq!(r[7], 0, "lane {lane} firstbitLo(1)");
        assert_eq!(r[8], 31, "lane {lane} firstbitLo(0x8000_0000)");
        assert_eq!(r[9], 20, "lane {lane} firstbitLo(0x0010_0000)");
        assert_eq!(r[10], u32::MAX, "lane {lane} firstbitHi(0)");
        assert_eq!(r[11], 0, "lane {lane} firstbitHi(0x8000_0000)");
        assert_eq!(r[12], 31, "lane {lane} firstbitHi(1)");
        assert_eq!(r[13], 27, "lane {lane} firstbitHi(0x0000_0010)");
        assert_eq!(r[14], (-6i32) as u32, "lane {lane} ibfe(4,4,pat)");
        assert_eq!(r[15], 0, "lane {lane} ibfe(0,4,pat)");
        assert_eq!(r[16], (-1i32) as u32, "lane {lane} ibfe(10,28,pat)");
        assert_eq!(r[17], 0xA, "lane {lane} ubfe(4,4,pat)");
        assert_eq!(r[18], 0, "lane {lane} ubfe(0,4,pat)");
        assert_eq!(r[19], 0xF, "lane {lane} ubfe(10,28,pat)");
        assert_eq!(r[20], 0x5, "lane {lane} ubfe(4,32,pat)");
        assert_eq!(r[21], 0x3E00, "lane {lane} legacyF32ToF16(1.5)");
        assert_eq!(r[22], 0x8000, "lane {lane} legacyF32ToF16(-0.0)");
        assert_eq!(
            r[23],
            1.5f32.to_bits(),
            "lane {lane} legacyF16ToF32(0x3E00)"
        );
        assert_eq!(r[24], (-3.5f32).to_bits(), "lane {lane} copysign(3.5,-1.0)");
        assert_eq!(r[25], 0x8000_0000, "lane {lane} copysign(+0.0,-0.0)");
        assert_eq!(r[26], 0x0000_0000, "lane {lane} copysign(-0.0,+0.0)");
        assert_eq!(r[27], 0xFFC1_2345, "lane {lane} copysign(NaN,-1.0)");

        // Subgroup-relative assertions (works even if multiple subgroups exist).
        let sg_base = lane - (sub_lane as usize);
        let sg_end = (sg_base + sub_size as usize).min(LANES);
        let mut expected_ballot0 = 0u32;
        let mut expected_all_cnt = 0u32;
        let mut expected_pfx_cnt = 0u32;
        for other in sg_base..sg_end {
            let o_sub = lane_slice(other)[1];
            if other % 2 == 0 {
                expected_ballot0 |= 1u32 << o_sub;
                expected_all_cnt += 1;
                if o_sub < sub_lane {
                    expected_pfx_cnt += 1;
                }
            }
        }
        assert_eq!(
            r[28],
            u32::from(sub_lane == 0),
            "lane {lane} waveIsFirstLane"
        );
        assert_eq!(r[29], expected_ballot0, "lane {lane} waveActiveBallot.x");
        assert_eq!(r[30], expected_all_cnt, "lane {lane} waveAllBitCount");
        assert_eq!(r[31], expected_pfx_cnt, "lane {lane} wavePrefixBitCount");
        assert_eq!(r[32], sub_lane, "lane {lane} wavePrefixOp Sum i32");
        assert_eq!(r[33], 1u32 << sub_lane, "lane {lane} wavePrefixOp Prod i32");
        assert_eq!(
            r[34],
            (sub_lane as f32).to_bits(),
            "lane {lane} wavePrefixOp Sum f32"
        );
    }
    println!(
        "std_ops_batch1_vk_e2e PASS: lanes={LANES} | sub_size={sub_size} | validation_errors={errs}"
    );
}
