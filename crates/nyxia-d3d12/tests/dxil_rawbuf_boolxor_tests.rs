//! Clean-room synthetic LLVM 3.7 bitcode tests for:
//! 1. `RawBuffer` (`kind == 11`, `stride == 0`) handles in `dx.op.bufferLoad` (68)
//!    and `dx.op.bufferStore` (69), including `annotateHandle` on heap handles
//!    and negative tests confirming `TypedBuffer` (`kind == 10`, `stride == 0`)
//!    still fails closed.
//! 2. `i1` (`Bool`) LLVM `xor` lowering to SPIR-V `OpLogicalNotEqual` (165)
//!    instead of `OpBitwiseXor` (198).
//!
//! All bitcode is hand-built in pure Rust from public LLVM 3.7 / DXIL / SPIR-V 1.6
//! specifications. No external compiler, fixture bytes, or title data is used.

use std::io::Write;
use std::process::{Command, Stdio};

use gantry_host_api::pipeline::ShaderStage;
use nyxia_d3d12::dxbc::{DXBC_MAGIC, compile_dxbc_to_spirv_with_root};
use nyxia_d3d12::dxil::{DXIL_MAGIC, LLVM_BITCODE_MAGIC};
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::shader::{SPIRV_MAGIC, ShaderBridgeError};

// DXIL opcodes used in synthetic tests.
const DXOP_CREATE_HANDLE: u32 = 57;
const DXOP_BUFFER_LOAD: u32 = 68;
const DXOP_BUFFER_STORE: u32 = 69;
const DXOP_THREAD_ID: u32 = 93;
const DXOP_ANNOTATE_HANDLE: u32 = 216;
const DXOP_CREATE_HANDLE_FROM_HEAP: u32 = 218;

// DXIL resource kinds.
const RES_KIND_TYPED_BUFFER: u32 = 10;
const RES_KIND_RAW_BUFFER: u32 = 11;

// LLVM 3.7 binary / icmp opcodes.
const BINOP_AND: u64 = 10;
const BINOP_OR: u64 = 11;
const BINOP_XOR: u64 = 12;
const ICMP_EQ: u64 = 32;
const ICMP_UGT: u64 = 34;

// SPIR-V opcodes & type IDs for assertions.
const OP_TYPE_BOOL: u16 = 20;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_I_ADD: u16 = 128;
const OP_I_MUL: u16 = 132;
const OP_LOGICAL_NOT_EQUAL: u16 = 165;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_AND: u16 = 167;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;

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

    fn align32(&mut self) {
        let rem = self.bit_pos % 32;
        if rem != 0 {
            self.write_bits(0, (32 - rem) as u32);
        }
    }

    fn enter_subblock(&mut self, block_id: u64, new_abbrev_width: u32) {
        let cur = self.cur_width();
        self.write_bits(1, cur);
        self.write_vbr(block_id, 8);
        self.write_vbr(u64::from(new_abbrev_width), 4);
        self.align32();
        let len_pos = self.bit_pos / 32;
        self.write_bits(0, 32);
        self.width_stack.push((new_abbrev_width, len_pos));
    }

    fn end_block(&mut self) {
        let cur = self.cur_width();
        self.write_bits(0, cur);
        self.align32();
        let (_, len_pos) = self.width_stack.pop().expect("balanced end_block");
        let words = ((self.bit_pos / 32) - (len_pos + 1)) as u32;
        self.bytes[len_pos * 4..len_pos * 4 + 4].copy_from_slice(&words.to_le_bytes());
    }

    fn unabbrev(&mut self, code: u64, ops: &[u64]) {
        let cur = self.cur_width();
        self.write_bits(3, cur);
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

    fn finish(mut self) -> Vec<u8> {
        self.align32();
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

fn build_dxil_chunk(stage_kind: u16, major: u8, minor: u8, bitcode: &[u8]) -> Vec<u8> {
    let mut chunk = vec![0u8; 24 + bitcode.len()];
    chunk[0] = minor;
    chunk[1] = major;
    chunk[2..4].copy_from_slice(&stage_kind.to_le_bytes());
    let total_words = (chunk.len().div_ceil(4)) as u32;
    chunk[4..8].copy_from_slice(&total_words.to_le_bytes());
    chunk[8..12].copy_from_slice(&DXIL_MAGIC.to_le_bytes());
    chunk[12..16].copy_from_slice(&0x0001_0000u32.to_le_bytes());
    chunk[16..20].copy_from_slice(&16u32.to_le_bytes());
    chunk[20..24].copy_from_slice(&(bitcode.len() as u32).to_le_bytes());
    chunk[24..].copy_from_slice(bitcode);
    chunk
}

fn build_dxbc_container(parts: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header_len = 32 + parts.len() * 4;
    let mut total = header_len;
    let mut offsets = Vec::with_capacity(parts.len());
    for &(_, body) in parts {
        offsets.push(total as u32);
        total += 8 + body.len();
    }
    let mut out = vec![0u8; total];
    out[0..4].copy_from_slice(&DXBC_MAGIC);
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[24..28].copy_from_slice(&(total as u32).to_le_bytes());
    out[28..32].copy_from_slice(&(parts.len() as u32).to_le_bytes());
    for (i, &off) in offsets.iter().enumerate() {
        out[32 + i * 4..36 + i * 4].copy_from_slice(&off.to_le_bytes());
    }
    for (i, &(tag, body)) in parts.iter().enumerate() {
        let off = offsets[i] as usize;
        out[off..off + 4].copy_from_slice(tag);
        out[off + 4..off + 8].copy_from_slice(&(body.len() as u32).to_le_bytes());
        out[off + 8..off + 8 + body.len()].copy_from_slice(body);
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
    Function { ret: usize, params: Vec<usize> },
}

#[derive(Clone, Debug)]
enum ConstSpec {
    Undef,
    Int(i64),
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

    fn call(&mut self, callee: usize, args: &[usize], has_result: bool) -> Option<usize> {
        let mut ops = vec![0u64, 0u64, self.rel(callee)];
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

    fn icmp(&mut self, lhs: usize, rhs: usize, pred: u64) -> usize {
        let ops = vec![self.rel(lhs), self.rel(rhs), pred];
        let id = self.nv;
        self.nv += 1;
        self.records.push((28, ops));
        id
    }

    fn select(&mut self, cond: usize, t_val: usize, f_val: usize) -> usize {
        let ops = vec![self.rel(t_val), self.rel(f_val), self.rel(cond)];
        let id = self.nv;
        self.nv += 1;
        self.records.push((29, ops));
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

    fn add_fn_type(&mut self, ret: usize, params: &[usize]) -> usize {
        self.add_type(TypeSpec::Function {
            ret,
            params: params.to_vec(),
        })
    }

    fn add_function(&mut self, ty_id: usize, is_proto: bool, name: Option<&str>) -> FuncHandle {
        assert!(
            self.module_consts.is_empty(),
            "declare functions before module constants"
        );
        let val_id = self.next_module_value;
        self.next_module_value += 1;
        self.funcs.push(FuncDecl { ty_id, is_proto });
        let defined_index = if is_proto {
            None
        } else {
            let idx = self.defined.len();
            self.defined.push(None);
            Some(idx)
        };
        if let Some(n) = name {
            self.value_names.push((val_id, n.to_string()));
        }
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

    fn finish_bitcode(self) -> Vec<u8> {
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
                TypeSpec::Function { ret, params } => {
                    let mut ops = vec![0u64, *ret as u64];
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
        bw.finish()
    }

    fn finish_compute(self) -> Vec<u8> {
        let bitcode = self.finish_bitcode();
        let dxil = build_dxil_chunk(5, 6, 0, &bitcode);
        build_dxbc_container(&[(b"DXIL", &dxil)])
    }
}

fn emit_const(bw: &mut BitWriter, spec: &ConstSpec) {
    match spec {
        ConstSpec::Undef => bw.unabbrev(3, &[]),
        ConstSpec::Int(v) => bw.unabbrev(4, &[encode_sign_rotated(*v)]),
        ConstSpec::Aggregate(elems) => {
            let ops: Vec<u64> = elems.iter().map(|&e| e as u64).collect();
            bw.unabbrev(7, &ops);
        }
    }
}

// ---------------------------------------------------------------------------
// SPIR-V inspection & graceful spirv-val helpers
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

fn find_bool_type_id(insts: &[SpvInst<'_>]) -> Option<u32> {
    insts
        .iter()
        .find(|i| i.op == OP_TYPE_BOOL)
        .and_then(|i| i.ops.first().copied())
}

fn count_op(insts: &[SpvInst<'_>], op: u16) -> usize {
    insts.iter().filter(|i| i.op == op).count()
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
        "spirv-val --target-env vulkan1.3 failed (status {}):\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}

fn srv_root_sig(reg: u32) -> NyrsRootSignature {
    NyrsRootSignature {
        parameters: vec![RootParamMeta::Srv {
            shader_register: reg,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    }
}

fn uav_root_sig(reg: u32) -> NyrsRootSignature {
    NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: reg,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    }
}

fn compile_ok(dxbc: &[u8], rs: Option<&NyrsRootSignature>) -> Vec<u32> {
    let spv = compile_dxbc_to_spirv_with_root(dxbc, ShaderStage::Compute, rs)
        .expect("expected SPIR-V compile success");
    validate_with_spirv_val(&spv);
    spv
}

fn compile_err(dxbc: &[u8], rs: Option<&NyrsRootSignature>) -> ShaderBridgeError {
    compile_dxbc_to_spirv_with_root(dxbc, ShaderStage::Compute, rs).unwrap_err()
}

// ---------------------------------------------------------------------------
// 1. RawBuffer (kind == 11, stride == 0) in dx.op.bufferLoad/bufferStore
// ---------------------------------------------------------------------------

#[test]
fn raw_buffer_allows_buffer_load_68_with_undef_and_explicit_offset() {
    for (is_f32, elem_offset) in [(false, None), (false, Some(4i64)), (true, None)] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i8_ty = m.add_type(TypeSpec::Int(8));
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let f32_ty = m.add_type(TypeSpec::Float);
        let handle_ty = m.add_type(TypeSpec::Opaque);
        let elem_ty = if is_f32 { f32_ty } else { i32_ty };
        let resret_ty = m.add_type(TypeSpec::Struct(vec![
            elem_ty, elem_ty, elem_ty, elem_ty, i32_ty,
        ]));
        let main_fn_ty = m.add_fn_type(void_ty, &[]);
        let ch_fn_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
        let bload_ty = m.add_fn_type(resret_ty, &[i32_ty, handle_ty, i32_ty, i32_ty]);
        let ch_fn = m.add_function(ch_fn_ty, true, Some("dx.op.createHandle"));
        let bload_name = if is_f32 {
            "dx.op.bufferLoad.f32"
        } else {
            "dx.op.bufferLoad.i32"
        };
        let bload = m.add_function(bload_ty, true, Some(bload_name));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        // SRV RawBuffer (kind == 11) with stride == 0 at t0.
        m.set_resources_metadata(i32_ty, &[(0, "raw_src", 0, 0, 0, 1, RES_KIND_RAW_BUFFER)]);
        let mut body = m.begin_body(main, 1);
        let c57 = body.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
        let c68 = body.local_const(i32_ty, ConstSpec::Int(DXOP_BUFFER_LOAD as i64));
        let c0_i8 = body.local_const(i8_ty, ConstSpec::Int(0));
        let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
        let c16 = body.local_const(i32_ty, ConstSpec::Int(16));
        let elem_off = match elem_offset {
            Some(off) => body.local_const(i32_ty, ConstSpec::Int(off)),
            None => body.local_const(i32_ty, ConstSpec::Undef),
        };
        let h = body
            .call(ch_fn.val_id, &[c57, c0_i8, c0, c0, c0], true)
            .unwrap();
        let res = body
            .call(bload.val_id, &[c68, h, c16, elem_off], true)
            .unwrap();
        let _x = body.extractval(res, 0);
        body.ret_void();
        m.attach(main, body);

        let spv = compile_ok(&m.finish_compute(), Some(&srv_root_sig(0)));
        let insts = iter_spv(&spv);
        // 1 descriptor base-VA load + 4 buffer channel loads.
        assert_eq!(count_op(&insts, OP_LOAD), 5);
        // RawBuffer index is already a byte offset: must NOT scale by stride.
        assert_eq!(count_op(&insts, OP_I_MUL), 0);
        if elem_offset.is_some() {
            assert!(count_op(&insts, OP_I_ADD) >= 4);
        }
    }
}

#[test]
fn raw_buffer_allows_buffer_store_69_with_undef_and_explicit_offset() {
    for elem_offset in [None, Some(4i64)] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i8_ty = m.add_type(TypeSpec::Int(8));
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let handle_ty = m.add_type(TypeSpec::Opaque);
        let main_fn_ty = m.add_fn_type(void_ty, &[]);
        let ch_fn_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
        let bstore_ty = m.add_fn_type(
            void_ty,
            &[
                i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty,
            ],
        );
        let ch_fn = m.add_function(ch_fn_ty, true, Some("dx.op.createHandle"));
        let bstore = m.add_function(bstore_ty, true, Some("dx.op.bufferStore.i32"));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        // UAV RawBuffer (kind == 11) with stride == 0 at u0.
        m.set_resources_metadata(i32_ty, &[(1, "raw_dst", 0, 0, 0, 1, RES_KIND_RAW_BUFFER)]);
        let mut body = m.begin_body(main, 1);
        let c57 = body.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
        let c69 = body.local_const(i32_ty, ConstSpec::Int(DXOP_BUFFER_STORE as i64));
        let c1_i8 = body.local_const(i8_ty, ConstSpec::Int(1));
        let mask_xyzw = body.local_const(i8_ty, ConstSpec::Int(0xF));
        let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
        let c16 = body.local_const(i32_ty, ConstSpec::Int(16));
        let v1 = body.local_const(i32_ty, ConstSpec::Int(11));
        let v2 = body.local_const(i32_ty, ConstSpec::Int(22));
        let v3 = body.local_const(i32_ty, ConstSpec::Int(33));
        let v4 = body.local_const(i32_ty, ConstSpec::Int(44));
        let elem_off = match elem_offset {
            Some(off) => body.local_const(i32_ty, ConstSpec::Int(off)),
            None => body.local_const(i32_ty, ConstSpec::Undef),
        };
        let h = body
            .call(ch_fn.val_id, &[c57, c1_i8, c0, c0, c0], true)
            .unwrap();
        body.call(
            bstore.val_id,
            &[c69, h, c16, elem_off, v1, v2, v3, v4, mask_xyzw],
            false,
        );
        body.ret_void();
        m.attach(main, body);

        let spv = compile_ok(&m.finish_compute(), Some(&uav_root_sig(0)));
        let insts = iter_spv(&spv);
        assert_eq!(count_op(&insts, OP_STORE), 4);
        assert_eq!(count_op(&insts, OP_I_MUL), 0);
        if elem_offset.is_some() {
            assert!(count_op(&insts, OP_I_ADD) >= 4);
        }
    }
}

#[test]
fn annotated_heap_handle_raw_buffer_allows_buffer_load_and_store() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.add_type(TypeSpec::Void);
    let i1_ty = m.add_type(TypeSpec::Int(1));
    let i8_ty = m.add_type(TypeSpec::Int(8));
    let i32_ty = m.add_type(TypeSpec::Int(32));
    let handle_ty = m.add_type(TypeSpec::Opaque);
    let props_ty = m.add_type(TypeSpec::Struct(vec![i32_ty, i32_ty]));
    let resret_ty = m.add_type(TypeSpec::Struct(vec![
        i32_ty, i32_ty, i32_ty, i32_ty, i32_ty,
    ]));
    let main_fn_ty = m.add_fn_type(void_ty, &[]);
    let heap_fn_ty = m.add_fn_type(handle_ty, &[i32_ty, i32_ty, i1_ty]);
    let ann_fn_ty = m.add_fn_type(handle_ty, &[i32_ty, handle_ty, props_ty]);
    let bload_ty = m.add_fn_type(resret_ty, &[i32_ty, handle_ty, i32_ty, i32_ty]);
    let bstore_ty = m.add_fn_type(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty,
        ],
    );
    let heap_fn = m.add_function(heap_fn_ty, true, Some("dx.op.createHandleFromHeap"));
    let ann_fn = m.add_function(ann_fn_ty, true, Some("dx.op.annotateHandle"));
    let bload = m.add_function(bload_ty, true, Some("dx.op.bufferLoad.i32"));
    let bstore = m.add_function(bstore_ty, true, Some("dx.op.bufferStore.i32"));
    let main = m.add_function(main_fn_ty, false, Some("main"));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
    // 0x100B = UAV bit (0x1000) | RawBuffer kind (11), stride word = 0.
    let c_w0 = m.add_const(i32_ty, ConstSpec::Int(0x1000 | RES_KIND_RAW_BUFFER as i64));
    let c_w1 = m.add_const(i32_ty, ConstSpec::Int(0));
    let props_const = m.add_const(props_ty, ConstSpec::Aggregate(vec![c_w0, c_w1]));
    let mut body = m.begin_body(main, 1);
    let c218 = body.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE_FROM_HEAP as i64));
    let c216 = body.local_const(i32_ty, ConstSpec::Int(DXOP_ANNOTATE_HANDLE as i64));
    let c68 = body.local_const(i32_ty, ConstSpec::Int(DXOP_BUFFER_LOAD as i64));
    let c69 = body.local_const(i32_ty, ConstSpec::Int(DXOP_BUFFER_STORE as i64));
    let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
    let c16 = body.local_const(i32_ty, ConstSpec::Int(16));
    let c_false = body.local_const(i1_ty, ConstSpec::Int(0));
    let mask_x = body.local_const(i8_ty, ConstSpec::Int(1));
    let undef_i32 = body.local_const(i32_ty, ConstSpec::Undef);
    let h_raw = body
        .call(heap_fn.val_id, &[c218, c0, c_false], true)
        .unwrap();
    let h_ann = body
        .call(ann_fn.val_id, &[c216, h_raw, props_const], true)
        .unwrap();
    let res = body
        .call(bload.val_id, &[c68, h_ann, c16, undef_i32], true)
        .unwrap();
    let x = body.extractval(res, 0);
    body.call(
        bstore.val_id,
        &[c69, h_ann, c16, undef_i32, x, c0, c0, c0, mask_x],
        false,
    );
    body.ret_void();
    m.attach(main, body);

    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::ResourceHeap],
        static_samplers: Vec::new(),
    };
    let spv = compile_ok(&m.finish_compute(), Some(&rs));
    let insts = iter_spv(&spv);
    assert!(count_op(&insts, OP_LOAD) >= 4);
    assert!(count_op(&insts, OP_STORE) >= 1);

    // Unannotated HeapHandle (kind == 0, stride == 0) must still fail closed.
    let mut m_unann = ModuleBuilder::new();
    let void_ty = m_unann.add_type(TypeSpec::Void);
    let i1_ty = m_unann.add_type(TypeSpec::Int(1));
    let i32_ty = m_unann.add_type(TypeSpec::Int(32));
    let handle_ty = m_unann.add_type(TypeSpec::Opaque);
    let resret_ty = m_unann.add_type(TypeSpec::Struct(vec![
        i32_ty, i32_ty, i32_ty, i32_ty, i32_ty,
    ]));
    let main_fn_ty = m_unann.add_fn_type(void_ty, &[]);
    let heap_fn_ty = m_unann.add_fn_type(handle_ty, &[i32_ty, i32_ty, i1_ty]);
    let bload_ty = m_unann.add_fn_type(resret_ty, &[i32_ty, handle_ty, i32_ty, i32_ty]);
    let heap_fn = m_unann.add_function(heap_fn_ty, true, Some("dx.op.createHandleFromHeap"));
    let bload = m_unann.add_function(bload_ty, true, Some("dx.op.bufferLoad.i32"));
    let main = m_unann.add_function(main_fn_ty, false, Some("main"));
    m_unann.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
    let mut body = m_unann.begin_body(main, 1);
    let c218 = body.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE_FROM_HEAP as i64));
    let c68 = body.local_const(i32_ty, ConstSpec::Int(DXOP_BUFFER_LOAD as i64));
    let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
    let c_false = body.local_const(i1_ty, ConstSpec::Int(0));
    let undef_i32 = body.local_const(i32_ty, ConstSpec::Undef);
    let h_raw = body
        .call(heap_fn.val_id, &[c218, c0, c_false], true)
        .unwrap();
    let _res = body
        .call(bload.val_id, &[c68, h_raw, c0, undef_i32], true)
        .unwrap();
    body.ret_void();
    m_unann.attach(main, body);
    let err = compile_err(&m_unann.finish_compute(), Some(&rs));
    assert!(
        matches!(
            err,
            ShaderBridgeError::UnsupportedDxil("typed bufferLoad requires known element stride")
        ),
        "expected unannotated heap handle stride error, got {err:?}"
    );
}

#[test]
fn typed_buffer_zero_stride_still_fails_closed_for_buffer_load_and_store() {
    // bufferLoad (68) on TypedBuffer (kind == 10, stride == 0)
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i8_ty = m.add_type(TypeSpec::Int(8));
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let handle_ty = m.add_type(TypeSpec::Opaque);
        let resret_ty = m.add_type(TypeSpec::Struct(vec![
            i32_ty, i32_ty, i32_ty, i32_ty, i32_ty,
        ]));
        let main_fn_ty = m.add_fn_type(void_ty, &[]);
        let ch_fn_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
        let bload_ty = m.add_fn_type(resret_ty, &[i32_ty, handle_ty, i32_ty, i32_ty]);
        let ch_fn = m.add_function(ch_fn_ty, true, Some("dx.op.createHandle"));
        let bload = m.add_function(bload_ty, true, Some("dx.op.bufferLoad.i32"));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        m.set_resources_metadata(
            i32_ty,
            &[(0, "typed_src", 0, 0, 0, 1, RES_KIND_TYPED_BUFFER)],
        );
        let mut body = m.begin_body(main, 1);
        let c57 = body.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
        let c68 = body.local_const(i32_ty, ConstSpec::Int(DXOP_BUFFER_LOAD as i64));
        let c0_i8 = body.local_const(i8_ty, ConstSpec::Int(0));
        let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
        let undef_i32 = body.local_const(i32_ty, ConstSpec::Undef);
        let h = body
            .call(ch_fn.val_id, &[c57, c0_i8, c0, c0, c0], true)
            .unwrap();
        let _res = body
            .call(bload.val_id, &[c68, h, c0, undef_i32], true)
            .unwrap();
        body.ret_void();
        m.attach(main, body);

        let err = compile_err(&m.finish_compute(), Some(&srv_root_sig(0)));
        assert!(
            matches!(
                err,
                ShaderBridgeError::UnsupportedDxil(
                    "typed bufferLoad requires known element stride"
                )
            ),
            "expected typed bufferLoad stride error, got {err:?}"
        );
    }

    // bufferStore (69) on TypedBuffer (kind == 10, stride == 0)
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i8_ty = m.add_type(TypeSpec::Int(8));
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let handle_ty = m.add_type(TypeSpec::Opaque);
        let main_fn_ty = m.add_fn_type(void_ty, &[]);
        let ch_fn_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
        let bstore_ty = m.add_fn_type(
            void_ty,
            &[
                i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty,
            ],
        );
        let ch_fn = m.add_function(ch_fn_ty, true, Some("dx.op.createHandle"));
        let bstore = m.add_function(bstore_ty, true, Some("dx.op.bufferStore.i32"));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        m.set_resources_metadata(
            i32_ty,
            &[(1, "typed_dst", 0, 0, 0, 1, RES_KIND_TYPED_BUFFER)],
        );
        let mut body = m.begin_body(main, 1);
        let c57 = body.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
        let c69 = body.local_const(i32_ty, ConstSpec::Int(DXOP_BUFFER_STORE as i64));
        let c1_i8 = body.local_const(i8_ty, ConstSpec::Int(1));
        let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
        let undef_i32 = body.local_const(i32_ty, ConstSpec::Undef);
        let h = body
            .call(ch_fn.val_id, &[c57, c1_i8, c0, c0, c0], true)
            .unwrap();
        body.call(
            bstore.val_id,
            &[c69, h, c0, undef_i32, c0, c0, c0, c0, c1_i8],
            false,
        );
        body.ret_void();
        m.attach(main, body);

        let err = compile_err(&m.finish_compute(), Some(&uav_root_sig(0)));
        assert!(
            matches!(
                err,
                ShaderBridgeError::UnsupportedDxil(
                    "typed bufferStore requires known element stride"
                )
            ),
            "expected typed bufferStore stride error, got {err:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. i1 (Bool) xor -> OpLogicalNotEqual
// ---------------------------------------------------------------------------

#[test]
fn bool_xor_not_and_pair_emit_op_logical_not_equal() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.add_type(TypeSpec::Void);
    let i1_ty = m.add_type(TypeSpec::Int(1));
    let i8_ty = m.add_type(TypeSpec::Int(8));
    let i32_ty = m.add_type(TypeSpec::Int(32));
    let handle_ty = m.add_type(TypeSpec::Opaque);
    let main_fn_ty = m.add_fn_type(void_ty, &[]);
    let tid_ty = m.add_fn_type(i32_ty, &[i32_ty, i32_ty]);
    let ch_fn_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
    let bstore_ty = m.add_fn_type(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty,
        ],
    );
    let tid_fn = m.add_function(tid_ty, true, Some("dx.op.threadId.i32"));
    let ch_fn = m.add_function(ch_fn_ty, true, Some("dx.op.createHandle"));
    let bstore = m.add_function(bstore_ty, true, Some("dx.op.bufferStore.i32"));
    let main = m.add_function(main_fn_ty, false, Some("main"));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
    m.set_resources_metadata(i32_ty, &[(1, "dst", 0, 0, 0, 1, RES_KIND_RAW_BUFFER)]);
    let mut body = m.begin_body(main, 1);
    let c93 = body.local_const(i32_ty, ConstSpec::Int(DXOP_THREAD_ID as i64));
    let c57 = body.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let c69 = body.local_const(i32_ty, ConstSpec::Int(DXOP_BUFFER_STORE as i64));
    let c1_i8 = body.local_const(i8_ty, ConstSpec::Int(1));
    let mask_xyz = body.local_const(i8_ty, ConstSpec::Int(0x7));
    let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
    let c1 = body.local_const(i32_ty, ConstSpec::Int(1));
    let c2 = body.local_const(i32_ty, ConstSpec::Int(2));
    let c_true = body.local_const(i1_ty, ConstSpec::Int(1));
    let undef_i32 = body.local_const(i32_ty, ConstSpec::Undef);
    let tid_x = body.call(tid_fn.val_id, &[c93, c0], true).unwrap();
    let tid_y = body.call(tid_fn.val_id, &[c93, c1], true).unwrap();
    let a = body.icmp(tid_x, c0, ICMP_EQ);
    let b = body.icmp(tid_y, c2, ICMP_UGT);
    let not_a = body.binop(a, c_true, BINOP_XOR);
    let a_xor_b = body.binop(a, b, BINOP_XOR);
    let a_and_b = body.binop(a, b, BINOP_AND);
    let a_or_b = body.binop(a, b, BINOP_OR);
    let combined = body.binop(a_and_b, a_or_b, BINOP_XOR);
    let v_i32 = body.binop(tid_x, tid_y, BINOP_XOR);
    let r0 = body.select(not_a, c1, c0);
    let r1 = body.select(a_xor_b, c1, c0);
    let r2 = body.select(combined, v_i32, c0);
    let h = body
        .call(ch_fn.val_id, &[c57, c1_i8, c0, c0, c0], true)
        .unwrap();
    body.call(
        bstore.val_id,
        &[c69, h, c0, undef_i32, r0, r1, r2, c0, mask_xyz],
        false,
    );
    body.ret_void();
    m.attach(main, body);

    let spv = compile_ok(&m.finish_compute(), Some(&uav_root_sig(0)));
    let insts = iter_spv(&spv);
    let ty_bool = find_bool_type_id(&insts).expect("OpTypeBool must exist");

    assert_eq!(count_op(&insts, OP_LOGICAL_NOT_EQUAL), 3);
    assert_eq!(count_op(&insts, OP_LOGICAL_AND), 1 + 3); // 1 from bool and + 3 from bufferStore bounds guards
    assert_eq!(count_op(&insts, OP_LOGICAL_OR), 1);
    assert_eq!(count_op(&insts, OP_BITWISE_XOR), 1);

    for inst in &insts {
        if matches!(inst.op, OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR) {
            assert_ne!(
                inst.ops[0], ty_bool,
                "bitwise op {} must not produce %bool",
                inst.op
            );
        }
        if inst.op == OP_LOGICAL_NOT_EQUAL {
            assert_eq!(inst.ops[0], ty_bool, "OpLogicalNotEqual must produce %bool");
        }
    }
}
