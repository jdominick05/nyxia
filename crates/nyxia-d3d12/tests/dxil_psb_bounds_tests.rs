//! Clean-room synthetic LLVM 3.7 bitcode tests for issue #713:
//! bounds-checking DXIL `PhysicalStorageBuffer` loads, stores, atomics,
//! `xbox.TypedLoad.i32`, and `cbufferLoadLegacy` against normalized V# byte size.
//!
//! Includes:
//! - `spirv-val --target-env vulkan1.3` validation (when installed on PATH),
//! - structural checks confirming `OpSelectionMerge` + `OpBranchConditional` +
//!   `OpPhi` guards (never `OpSelect` alone), and
//! - a minimal pure-Rust SPIR-V interpreter verifying runtime semantics for
//!   exact-fit boundaries, out-of-bounds skipping/zeroing, narrow-element widths,
//!   overflowing offset math, and V# normalization across root, table, and heap
//!   descriptor sources.

use std::collections::HashMap;
use std::io::Write;
use std::process::{Command, Stdio};

use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::pipeline::{ShaderStage, TableRange};
use nyxia_d3d12::dxbc::{DXBC_MAGIC, compile_dxbc_to_spirv_with_root};
use nyxia_d3d12::dxil::{DXIL_MAGIC, LLVM_BITCODE_MAGIC};
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::shader::SPIRV_MAGIC;

// DXIL opcodes.
const DXOP_CREATE_HANDLE: u32 = 57;
const DXOP_CBUFFER_LOAD_LEGACY: u32 = 59;
const DXOP_BUFFER_LOAD: u32 = 68;
const DXOP_BUFFER_STORE: u32 = 69;
const DXOP_ATOMIC_BIN_OP: u32 = 78;
const DXOP_ATOMIC_COMPARE_EXCHANGE: u32 = 79;
const DXOP_THREAD_ID: u32 = 93;
const DXOP_RAW_BUFFER_LOAD: u32 = 139;
const DXOP_RAW_BUFFER_STORE: u32 = 140;
const DXOP_ANNOTATE_HANDLE: u32 = 216;
const DXOP_CREATE_HANDLE_FROM_HEAP: u32 = 218;

// DXIL resource kinds.
const RES_KIND_TYPED_BUFFER: u32 = 10;
const RES_KIND_RAW_BUFFER: u32 = 11;
const RES_KIND_STRUCTURED_BUFFER: u32 = 12;

// SPIR-V opcodes used by assertions and the interpreter.
const OP_EXT_INST: u16 = 12;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_POINTER: u16 = 32;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_CONSTANT_NULL: u16 = 46;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_BITCAST: u16 = 124;
const OP_I_ADD: u16 = 128;
const OP_I_SUB: u16 = 130;
const OP_I_MUL: u16 = 132;
const OP_I_ADD_CARRY: u16 = 149;
const OP_U_MUL_EXTENDED: u16 = 151;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_AND: u16 = 167;
const OP_LOGICAL_NOT: u16 = 168;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 170;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_U_GREATER_THAN: u16 = 172;
const OP_S_GREATER_THAN: u16 = 173;
const OP_U_GREATER_THAN_EQUAL: u16 = 174;
const OP_U_LESS_THAN: u16 = 176;
const OP_S_LESS_THAN: u16 = 177;
const OP_U_LESS_THAN_EQUAL: u16 = 178;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_NOT: u16 = 200;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_ATOMIC_LOAD: u16 = 227;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_S_MIN: u16 = 236;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_S_MAX: u16 = 238;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;
const OP_PHI: u16 = 245;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

const SC_INPUT: u32 = 1;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;
const DEC_BUILTIN: u32 = 11;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const GLSL_UNPACK_HALF_2X16: u32 = 62;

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
#[allow(dead_code)]
enum TypeSpec {
    Void,
    Half,
    Float,
    Int(u32),
    Opaque,
    Struct(Vec<usize>),
    Function { ret: usize, params: Vec<usize> },
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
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

    fn icmp(&mut self, lhs: usize, rhs: usize, pred: u64) -> usize {
        let ops = vec![self.rel(lhs), self.rel(rhs), pred];
        let id = self.nv;
        self.nv += 1;
        self.records.push((28, ops));
        id
    }

    fn extractval(&mut self, agg: usize, idx: u64) -> usize {
        let ops = vec![self.rel(agg), idx];
        let id = self.nv;
        self.nv += 1;
        self.records.push((26, ops));
        id
    }

    fn br(&mut self, dest: u64) {
        self.records.push((11, vec![dest]));
    }

    fn br_cond(&mut self, cond: usize, true_bb: u64, false_bb: u64) {
        self.records
            .push((11, vec![true_bb, false_bb, self.rel(cond)]));
    }

    fn ret_void(&mut self) {
        self.records.push((10, vec![]));
    }
}

struct ModuleBuilder {
    /// UAV registers declared `globallycoherent` by `set_resources_metadata`.
    coherent_uavs: Vec<u32>,
    types: Vec<TypeSpec>,
    funcs: Vec<FuncDecl>,
    func_names: Vec<Option<String>>,
    global_consts: Vec<(usize, ConstSpec)>,
    md_items: Vec<MdItem>,
    named_md: Vec<(String, Vec<usize>)>,
    bodies: Vec<(usize, FunctionBody)>,
    next_defined_idx: usize,
}

impl ModuleBuilder {
    fn new() -> Self {
        Self {
            coherent_uavs: Vec::new(),
            types: Vec::new(),
            funcs: Vec::new(),
            func_names: Vec::new(),
            global_consts: Vec::new(),
            md_items: Vec::new(),
            named_md: Vec::new(),
            bodies: Vec::new(),
            next_defined_idx: 0,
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
            self.global_consts.is_empty(),
            "declare all functions before global constants"
        );
        let val_id = self.funcs.len();
        let defined_index = if is_proto {
            None
        } else {
            let idx = self.next_defined_idx;
            self.next_defined_idx += 1;
            Some(idx)
        };
        self.funcs.push(FuncDecl { ty_id, is_proto });
        self.func_names.push(name.map(str::to_string));
        FuncHandle {
            val_id,
            defined_index,
            ty_id,
        }
    }

    fn add_const(&mut self, ty_id: usize, spec: ConstSpec) -> usize {
        let id = self.funcs.len() + self.global_consts.len();
        self.global_consts.push((ty_id, spec));
        id
    }

    fn add_md_str(&mut self, s: &str) -> usize {
        let id = self.md_items.len();
        self.md_items.push(MdItem::Str(s.to_string()));
        id
    }

    fn add_md_val(&mut self, val_id: usize) -> usize {
        let id = self.md_items.len();
        self.md_items.push(MdItem::Value(val_id));
        id
    }

    fn add_md_node(&mut self, elems: Vec<Option<usize>>) -> usize {
        let id = self.md_items.len();
        self.md_items.push(MdItem::Node(elems));
        id
    }

    fn add_named_md(&mut self, name: &str, nodes: Vec<usize>) {
        self.named_md.push((name.to_string(), nodes));
    }

    fn set_entry_metadata(&mut self, i32_ty: usize, entry_val_id: usize, tg: [i64; 3]) {
        let fn_md = self.add_md_val(entry_val_id);
        let name_md = self.add_md_str("main");
        let k_tg = self.add_const(i32_ty, ConstSpec::Int(4));
        let k_tg_md = self.add_md_val(k_tg);
        let mut tg_elems = Vec::new();
        for t in tg {
            let c = self.add_const(i32_ty, ConstSpec::Int(t));
            tg_elems.push(Some(self.add_md_val(c)));
        }
        let tg_node = self.add_md_node(tg_elems);
        let props = self.add_md_node(vec![Some(k_tg_md), Some(tg_node)]);
        let ep_node = self.add_md_node(vec![Some(fn_md), Some(name_md), None, None, Some(props)]);
        self.add_named_md("dx.entryPoints", vec![ep_node]);
    }

    /// `(class, name, space, reg, stride, count, kind)`: class 0=SRV, 1=UAV, 2=CBV, 3=Sampler.
    fn set_resources_metadata(
        &mut self,
        i32_ty: usize,
        entries: &[(u8, &str, u32, u32, u32, u32, u32)],
    ) {
        let mut srvs = Vec::new();
        let mut uavs = Vec::new();
        let mut cbvs = Vec::new();
        let mut samps = Vec::new();
        for &(class, name, space, reg, stride, count, kind) in entries {
            let c_rid = self.add_const(i32_ty, ConstSpec::Int(i64::from(reg)));
            let c_space = self.add_const(i32_ty, ConstSpec::Int(i64::from(space)));
            let c_reg = self.add_const(i32_ty, ConstSpec::Int(i64::from(reg)));
            let c_cnt = self.add_const(i32_ty, ConstSpec::Int(i64::from(count)));
            let m_rid = self.add_md_val(c_rid);
            let m_name = self.add_md_str(name);
            let m_space = self.add_md_val(c_space);
            let m_reg = self.add_md_val(c_reg);
            let m_cnt = self.add_md_val(c_cnt);
            let node = match class {
                0 => {
                    let c_kind = self.add_const(i32_ty, ConstSpec::Int(i64::from(kind)));
                    let m_kind = self.add_md_val(c_kind);
                    let tags = if stride > 0 {
                        let tk = self.add_const(i32_ty, ConstSpec::Int(1));
                        let tv = self.add_const(i32_ty, ConstSpec::Int(i64::from(stride)));
                        let mtk = self.add_md_val(tk);
                        let mtv = self.add_md_val(tv);
                        Some(self.add_md_node(vec![Some(mtk), Some(mtv)]))
                    } else {
                        None
                    };
                    self.add_md_node(vec![
                        Some(m_rid),
                        None,
                        Some(m_name),
                        Some(m_space),
                        Some(m_reg),
                        Some(m_cnt),
                        Some(m_kind),
                        None,
                        tags,
                    ])
                }
                1 => {
                    let c_kind = self.add_const(i32_ty, ConstSpec::Int(i64::from(kind)));
                    let m_kind = self.add_md_val(c_kind);
                    let tags = if stride > 0 {
                        let tk = self.add_const(i32_ty, ConstSpec::Int(1));
                        let tv = self.add_const(i32_ty, ConstSpec::Int(i64::from(stride)));
                        let mtk = self.add_md_val(tk);
                        let mtv = self.add_md_val(tv);
                        Some(self.add_md_node(vec![Some(mtk), Some(mtv)]))
                    } else {
                        None
                    };
                    let coherent = self.coherent_uavs.contains(&reg).then(|| {
                        let c_true = self.add_const(i32_ty, ConstSpec::Int(1));
                        self.add_md_val(c_true)
                    });
                    self.add_md_node(vec![
                        Some(m_rid),
                        None,
                        Some(m_name),
                        Some(m_space),
                        Some(m_reg),
                        Some(m_cnt),
                        Some(m_kind),
                        coherent,
                        None,
                        None,
                        tags,
                    ])
                }
                2 => {
                    let c_size = self.add_const(i32_ty, ConstSpec::Int(64));
                    let m_size = self.add_md_val(c_size);
                    self.add_md_node(vec![
                        Some(m_rid),
                        None,
                        Some(m_name),
                        Some(m_space),
                        Some(m_reg),
                        Some(m_cnt),
                        Some(m_size),
                        None,
                    ])
                }
                _ => self.add_md_node(vec![
                    Some(m_rid),
                    None,
                    Some(m_name),
                    Some(m_space),
                    Some(m_reg),
                    Some(m_cnt),
                    None,
                    None,
                ]),
            };
            match class {
                0 => srvs.push(Some(node)),
                1 => uavs.push(Some(node)),
                2 => cbvs.push(Some(node)),
                _ => samps.push(Some(node)),
            }
        }
        let n_srv = (!srvs.is_empty()).then(|| self.add_md_node(srvs));
        let n_uav = (!uavs.is_empty()).then(|| self.add_md_node(uavs));
        let n_cbv = (!cbvs.is_empty()).then(|| self.add_md_node(cbvs));
        let n_samp = (!samps.is_empty()).then(|| self.add_md_node(samps));
        let root = self.add_md_node(vec![n_srv, n_uav, n_cbv, n_samp]);
        self.add_named_md("dx.resources", vec![root]);
    }

    fn begin_body(&self, func: FuncHandle, blocks: usize) -> FunctionBody {
        let param_count = match &self.types[func.ty_id] {
            TypeSpec::Function { params, .. } => params.len(),
            _ => unreachable!(),
        };
        FunctionBody::new(
            self.funcs.len() + self.global_consts.len(),
            param_count,
            blocks,
        )
    }

    fn attach(&mut self, func: FuncHandle, body: FunctionBody) {
        self.bodies.push((func.defined_index.unwrap(), body));
    }

    fn write_const_spec(
        bw: &mut BitWriter,
        spec: &ConstSpec,
        cur_ty: &mut Option<usize>,
        ty: usize,
    ) {
        if *cur_ty != Some(ty) {
            bw.unabbrev(1, &[ty as u64]);
            *cur_ty = Some(ty);
        }
        match spec {
            ConstSpec::Undef => bw.unabbrev(3, &[]),
            ConstSpec::Int(v) => bw.unabbrev(4, &[encode_sign_rotated(*v)]),
            ConstSpec::Aggregate(elems) => {
                let ops: Vec<u64> = elems.iter().map(|&e| e as u64).collect();
                bw.unabbrev(7, &ops);
            }
        }
    }

    fn finish_compute(&self) -> Vec<u8> {
        let mut bw = BitWriter::new();
        bw.enter_subblock(8, 4);

        bw.enter_subblock(17, 4);
        bw.unabbrev(1, &[self.types.len() as u64]);
        for ty in &self.types {
            match ty {
                TypeSpec::Void => bw.unabbrev(2, &[]),
                TypeSpec::Half => bw.unabbrev(10, &[]),
                TypeSpec::Float => bw.unabbrev(3, &[]),
                TypeSpec::Int(w) => bw.unabbrev(7, &[u64::from(*w)]),
                TypeSpec::Opaque => bw.unabbrev(6, &[]),
                TypeSpec::Struct(fields) => {
                    let mut ops = vec![0u64];
                    for &f in fields {
                        ops.push(f as u64);
                    }
                    bw.unabbrev(18, &ops);
                }
                TypeSpec::Function { ret, params } => {
                    let mut ops = vec![0u64, *ret as u64];
                    for &p in params {
                        ops.push(p as u64);
                    }
                    bw.unabbrev(21, &ops);
                }
            }
        }
        bw.end_block();

        for f in &self.funcs {
            bw.unabbrev(8, &[f.ty_id as u64, 0, u64::from(f.is_proto), 0]);
        }

        if !self.global_consts.is_empty() {
            bw.enter_subblock(11, 4);
            let mut cur_ty = None;
            for (ty, spec) in &self.global_consts {
                Self::write_const_spec(&mut bw, spec, &mut cur_ty, *ty);
            }
            bw.end_block();
        }

        if self.func_names.iter().any(Option::is_some) {
            bw.enter_subblock(14, 4);
            for (idx, name) in self.func_names.iter().enumerate() {
                if let Some(n) = name {
                    bw.unabbrev_str(1, &[idx as u64], n);
                }
            }
            bw.end_block();
        }

        if !self.md_items.is_empty() || !self.named_md.is_empty() {
            bw.enter_subblock(15, 4);
            for item in &self.md_items {
                match item {
                    MdItem::Str(s) => bw.unabbrev_str(1, &[], s),
                    MdItem::Value(vid) => {
                        let ty = if *vid < self.funcs.len() {
                            self.funcs[*vid].ty_id
                        } else {
                            self.global_consts[*vid - self.funcs.len()].0
                        };
                        bw.unabbrev(2, &[ty as u64, *vid as u64]);
                    }
                    MdItem::Node(elems) => {
                        let ops: Vec<u64> = elems
                            .iter()
                            .map(|opt| opt.map_or(0, |id| (id + 1) as u64))
                            .collect();
                        bw.unabbrev(3, &ops);
                    }
                }
            }
            for (name, nodes) in &self.named_md {
                bw.unabbrev_str(4, &[], name);
                let ops: Vec<u64> = nodes.iter().map(|&id| id as u64).collect();
                bw.unabbrev(10, &ops);
            }
            bw.end_block();
        }

        for (_, body) in &self.bodies {
            bw.enter_subblock(12, 4);
            bw.unabbrev(1, &[body.blocks as u64]);
            if !body.local_consts.is_empty() {
                bw.enter_subblock(11, 4);
                let mut cur_ty = None;
                for (ty, spec) in &body.local_consts {
                    Self::write_const_spec(&mut bw, spec, &mut cur_ty, *ty);
                }
                bw.end_block();
            }
            for (code, ops) in &body.records {
                bw.unabbrev(*code, ops);
            }
            bw.end_block();
        }

        bw.end_block();
        let bc = bw.finish();
        let dxil = build_dxil_chunk(5, 6, 6, &bc);
        build_dxbc_container(&[(b"DXIL", &dxil)])
    }
}

// ---------------------------------------------------------------------------
// SPIR-V decoder, spirv-val hook, and minimal pure-Rust bounds simulator
// ---------------------------------------------------------------------------

struct SpvInst<'a> {
    op: u16,
    ops: &'a [u32],
}

fn iter_spv(words: &[u32]) -> Vec<SpvInst<'_>> {
    assert!(words.len() >= 5 && words[0] == SPIRV_MAGIC);
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        assert!(
            wc >= 1 && i + wc <= words.len(),
            "truncated SPIR-V word stream"
        );
        out.push(SpvInst {
            op,
            ops: &words[i + 1..i + wc],
        });
        i += wc;
    }
    out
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
        .unwrap()
        .write_all(&bytes)
        .expect("write spirv-val stdin");
    let out = child.wait_with_output().expect("wait spirv-val");
    assert!(
        out.status.success(),
        "spirv-val failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn compile_ok(dxbc: &[u8], root_sig: Option<&NyrsRootSignature>) -> Vec<u32> {
    let spv = compile_dxbc_to_spirv_with_root(dxbc, ShaderStage::Compute, root_sig)
        .expect("compile_dxbc_to_spirv_with_root failed");
    validate_with_spirv_val(&spv);
    spv
}

#[derive(Clone, Debug)]
enum SimVal {
    Bool(bool),
    U32(u32),
    Vec(Vec<u32>),
    PtrPc(usize),
    PtrPsb(u64),
    PtrIn(u32),
}

impl SimVal {
    fn as_u32(&self) -> u32 {
        match *self {
            SimVal::U32(v) => v,
            ref other => panic!("expected U32, got {other:?}"),
        }
    }

    fn as_bool(&self) -> bool {
        match *self {
            SimVal::Bool(v) => v,
            ref other => panic!("expected Bool, got {other:?}"),
        }
    }

    fn as_vec(&self) -> &[u32] {
        match self {
            SimVal::Vec(v) => v,
            other => panic!("expected Vec, got {other:?}"),
        }
    }

    fn as_u64_addr(&self) -> u64 {
        match self {
            SimVal::Vec(v) if v.len() == 2 => u64::from(v[0]) | (u64::from(v[1]) << 32),
            SimVal::PtrPsb(a) => *a,
            other => panic!("expected uvec2/PSB addr, got {other:?}"),
        }
    }
}

struct SimMemRegion {
    base: u64,
    bytes: Vec<u8>,
}

struct SimEnv {
    tid: [u32; 3],
    /// Push-constant members indexed by struct member index.
    pc_members: Vec<Vec<u32>>,
    /// Strict mapped memory regions: any load/store/atomic outside panics!
    regions: Vec<SimMemRegion>,
    psb_loads: usize,
    psb_stores: usize,
    psb_atomics: usize,
}

impl SimEnv {
    fn new(tid: [u32; 3], pc_members: Vec<Vec<u32>>) -> Self {
        Self {
            tid,
            pc_members,
            regions: Vec::new(),
            psb_loads: 0,
            psb_stores: 0,
            psb_atomics: 0,
        }
    }

    fn add_region(&mut self, base: u64, bytes: Vec<u8>) {
        self.regions.push(SimMemRegion { base, bytes });
    }

    fn read_bytes(&mut self, addr: u64, len: usize) -> Vec<u8> {
        self.psb_loads += 1;
        for r in &self.regions {
            if addr >= r.base {
                let off = (addr - r.base) as usize;
                if off.checked_add(len).is_some_and(|e| e <= r.bytes.len()) {
                    return r.bytes[off..off + len].to_vec();
                }
            }
        }
        panic!("OUT-OF-BOUNDS PSB LOAD at 0x{addr:x} (len={len})!");
    }

    fn write_bytes(&mut self, addr: u64, data: &[u8]) {
        self.psb_stores += 1;
        for r in &mut self.regions {
            if addr >= r.base {
                let off = (addr - r.base) as usize;
                if off
                    .checked_add(data.len())
                    .is_some_and(|e| e <= r.bytes.len())
                {
                    r.bytes[off..off + data.len()].copy_from_slice(data);
                    return;
                }
            }
        }
        panic!(
            "OUT-OF-BOUNDS PSB STORE at 0x{addr:x} (len={})!",
            data.len()
        );
    }

    fn read_u32(&mut self, addr: u64) -> u32 {
        let b = self.read_bytes(addr, 4);
        u32::from_le_bytes(b.try_into().unwrap())
    }

    fn write_u32(&mut self, addr: u64, val: u32) {
        self.write_bytes(addr, &val.to_le_bytes());
    }

    fn region_bytes(&self, base: u64) -> &[u8] {
        &self
            .regions
            .iter()
            .find(|r| r.base == base)
            .expect("region exists")
            .bytes
    }

    fn atomic_rmw(&mut self, addr: u64, op: u16, operand: u32, cmp: u32) -> u32 {
        self.psb_atomics += 1;
        for r in &mut self.regions {
            if addr >= r.base {
                let off = (addr - r.base) as usize;
                if off.checked_add(4).is_some_and(|e| e <= r.bytes.len()) {
                    let cur = u32::from_le_bytes(r.bytes[off..off + 4].try_into().unwrap());
                    let next = match op {
                        OP_ATOMIC_I_ADD => cur.wrapping_add(operand),
                        OP_ATOMIC_AND => cur & operand,
                        OP_ATOMIC_OR => cur | operand,
                        OP_ATOMIC_XOR => cur ^ operand,
                        OP_ATOMIC_S_MIN => (cur as i32).min(operand as i32) as u32,
                        OP_ATOMIC_S_MAX => (cur as i32).max(operand as i32) as u32,
                        OP_ATOMIC_U_MIN => cur.min(operand),
                        OP_ATOMIC_U_MAX => cur.max(operand),
                        OP_ATOMIC_EXCHANGE => operand,
                        OP_ATOMIC_COMPARE_EXCHANGE => {
                            if cur == cmp {
                                operand
                            } else {
                                cur
                            }
                        }
                        other => panic!("unexpected atomic op {other}"),
                    };
                    r.bytes[off..off + 4].copy_from_slice(&next.to_le_bytes());
                    return cur;
                }
            }
        }
        panic!("OUT-OF-BOUNDS PSB ATOMIC at 0x{addr:x}!");
    }
}

fn f16_to_f32_bits(bits: u16) -> u32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = (bits >> 10) & 0x1F;
    let frac = bits & 0x3FF;
    if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = -14i32;
            let mut m = u32::from(frac);
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (u32::from(frac) << 13)
    } else {
        sign | ((u32::from(exp) + 112) << 23) | (u32::from(frac) << 13)
    }
}

fn run_spv(words: &[u32], env: &mut SimEnv) {
    let insts = iter_spv(words);
    let mut vec_lens: HashMap<u32, usize> = HashMap::new();
    let mut ptr_elem_ty: HashMap<u32, (u32, u32)> = HashMap::new(); // ptr_ty -> (sc, pointee_ty)
    let mut int_signed: HashMap<u32, bool> = HashMap::new();
    let mut builtins: HashMap<u32, u32> = HashMap::new();
    let mut vars: HashMap<u32, SimVal> = HashMap::new();
    let mut consts: HashMap<u32, SimVal> = HashMap::new();
    let mut blocks: HashMap<u32, usize> = HashMap::new();
    let mut entry_block = 0u32;
    let mut in_fn = false;

    for (idx, inst) in insts.iter().enumerate() {
        match inst.op {
            OP_TYPE_INT => {
                int_signed.insert(inst.ops[0], inst.ops[2] != 0);
            }
            OP_TYPE_VECTOR => {
                vec_lens.insert(inst.ops[0], inst.ops[2] as usize);
            }
            OP_TYPE_POINTER => {
                ptr_elem_ty.insert(inst.ops[0], (inst.ops[1], inst.ops[2]));
            }
            OP_DECORATE => {
                if inst.ops.len() >= 3 && inst.ops[1] == DEC_BUILTIN {
                    builtins.insert(inst.ops[0], inst.ops[2]);
                }
            }
            OP_CONSTANT_TRUE => {
                consts.insert(inst.ops[1], SimVal::Bool(true));
            }
            OP_CONSTANT_FALSE => {
                consts.insert(inst.ops[1], SimVal::Bool(false));
            }
            OP_CONSTANT => {
                consts.insert(inst.ops[1], SimVal::U32(inst.ops[2]));
            }
            OP_CONSTANT_COMPOSITE => {
                let vals: Vec<u32> = inst.ops[2..].iter().map(|id| consts[id].as_u32()).collect();
                consts.insert(inst.ops[1], SimVal::Vec(vals));
            }
            OP_CONSTANT_NULL => {
                let ty = inst.ops[0];
                let val = if let Some(&len) = vec_lens.get(&ty) {
                    SimVal::Vec(vec![0; len])
                } else {
                    SimVal::U32(0)
                };
                consts.insert(inst.ops[1], val);
            }
            OP_VARIABLE => {
                let ptr_ty = inst.ops[0];
                let id = inst.ops[1];
                let sc = inst.ops[2];
                if sc == SC_PUSH_CONSTANT {
                    vars.insert(id, SimVal::PtrPc(usize::MAX));
                } else if sc == SC_INPUT {
                    vars.insert(id, SimVal::PtrIn(builtins.get(&id).copied().unwrap_or(0)));
                } else {
                    let _ = ptr_ty;
                }
            }
            OP_FUNCTION => {
                in_fn = true;
            }
            OP_FUNCTION_END => {
                in_fn = false;
            }
            OP_LABEL if in_fn => {
                if entry_block == 0 {
                    entry_block = inst.ops[0];
                }
                blocks.insert(inst.ops[0], idx + 1);
            }
            _ => {}
        }
    }

    let mut vals: HashMap<u32, SimVal> = consts;
    vals.extend(vars);

    let mut cur_lbl = entry_block;
    let mut prev_lbl = 0u32;
    let mut pc = blocks[&entry_block];
    let mut steps = 0usize;
    loop {
        steps += 1;
        assert!(steps < 50_000, "SPIR-V interpreter hit step limit");
        let inst = &insts[pc];
        pc += 1;
        match inst.op {
            OP_SELECTION_MERGE | OP_LOOP_MERGE => {}
            OP_BRANCH => {
                prev_lbl = cur_lbl;
                cur_lbl = inst.ops[0];
                pc = blocks[&cur_lbl];
            }
            OP_BRANCH_CONDITIONAL => {
                let cond = vals[&inst.ops[0]].as_bool();
                prev_lbl = cur_lbl;
                cur_lbl = if cond { inst.ops[1] } else { inst.ops[2] };
                pc = blocks[&cur_lbl];
            }
            OP_RETURN => break,
            OP_PHI => {
                let mut chosen = None;
                let (pairs, _) = inst.ops[2..].as_chunks::<2>();
                for &[val_id, pred_id] in pairs {
                    if pred_id == prev_lbl {
                        chosen = Some(vals[&val_id].clone());
                        break;
                    }
                }
                vals.insert(inst.ops[1], chosen.expect("matching OpPhi predecessor"));
            }
            OP_ACCESS_CHAIN => {
                let (_, _elem_ty) = ptr_elem_ty[&inst.ops[0]];
                let base = &vals[&inst.ops[2]];
                if matches!(base, SimVal::PtrPc(_)) {
                    let member_idx = vals[&inst.ops[3]].as_u32() as usize;
                    vals.insert(inst.ops[1], SimVal::PtrPc(member_idx));
                } else {
                    panic!("unsupported access chain base: {base:?}");
                }
            }
            OP_LOAD => {
                let res_ty = inst.ops[0];
                let res = inst.ops[1];
                let ptr = &vals[&inst.ops[2]];
                let v = match ptr {
                    SimVal::PtrPc(idx) => {
                        let m = &env.pc_members[*idx];
                        if m.len() == 1 {
                            SimVal::U32(m[0])
                        } else {
                            SimVal::Vec(m.clone())
                        }
                    }
                    SimVal::PtrIn(b) if *b == BUILTIN_GLOBAL_INVOCATION_ID => {
                        SimVal::Vec(env.tid.to_vec())
                    }
                    SimVal::PtrPsb(addr) => {
                        let len = vec_lens.get(&res_ty).copied().unwrap_or(1);
                        if len == 1 {
                            SimVal::U32(env.read_u32(*addr))
                        } else {
                            let mut out = Vec::with_capacity(len);
                            for k in 0..len {
                                out.push(env.read_u32(*addr + (k as u64) * 4));
                            }
                            SimVal::Vec(out)
                        }
                    }
                    other => panic!("unsupported load ptr: {other:?}"),
                };
                vals.insert(res, v);
            }
            OP_STORE => {
                let ptr = vals[&inst.ops[0]].as_u64_addr();
                let data = &vals[&inst.ops[1]];
                match data {
                    SimVal::U32(v) => env.write_u32(ptr, *v),
                    SimVal::Vec(vs) => {
                        for (k, &v) in vs.iter().enumerate() {
                            env.write_u32(ptr + (k as u64) * 4, v);
                        }
                    }
                    other => panic!("unsupported store data: {other:?}"),
                }
            }
            OP_BITCAST => {
                let (sc, _) = ptr_elem_ty
                    .get(&inst.ops[0])
                    .copied()
                    .unwrap_or((0, inst.ops[0]));
                let src = &vals[&inst.ops[2]];
                let out = if sc == SC_PHYSICAL_STORAGE_BUFFER {
                    SimVal::PtrPsb(src.as_u64_addr())
                } else {
                    src.clone()
                };
                vals.insert(inst.ops[1], out);
            }
            OP_COMPOSITE_EXTRACT => {
                let src = vals[&inst.ops[2]].as_vec();
                let idx = inst.ops[3] as usize;
                vals.insert(inst.ops[1], SimVal::U32(src[idx]));
            }
            OP_COMPOSITE_CONSTRUCT => {
                let elems: Vec<u32> = inst.ops[2..].iter().map(|id| vals[id].as_u32()).collect();
                vals.insert(inst.ops[1], SimVal::Vec(elems));
            }
            OP_I_ADD => {
                let a = vals[&inst.ops[2]].as_u32();
                let b = vals[&inst.ops[3]].as_u32();
                vals.insert(inst.ops[1], SimVal::U32(a.wrapping_add(b)));
            }
            OP_I_SUB => {
                let a = vals[&inst.ops[2]].as_u32();
                let b = vals[&inst.ops[3]].as_u32();
                vals.insert(inst.ops[1], SimVal::U32(a.wrapping_sub(b)));
            }
            OP_I_MUL => {
                let a = vals[&inst.ops[2]].as_u32();
                let b = vals[&inst.ops[3]].as_u32();
                vals.insert(inst.ops[1], SimVal::U32(a.wrapping_mul(b)));
            }
            OP_I_ADD_CARRY => {
                let a = u64::from(vals[&inst.ops[2]].as_u32());
                let b = u64::from(vals[&inst.ops[3]].as_u32());
                let sum = a + b;
                vals.insert(
                    inst.ops[1],
                    SimVal::Vec(vec![sum as u32, (sum >> 32) as u32]),
                );
            }
            OP_U_MUL_EXTENDED => {
                let a = u64::from(vals[&inst.ops[2]].as_u32());
                let b = u64::from(vals[&inst.ops[3]].as_u32());
                let prod = a * b;
                vals.insert(
                    inst.ops[1],
                    SimVal::Vec(vec![prod as u32, (prod >> 32) as u32]),
                );
            }
            OP_SHIFT_LEFT_LOGICAL => {
                let a = vals[&inst.ops[2]].as_u32();
                let s = vals[&inst.ops[3]].as_u32() & 31;
                vals.insert(inst.ops[1], SimVal::U32(a.wrapping_shl(s)));
            }
            OP_SHIFT_RIGHT_LOGICAL => {
                let a = vals[&inst.ops[2]].as_u32();
                let s = vals[&inst.ops[3]].as_u32() & 31;
                vals.insert(inst.ops[1], SimVal::U32(a.wrapping_shr(s)));
            }
            OP_BITWISE_AND => {
                let a = vals[&inst.ops[2]].as_u32();
                let b = vals[&inst.ops[3]].as_u32();
                vals.insert(inst.ops[1], SimVal::U32(a & b));
            }
            OP_BITWISE_OR => {
                let a = vals[&inst.ops[2]].as_u32();
                let b = vals[&inst.ops[3]].as_u32();
                vals.insert(inst.ops[1], SimVal::U32(a | b));
            }
            OP_BITWISE_XOR => {
                let a = vals[&inst.ops[2]].as_u32();
                let b = vals[&inst.ops[3]].as_u32();
                vals.insert(inst.ops[1], SimVal::U32(a ^ b));
            }
            OP_NOT => {
                let a = vals[&inst.ops[2]].as_u32();
                vals.insert(inst.ops[1], SimVal::U32(!a));
            }
            OP_BIT_FIELD_U_EXTRACT => {
                let base = vals[&inst.ops[2]].as_u32();
                let off = vals[&inst.ops[3]].as_u32();
                let cnt = vals[&inst.ops[4]].as_u32();
                let out = if cnt == 0 {
                    0
                } else if cnt >= 32 {
                    base >> off
                } else {
                    (base >> off) & ((1u32 << cnt) - 1)
                };
                vals.insert(inst.ops[1], SimVal::U32(out));
            }
            OP_BIT_FIELD_S_EXTRACT => {
                let base = vals[&inst.ops[2]].as_u32() as i32;
                let off = vals[&inst.ops[3]].as_u32();
                let cnt = vals[&inst.ops[4]].as_u32();
                let out = if cnt == 0 {
                    0
                } else {
                    let sh = 32 - cnt;
                    ((base << (sh - off)) >> sh) as u32
                };
                vals.insert(inst.ops[1], SimVal::U32(out));
            }
            OP_EXT_INST => {
                let glsl_op = inst.ops[3];
                if glsl_op == GLSL_UNPACK_HALF_2X16 {
                    let w = vals[&inst.ops[4]].as_u32();
                    let lo = f16_to_f32_bits(w as u16);
                    let hi = f16_to_f32_bits((w >> 16) as u16);
                    vals.insert(inst.ops[1], SimVal::Vec(vec![lo, hi]));
                } else {
                    panic!("unsupported GLSL ext inst {glsl_op}");
                }
            }
            OP_LOGICAL_AND => {
                let a = vals[&inst.ops[2]].as_bool();
                let b = vals[&inst.ops[3]].as_bool();
                vals.insert(inst.ops[1], SimVal::Bool(a && b));
            }
            OP_LOGICAL_OR => {
                let a = vals[&inst.ops[2]].as_bool();
                let b = vals[&inst.ops[3]].as_bool();
                vals.insert(inst.ops[1], SimVal::Bool(a || b));
            }
            OP_LOGICAL_NOT => {
                let a = vals[&inst.ops[2]].as_bool();
                vals.insert(inst.ops[1], SimVal::Bool(!a));
            }
            OP_SELECT => {
                let c = vals[&inst.ops[2]].as_bool();
                let chosen = if c {
                    vals[&inst.ops[3]].clone()
                } else {
                    vals[&inst.ops[4]].clone()
                };
                vals.insert(inst.ops[1], chosen);
            }
            OP_I_EQUAL => {
                let a = vals[&inst.ops[2]].as_u32();
                let b = vals[&inst.ops[3]].as_u32();
                vals.insert(inst.ops[1], SimVal::Bool(a == b));
            }
            OP_I_NOT_EQUAL => {
                let a = vals[&inst.ops[2]].as_u32();
                let b = vals[&inst.ops[3]].as_u32();
                vals.insert(inst.ops[1], SimVal::Bool(a != b));
            }
            OP_U_LESS_THAN => {
                let a = vals[&inst.ops[2]].as_u32();
                let b = vals[&inst.ops[3]].as_u32();
                vals.insert(inst.ops[1], SimVal::Bool(a < b));
            }
            OP_U_LESS_THAN_EQUAL => {
                let a = vals[&inst.ops[2]].as_u32();
                let b = vals[&inst.ops[3]].as_u32();
                vals.insert(inst.ops[1], SimVal::Bool(a <= b));
            }
            OP_U_GREATER_THAN => {
                let a = vals[&inst.ops[2]].as_u32();
                let b = vals[&inst.ops[3]].as_u32();
                vals.insert(inst.ops[1], SimVal::Bool(a > b));
            }
            OP_U_GREATER_THAN_EQUAL => {
                let a = vals[&inst.ops[2]].as_u32();
                let b = vals[&inst.ops[3]].as_u32();
                vals.insert(inst.ops[1], SimVal::Bool(a >= b));
            }
            OP_S_LESS_THAN => {
                let a = vals[&inst.ops[2]].as_u32() as i32;
                let b = vals[&inst.ops[3]].as_u32() as i32;
                vals.insert(inst.ops[1], SimVal::Bool(a < b));
            }
            OP_S_GREATER_THAN => {
                let a = vals[&inst.ops[2]].as_u32() as i32;
                let b = vals[&inst.ops[3]].as_u32() as i32;
                vals.insert(inst.ops[1], SimVal::Bool(a > b));
            }
            OP_ATOMIC_LOAD => {
                let addr = vals[&inst.ops[2]].as_u64_addr();
                vals.insert(inst.ops[1], SimVal::U32(env.read_u32(addr)));
            }
            OP_ATOMIC_I_ADD | OP_ATOMIC_AND | OP_ATOMIC_OR | OP_ATOMIC_XOR | OP_ATOMIC_S_MIN
            | OP_ATOMIC_S_MAX | OP_ATOMIC_U_MIN | OP_ATOMIC_U_MAX | OP_ATOMIC_EXCHANGE => {
                let addr = vals[&inst.ops[2]].as_u64_addr();
                let val = vals[&inst.ops[5]].as_u32();
                let old = env.atomic_rmw(addr, inst.op, val, 0);
                vals.insert(inst.ops[1], SimVal::U32(old));
            }
            OP_ATOMIC_COMPARE_EXCHANGE => {
                let addr = vals[&inst.ops[2]].as_u64_addr();
                let val = vals[&inst.ops[6]].as_u32();
                let cmp = vals[&inst.ops[7]].as_u32();
                let old = env.atomic_rmw(addr, inst.op, val, cmp);
                vals.insert(inst.ops[1], SimVal::U32(old));
            }
            other => panic!("unsupported SPIR-V op {other} in simulator"),
        }
    }
}

fn vsharp(addr: u64, stride: u32, num_records: u32) -> Vec<u32> {
    vec![
        addr as u32,
        (((addr >> 32) as u32) & 0xFFFF) | ((stride & 0x3FFF) << 16),
        num_records,
        0,
    ]
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn u32_words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn srv_uav_root_sig() -> NyrsRootSignature {
    NyrsRootSignature {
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
    }
}

fn uav_root_sig() -> NyrsRootSignature {
    NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn raw_buffer_load_and_store_guard_exact_fit_and_oob_with_control_flow() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.add_type(TypeSpec::Void);
    let i1_ty = m.add_type(TypeSpec::Int(1));
    let i8_ty = m.add_type(TypeSpec::Int(8));
    let i32_ty = m.add_type(TypeSpec::Int(32));
    let handle_ty = m.add_type(TypeSpec::Opaque);
    let resret_ty = m.add_type(TypeSpec::Struct(vec![
        i32_ty, i32_ty, i32_ty, i32_ty, i32_ty,
    ]));
    let main_fn_ty = m.add_fn_type(void_ty, &[]);
    let tid_ty = m.add_fn_type(i32_ty, &[i32_ty, i32_ty]);
    let ch_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
    let rbl_ty = m.add_fn_type(
        resret_ty,
        &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty],
    );
    let rbs_ty = m.add_fn_type(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty, i32_ty,
        ],
    );
    let tid_fn = m.add_function(tid_ty, true, Some("dx.op.threadId.i32"));
    let ch_fn = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
    let rbl_fn = m.add_function(rbl_ty, true, Some("dx.op.rawBufferLoad.i32"));
    let rbs_fn = m.add_function(rbs_ty, true, Some("dx.op.rawBufferStore.i32"));
    let main = m.add_function(main_fn_ty, false, Some("main"));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
    m.set_resources_metadata(
        i32_ty,
        &[
            (0, "src", 0, 0, 0, 1, RES_KIND_RAW_BUFFER),
            (1, "dst", 0, 0, 0, 1, RES_KIND_RAW_BUFFER),
        ],
    );
    let _ = i1_ty;
    let mut b = m.begin_body(main, 1);
    let c93 = b.local_const(i32_ty, ConstSpec::Int(DXOP_THREAD_ID as i64));
    let c57 = b.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let c139 = b.local_const(i32_ty, ConstSpec::Int(DXOP_RAW_BUFFER_LOAD as i64));
    let c140 = b.local_const(i32_ty, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
    let c0_i8 = b.local_const(i8_ty, ConstSpec::Int(0));
    let c1_i8 = b.local_const(i8_ty, ConstSpec::Int(1));
    let mask_xy = b.local_const(i8_ty, ConstSpec::Int(0x3));
    let mask_xyzw = b.local_const(i8_ty, ConstSpec::Int(0xF));
    let c0 = b.local_const(i32_ty, ConstSpec::Int(0));
    let c1 = b.local_const(i32_ty, ConstSpec::Int(1));
    let c4 = b.local_const(i32_ty, ConstSpec::Int(4));
    let c_undef = b.local_const(i32_ty, ConstSpec::Undef);

    // tid.x = src byte_off, tid.y = dst byte_off
    let src_off = b.call(tid_fn.val_id, &[c93, c0], true).unwrap();
    let dst_off = b.call(tid_fn.val_id, &[c93, c1], true).unwrap();
    let h_src = b
        .call(ch_fn.val_id, &[c57, c0_i8, c0, c0, c0], true)
        .unwrap();
    let h_dst = b
        .call(ch_fn.val_id, &[c57, c1_i8, c0, c0, c0], true)
        .unwrap();
    let loaded = b
        .call(
            rbl_fn.val_id,
            &[c139, h_src, src_off, c_undef, mask_xy, c4],
            true,
        )
        .unwrap();
    let x = b.extractval(loaded, 0);
    let y = b.extractval(loaded, 1);
    b.call(
        rbs_fn.val_id,
        &[c140, h_dst, dst_off, c_undef, x, y, c0, c0, mask_xyzw, c4],
        false,
    );
    b.ret_void();
    m.attach(main, b);

    let spv = compile_ok(&m.finish_compute(), Some(&srv_uav_root_sig()));
    let insts = iter_spv(&spv);
    assert!(count_op(&insts, OP_SELECTION_MERGE) >= 6);
    assert!(count_op(&insts, OP_BRANCH_CONDITIONAL) >= 6);
    assert!(count_op(&insts, OP_PHI) >= 2);
    assert!(count_op(&insts, OP_U_LESS_THAN_EQUAL) >= 12);

    const SRC_BASE: u64 = 0x10_0000;
    const DST_BASE: u64 = 0x20_0000;

    // 1. Exact-fit load at offset 4 of 8-byte buffer: lane 0 = 0xBBBB_BBBB, lane 1 = 0 (OOB).
    let mut env = SimEnv::new(
        [4, 0, 0],
        vec![vsharp(SRC_BASE, 0, 8), vsharp(DST_BASE, 0, 16)],
    );
    env.add_region(SRC_BASE, u32_words_to_bytes(&[0xAAAA_AAAA, 0xBBBB_BBBB]));
    env.add_region(DST_BASE, u32_words_to_bytes(&[0xDEAD_DEAD; 4]));
    run_spv(&spv, &mut env);
    let out = env.region_bytes(DST_BASE);
    assert_eq!(read_u32_le(out, 0), 0xBBBB_BBBB);
    assert_eq!(read_u32_le(out, 4), 0);
    assert_eq!(read_u32_le(out, 8), 0);
    assert_eq!(read_u32_le(out, 12), 0);

    // 2. Out-of-bounds src (off=5, width=4 > 8-5) & partial dst (off=8 of 12-byte buffer).
    let mut env2 = SimEnv::new(
        [5, 8, 0],
        vec![vsharp(SRC_BASE, 0, 8), vsharp(DST_BASE, 0, 12)],
    );
    env2.add_region(SRC_BASE, u32_words_to_bytes(&[0xAAAA_AAAA, 0xBBBB_BBBB]));
    env2.add_region(
        DST_BASE,
        u32_words_to_bytes(&[0x1111_1111, 0x2222_2222, 0x3333_3333]),
    );
    run_spv(&spv, &mut env2);
    assert_eq!(
        env2.psb_loads, 0,
        "OOB load must not dereference PSB memory"
    );
    assert_eq!(env2.psb_stores, 1, "only channel 0 fits inside [8..12)");
    let out2 = env2.region_bytes(DST_BASE);
    assert_eq!(read_u32_le(out2, 0), 0x1111_1111);
    assert_eq!(read_u32_le(out2, 4), 0x2222_2222);
    assert_eq!(read_u32_le(out2, 8), 0);

    // 3. u32::MAX - 2 offset must not wrap around when adding channel offset +4!
    let mut env3 = SimEnv::new(
        [u32::MAX - 2, u32::MAX - 3, 0],
        vec![vsharp(SRC_BASE, 0, 8), vsharp(DST_BASE, 0, 16)],
    );
    env3.add_region(SRC_BASE, u32_words_to_bytes(&[0x1234_5678, 0x9ABC_DEF0]));
    env3.add_region(DST_BASE, u32_words_to_bytes(&[0xFFFF_FFFF; 4]));
    run_spv(&spv, &mut env3);
    assert_eq!(env3.psb_loads, 0);
    assert_eq!(env3.psb_stores, 0);
}

#[test]
fn raw_buffer_narrow_u16_u8_check_at_exact_byte_width() {
    // rawBufferLoad.u16 with 1 lane on a 6-byte buffer: off=4 succeeds, off=5 fails.
    let mut m16 = ModuleBuilder::new();
    let void_ty = m16.add_type(TypeSpec::Void);
    let i8_ty = m16.add_type(TypeSpec::Int(8));
    let i16_ty = m16.add_type(TypeSpec::Int(16));
    let i32_ty = m16.add_type(TypeSpec::Int(32));
    let handle_ty = m16.add_type(TypeSpec::Opaque);
    let resret16_ty = m16.add_type(TypeSpec::Struct(vec![
        i16_ty, i16_ty, i16_ty, i16_ty, i32_ty,
    ]));
    let main_fn_ty = m16.add_fn_type(void_ty, &[]);
    let tid_ty = m16.add_fn_type(i32_ty, &[i32_ty, i32_ty]);
    let ch_ty = m16.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
    let rbl_ty = m16.add_fn_type(
        resret16_ty,
        &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty],
    );
    let bstore_ty = m16.add_fn_type(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty,
        ],
    );
    let tid_fn = m16.add_function(tid_ty, true, Some("dx.op.threadId.i32"));
    let ch_fn = m16.add_function(ch_ty, true, Some("dx.op.createHandle"));
    let rbl_fn = m16.add_function(rbl_ty, true, Some("dx.op.rawBufferLoad.u16"));
    let bs_fn = m16.add_function(bstore_ty, true, Some("dx.op.bufferStore.i32"));
    let main = m16.add_function(main_fn_ty, false, Some("main"));
    m16.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
    m16.set_resources_metadata(
        i32_ty,
        &[
            (0, "src", 0, 0, 0, 1, RES_KIND_RAW_BUFFER),
            (1, "dst", 0, 0, 0, 1, RES_KIND_RAW_BUFFER),
        ],
    );
    let mut b = m16.begin_body(main, 1);
    let c93 = b.local_const(i32_ty, ConstSpec::Int(DXOP_THREAD_ID as i64));
    let c57 = b.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let c139 = b.local_const(i32_ty, ConstSpec::Int(DXOP_RAW_BUFFER_LOAD as i64));
    let c69 = b.local_const(i32_ty, ConstSpec::Int(DXOP_BUFFER_STORE as i64));
    let c0_i8 = b.local_const(i8_ty, ConstSpec::Int(0));
    let c1_i8 = b.local_const(i8_ty, ConstSpec::Int(1));
    let c0 = b.local_const(i32_ty, ConstSpec::Int(0));
    let c2 = b.local_const(i32_ty, ConstSpec::Int(2));
    let c_undef = b.local_const(i32_ty, ConstSpec::Undef);
    let src_off = b.call(tid_fn.val_id, &[c93, c0], true).unwrap();
    let h_src = b
        .call(ch_fn.val_id, &[c57, c0_i8, c0, c0, c0], true)
        .unwrap();
    let h_dst = b
        .call(ch_fn.val_id, &[c57, c1_i8, c0, c0, c0], true)
        .unwrap();
    let loaded = b
        .call(
            rbl_fn.val_id,
            &[c139, h_src, src_off, c_undef, c1_i8, c2],
            true,
        )
        .unwrap();
    let x = b.extractval(loaded, 0);
    b.call(
        bs_fn.val_id,
        &[c69, h_dst, c0, c_undef, x, c0, c0, c0, c1_i8],
        false,
    );
    b.ret_void();
    m16.attach(main, b);

    let spv16 = compile_ok(&m16.finish_compute(), Some(&srv_uav_root_sig()));
    const SRC_BASE: u64 = 0x30_0000;
    const DST_BASE: u64 = 0x40_0000;
    let src_data = vec![0x11, 0x22, 0x33, 0x44, 0x78, 0x56, 0x00, 0x00];

    let mut env_ok = SimEnv::new(
        [4, 0, 0],
        vec![vsharp(SRC_BASE, 0, 6), vsharp(DST_BASE, 0, 4)],
    );
    env_ok.add_region(SRC_BASE, src_data.clone());
    env_ok.add_region(DST_BASE, vec![0xFF; 4]);
    run_spv(&spv16, &mut env_ok);
    assert_eq!(read_u32_le(env_ok.region_bytes(DST_BASE), 0), 0x5678);

    let mut env_oob = SimEnv::new(
        [5, 0, 0],
        vec![vsharp(SRC_BASE, 0, 6), vsharp(DST_BASE, 0, 4)],
    );
    env_oob.add_region(SRC_BASE, src_data);
    env_oob.add_region(DST_BASE, vec![0xFF; 4]);
    run_spv(&spv16, &mut env_oob);
    assert_eq!(env_oob.psb_loads, 0);
    assert_eq!(read_u32_le(env_oob.region_bytes(DST_BASE), 0), 0);

    // rawBufferLoad.u8 on a 6-byte buffer: off=5 succeeds, off=6 fails.
    let mut m8 = ModuleBuilder::new();
    let void_ty = m8.add_type(TypeSpec::Void);
    let i8_ty = m8.add_type(TypeSpec::Int(8));
    let i32_ty = m8.add_type(TypeSpec::Int(32));
    let handle_ty = m8.add_type(TypeSpec::Opaque);
    let resret8_ty = m8.add_type(TypeSpec::Struct(vec![i8_ty, i8_ty, i8_ty, i8_ty, i32_ty]));
    let main_fn_ty = m8.add_fn_type(void_ty, &[]);
    let tid_ty = m8.add_fn_type(i32_ty, &[i32_ty, i32_ty]);
    let ch_ty = m8.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
    let rbl_ty = m8.add_fn_type(
        resret8_ty,
        &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty],
    );
    let bstore_ty = m8.add_fn_type(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty,
        ],
    );
    let tid_fn = m8.add_function(tid_ty, true, Some("dx.op.threadId.i32"));
    let ch_fn = m8.add_function(ch_ty, true, Some("dx.op.createHandle"));
    let rbl_fn = m8.add_function(rbl_ty, true, Some("dx.op.rawBufferLoad.u8"));
    let bs_fn = m8.add_function(bstore_ty, true, Some("dx.op.bufferStore.i32"));
    let main = m8.add_function(main_fn_ty, false, Some("main"));
    m8.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
    m8.set_resources_metadata(
        i32_ty,
        &[
            (0, "src", 0, 0, 0, 1, RES_KIND_RAW_BUFFER),
            (1, "dst", 0, 0, 0, 1, RES_KIND_RAW_BUFFER),
        ],
    );
    let mut b8 = m8.begin_body(main, 1);
    let c93 = b8.local_const(i32_ty, ConstSpec::Int(DXOP_THREAD_ID as i64));
    let c57 = b8.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let c139 = b8.local_const(i32_ty, ConstSpec::Int(DXOP_RAW_BUFFER_LOAD as i64));
    let c69 = b8.local_const(i32_ty, ConstSpec::Int(DXOP_BUFFER_STORE as i64));
    let c0_i8 = b8.local_const(i8_ty, ConstSpec::Int(0));
    let c1_i8 = b8.local_const(i8_ty, ConstSpec::Int(1));
    let c0 = b8.local_const(i32_ty, ConstSpec::Int(0));
    let c1 = b8.local_const(i32_ty, ConstSpec::Int(1));
    let c_undef = b8.local_const(i32_ty, ConstSpec::Undef);
    let src_off = b8.call(tid_fn.val_id, &[c93, c0], true).unwrap();
    let h_src = b8
        .call(ch_fn.val_id, &[c57, c0_i8, c0, c0, c0], true)
        .unwrap();
    let h_dst = b8
        .call(ch_fn.val_id, &[c57, c1_i8, c0, c0, c0], true)
        .unwrap();
    let loaded = b8
        .call(
            rbl_fn.val_id,
            &[c139, h_src, src_off, c_undef, c1_i8, c1],
            true,
        )
        .unwrap();
    let x = b8.extractval(loaded, 0);
    b8.call(
        bs_fn.val_id,
        &[c69, h_dst, c0, c_undef, x, c0, c0, c0, c1_i8],
        false,
    );
    b8.ret_void();
    m8.attach(main, b8);

    let spv8 = compile_ok(&m8.finish_compute(), Some(&srv_uav_root_sig()));
    let src8 = vec![0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0x42, 0x00, 0x00];
    let mut env8_ok = SimEnv::new(
        [5, 0, 0],
        vec![vsharp(SRC_BASE, 0, 6), vsharp(DST_BASE, 0, 4)],
    );
    env8_ok.add_region(SRC_BASE, src8.clone());
    env8_ok.add_region(DST_BASE, vec![0xFF; 4]);
    run_spv(&spv8, &mut env8_ok);
    assert_eq!(read_u32_le(env8_ok.region_bytes(DST_BASE), 0), 0x42);

    let mut env8_oob = SimEnv::new(
        [6, 0, 0],
        vec![vsharp(SRC_BASE, 0, 6), vsharp(DST_BASE, 0, 4)],
    );
    env8_oob.add_region(SRC_BASE, src8);
    env8_oob.add_region(DST_BASE, vec![0xFF; 4]);
    run_spv(&spv8, &mut env8_oob);
    assert_eq!(env8_oob.psb_loads, 0);
    assert_eq!(read_u32_le(env8_oob.region_bytes(DST_BASE), 0), 0);
}

#[test]
fn atomics_binop_and_cmpxchg_skip_oob_and_pass_exact_boundary() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.add_type(TypeSpec::Void);
    let i8_ty = m.add_type(TypeSpec::Int(8));
    let i32_ty = m.add_type(TypeSpec::Int(32));
    let handle_ty = m.add_type(TypeSpec::Opaque);
    let main_fn_ty = m.add_fn_type(void_ty, &[]);
    let tid_ty = m.add_fn_type(i32_ty, &[i32_ty, i32_ty]);
    let ch_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
    let abin_ty = m.add_fn_type(
        i32_ty,
        &[i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty],
    );
    let acas_ty = m.add_fn_type(
        i32_ty,
        &[i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty],
    );
    let bstore_ty = m.add_fn_type(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty,
        ],
    );
    let tid_fn = m.add_function(tid_ty, true, Some("dx.op.threadId.i32"));
    let ch_fn = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
    let abin_fn = m.add_function(abin_ty, true, Some("dx.op.atomicBinOp.i32"));
    let acas_fn = m.add_function(acas_ty, true, Some("dx.op.atomicCompareExchange.i32"));
    let bs_fn = m.add_function(bstore_ty, true, Some("dx.op.bufferStore.i32"));
    let main = m.add_function(main_fn_ty, false, Some("main"));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
    m.set_resources_metadata(
        i32_ty,
        &[
            (1, "uav", 0, 0, 0, 1, RES_KIND_RAW_BUFFER),
            (1, "out", 0, 1, 0, 1, RES_KIND_RAW_BUFFER),
        ],
    );
    let mut b = m.begin_body(main, 1);
    let c93 = b.local_const(i32_ty, ConstSpec::Int(DXOP_THREAD_ID as i64));
    let c57 = b.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let c78 = b.local_const(i32_ty, ConstSpec::Int(DXOP_ATOMIC_BIN_OP as i64));
    let c79 = b.local_const(i32_ty, ConstSpec::Int(DXOP_ATOMIC_COMPARE_EXCHANGE as i64));
    let c69 = b.local_const(i32_ty, ConstSpec::Int(DXOP_BUFFER_STORE as i64));
    let c1_i8 = b.local_const(i8_ty, ConstSpec::Int(1));
    let mask_xy = b.local_const(i8_ty, ConstSpec::Int(0x3));
    let c0 = b.local_const(i32_ty, ConstSpec::Int(0));
    let c1 = b.local_const(i32_ty, ConstSpec::Int(1));
    let c5 = b.local_const(i32_ty, ConstSpec::Int(5));
    let c10 = b.local_const(i32_ty, ConstSpec::Int(10));
    let c99 = b.local_const(i32_ty, ConstSpec::Int(99));
    let c_undef = b.local_const(i32_ty, ConstSpec::Undef);

    let off = b.call(tid_fn.val_id, &[c93, c0], true).unwrap();
    let h_uav = b
        .call(ch_fn.val_id, &[c57, c1_i8, c0, c0, c0], true)
        .unwrap();
    let h_out = b
        .call(ch_fn.val_id, &[c57, c1_i8, c1, c0, c0], true)
        .unwrap();
    let old_add = b
        .call(
            abin_fn.val_id,
            &[c78, h_uav, c0, off, c_undef, c_undef, c5],
            true,
        )
        .unwrap();
    let old_cas = b
        .call(
            acas_fn.val_id,
            &[c79, h_uav, off, c_undef, c_undef, c10, c99],
            true,
        )
        .unwrap();
    b.call(
        bs_fn.val_id,
        &[c69, h_out, c0, c_undef, old_add, old_cas, c0, c0, mask_xy],
        false,
    );
    b.ret_void();
    m.attach(main, b);

    let rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 1,
                register_space: 0,
            },
        ],
        static_samplers: Vec::new(),
    };
    let spv = compile_ok(&m.finish_compute(), Some(&rs));
    let insts = iter_spv(&spv);
    assert!(count_op(&insts, OP_ATOMIC_I_ADD) == 1);
    assert!(count_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE) == 1);
    assert!(count_op(&insts, OP_SELECTION_MERGE) >= 4);
    assert!(count_op(&insts, OP_PHI) >= 2);

    const UAV_BASE: u64 = 0x50_0000;
    const OUT_BASE: u64 = 0x60_0000;

    // Exact fit: off=4 in 8-byte buffer -> add(5) turns 5 into 10, then cmpxchg(10, 99) turns 10 into 99.
    let mut env_ok = SimEnv::new(
        [4, 0, 0],
        vec![vsharp(UAV_BASE, 0, 8), vsharp(OUT_BASE, 0, 8)],
    );
    env_ok.add_region(UAV_BASE, u32_words_to_bytes(&[1, 5]));
    env_ok.add_region(OUT_BASE, u32_words_to_bytes(&[0xFFFF_FFFF, 0xFFFF_FFFF]));
    run_spv(&spv, &mut env_ok);
    assert_eq!(env_ok.psb_atomics, 2);
    assert_eq!(read_u32_le(env_ok.region_bytes(UAV_BASE), 4), 99);
    assert_eq!(read_u32_le(env_ok.region_bytes(OUT_BASE), 0), 5);
    assert_eq!(read_u32_le(env_ok.region_bytes(OUT_BASE), 4), 10);

    // Out-of-bounds: off=5 in 8-byte buffer -> both atomics skipped and return 0.
    let mut env_oob = SimEnv::new(
        [5, 0, 0],
        vec![vsharp(UAV_BASE, 0, 8), vsharp(OUT_BASE, 0, 8)],
    );
    env_oob.add_region(UAV_BASE, u32_words_to_bytes(&[1, 5]));
    env_oob.add_region(OUT_BASE, u32_words_to_bytes(&[0xFFFF_FFFF, 0xFFFF_FFFF]));
    run_spv(&spv, &mut env_oob);
    assert_eq!(env_oob.psb_atomics, 0);
    assert_eq!(read_u32_le(env_oob.region_bytes(OUT_BASE), 0), 0);
    assert_eq!(read_u32_le(env_oob.region_bytes(OUT_BASE), 4), 0);
}

#[test]
fn table_and_heap_structured_vsharps_normalize_byte_size_and_guard_overflow() {
    // SRV from descriptor table (structured stride=16) + UAV from resource heap (raw).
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
    let tid_ty = m.add_fn_type(i32_ty, &[i32_ty, i32_ty]);
    let ch_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
    let heap_ty = m.add_fn_type(handle_ty, &[i32_ty, i32_ty, i1_ty]);
    let ann_ty = m.add_fn_type(handle_ty, &[i32_ty, handle_ty, props_ty]);
    let bl_ty = m.add_fn_type(resret_ty, &[i32_ty, handle_ty, i32_ty, i32_ty]);
    let bs_ty = m.add_fn_type(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty,
        ],
    );
    let tid_fn = m.add_function(tid_ty, true, Some("dx.op.threadId.i32"));
    let ch_fn = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
    let heap_fn = m.add_function(heap_ty, true, Some("dx.op.createHandleFromHeap"));
    let ann_fn = m.add_function(ann_ty, true, Some("dx.op.annotateHandle"));
    let bl_fn = m.add_function(bl_ty, true, Some("dx.op.bufferLoad.i32"));
    let bs_fn = m.add_function(bs_ty, true, Some("dx.op.bufferStore.i32"));
    let main = m.add_function(main_fn_ty, false, Some("main"));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
    // SRV StructuredBuffer with stride=16 at t0.
    m.set_resources_metadata(
        i32_ty,
        &[(0, "struct_src", 0, 0, 16, 1, RES_KIND_STRUCTURED_BUFFER)],
    );
    let c_w0 = m.add_const(
        i32_ty,
        ConstSpec::Int(0x1000 | i64::from(RES_KIND_RAW_BUFFER)),
    );
    let c_w1 = m.add_const(i32_ty, ConstSpec::Int(0));
    let props_const = m.add_const(props_ty, ConstSpec::Aggregate(vec![c_w0, c_w1]));
    let mut b = m.begin_body(main, 1);
    let c93 = b.local_const(i32_ty, ConstSpec::Int(DXOP_THREAD_ID as i64));
    let c57 = b.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let c218 = b.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE_FROM_HEAP as i64));
    let c216 = b.local_const(i32_ty, ConstSpec::Int(DXOP_ANNOTATE_HANDLE as i64));
    let c68 = b.local_const(i32_ty, ConstSpec::Int(DXOP_BUFFER_LOAD as i64));
    let c69 = b.local_const(i32_ty, ConstSpec::Int(DXOP_BUFFER_STORE as i64));
    let c0_i8 = b.local_const(i8_ty, ConstSpec::Int(0));
    let c1_i8 = b.local_const(i8_ty, ConstSpec::Int(1));
    let c0 = b.local_const(i32_ty, ConstSpec::Int(0));
    let c_false = b.local_const(i1_ty, ConstSpec::Int(0));
    let c_undef = b.local_const(i32_ty, ConstSpec::Undef);

    let elem_idx = b.call(tid_fn.val_id, &[c93, c0], true).unwrap();
    let h_srv = b
        .call(ch_fn.val_id, &[c57, c0_i8, c0, c0, c0], true)
        .unwrap();
    let h_heap_raw = b.call(heap_fn.val_id, &[c218, c0, c_false], true).unwrap();
    let h_heap = b
        .call(ann_fn.val_id, &[c216, h_heap_raw, props_const], true)
        .unwrap();
    let res = b
        .call(bl_fn.val_id, &[c68, h_srv, elem_idx, c_undef], true)
        .unwrap();
    let x = b.extractval(res, 0);
    b.call(
        bs_fn.val_id,
        &[c69, h_heap, c0, c_undef, x, c0, c0, c0, c1_i8],
        false,
    );
    b.ret_void();
    m.attach(main, b);

    let rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange {
                    kind: DescriptorKind::ShaderResourceView,
                    count: 1,
                }],
            },
            RootParamMeta::ResourceHeap,
        ],
        static_samplers: Vec::new(),
    };
    let spv = compile_ok(&m.finish_compute(), Some(&rs));

    const TABLE_BASE: u64 = 0x10_0000;
    const HEAP_BASE: u64 = 0x20_0000;
    const SRV_BASE: u64 = 0x30_0000;
    const DST_BASE: u64 = 0x40_0000;

    // Table slot 0 holds a structured V# with stride=16, NUM_RECORDS=2 (32 bytes total!).
    let table_vsharp = vsharp(SRV_BASE, 16, 2);
    // Heap slot 0 holds a raw V# with byte size=4.
    let heap_vsharp = vsharp(DST_BASE, 0, 4);
    let srv_data = u32_words_to_bytes(&[10, 11, 12, 13, 20, 21, 22, 23]);

    // 1. Record 1 (byte_off = 16) is IN bounds because loader normalized 2 * 16 = 32 bytes.
    let mut env_ok = SimEnv::new(
        [1, 0, 0],
        vec![
            vec![TABLE_BASE as u32, (TABLE_BASE >> 32) as u32],
            vsharp(HEAP_BASE, 0, 32),
        ],
    );
    env_ok.add_region(TABLE_BASE, u32_words_to_bytes(&table_vsharp));
    env_ok.add_region(HEAP_BASE, u32_words_to_bytes(&heap_vsharp));
    env_ok.add_region(SRV_BASE, srv_data.clone());
    env_ok.add_region(DST_BASE, u32_words_to_bytes(&[0xDEAD_BEEF]));
    run_spv(&spv, &mut env_ok);
    assert_eq!(read_u32_le(env_ok.region_bytes(DST_BASE), 0), 20);

    // 2. Record 2 (byte_off = 32) is OUT of bounds -> returns 0 without reading SRV_BASE.
    let mut env_oob = SimEnv::new(
        [2, 0, 0],
        vec![
            vec![TABLE_BASE as u32, (TABLE_BASE >> 32) as u32],
            vsharp(HEAP_BASE, 0, 32),
        ],
    );
    env_oob.add_region(TABLE_BASE, u32_words_to_bytes(&table_vsharp));
    env_oob.add_region(HEAP_BASE, u32_words_to_bytes(&heap_vsharp));
    env_oob.add_region(SRV_BASE, srv_data.clone());
    env_oob.add_region(DST_BASE, u32_words_to_bytes(&[0xDEAD_BEEF]));
    run_spv(&spv, &mut env_oob);
    assert_eq!(read_u32_le(env_oob.region_bytes(DST_BASE), 0), 0);

    // 3. Overflowing idx = 0x1000_0000 (idx * 16 wraps to 0 in u32) MUST still be rejected!
    let mut env_wrap = SimEnv::new(
        [0x1000_0000, 0, 0],
        vec![
            vec![TABLE_BASE as u32, (TABLE_BASE >> 32) as u32],
            vsharp(HEAP_BASE, 0, 32),
        ],
    );
    env_wrap.add_region(TABLE_BASE, u32_words_to_bytes(&table_vsharp));
    env_wrap.add_region(HEAP_BASE, u32_words_to_bytes(&heap_vsharp));
    env_wrap.add_region(SRV_BASE, srv_data);
    env_wrap.add_region(DST_BASE, u32_words_to_bytes(&[0xDEAD_BEEF]));
    run_spv(&spv, &mut env_wrap);
    assert_eq!(read_u32_le(env_wrap.region_bytes(DST_BASE), 0), 0);

    // 4. Heap slot with byte size 0 rejects the store entirely!
    let mut env_zero_heap = SimEnv::new(
        [0, 0, 0],
        vec![
            vec![TABLE_BASE as u32, (TABLE_BASE >> 32) as u32],
            vsharp(HEAP_BASE, 0, 32),
        ],
    );
    env_zero_heap.add_region(TABLE_BASE, u32_words_to_bytes(&table_vsharp));
    env_zero_heap.add_region(HEAP_BASE, u32_words_to_bytes(&vsharp(DST_BASE, 0, 0)));
    env_zero_heap.add_region(
        SRV_BASE,
        u32_words_to_bytes(&[10, 11, 12, 13, 20, 21, 22, 23]),
    );
    env_zero_heap.add_region(DST_BASE, u32_words_to_bytes(&[0xDEAD_BEEF]));
    run_spv(&spv, &mut env_zero_heap);
    assert_eq!(
        read_u32_le(env_zero_heap.region_bytes(DST_BASE), 0),
        0xDEAD_BEEF
    );
}

#[test]
fn cbuffer_load_legacy_buffer_path_is_guarded_for_const_and_dynamic_rows() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.add_type(TypeSpec::Void);
    let i8_ty = m.add_type(TypeSpec::Int(8));
    let i32_ty = m.add_type(TypeSpec::Int(32));
    let handle_ty = m.add_type(TypeSpec::Opaque);
    let cbret_ty = m.add_type(TypeSpec::Struct(vec![i32_ty, i32_ty, i32_ty, i32_ty]));
    let main_fn_ty = m.add_fn_type(void_ty, &[]);
    let tid_ty = m.add_fn_type(i32_ty, &[i32_ty, i32_ty]);
    let ch_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
    let cbl_ty = m.add_fn_type(cbret_ty, &[i32_ty, handle_ty, i32_ty]);
    let bs_ty = m.add_fn_type(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty,
        ],
    );
    let tid_fn = m.add_function(tid_ty, true, Some("dx.op.threadId.i32"));
    let ch_fn = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
    let cbl_fn = m.add_function(cbl_ty, true, Some("dx.op.cbufferLoadLegacy.i32"));
    let bs_fn = m.add_function(bs_ty, true, Some("dx.op.bufferStore.i32"));
    let main = m.add_function(main_fn_ty, false, Some("main"));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
    m.set_resources_metadata(
        i32_ty,
        &[
            (2, "cb", 0, 0, 0, 1, 13),
            (1, "dst", 0, 0, 0, 1, RES_KIND_RAW_BUFFER),
        ],
    );
    let mut b = m.begin_body(main, 1);
    let c93 = b.local_const(i32_ty, ConstSpec::Int(DXOP_THREAD_ID as i64));
    let c57 = b.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let c59 = b.local_const(i32_ty, ConstSpec::Int(DXOP_CBUFFER_LOAD_LEGACY as i64));
    let c69 = b.local_const(i32_ty, ConstSpec::Int(DXOP_BUFFER_STORE as i64));
    let c1_i8 = b.local_const(i8_ty, ConstSpec::Int(1));
    let c2_i8 = b.local_const(i8_ty, ConstSpec::Int(2));
    let mask_xyz = b.local_const(i8_ty, ConstSpec::Int(0x7));
    let c0 = b.local_const(i32_ty, ConstSpec::Int(0));
    let c1 = b.local_const(i32_ty, ConstSpec::Int(1));
    let c_huge = b.local_const(i32_ty, ConstSpec::Int(0x1000_0000));
    let c_undef = b.local_const(i32_ty, ConstSpec::Undef);

    let dyn_row = b.call(tid_fn.val_id, &[c93, c0], true).unwrap();
    let h_cb = b
        .call(ch_fn.val_id, &[c57, c2_i8, c0, c0, c0], true)
        .unwrap();
    let h_dst = b
        .call(ch_fn.val_id, &[c57, c1_i8, c0, c0, c0], true)
        .unwrap();
    let r_const_ok = b.call(cbl_fn.val_id, &[c59, h_cb, c1], true).unwrap();
    let r_const_huge = b.call(cbl_fn.val_id, &[c59, h_cb, c_huge], true).unwrap();
    let r_dyn = b.call(cbl_fn.val_id, &[c59, h_cb, dyn_row], true).unwrap();
    let v0 = b.extractval(r_const_ok, 0);
    let v1 = b.extractval(r_const_huge, 0);
    let v2 = b.extractval(r_dyn, 0);
    b.call(
        bs_fn.val_id,
        &[c69, h_dst, c0, c_undef, v0, v1, v2, c0, mask_xyz],
        false,
    );
    b.ret_void();
    m.attach(main, b);

    let rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange {
                    kind: DescriptorKind::ConstantBufferView,
                    count: 1,
                }],
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ],
        static_samplers: Vec::new(),
    };
    let spv = compile_ok(&m.finish_compute(), Some(&rs));
    let insts = iter_spv(&spv);
    assert!(count_op(&insts, OP_SELECTION_MERGE) >= 5);
    assert!(count_op(&insts, OP_PHI) >= 2);

    const CB_TABLE_BASE: u64 = 0x6F_0000;
    const CB_BASE: u64 = 0x70_0000;
    const DST_BASE: u64 = 0x80_0000;
    let cb_data = u32_words_to_bytes(&[100, 101, 102, 103, 200, 201, 202, 203]);
    let table_ptr = vec![CB_TABLE_BASE as u32, (CB_TABLE_BASE >> 32) as u32];

    // 1. CBV structured in descriptor table (Xbox style: stride=16, num_records=2 -> 32 bytes). dyn_row=0 succeeds.
    let mut env_ok = SimEnv::new([0, 0, 0], vec![table_ptr.clone(), vsharp(DST_BASE, 0, 16)]);
    env_ok.add_region(CB_TABLE_BASE, u32_words_to_bytes(&vsharp(CB_BASE, 16, 2)));
    env_ok.add_region(CB_BASE, cb_data.clone());
    env_ok.add_region(DST_BASE, u32_words_to_bytes(&[0xDEAD_DEAD; 4]));
    run_spv(&spv, &mut env_ok);
    let out = env_ok.region_bytes(DST_BASE);
    assert_eq!(read_u32_le(out, 0), 200);
    assert_eq!(read_u32_le(out, 4), 0, "huge const row must be zero");
    assert_eq!(read_u32_le(out, 8), 100);

    // 2. dyn_row=0x1000_0000 (wraps off_lo to 0) must return 0 without faulting!
    let mut env_wrap = SimEnv::new(
        [0x1000_0000, 0, 0],
        vec![table_ptr.clone(), vsharp(DST_BASE, 0, 16)],
    );
    env_wrap.add_region(CB_TABLE_BASE, u32_words_to_bytes(&vsharp(CB_BASE, 16, 2)));
    env_wrap.add_region(CB_BASE, cb_data.clone());
    env_wrap.add_region(DST_BASE, u32_words_to_bytes(&[0xDEAD_DEAD; 4]));
    run_spv(&spv, &mut env_wrap);
    let out_w = env_wrap.region_bytes(DST_BASE);
    assert_eq!(read_u32_le(out_w, 0), 200);
    assert_eq!(read_u32_le(out_w, 4), 0);
    assert_eq!(read_u32_le(out_w, 8), 0);

    // 3. 16-byte CBV (raw, stride=0): const row 1 (offset 16) is OOB -> returns 0!
    let mut env_short = SimEnv::new([0, 0, 0], vec![table_ptr, vsharp(DST_BASE, 0, 16)]);
    env_short.add_region(CB_TABLE_BASE, u32_words_to_bytes(&vsharp(CB_BASE, 0, 16)));
    env_short.add_region(CB_BASE, cb_data[..16].to_vec());
    env_short.add_region(DST_BASE, u32_words_to_bytes(&[0xDEAD_DEAD; 4]));
    run_spv(&spv, &mut env_short);
    let out_s = env_short.region_bytes(DST_BASE);
    assert_eq!(read_u32_le(out_s, 0), 0);
    assert_eq!(read_u32_le(out_s, 4), 0);
    assert_eq!(read_u32_le(out_s, 8), 100);
}

#[test]
fn typed_load_i32_and_loop_header_guarded_access_validate() {
    // TypedLoad.i32 inside a loop header verifies header splitting + spirv-val.
    let mut m = ModuleBuilder::new();
    let void_ty = m.add_type(TypeSpec::Void);
    let i8_ty = m.add_type(TypeSpec::Int(8));
    let i32_ty = m.add_type(TypeSpec::Int(32));
    let handle_ty = m.add_type(TypeSpec::Opaque);
    let resret_ty = m.add_type(TypeSpec::Struct(vec![
        i32_ty, i32_ty, i32_ty, i32_ty, i32_ty,
    ]));
    let main_fn_ty = m.add_fn_type(void_ty, &[]);
    let ch_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
    let tl_ty = m.add_fn_type(resret_ty, &[i32_ty, handle_ty, i32_ty, i32_ty]);
    let bs_ty = m.add_fn_type(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty,
        ],
    );
    let ch_fn = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
    let tl_fn = m.add_function(tl_ty, true, Some("xbox.TypedLoad.i32"));
    let bs_fn = m.add_function(bs_ty, true, Some("dx.op.bufferStore.i32"));
    let main = m.add_function(main_fn_ty, false, Some("main"));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
    m.set_resources_metadata(
        i32_ty,
        &[
            (0, "src", 0, 0, 0, 1, RES_KIND_RAW_BUFFER),
            (1, "dst", 0, 0, 0, 1, RES_KIND_RAW_BUFFER),
        ],
    );
    let mut b = m.begin_body(main, 3);
    let c57 = b.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let c69 = b.local_const(i32_ty, ConstSpec::Int(DXOP_BUFFER_STORE as i64));
    let c0_i8 = b.local_const(i8_ty, ConstSpec::Int(0));
    let c1_i8 = b.local_const(i8_ty, ConstSpec::Int(1));
    let c0 = b.local_const(i32_ty, ConstSpec::Int(0));
    let c4 = b.local_const(i32_ty, ConstSpec::Int(4));
    let c_undef = b.local_const(i32_ty, ConstSpec::Undef);
    let h_src = b
        .call(ch_fn.val_id, &[c57, c0_i8, c0, c0, c0], true)
        .unwrap();
    let h_dst = b
        .call(ch_fn.val_id, &[c57, c1_i8, c0, c0, c0], true)
        .unwrap();
    b.br(1);
    // Block 1: loop header with guarded TypedLoad.i32!
    let tl = b.call(tl_fn.val_id, &[c0, h_src, c4, c0], true).unwrap();
    let x = b.extractval(tl, 0);
    let cond = b.icmp(x, c0, 32 /* ICMP_EQ */);
    b.br_cond(cond, 1, 2);
    // Block 2: exit
    b.call(
        bs_fn.val_id,
        &[c69, h_dst, c0, c_undef, x, c0, c0, c0, c1_i8],
        false,
    );
    b.ret_void();
    m.attach(main, b);

    let spv = compile_ok(&m.finish_compute(), Some(&srv_uav_root_sig()));
    let insts = iter_spv(&spv);
    assert!(count_op(&insts, OP_LOOP_MERGE) >= 1);
    assert!(count_op(&insts, OP_SELECTION_MERGE) >= 5);
    assert!(count_op(&insts, OP_PHI) >= 4);

    // Execute with non-zero word at offset 4 of 8-byte buffer -> exits loop on first iteration.
    const SRC_BASE: u64 = 0x90_0000;
    const DST_BASE: u64 = 0xA0_0000;
    let mut env = SimEnv::new(
        [0, 0, 0],
        vec![vsharp(SRC_BASE, 0, 8), vsharp(DST_BASE, 0, 4)],
    );
    env.add_region(SRC_BASE, u32_words_to_bytes(&[0x1111_2222, 0x3333_4444]));
    env.add_region(DST_BASE, u32_words_to_bytes(&[0]));
    run_spv(&spv, &mut env);
    assert_eq!(read_u32_le(env.region_bytes(DST_BASE), 0), 0x3333_4444);

    let _ = (
        RES_KIND_TYPED_BUFFER,
        uav_root_sig as fn() -> NyrsRootSignature,
    );
}

#[test]
fn structured_vsharp_num_records_mul_overflow_saturates_to_u32_max() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.add_type(TypeSpec::Void);
    let i8_ty = m.add_type(TypeSpec::Int(8));
    let i32_ty = m.add_type(TypeSpec::Int(32));
    let handle_ty = m.add_type(TypeSpec::Opaque);
    let resret_ty = m.add_type(TypeSpec::Struct(vec![
        i32_ty, i32_ty, i32_ty, i32_ty, i32_ty,
    ]));
    let main_fn_ty = m.add_fn_type(void_ty, &[]);
    let ch_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
    let bl_ty = m.add_fn_type(resret_ty, &[i32_ty, handle_ty, i32_ty, i32_ty]);
    let bs_ty = m.add_fn_type(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty,
        ],
    );
    let ch_fn = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
    let bl_fn = m.add_function(bl_ty, true, Some("dx.op.bufferLoad.i32"));
    let bs_fn = m.add_function(bs_ty, true, Some("dx.op.bufferStore.i32"));
    let main = m.add_function(main_fn_ty, false, Some("main"));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
    m.set_resources_metadata(
        i32_ty,
        &[
            (0, "src", 0, 0, 0, 1, RES_KIND_RAW_BUFFER),
            (1, "dst", 0, 0, 0, 1, RES_KIND_RAW_BUFFER),
        ],
    );
    let mut b = m.begin_body(main, 1);
    let c57 = b.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let c68 = b.local_const(i32_ty, ConstSpec::Int(DXOP_BUFFER_LOAD as i64));
    let c69 = b.local_const(i32_ty, ConstSpec::Int(DXOP_BUFFER_STORE as i64));
    let c0_i8 = b.local_const(i8_ty, ConstSpec::Int(0));
    let c1_i8 = b.local_const(i8_ty, ConstSpec::Int(1));
    let c0 = b.local_const(i32_ty, ConstSpec::Int(0));
    let c_undef = b.local_const(i32_ty, ConstSpec::Undef);
    let h_src = b
        .call(ch_fn.val_id, &[c57, c0_i8, c0, c0, c0], true)
        .unwrap();
    let h_dst = b
        .call(ch_fn.val_id, &[c57, c1_i8, c0, c0, c0], true)
        .unwrap();
    let res = b
        .call(bl_fn.val_id, &[c68, h_src, c0, c_undef], true)
        .unwrap();
    let x = b.extractval(res, 0);
    b.call(
        bs_fn.val_id,
        &[c69, h_dst, c0, c_undef, x, c0, c0, c0, c1_i8],
        false,
    );
    b.ret_void();
    m.attach(main, b);

    let rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange {
                    kind: DescriptorKind::ShaderResourceView,
                    count: 1,
                }],
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ],
        static_samplers: Vec::new(),
    };
    let spv = compile_ok(&m.finish_compute(), Some(&rs));
    const TABLE_BASE: u64 = 0xAF_0000;
    const SRC_BASE: u64 = 0xB0_0000;
    const DST_BASE: u64 = 0xC0_0000;
    // stride = 16, num_records = 0x1000_0000 -> 16 * 0x1000_0000 = 0x1_0000_0000 (wraps to 0 in u32!).
    // Must saturate to u32::MAX, NOT 0!
    let mut env = SimEnv::new(
        [0, 0, 0],
        vec![
            vec![TABLE_BASE as u32, (TABLE_BASE >> 32) as u32],
            vsharp(DST_BASE, 0, 4),
        ],
    );
    env.add_region(
        TABLE_BASE,
        u32_words_to_bytes(&vsharp(SRC_BASE, 16, 0x1000_0000)),
    );
    env.add_region(SRC_BASE, u32_words_to_bytes(&[0xCAFE_0001, 0, 0, 0]));
    env.add_region(DST_BASE, u32_words_to_bytes(&[0]));
    run_spv(&spv, &mut env);
    assert_eq!(read_u32_le(env.region_bytes(DST_BASE), 0), 0xCAFE_0001);
}

// ---------------------------------------------------------------------------
// `globallycoherent` UAVs and barriers
// ---------------------------------------------------------------------------

const DXOP_BARRIER: u32 = 80;
const DXOP_TEXTURE_LOAD: u32 = 66;
const DXOP_TEXTURE_STORE: u32 = 67;
const RES_KIND_TEXTURE_2D: u32 = 2;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_MEMORY_BARRIER: u16 = 225;
const DEC_COHERENT: u32 = 23;
const ALIGNED: u32 = 0x2;
const VOLATILE_ALIGNED: u32 = 0x3;

/// Memory operand masks of the loads and of the stores that carry one, without the 16-byte
/// descriptor reads.
fn access_masks(spv: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut loads = Vec::new();
    let mut stores = Vec::new();
    for inst in iter_spv(spv) {
        match (inst.op, inst.ops) {
            (OP_LOAD, [_, _, _, mask, align]) if *align != 16 => loads.push(*mask),
            (OP_STORE, [_, _, mask, _]) => stores.push(*mask),
            _ => {}
        }
    }
    (loads, stores)
}

fn constants(spv: &[u32]) -> HashMap<u32, u32> {
    iter_spv(spv)
        .iter()
        .filter(|i| i.op == OP_CONSTANT && i.ops.len() == 3)
        .map(|i| (i.ops[1], i.ops[2]))
        .collect()
}

#[derive(Clone, Copy, Debug)]
enum Elem {
    I32,
    F32,
    I64,
    I16,
    F16,
}

#[derive(Clone, Copy, Debug)]
enum Form {
    /// `rawBufferLoad` then `rawBufferStore`.
    Raw(Elem),
    /// `bufferLoad` then `bufferStore`.
    Buffer,
    /// `xbox.TypedLoad.i32` then `bufferStore`.
    Typed,
    /// Raw access through `createHandleFromHeap` + `annotateHandle`.
    Heap,
}

/// Loads element 0 of `u0` and stores it back through the given form.
fn copy_module(form: Form, coherent: bool) -> Vec<u32> {
    let mut m = ModuleBuilder::new();
    if coherent {
        m.coherent_uavs.push(0);
    }
    let void_ty = m.add_type(TypeSpec::Void);
    let i1_ty = m.add_type(TypeSpec::Int(1));
    let i8_ty = m.add_type(TypeSpec::Int(8));
    let i32_ty = m.add_type(TypeSpec::Int(32));
    let (elem_ty, suffix, align) = match form {
        Form::Raw(Elem::F32) => (m.add_type(TypeSpec::Float), "f32", 4),
        Form::Raw(Elem::I64) => (m.add_type(TypeSpec::Int(64)), "i64", 8),
        Form::Raw(Elem::I16) => (m.add_type(TypeSpec::Int(16)), "i16", 2),
        Form::Raw(Elem::F16) => (m.add_type(TypeSpec::Half), "f16", 2),
        _ => (i32_ty, "i32", 4),
    };
    let handle_ty = m.add_type(TypeSpec::Opaque);
    let props_ty = m.add_type(TypeSpec::Struct(vec![i32_ty, i32_ty]));
    let ret_ty = m.add_type(TypeSpec::Struct(vec![
        elem_ty, elem_ty, elem_ty, elem_ty, i32_ty,
    ]));
    let main_fn_ty = m.add_fn_type(void_ty, &[]);
    let ch_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
    let heap_ty = m.add_fn_type(handle_ty, &[i32_ty, i32_ty, i1_ty]);
    let ann_ty = m.add_fn_type(handle_ty, &[i32_ty, handle_ty, props_ty]);
    let raw = matches!(form, Form::Raw(_) | Form::Heap);
    let load_ty = if raw {
        m.add_fn_type(ret_ty, &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty])
    } else {
        m.add_fn_type(ret_ty, &[i32_ty, handle_ty, i32_ty, i32_ty])
    };
    let mut store_params = vec![
        i32_ty, handle_ty, i32_ty, i32_ty, elem_ty, elem_ty, elem_ty, elem_ty, i8_ty,
    ];
    if raw {
        store_params.push(i32_ty);
    }
    let store_ty = m.add_fn_type(void_ty, &store_params);
    let (load_name, store_name, load_op, store_op) = match form {
        Form::Raw(_) | Form::Heap => (
            format!("dx.op.rawBufferLoad.{suffix}"),
            format!("dx.op.rawBufferStore.{suffix}"),
            DXOP_RAW_BUFFER_LOAD,
            DXOP_RAW_BUFFER_STORE,
        ),
        Form::Buffer => (
            "dx.op.bufferLoad.i32".to_string(),
            "dx.op.bufferStore.i32".to_string(),
            DXOP_BUFFER_LOAD,
            DXOP_BUFFER_STORE,
        ),
        Form::Typed => (
            "xbox.TypedLoad.i32".to_string(),
            "dx.op.bufferStore.i32".to_string(),
            0,
            DXOP_BUFFER_STORE,
        ),
    };
    let ch_fn = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
    let heap_fn = m.add_function(heap_ty, true, Some("dx.op.createHandleFromHeap"));
    let ann_fn = m.add_function(ann_ty, true, Some("dx.op.annotateHandle"));
    let load_fn = m.add_function(load_ty, true, Some(&load_name));
    let store_fn = m.add_function(store_ty, true, Some(&store_name));
    let main = m.add_function(main_fn_ty, false, Some("main"));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
    m.set_resources_metadata(i32_ty, &[(1, "u0", 0, 0, 0, 1, RES_KIND_RAW_BUFFER)]);
    // UAV bit, plus `IsGloballyCoherent` when asked for.
    let word0 = 0x1000 | i64::from(RES_KIND_RAW_BUFFER) | if coherent { 0x4000 } else { 0 };
    let c_w0 = m.add_const(i32_ty, ConstSpec::Int(word0));
    let c_w1 = m.add_const(i32_ty, ConstSpec::Int(0));
    let props = m.add_const(props_ty, ConstSpec::Aggregate(vec![c_w0, c_w1]));
    let mut b = m.begin_body(main, 1);
    let c0 = b.local_const(i32_ty, ConstSpec::Int(0));
    let c_align = b.local_const(i32_ty, ConstSpec::Int(align));
    let c_false = b.local_const(i1_ty, ConstSpec::Int(0));
    let c_undef = b.local_const(i32_ty, ConstSpec::Undef);
    let c_uav = b.local_const(i8_ty, ConstSpec::Int(1));
    let mask = b.local_const(i8_ty, ConstSpec::Int(1));
    let c_load = b.local_const(i32_ty, ConstSpec::Int(i64::from(load_op)));
    let c_store = b.local_const(i32_ty, ConstSpec::Int(i64::from(store_op)));
    let handle = if matches!(form, Form::Heap) {
        let c218 = b.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE_FROM_HEAP as i64));
        let c216 = b.local_const(i32_ty, ConstSpec::Int(DXOP_ANNOTATE_HANDLE as i64));
        let h = b.call(heap_fn.val_id, &[c218, c0, c_false], true).unwrap();
        b.call(ann_fn.val_id, &[c216, h, props], true).unwrap()
    } else {
        let c57 = b.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
        b.call(ch_fn.val_id, &[c57, c_uav, c0, c0, c0], true)
            .unwrap()
    };
    let res = match form {
        Form::Raw(_) | Form::Heap => b.call(
            load_fn.val_id,
            &[c_load, handle, c0, c_undef, mask, c_align],
            true,
        ),
        _ => b.call(load_fn.val_id, &[c_load, handle, c0, c_undef], true),
    }
    .unwrap();
    let x = b.extractval(res, 0);
    let mut args = vec![c_store, handle, c0, c_undef, x, x, x, x, mask];
    if raw {
        args.push(c_align);
    }
    b.call(store_fn.val_id, &args, false);
    b.ret_void();
    m.attach(main, b);
    let rs = if matches!(form, Form::Heap) {
        NyrsRootSignature {
            parameters: vec![RootParamMeta::ResourceHeap],
            static_samplers: Vec::new(),
        }
    } else {
        uav_root_sig()
    };
    compile_ok(&m.finish_compute(), Some(&rs))
}

#[test]
fn globally_coherent_uav_accesses_are_volatile_and_others_stay_plain() {
    let forms = [
        Form::Raw(Elem::I32),
        Form::Raw(Elem::F32),
        Form::Raw(Elem::I64),
        Form::Raw(Elem::I16),
        Form::Raw(Elem::F16),
        Form::Buffer,
        Form::Typed,
        Form::Heap,
    ];
    for form in forms {
        for coherent in [true, false] {
            let spv = copy_module(form, coherent);
            let (loads, stores) = access_masks(&spv);
            let want = if coherent { VOLATILE_ALIGNED } else { ALIGNED };
            assert!(!loads.is_empty(), "{form:?}: no load");
            assert!(
                loads.iter().chain(&stores).all(|&m| m == want),
                "{form:?} coherent={coherent}: {loads:?} {stores:?}"
            );
            // 16-bit stores are atomic compare-exchange loops, not OpStore.
            let sub_dword = matches!(form, Form::Raw(Elem::I16 | Elem::F16));
            assert_eq!(stores.is_empty(), sub_dword, "{form:?}: {stores:?}");
            assert_eq!(spv, copy_module(form, coherent), "{form:?}: not repeatable");
        }
    }
}

/// `u0` (coherent when asked for) is read, `u1` (never coherent) is read and updated with
/// `InterlockedAdd` and `InterlockedCompareExchange`, and the address read from `u0` is used
/// for a load and a store by guest address.
fn atomics_module(coherent: bool) -> Vec<u32> {
    let mut m = ModuleBuilder::new();
    if coherent {
        m.coherent_uavs.push(0);
    }
    let void_ty = m.add_type(TypeSpec::Void);
    let i8_ty = m.add_type(TypeSpec::Int(8));
    let i32_ty = m.add_type(TypeSpec::Int(32));
    let i64_ty = m.add_type(TypeSpec::Int(64));
    let handle_ty = m.add_type(TypeSpec::Opaque);
    let ret32 = m.add_type(TypeSpec::Struct(vec![
        i32_ty, i32_ty, i32_ty, i32_ty, i32_ty,
    ]));
    let ret64 = m.add_type(TypeSpec::Struct(vec![
        i64_ty, i64_ty, i64_ty, i64_ty, i32_ty,
    ]));
    let main_fn_ty = m.add_fn_type(void_ty, &[]);
    let ch_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
    let rl32_ty = m.add_fn_type(ret32, &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty]);
    let rl64_ty = m.add_fn_type(ret64, &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty]);
    let add_ty = m.add_fn_type(
        i32_ty,
        &[i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty],
    );
    let cas_ty = m.add_fn_type(
        i32_ty,
        &[i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty],
    );
    let gl_ty = m.add_fn_type(i32_ty, &[i32_ty, i64_ty, i32_ty, i32_ty]);
    let gs_ty = m.add_fn_type(void_ty, &[i32_ty, i64_ty, i32_ty, i32_ty, i32_ty]);
    let ch_fn = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
    let rl32_fn = m.add_function(rl32_ty, true, Some("dx.op.rawBufferLoad.i32"));
    let rl64_fn = m.add_function(rl64_ty, true, Some("dx.op.rawBufferLoad.i64"));
    let add_fn = m.add_function(add_ty, true, Some("dx.op.atomicBinOp.i32"));
    let cas_fn = m.add_function(cas_ty, true, Some("dx.op.atomicCompareExchange.i32"));
    let gl_fn = m.add_function(gl_ty, true, Some("xbox.global_load_dword_with_cache"));
    let gs_fn = m.add_function(gs_ty, true, Some("xbox.global_store_dword_with_cache"));
    let main = m.add_function(main_fn_ty, false, Some("main"));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
    m.set_resources_metadata(
        i32_ty,
        &[
            (1, "u0", 0, 0, 0, 1, RES_KIND_RAW_BUFFER),
            (1, "u1", 0, 1, 0, 1, RES_KIND_RAW_BUFFER),
        ],
    );
    let mut b = m.begin_body(main, 1);
    let c0 = b.local_const(i32_ty, ConstSpec::Int(0));
    let c1 = b.local_const(i32_ty, ConstSpec::Int(1));
    let c8 = b.local_const(i32_ty, ConstSpec::Int(8));
    let c_undef = b.local_const(i32_ty, ConstSpec::Undef);
    let c_uav = b.local_const(i8_ty, ConstSpec::Int(1));
    let mask = b.local_const(i8_ty, ConstSpec::Int(1));
    let c57 = b.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let c139 = b.local_const(i32_ty, ConstSpec::Int(DXOP_RAW_BUFFER_LOAD as i64));
    let c78 = b.local_const(i32_ty, ConstSpec::Int(DXOP_ATOMIC_BIN_OP as i64));
    let c79 = b.local_const(i32_ty, ConstSpec::Int(DXOP_ATOMIC_COMPARE_EXCHANGE as i64));
    let c356 = b.local_const(i32_ty, ConstSpec::Int(356));
    let c360 = b.local_const(i32_ty, ConstSpec::Int(360));
    let u0 = b
        .call(ch_fn.val_id, &[c57, c_uav, c0, c0, c0], true)
        .unwrap();
    let u1 = b
        .call(ch_fn.val_id, &[c57, c_uav, c1, c1, c0], true)
        .unwrap();
    let a = b
        .call(rl64_fn.val_id, &[c139, u0, c0, c_undef, mask, c8], true)
        .unwrap();
    let addr = b.extractval(a, 0);
    let p = b
        .call(rl32_fn.val_id, &[c139, u1, c0, c_undef, mask, c8], true)
        .unwrap();
    let value = b.extractval(p, 0);
    b.call(
        add_fn.val_id,
        &[c78, u1, c0, c0, c_undef, c_undef, value],
        true,
    );
    b.call(
        cas_fn.val_id,
        &[c79, u1, c0, c_undef, c_undef, c0, value],
        true,
    );
    let g = b
        .call(gl_fn.val_id, &[c356, addr, c_undef, c_undef], true)
        .unwrap();
    b.call(gs_fn.val_id, &[c360, addr, g, c_undef, c_undef], false);
    b.ret_void();
    m.attach(main, b);
    let rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 1,
                register_space: 0,
            },
        ],
        static_samplers: Vec::new(),
    };
    compile_ok(&m.finish_compute(), Some(&rs))
}

#[test]
fn coherent_protocol_orders_atomics_and_leaves_plain_and_global_accesses_alone() {
    for coherent in [true, false] {
        let spv = atomics_module(coherent);
        let (loads, stores) = access_masks(&spv);
        // Only the two words of the i64 read from `u0` are volatile.
        assert_eq!(
            loads.iter().filter(|&&m| m == VOLATILE_ALIGNED).count(),
            if coherent { 2 } else { 0 },
            "{loads:?}"
        );
        assert!(stores.iter().all(|&m| m == ALIGNED), "{stores:?}");
        let k = constants(&spv);
        let insts = iter_spv(&spv);
        // The guest-address helper has atomics of its own ahead of the shader body.
        let add = insts
            .iter()
            .rev()
            .find(|i| i.op == OP_ATOMIC_I_ADD)
            .unwrap();
        let cas = insts
            .iter()
            .find(|i| i.op == OP_ATOMIC_COMPARE_EXCHANGE)
            .unwrap();
        let (sem, unequal) = if coherent { (0x848, 0x842) } else { (0, 0) };
        assert_eq!(k[&add.ops[4]], sem);
        assert_eq!(k[&cas.ops[4]], sem);
        assert_eq!(k[&cas.ops[5]], unequal);
    }
}

fn barrier_module(mode: u32) -> Vec<u32> {
    let mut m = ModuleBuilder::new();
    let void_ty = m.add_type(TypeSpec::Void);
    let i32_ty = m.add_type(TypeSpec::Int(32));
    let main_fn_ty = m.add_fn_type(void_ty, &[]);
    let bar_ty = m.add_fn_type(void_ty, &[i32_ty, i32_ty]);
    let bar_fn = m.add_function(bar_ty, true, Some("dx.op.barrier"));
    let main = m.add_function(main_fn_ty, false, Some("main"));
    m.set_entry_metadata(i32_ty, main.val_id, [8, 1, 1]);
    let mut b = m.begin_body(main, 1);
    let c80 = b.local_const(i32_ty, ConstSpec::Int(DXOP_BARRIER as i64));
    let c_mode = b.local_const(i32_ty, ConstSpec::Int(i64::from(mode)));
    b.call(bar_fn.val_id, &[c80, c_mode], false);
    b.ret_void();
    m.attach(main, b);
    compile_ok(&m.finish_compute(), Some(&uav_root_sig()))
}

#[test]
fn barrier_without_thread_group_sync_is_a_memory_barrier() {
    // (mode, synchronizes the group, memory scope, semantics)
    let cases = [
        (2, false, 1, 0x848),
        (10, false, 1, 0x948),
        (8, false, 2, 0x108),
        (4, false, 2, 0x848),
        (9, true, 2, 0x108),
        (3, true, 1, 0x848),
        (11, true, 1, 0x948),
    ];
    for (mode, sync, mem_scope, sem) in cases {
        let spv = barrier_module(mode);
        let k = constants(&spv);
        let insts = iter_spv(&spv);
        assert_eq!(
            count_op(&insts, OP_CONTROL_BARRIER),
            usize::from(sync),
            "{mode}"
        );
        assert_eq!(
            count_op(&insts, OP_MEMORY_BARRIER),
            usize::from(!sync),
            "{mode}"
        );
        let inst = insts
            .iter()
            .find(|i| i.op == OP_CONTROL_BARRIER || i.op == OP_MEMORY_BARRIER)
            .unwrap();
        let ops = &inst.ops[usize::from(sync)..];
        assert_eq!((k[&ops[0]], k[&ops[1]]), (mem_scope, sem), "{mode}");
    }
}

fn texture_module(coherent: bool) -> Vec<u32> {
    let mut m = ModuleBuilder::new();
    if coherent {
        m.coherent_uavs.push(0);
    }
    let void_ty = m.add_type(TypeSpec::Void);
    let i8_ty = m.add_type(TypeSpec::Int(8));
    let i32_ty = m.add_type(TypeSpec::Int(32));
    let f32_ty = m.add_type(TypeSpec::Float);
    let handle_ty = m.add_type(TypeSpec::Opaque);
    let ret_ty = m.add_type(TypeSpec::Struct(vec![
        f32_ty, f32_ty, f32_ty, f32_ty, i32_ty,
    ]));
    let main_fn_ty = m.add_fn_type(void_ty, &[]);
    let ch_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
    let tl_ty = m.add_fn_type(
        ret_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty,
        ],
    );
    let ts_ty = m.add_fn_type(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, f32_ty, f32_ty, f32_ty, f32_ty, i8_ty,
        ],
    );
    let ch_fn = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
    let tl_fn = m.add_function(tl_ty, true, Some("dx.op.textureLoad.f32"));
    let ts_fn = m.add_function(ts_ty, true, Some("dx.op.textureStore.f32"));
    let main = m.add_function(main_fn_ty, false, Some("main"));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
    m.set_resources_metadata(i32_ty, &[(1, "u0", 0, 0, 0, 1, RES_KIND_TEXTURE_2D)]);
    let mut b = m.begin_body(main, 1);
    let c0 = b.local_const(i32_ty, ConstSpec::Int(0));
    let c_uav = b.local_const(i8_ty, ConstSpec::Int(1));
    let mask = b.local_const(i8_ty, ConstSpec::Int(0xF));
    let c_undef = b.local_const(i32_ty, ConstSpec::Undef);
    let c57 = b.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let c66 = b.local_const(i32_ty, ConstSpec::Int(DXOP_TEXTURE_LOAD as i64));
    let c67 = b.local_const(i32_ty, ConstSpec::Int(DXOP_TEXTURE_STORE as i64));
    let h = b
        .call(ch_fn.val_id, &[c57, c_uav, c0, c0, c0], true)
        .unwrap();
    let t = b
        .call(
            tl_fn.val_id,
            &[c66, h, c0, c0, c0, c_undef, c_undef, c_undef, c_undef],
            true,
        )
        .unwrap();
    let x = b.extractval(t, 0);
    b.call(
        ts_fn.val_id,
        &[c67, h, c0, c0, c_undef, x, x, x, x, mask],
        false,
    );
    b.ret_void();
    m.attach(main, b);
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![TableRange {
                kind: DescriptorKind::UnorderedAccessView,
                count: 1,
            }],
        }],
        static_samplers: Vec::new(),
    };
    compile_ok(&m.finish_compute(), Some(&rs))
}

#[test]
fn globally_coherent_texture_uav_marks_the_image_array_once() {
    for coherent in [true, false] {
        let spv = texture_module(coherent);
        let marked = iter_spv(&spv)
            .iter()
            .filter(|i| i.op == OP_DECORATE && i.ops[1] == DEC_COHERENT)
            .count();
        assert_eq!(marked, usize::from(coherent));
    }
}

/// The program the lavapipe spin-wait test runs: every access to its coherent
/// flag buffer is volatile, so the loop reloads the flag, and the fence without
/// a thread group sync is not a control barrier.
#[test]
fn spin_wait_fixture_reloads_the_flag_and_fences_without_a_control_barrier() {
    let spv = compile_ok(
        include_bytes!("fixtures/spin_wait_cs_6_0.dxil"),
        Some(&NyrsRootSignature {
            parameters: vec![RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            }],
            static_samplers: Vec::new(),
        }),
    );
    let (loads, stores) = access_masks(&spv);
    assert!(!loads.is_empty() && !stores.is_empty());
    assert!(loads.iter().chain(&stores).all(|&mask| mask == 3));
    let insts = iter_spv(&spv);
    assert_eq!(count_op(&insts, 224), 1, "only the group sync");
    assert_eq!(count_op(&insts, 225), 1, "the fence without sync");
}
