#![allow(dead_code)]

//! Clean-room synthetic LLVM 3.7 bitcode tests for console memory/atomic
//! intrinsics, extended `rawBufferLoad`/`rawBufferStore` element types, and
//! LLVM `FUNC_CODE_INST_ATOMICRMW` (record 38) in `nyxia-d3d12`.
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
    IID_ID3D12ROOT_SIGNATURE, S_OK,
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
    D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    D3D12_SHADER_BYTECODE,
};

// DXIL opcodes used in synthetic tests.
const DXOP_CREATE_HANDLE: u32 = 57;
const DXOP_BARRIER: u32 = 80;
const DXOP_THREAD_ID: u32 = 93;
const DXOP_RAW_BUFFER_LOAD: u32 = 139;
const DXOP_RAW_BUFFER_STORE: u32 = 140;

// LLVM 3.7 binary / cast / icmp opcodes.
const BINOP_ADD: u64 = 0;
const BINOP_MUL: u64 = 2;
const BINOP_SHL: u64 = 7;
const BINOP_AND: u64 = 10;
const CAST_ZEXT: u64 = 1;
const CAST_UITOF: u64 = 5;
const CAST_BITCAST: u64 = 11;
const ICMP_EQ: u64 = 32;
const ICMP_ULT: u64 = 36;

// SPIR-V opcodes & capability/extension IDs for assertions.
const OP_EXT_INST: u16 = 12;
const OP_EXTENSION: u16 = 10;
const OP_CAPABILITY: u16 = 17;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_I_SUB: u16 = 130;
const OP_I_MUL: u16 = 132;
const OP_IS_NAN: u16 = 156;
const OP_F_ORD_LESS_THAN: u16 = 184;
const OP_F_ORD_GREATER_THAN: u16 = 186;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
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
const OP_LOOP_MERGE: u16 = 246;
const OP_ATOMIC_F_MIN_EXT: u16 = 5614;
const OP_ATOMIC_F_MAX_EXT: u16 = 5615;

const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;

const CAP_FLOAT16: u32 = 9;
const CAP_INT64: u32 = 11;
const CAP_INT16: u32 = 22;
const CAP_INT8: u32 = 39;
const CAP_PSB_ADDRESSES: u32 = 5347;

// ---------------------------------------------------------------------------
// Pure-Rust LLVM 3.7 bitcode / DXIL / DXBC builder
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
    Half,
    Float,
    Double,
    Int(u32),
    Opaque,
    Pointer(usize, u32), // pointee, addrspace
    Array(u64, usize),   // len, elem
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
    Null,
    Int(i64),
    Float(u32),
    Aggregate(Vec<usize>),
}

struct GlobalVarDecl {
    ty_id: usize, // pointer type
    is_const: bool,
    init_id: usize, // 0 = no init, else 1-based value id
    addrspace: u32,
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

    fn alloca(&mut self, elem_ty: usize, count_val: usize) -> usize {
        let ops = vec![elem_ty as u64, elem_ty as u64, count_val as u64, 0x41];
        let id = self.nv;
        self.nv += 1;
        self.records.push((19, ops));
        id
    }

    fn gep_inbounds(&mut self, elem_ty: usize, ptr: usize, indices: &[usize]) -> usize {
        let mut ops = vec![1u64, elem_ty as u64, self.rel(ptr)];
        for &idx in indices {
            ops.push(self.rel(idx));
        }
        let id = self.nv;
        self.nv += 1;
        self.records.push((43, ops));
        id
    }

    fn load(&mut self, ptr: usize) -> usize {
        let ops = vec![self.rel(ptr), 0, 0];
        let id = self.nv;
        self.nv += 1;
        self.records.push((20, ops));
        id
    }

    fn load_explicit(&mut self, ptr: usize, res_ty: usize) -> usize {
        let ops = vec![self.rel(ptr), res_ty as u64, 0, 0];
        let id = self.nv;
        self.nv += 1;
        self.records.push((20, ops));
        id
    }

    fn store(&mut self, ptr: usize, val: usize) {
        self.records
            .push((24, vec![self.rel(ptr), self.rel(val), 0, 0]));
    }

    fn atomicrmw(
        &mut self,
        ptr: usize,
        fwd_ptr_ty: Option<usize>,
        val: usize,
        op_code: u64,
        volatile: bool,
        ordering: u64,
        synch_scope: u64,
    ) -> usize {
        let mut ops = Vec::new();
        if let Some(pty) = fwd_ptr_ty {
            // Force forward encoding `enc = 0` to exercise explicit ptr_ty slot.
            let _ = ptr;
            ops.push(0);
            ops.push(pty as u64);
        } else {
            ops.push(self.rel(ptr));
        }
        ops.push(self.rel(val));
        ops.push(op_code);
        ops.push(u64::from(u8::from(volatile)));
        ops.push(ordering);
        ops.push(synch_scope);
        let id = self.nv;
        self.nv += 1;
        self.records.push((38, ops));
        id
    }

    fn phi(&mut self, ty: usize, incoming: &[(usize, usize)]) -> usize {
        let mut ops = vec![ty as u64];
        for &(val, bb) in incoming {
            let diff = (self.nv as i64) - (val as i64);
            ops.push(encode_sign_rotated(diff));
            ops.push(bb as u64);
        }
        let id = self.nv;
        self.nv += 1;
        self.records.push((16, ops));
        id
    }

    fn br(&mut self, dest: usize) {
        self.records.push((11, vec![dest as u64]));
    }

    fn br_cond(&mut self, cond: usize, true_bb: usize, false_bb: usize) {
        self.records
            .push((11, vec![true_bb as u64, false_bb as u64, self.rel(cond)]));
    }

    fn ret_void(&mut self) {
        self.records.push((10, vec![]));
    }

    fn ret_val(&mut self, v: usize) {
        self.records.push((10, vec![1, self.rel(v)]));
    }
}

struct ModuleBuilder {
    types: Vec<TypeSpec>,
    globals: Vec<GlobalVarDecl>,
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
            globals: Vec::new(),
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

    fn add_global(
        &mut self,
        ptr_ty: usize,
        is_const: bool,
        init_id: usize,
        addrspace: u32,
    ) -> usize {
        assert!(
            self.funcs.is_empty(),
            "globals must be declared before functions"
        );
        let val_id = self.next_module_value;
        self.next_module_value += 1;
        self.globals.push(GlobalVarDecl {
            ty_id: ptr_ty,
            is_const,
            init_id,
            addrspace,
        });
        val_id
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

    fn set_structured_srv_metadata(
        &mut self,
        i32_ty: usize,
        name: &str,
        space: u32,
        register: u32,
        stride: u32,
    ) {
        let c_range = self.add_const(i32_ty, ConstSpec::Int(0));
        let md_range = self.md_value(c_range);
        let md_name = self.md_string(name);
        let c_space = self.add_const(i32_ty, ConstSpec::Int(space as i64));
        let md_space = self.md_value(c_space);
        let c_register = self.add_const(i32_ty, ConstSpec::Int(register as i64));
        let md_register = self.md_value(c_register);
        let c_count = self.add_const(i32_ty, ConstSpec::Int(1));
        let md_count = self.md_value(c_count);
        let c_kind = self.add_const(i32_ty, ConstSpec::Int(12));
        let md_kind = self.md_value(c_kind);
        let c_key = self.add_const(i32_ty, ConstSpec::Int(1));
        let md_key = self.md_value(c_key);
        let c_stride = self.add_const(i32_ty, ConstSpec::Int(stride as i64));
        let md_stride = self.md_value(c_stride);
        let md_tv = self.md_node(vec![Some(md_key), Some(md_stride)]);
        // SRV structured buffer stride metadata lives at field index 8.
        let entry = self.md_node(vec![
            Some(md_range),
            None,
            Some(md_name),
            Some(md_space),
            Some(md_register),
            Some(md_count),
            Some(md_kind),
            None,
            Some(md_tv),
        ]);
        let srv_list = self.md_node(vec![Some(entry)]);
        let root = self.md_node(vec![Some(srv_list), None, None, None]);
        self.md_named("dx.resources", vec![root]);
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
                TypeSpec::Half => bw.unabbrev(10, &[]),
                TypeSpec::Float => bw.unabbrev(3, &[]),
                TypeSpec::Double => bw.unabbrev(4, &[]),
                TypeSpec::Int(bits) => bw.unabbrev(7, &[u64::from(*bits)]),
                TypeSpec::Opaque => bw.unabbrev(6, &[]),
                TypeSpec::Pointer(pt, aspace) => bw.unabbrev(8, &[*pt as u64, u64::from(*aspace)]),
                TypeSpec::Array(len, elem) => bw.unabbrev(11, &[*len, *elem as u64]),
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

        for g in &self.globals {
            let align_plus_as = (g.addrspace as u64) << 2;
            bw.unabbrev(
                7,
                &[
                    g.ty_id as u64,
                    u64::from(u8::from(g.is_const)) | align_plus_as,
                    g.init_id as u64,
                    0,
                    0,
                ],
            );
        }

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
        ConstSpec::Null => bw.unabbrev(2, &[]),
        ConstSpec::Int(v) => bw.unabbrev(4, &[encode_sign_rotated(*v)]),
        ConstSpec::Float(bits) => bw.unabbrev(6, &[u64::from(*bits)]),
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

fn has_cap(insts: &[SpvInst<'_>], cap: u32) -> bool {
    insts
        .iter()
        .any(|i| i.op == OP_CAPABILITY && i.ops == [cap])
}

fn has_extension(insts: &[SpvInst<'_>], ext: &str) -> bool {
    insts.iter().any(|i| {
        if i.op != OP_EXTENSION {
            return false;
        }
        let mut bytes = Vec::new();
        for &w in i.ops {
            for b in w.to_le_bytes() {
                if b == 0 {
                    return bytes == ext.as_bytes();
                }
                bytes.push(b);
            }
        }
        bytes == ext.as_bytes()
    })
}

fn count_op(insts: &[SpvInst<'_>], op: u16) -> usize {
    insts.iter().filter(|i| i.op == op).count()
}

/// Instructions inside the `"main"` `OpEntryPoint` function (excluding shared `DontInline` helpers
/// such as `#934`'s VA->BDA binary-search helper).
fn iter_main_spv(words: &[u32]) -> Vec<SpvInst<'_>> {
    let insts = iter_spv(words);
    let main_id = insts
        .iter()
        .find(|i| {
            if i.op != 15 || i.ops.len() < 3 {
                return false;
            }
            let mut bytes = Vec::new();
            for &w in &i.ops[2..] {
                for b in w.to_le_bytes() {
                    if b == 0 {
                        return bytes == b"main";
                    }
                    bytes.push(b);
                }
            }
            bytes == b"main"
        })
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

fn has_glsl_ext_inst(insts: &[SpvInst<'_>], glsl_op: u32) -> bool {
    insts
        .iter()
        .any(|i| i.op == OP_EXT_INST && i.ops.get(3) == Some(&glsl_op))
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

fn uav_root_sig(reg: u32) -> NyrsRootSignature {
    NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: reg,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    }
}

fn scan_dxbc(dxbc: &[u8]) -> DxilScanSummary {
    let mut scanner = DxilScanner::new(DxilScanOptions::default());
    scanner.scan_bytes(dxbc);
    scanner.finish()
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
// 1. Console memory intrinsics
// ---------------------------------------------------------------------------

#[test]
fn console_scalar_load_and_store_dwordx3() {
    // xbox.s_load_dword_with_cache(i32, i64, i32, i32) -> i32 with root_sig = None
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let i64_ty = m.add_type(TypeSpec::Int(64));
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let sload_ty = m.add_fn_type(i32_ty, &[i32_ty, i64_ty, i32_ty, i32_ty], false);
        let sload = m.add_function(sload_ty, true, Some("xbox.s_load_dword_with_cache"));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let mut body = m.begin_body(main, 1);
        let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
        let c_addr = body.local_const(i64_ty, ConstSpec::Int(0x1000));
        let _val = body
            .call(sload.val_id, &[c0, c_addr, c0, c0], true, None)
            .unwrap();
        body.ret_void();
        m.attach(main, body);
        let spv = compile_ok(&m.finish_compute(), None);
        let insts = iter_spv(&spv);
        assert!(has_cap(&insts, CAP_PSB_ADDRESSES));
        assert!(has_extension(&insts, "SPV_KHR_physical_storage_buffer"));
        assert!(!has_cap(&insts, CAP_INT64));
        assert!(count_op(&insts, OP_LOAD) >= 1);
    }

    // xbox.global_store_dwordx3_with_cache(i32, i64, { i32, i32, i32 }, i32, i32) -> void
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let i64_ty = m.add_type(TypeSpec::Int(64));
        let i32x3_ty = m.add_type(TypeSpec::Struct(vec![i32_ty, i32_ty, i32_ty]));
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let st3_ty = m.add_fn_type(void_ty, &[i32_ty, i64_ty, i32x3_ty, i32_ty, i32_ty], false);
        let st3 = m.add_function(st3_ty, true, Some("xbox.global_store_dwordx3_with_cache"));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let c1 = m.add_const(i32_ty, ConstSpec::Int(11));
        let c2 = m.add_const(i32_ty, ConstSpec::Int(22));
        let c3 = m.add_const(i32_ty, ConstSpec::Int(33));
        let agg = m.add_const(i32x3_ty, ConstSpec::Aggregate(vec![c1, c2, c3]));
        let mut body = m.begin_body(main, 1);
        let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
        let c_addr = body.local_const(i64_ty, ConstSpec::Int(0x2000));
        body.call(st3.val_id, &[c0, c_addr, agg, c0, c0], false, None);
        body.ret_void();
        m.attach(main, body);
        let spv = compile_ok(&m.finish_compute(), None);
        let insts = iter_spv(&spv);
        assert!(has_cap(&insts, CAP_PSB_ADDRESSES));
        assert!(!has_cap(&insts, CAP_INT64));
        assert_eq!(count_op(&iter_main_spv(&spv), OP_STORE), 3);
    }
}

#[test]
fn console_typed_load_i32_accepts_opaque_and_named_struct_handle() {
    for use_struct_handle in [false, true] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i8_ty = m.add_type(TypeSpec::Int(8));
        let i8_ptr_ty = m.add_type(TypeSpec::Pointer(i8_ty, 0));
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let handle_ty = if use_struct_handle {
            m.add_type(TypeSpec::Struct(vec![i8_ptr_ty]))
        } else {
            m.add_type(TypeSpec::Opaque)
        };
        let resret_ty = m.add_type(TypeSpec::Struct(vec![
            i32_ty, i32_ty, i32_ty, i32_ty, i32_ty,
        ]));
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let ch_fn_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty], false);
        let tload_ty = m.add_fn_type(resret_ty, &[i32_ty, handle_ty, i32_ty, i32_ty], false);
        let ch_fn = m.add_function(ch_fn_ty, true, Some("dx.op.createHandle"));
        let tload = m.add_function(tload_ty, true, Some("xbox.TypedLoad.i32"));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        // SRV structured buffer at t0 with known stride = 16 bytes
        m.set_structured_srv_metadata(i32_ty, "src", 0, 0, 16);
        let mut body = m.begin_body(main, 1);
        let c57 = body.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
        let c0_i8 = body.local_const(i8_ty, ConstSpec::Int(0));
        let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
        let c2 = body.local_const(i32_ty, ConstSpec::Int(2));
        let h = body
            .call(ch_fn.val_id, &[c57, c0_i8, c0, c0, c0], true, None)
            .unwrap();
        let res = body
            .call(tload.val_id, &[c0, h, c2, c0], true, None)
            .unwrap();
        let _x = body.extractval(res, 0);
        body.ret_void();
        m.attach(main, body);
        let rs = NyrsRootSignature {
            parameters: vec![RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            }],
            static_samplers: Vec::new(),
        };
        let spv = compile_ok(&m.finish_compute(), Some(&rs));
        let insts = iter_spv(&spv);
        assert!(has_cap(&insts, CAP_PSB_ADDRESSES));
        assert!(!has_cap(&insts, CAP_INT64));
        assert!(count_op(&insts, OP_LOAD) >= 4);
    }

    // Unknown handle stride (stride == 0) must fail closed.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i8_ty = m.add_type(TypeSpec::Int(8));
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let handle_ty = m.add_type(TypeSpec::Opaque);
        let resret_ty = m.add_type(TypeSpec::Struct(vec![
            i32_ty, i32_ty, i32_ty, i32_ty, i32_ty,
        ]));
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let ch_fn_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty], false);
        let tload_ty = m.add_fn_type(resret_ty, &[i32_ty, handle_ty, i32_ty, i32_ty], false);
        let ch_fn = m.add_function(ch_fn_ty, true, Some("dx.op.createHandle"));
        let tload = m.add_function(tload_ty, true, Some("xbox.TypedLoad.i32"));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        m.set_resources_metadata(i32_ty, &[(0, "src", 0, 0, 0, 1, 10)]);
        let mut body = m.begin_body(main, 1);
        let c57 = body.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
        let c0_i8 = body.local_const(i8_ty, ConstSpec::Int(0));
        let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
        let h = body
            .call(ch_fn.val_id, &[c57, c0_i8, c0, c0, c0], true, None)
            .unwrap();
        let _res = body
            .call(tload.val_id, &[c0, h, c0, c0], true, None)
            .unwrap();
        body.ret_void();
        m.attach(main, body);
        let rs = NyrsRootSignature {
            parameters: vec![RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            }],
            static_samplers: Vec::new(),
        };
        let err = compile_err(&m.finish_compute(), Some(&rs));
        assert!(
            matches!(
                err,
                ShaderBridgeError::UnsupportedDxil(
                    "typed bufferLoad requires known element stride"
                )
            ),
            "expected unknown stride error, got {err:?}"
        );
    }
}

#[test]
fn console_typed_load_i32_accepts_raw_buffer_unscaled_byte_offset() {
    for use_struct_handle in [false, true] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i8_ty = m.add_type(TypeSpec::Int(8));
        let i8_ptr_ty = m.add_type(TypeSpec::Pointer(i8_ty, 0));
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let handle_ty = if use_struct_handle {
            m.add_type(TypeSpec::Struct(vec![i8_ptr_ty]))
        } else {
            m.add_type(TypeSpec::Opaque)
        };
        let resret_ty = m.add_type(TypeSpec::Struct(vec![
            i32_ty, i32_ty, i32_ty, i32_ty, i32_ty,
        ]));
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let ch_fn_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty], false);
        let tload_ty = m.add_fn_type(resret_ty, &[i32_ty, handle_ty, i32_ty, i32_ty], false);
        let ch_fn = m.add_function(ch_fn_ty, true, Some("dx.op.createHandle"));
        let tload = m.add_function(tload_ty, true, Some("xbox.TypedLoad.i32"));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        // SRV RawBuffer (kind == 11) with stride == 0 at t0.
        m.set_resources_metadata(i32_ty, &[(0, "raw_src", 0, 0, 0, 1, 11)]);
        let mut body = m.begin_body(main, 1);
        let c57 = body.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
        let c0_i8 = body.local_const(i8_ty, ConstSpec::Int(0));
        let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
        let c16 = body.local_const(i32_ty, ConstSpec::Int(16));
        let h = body
            .call(ch_fn.val_id, &[c57, c0_i8, c0, c0, c0], true, None)
            .unwrap();
        let res = body
            .call(tload.val_id, &[c0, h, c16, c0], true, None)
            .unwrap();
        let _x = body.extractval(res, 0);
        body.ret_void();
        m.attach(main, body);
        let rs = NyrsRootSignature {
            parameters: vec![RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            }],
            static_samplers: Vec::new(),
        };
        let spv = compile_ok(&m.finish_compute(), Some(&rs));
        let insts = iter_spv(&spv);
        assert!(has_cap(&insts, CAP_PSB_ADDRESSES));
        assert!(!has_cap(&insts, CAP_INT64));
        // 1 descriptor base-VA load + 4 buffer channel loads.
        assert_eq!(count_op(&insts, OP_LOAD), 5);
        // RawBuffer index is already a byte offset: must NOT scale by stride.
        assert_eq!(count_op(&insts, OP_I_MUL), 0);
    }
}

#[test]
fn console_mem_negative_signatures_fail_closed() {
    // Defined body
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let i64_ty = m.add_type(TypeSpec::Int(64));
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let add_ty = m.add_fn_type(i32_ty, &[i32_ty, i64_ty, i32_ty], false);
        let add_fn = m.add_function(add_ty, false, Some("xbox.global_atomic_add"));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let mut ab = m.begin_body(add_fn, 1);
        let z = ab.local_const(i32_ty, ConstSpec::Int(0));
        ab.ret_val(z);
        m.attach(add_fn, ab);
        let mut mb = m.begin_body(main, 1);
        let c0 = mb.local_const(i32_ty, ConstSpec::Int(0));
        let ca = mb.local_const(i64_ty, ConstSpec::Int(0));
        mb.call(add_fn.val_id, &[c0, ca, c0], true, None);
        mb.ret_void();
        m.attach(main, mb);
        let err = compile_err(&m.finish_compute(), None);
        assert!(
            matches!(
                err,
                ShaderBridgeError::UnsupportedDxil("defined console intrinsic in DXIL")
            ),
            "unexpected error: {err:?}"
        );
    }

    // Wrong arity (legacy 5-param atomic signature must fail closed!)
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let i64_ty = m.add_type(TypeSpec::Int(64));
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let add_ty = m.add_fn_type(i32_ty, &[i32_ty, i64_ty, i32_ty, i32_ty, i32_ty], false);
        let add_fn = m.add_function(add_ty, true, Some("xbox.global_atomic_add"));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let mut mb = m.begin_body(main, 1);
        let c0 = mb.local_const(i32_ty, ConstSpec::Int(0));
        let ca = mb.local_const(i64_ty, ConstSpec::Int(0));
        mb.call(add_fn.val_id, &[c0, ca, c0, c0, c0], true, None);
        mb.ret_void();
        m.attach(main, mb);
        let err = compile_err(&m.finish_compute(), None);
        assert!(
            matches!(
                err,
                ShaderBridgeError::UnsupportedDxil(
                    "unsupported console intrinsic signature in DXIL"
                )
            ),
            "unexpected error: {err:?}"
        );
    }

    // Varargs prototype
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let i64_ty = m.add_type(TypeSpec::Int(64));
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let add_ty = m.add_fn_type(i32_ty, &[i32_ty, i64_ty, i32_ty], true);
        let add_fn = m.add_function(add_ty, true, Some("xbox.global_atomic_add"));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let mut mb = m.begin_body(main, 1);
        let c0 = mb.local_const(i32_ty, ConstSpec::Int(0));
        let ca = mb.local_const(i64_ty, ConstSpec::Int(0));
        mb.call(add_fn.val_id, &[c0, ca, c0], true, None);
        mb.ret_void();
        m.attach(main, mb);
        let err = compile_err(&m.finish_compute(), None);
        assert!(
            matches!(
                err,
                ShaderBridgeError::UnsupportedDxil("varargs function call in DXIL")
            ),
            "unexpected error: {err:?}"
        );
    }

    // Explicit fnty mismatch at call site
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let i64_ty = m.add_type(TypeSpec::Int(64));
        let f32_ty = m.add_type(TypeSpec::Float);
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let add_ty = m.add_fn_type(i32_ty, &[i32_ty, i64_ty, i32_ty], false);
        let bad_fnty = m.add_fn_type(f32_ty, &[i32_ty, i64_ty, f32_ty], false);
        let add_fn = m.add_function(add_ty, true, Some("xbox.global_atomic_add"));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let mut mb = m.begin_body(main, 1);
        let c0 = mb.local_const(i32_ty, ConstSpec::Int(0));
        let ca = mb.local_const(i64_ty, ConstSpec::Int(0));
        mb.call(add_fn.val_id, &[c0, ca, c0], true, Some(bad_fnty));
        mb.ret_void();
        m.attach(main, mb);
        let err = compile_err(&m.finish_compute(), None);
        assert!(
            matches!(
                err,
                ShaderBridgeError::UnsupportedDxil(
                    "unsupported console intrinsic signature in DXIL"
                )
            ),
            "unexpected error: {err:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. Console global atomics & structured CAS CFG/PHI tests
// ---------------------------------------------------------------------------

#[test]
fn console_global_atomics_core_vulkan13() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.add_type(TypeSpec::Void);
    let i32_ty = m.add_type(TypeSpec::Int(32));
    let i64_ty = m.add_type(TypeSpec::Int(64));
    let f32_ty = m.add_type(TypeSpec::Float);
    let main_fn_ty = m.add_fn_type(void_ty, &[], false);
    let i_atom_ty = m.add_fn_type(i32_ty, &[i32_ty, i64_ty, i32_ty], false);
    let f_atom_ty = m.add_fn_type(f32_ty, &[i32_ty, i64_ty, f32_ty], false);
    let fn_add = m.add_function(i_atom_ty, true, Some("xbox.global_atomic_add"));
    let fn_sub = m.add_function(i_atom_ty, true, Some("xbox.global_atomic_sub"));
    let fn_fmax = m.add_function(f_atom_ty, true, Some("xbox.global_atomic_fmax"));
    let fn_fmin = m.add_function(f_atom_ty, true, Some("xbox.global_atomic_fmin"));
    let main = m.add_function(main_fn_ty, false, Some("main"));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
    let mut body = m.begin_body(main, 1);
    let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
    let c5 = body.local_const(i32_ty, ConstSpec::Int(5));
    let ca = body.local_const(i64_ty, ConstSpec::Int(0x3000));
    let cf = body.local_const(f32_ty, ConstSpec::Float(1.5f32.to_bits()));
    body.call(fn_add.val_id, &[c0, ca, c5], true, None);
    body.call(fn_sub.val_id, &[c0, ca, c5], true, None);
    // Two back-to-back CAS loops inside the same basic block.
    body.call(fn_fmax.val_id, &[c0, ca, cf], true, None);
    body.call(fn_fmin.val_id, &[c0, ca, cf], true, None);
    body.ret_void();
    m.attach(main, body);

    let spv = compile_ok(&m.finish_compute(), None);
    let insts = iter_spv(&spv);
    assert!(has_cap(&insts, CAP_PSB_ADDRESSES));
    assert!(!has_cap(&insts, CAP_INT64));
    assert!(!has_extension(
        &insts,
        "SPV_EXT_shader_atomic_float_min_max"
    ));
    assert_eq!(count_op(&insts, OP_ATOMIC_F_MAX_EXT), 0);
    assert_eq!(count_op(&insts, OP_ATOMIC_F_MIN_EXT), 0);
    assert_eq!(count_op(&iter_main_spv(&spv), OP_ATOMIC_I_ADD), 2);
    assert!(count_op(&insts, OP_I_SUB) >= 1);
    assert_eq!(count_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE), 2);
    assert_eq!(count_op(&iter_main_spv(&spv), OP_LOOP_MERGE), 2);
    assert!(count_op(&insts, OP_IS_NAN) >= 4);
    assert!(count_op(&insts, OP_F_ORD_GREATER_THAN) >= 1);
    assert!(count_op(&insts, OP_F_ORD_LESS_THAN) >= 1);
}

#[test]
fn cas_loop_inside_if_else_and_outer_loop_phis_validate() {
    // bb0 -> br_cond bb1 / bb2; bb1 runs fmax CAS loop; bb2 produces constant; bb3 merges with OpPhi.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let i64_ty = m.add_type(TypeSpec::Int(64));
        let f32_ty = m.add_type(TypeSpec::Float);
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let tid_ty = m.add_fn_type(i32_ty, &[i32_ty, i32_ty], false);
        let f_atom_ty = m.add_fn_type(f32_ty, &[i32_ty, i64_ty, f32_ty], false);
        let fn_tid = m.add_function(tid_ty, true, Some("dx.op.threadId.i32"));
        let fn_fmax = m.add_function(f_atom_ty, true, Some("xbox.global_atomic_fmax"));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let mut body = m.begin_body(main, 4);
        let c93 = body.local_const(i32_ty, ConstSpec::Int(DXOP_THREAD_ID as i64));
        let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
        let ca = body.local_const(i64_ty, ConstSpec::Int(0x4000));
        let cf1 = body.local_const(f32_ty, ConstSpec::Float(1.0f32.to_bits()));
        let cf2 = body.local_const(f32_ty, ConstSpec::Float(2.0f32.to_bits()));
        let tid = body.call(fn_tid.val_id, &[c93, c0], true, None).unwrap();
        let cond = body.icmp(tid, c0, ICMP_EQ);
        body.br_cond(cond, 1, 2);
        // bb1: CAS loop
        let cas_old = body
            .call(fn_fmax.val_id, &[c0, ca, cf1], true, None)
            .unwrap();
        body.br(3);
        // bb2: else
        body.br(3);
        // bb3: merge OpPhi (must see CAS %loop_merge for bb1!)
        let _merged = body.phi(f32_ty, &[(cas_old, 1), (cf2, 2)]);
        body.ret_void();
        m.attach(main, body);
        let spv = compile_ok(&m.finish_compute(), None);
        let insts = iter_spv(&spv);
        assert_eq!(count_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE), 1);
    }

    // Outer loop header contains a CAS loop feeding the back-edge OpPhi.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let i64_ty = m.add_type(TypeSpec::Int(64));
        let f32_ty = m.add_type(TypeSpec::Float);
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let f_atom_ty = m.add_fn_type(f32_ty, &[i32_ty, i64_ty, f32_ty], false);
        let fn_fmin = m.add_function(f_atom_ty, true, Some("xbox.global_atomic_fmin"));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let mut body = m.begin_body(main, 3);
        let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
        let c1 = body.local_const(i32_ty, ConstSpec::Int(1));
        let c4 = body.local_const(i32_ty, ConstSpec::Int(4));
        let ca = body.local_const(i64_ty, ConstSpec::Int(0x5000));
        let cf0 = body.local_const(f32_ty, ConstSpec::Float(0.0f32.to_bits()));
        let cf1 = body.local_const(f32_ty, ConstSpec::Float(3.0f32.to_bits()));
        // bb0 -> bb1
        body.br(1);
        // bb1: loop header with phi(i), phi(acc), CAS loop, br_cond -> bb1 / bb2
        let i_phi = body.nv;
        let _i = body.phi(i32_ty, &[(c0, 0), (i_phi + 3, 1)]);
        let acc_phi = body.nv;
        let _acc = body.phi(f32_ty, &[(cf0, 0), (acc_phi + 1, 1)]);
        let _cas_res = body
            .call(fn_fmin.val_id, &[c0, ca, cf1], true, None)
            .unwrap();
        let next_i = body.binop(i_phi, c1, BINOP_ADD);
        let keep = body.icmp(next_i, c4, ICMP_ULT);
        body.br_cond(keep, 1, 2);
        // bb2: exit
        body.ret_void();
        m.attach(main, body);
        let spv = compile_ok(&m.finish_compute(), None);
        let insts = iter_spv(&spv);
        assert_eq!(count_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE), 1);
        assert_eq!(count_op(&iter_main_spv(&spv), OP_LOOP_MERGE), 2);
    }
}

#[test]
fn cas_in_while_header_and_loop_latch_validate() {
    // (a) CAS in a while-shaped loop header (BrCond(body, exit)) with a distinct body block.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let i64_ty = m.add_type(TypeSpec::Int(64));
        let f32_ty = m.add_type(TypeSpec::Float);
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let f_atom_ty = m.add_fn_type(f32_ty, &[i32_ty, i64_ty, f32_ty], false);
        let fn_fmax = m.add_function(f_atom_ty, true, Some("xbox.global_atomic_fmax"));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let mut body = m.begin_body(main, 4);
        let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
        let c1 = body.local_const(i32_ty, ConstSpec::Int(1));
        let c4 = body.local_const(i32_ty, ConstSpec::Int(4));
        let ca = body.local_const(i64_ty, ConstSpec::Int(0x6000));
        let cf = body.local_const(f32_ty, ConstSpec::Float(1.0f32.to_bits()));
        // bb0 -> bb1 (while header)
        body.br(1);
        // bb1: phi(i) from bb0 or bb2, CAS loop, br_cond -> bb2 (distinct body) / bb3 (exit)
        let i_phi = body.nv;
        let _i = body.phi(i32_ty, &[(c0, 0), (i_phi + 3, 2)]);
        let _cas = body
            .call(fn_fmax.val_id, &[c0, ca, cf], true, None)
            .unwrap();
        let keep = body.icmp(i_phi, c4, ICMP_ULT);
        body.br_cond(keep, 2, 3);
        // bb2: distinct loop body / latch
        let _next_i = body.binop(i_phi, c1, BINOP_ADD);
        body.br(1);
        // bb3: exit
        body.ret_void();
        m.attach(main, body);
        let spv = compile_ok(&m.finish_compute(), None);
        let insts = iter_spv(&spv);
        assert_eq!(count_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE), 1);
        assert_eq!(count_op(&iter_main_spv(&spv), OP_LOOP_MERGE), 2);
    }

    // (b) CAS in a latch whose continue node would otherwise be Real(latch).
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let i64_ty = m.add_type(TypeSpec::Int(64));
        let f32_ty = m.add_type(TypeSpec::Float);
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let f_atom_ty = m.add_fn_type(f32_ty, &[i32_ty, i64_ty, f32_ty], false);
        let fn_fmin = m.add_function(f_atom_ty, true, Some("xbox.global_atomic_fmin"));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let mut body = m.begin_body(main, 4);
        let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
        let c1 = body.local_const(i32_ty, ConstSpec::Int(1));
        let c4 = body.local_const(i32_ty, ConstSpec::Int(4));
        let ca = body.local_const(i64_ty, ConstSpec::Int(0x7000));
        let cf = body.local_const(f32_ty, ConstSpec::Float(2.0f32.to_bits()));
        // bb0 -> bb1 (while header without CAS)
        body.br(1);
        // bb1: while header -> bb2 (latch) / bb3 (exit)
        let i_phi = body.nv;
        let _i = body.phi(i32_ty, &[(c0, 0), (i_phi + 2, 2)]);
        let keep = body.icmp(i_phi, c4, ICMP_ULT);
        body.br_cond(keep, 2, 3);
        // bb2: latch with unconditional backedge + CAS loop (would be Real(2) without CAS-aware analyze)
        let _next_i = body.binop(i_phi, c1, BINOP_ADD);
        let _cas = body
            .call(fn_fmin.val_id, &[c0, ca, cf], true, None)
            .unwrap();
        body.br(1);
        // bb3: exit
        body.ret_void();
        m.attach(main, body);
        let spv = compile_ok(&m.finish_compute(), None);
        let insts = iter_spv(&spv);
        assert_eq!(count_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE), 1);
        assert_eq!(count_op(&iter_main_spv(&spv), OP_LOOP_MERGE), 2);
    }

    // (c) atomicrmw nand with Release ordering must NOT skip CAS via no_change shortcut.
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let ptr_i32_ty = m.add_type(TypeSpec::Pointer(i32_ty, 3));
        let gv = m.add_global(ptr_i32_ty, false, 0, 3);
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let mut body = m.begin_body(main, 1);
        let c7 = body.local_const(i32_ty, ConstSpec::Int(7));
        let _old = body.atomicrmw(
            gv, None, c7, 4, /* nand */
            false, 4, /* Release */
            1,
        );
        body.ret_void();
        m.attach(main, body);
        let spv = compile_ok(&m.finish_compute(), None);
        let insts = iter_spv(&spv);
        assert_eq!(count_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE), 1);
        // Only the loop body's OpBranchConditional should exist (no header no_change skip branch).
        assert_eq!(count_op(&insts, 250 /* OpBranchConditional */), 1);
    }
}

// ---------------------------------------------------------------------------
// 3. rawBufferLoad (139) / rawBufferStore (140) extended element types
// ---------------------------------------------------------------------------

#[test]
fn raw_buffer_load_and_store_extended_types_zero_extra_caps() {
    let rs = uav_root_sig(0);

    // Load .i16, .u16, .f16, .i8, .u8 with odd offsets and full mask 0xF.
    for &(suffix, ref elem_spec, offset, expect_op, expect_glsl) in &[
        (
            ".u16",
            TypeSpec::Int(16),
            2i64,
            Some(OP_BIT_FIELD_U_EXTRACT),
            None,
        ),
        (
            ".i16",
            TypeSpec::Int(16),
            2i64,
            Some(OP_BIT_FIELD_S_EXTRACT),
            None,
        ),
        (
            ".f16",
            TypeSpec::Half,
            2i64,
            None,
            Some(GLSL_UNPACK_HALF_2X16),
        ),
        (
            ".u8",
            TypeSpec::Int(8),
            3i64,
            Some(OP_BIT_FIELD_U_EXTRACT),
            None,
        ),
        (
            ".i8",
            TypeSpec::Int(8),
            1i64,
            Some(OP_BIT_FIELD_S_EXTRACT),
            None,
        ),
    ] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i8_ty = m.add_type(TypeSpec::Int(8));
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let elem_ty = m.add_type(elem_spec.clone());
        let handle_ty = m.add_type(TypeSpec::Opaque);
        let res_ty = m.add_type(TypeSpec::Struct(vec![
            elem_ty, elem_ty, elem_ty, elem_ty, i32_ty,
        ]));
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let ch_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty], false);
        let ld_ty = m.add_fn_type(
            res_ty,
            &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty],
            false,
        );
        let ch_fn = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
        let ld_name = format!("dx.op.rawBufferLoad{suffix}");
        let ld_fn = m.add_function(ld_ty, true, Some(&ld_name));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        m.set_resources_metadata(i32_ty, &[(1, "buf", 0, 0, 0, 1, 11)]);
        let mut body = m.begin_body(main, 1);
        let c57 = body.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
        let c139 = body.local_const(i32_ty, ConstSpec::Int(DXOP_RAW_BUFFER_LOAD as i64));
        let c1_i8 = body.local_const(i8_ty, ConstSpec::Int(1));
        let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
        let c_off = body.local_const(i32_ty, ConstSpec::Int(offset));
        let c_undef = body.local_const(i32_ty, ConstSpec::Undef);
        let c_mask = body.local_const(i8_ty, ConstSpec::Int(0xF));
        let c_align = body.local_const(
            i32_ty,
            ConstSpec::Int(if suffix.ends_with('8') { 1 } else { 2 }),
        );
        let h = body
            .call(ch_fn.val_id, &[c57, c1_i8, c0, c0, c0], true, None)
            .unwrap();
        let res = body
            .call(
                ld_fn.val_id,
                &[c139, h, c_off, c_undef, c_mask, c_align],
                true,
                None,
            )
            .unwrap();
        let _x = body.extractval(res, 0);
        body.ret_void();
        m.attach(main, body);
        let spv = compile_ok(&m.finish_compute(), Some(&rs));
        let insts = iter_spv(&spv);
        assert!(!has_cap(&insts, CAP_INT64));
        assert!(!has_cap(&insts, CAP_FLOAT16));
        assert!(!has_cap(&insts, CAP_INT16));
        assert!(!has_cap(&insts, CAP_INT8));
        if let Some(op) = expect_op {
            assert_eq!(count_op(&insts, op), 4, "suffix {suffix}");
        }
        if let Some(g) = expect_glsl {
            assert!(has_glsl_ext_inst(&insts, g), "suffix {suffix}");
        }
    }

    // Store .i64 (2-word aligned stores, zero Int64 cap).
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i8_ty = m.add_type(TypeSpec::Int(8));
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let i64_ty = m.add_type(TypeSpec::Int(64));
        let handle_ty = m.add_type(TypeSpec::Opaque);
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let ch_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty], false);
        let st_ty = m.add_fn_type(
            void_ty,
            &[
                i32_ty, handle_ty, i32_ty, i32_ty, i64_ty, i64_ty, i64_ty, i64_ty, i8_ty, i32_ty,
            ],
            false,
        );
        let ch_fn = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
        let st_fn = m.add_function(st_ty, true, Some("dx.op.rawBufferStore.i64"));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        m.set_resources_metadata(i32_ty, &[(1, "buf", 0, 0, 0, 1, 11)]);
        let mut body = m.begin_body(main, 1);
        let c57 = body.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
        let c140 = body.local_const(i32_ty, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
        let c1_i8 = body.local_const(i8_ty, ConstSpec::Int(1));
        let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
        let c_undef = body.local_const(i32_ty, ConstSpec::Undef);
        let cv = body.local_const(i64_ty, ConstSpec::Int(0x1122_3344_5566_7788));
        let cu64 = body.local_const(i64_ty, ConstSpec::Undef);
        let c_mask = body.local_const(i8_ty, ConstSpec::Int(1));
        let c_align = body.local_const(i32_ty, ConstSpec::Int(4));
        let h = body
            .call(ch_fn.val_id, &[c57, c1_i8, c0, c0, c0], true, None)
            .unwrap();
        body.call(
            st_fn.val_id,
            &[c140, h, c0, c_undef, cv, cu64, cu64, cu64, c_mask, c_align],
            false,
            None,
        );
        body.ret_void();
        m.attach(main, body);
        let spv = compile_ok(&m.finish_compute(), Some(&rs));
        let insts = iter_spv(&spv);
        assert!(!has_cap(&insts, CAP_INT64));
        assert_eq!(count_op(&insts, OP_STORE), 2);
    }

    // Store .i16, .u16, .f16, .i8, .u8 (race-free CAS loop, zero Int16/Float16/Int8 caps).
    for &(suffix, ref elem_spec, is_float) in &[
        (".u16", TypeSpec::Int(16), false),
        (".i16", TypeSpec::Int(16), false),
        (".f16", TypeSpec::Half, true),
        (".u8", TypeSpec::Int(8), false),
        (".i8", TypeSpec::Int(8), false),
    ] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i8_ty = m.add_type(TypeSpec::Int(8));
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let elem_ty = m.add_type(elem_spec.clone());
        let handle_ty = m.add_type(TypeSpec::Opaque);
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let ch_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty], false);
        let st_ty = m.add_fn_type(
            void_ty,
            &[
                i32_ty, handle_ty, i32_ty, i32_ty, elem_ty, elem_ty, elem_ty, elem_ty, i8_ty,
                i32_ty,
            ],
            false,
        );
        let ch_fn = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
        let st_name = format!("dx.op.rawBufferStore{suffix}");
        let st_fn = m.add_function(st_ty, true, Some(&st_name));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        m.set_resources_metadata(i32_ty, &[(1, "buf", 0, 0, 0, 1, 11)]);
        let mut body = m.begin_body(main, 1);
        let c57 = body.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
        let c140 = body.local_const(i32_ty, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
        let c1_i8 = body.local_const(i8_ty, ConstSpec::Int(1));
        let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
        let c_undef = body.local_const(i32_ty, ConstSpec::Undef);
        let cv = body.local_const(
            elem_ty,
            if is_float {
                ConstSpec::Float(0x4100 /* f16 2.5 */)
            } else {
                ConstSpec::Int(0x42)
            },
        );
        let ce_undef = body.local_const(elem_ty, ConstSpec::Undef);
        let c_mask = body.local_const(i8_ty, ConstSpec::Int(1));
        let c_align = body.local_const(
            i32_ty,
            ConstSpec::Int(if suffix.ends_with('8') { 1 } else { 2 }),
        );
        let h = body
            .call(ch_fn.val_id, &[c57, c1_i8, c0, c0, c0], true, None)
            .unwrap();
        body.call(
            st_fn.val_id,
            &[
                c140, h, c0, c_undef, cv, ce_undef, ce_undef, ce_undef, c_mask, c_align,
            ],
            false,
            None,
        );
        body.ret_void();
        m.attach(main, body);
        let spv = compile_ok(&m.finish_compute(), Some(&rs));
        let insts = iter_spv(&spv);
        assert!(!has_cap(&insts, CAP_INT64));
        assert!(!has_cap(&insts, CAP_FLOAT16));
        assert!(!has_cap(&insts, CAP_INT16));
        assert!(!has_cap(&insts, CAP_INT8));
        assert_eq!(
            count_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE),
            1,
            "suffix {suffix}"
        );
        assert_eq!(count_op(&insts, OP_LOOP_MERGE), 1, "suffix {suffix}");
        if is_float {
            assert!(has_glsl_ext_inst(&insts, GLSL_PACK_HALF_2X16));
        }
    }
}

#[test]
fn raw_buffer_negative_suffix_mask_and_alignment() {
    let rs = uav_root_sig(0);
    for &(name, opcode, ref elem_spec, mask, align, expected) in &[
        (
            "dx.op.rawBufferStore.f64",
            DXOP_RAW_BUFFER_STORE,
            TypeSpec::Double,
            1i64,
            8i64,
            "unsupported rawBufferStore element type in DXIL",
        ),
        (
            "dx.op.rawBufferStore.bogus",
            DXOP_RAW_BUFFER_STORE,
            TypeSpec::Int(32),
            1i64,
            4i64,
            "unsupported rawBufferStore element type in DXIL",
        ),
        (
            "dx.op.rawBufferLoad.bogus",
            DXOP_RAW_BUFFER_LOAD,
            TypeSpec::Int(32),
            1i64,
            4i64,
            "unsupported rawBufferLoad element type in DXIL",
        ),
        (
            "dx.op.rawBufferLoad.i16",
            DXOP_RAW_BUFFER_LOAD,
            TypeSpec::Int(16),
            0x10i64,
            2i64,
            "unsupported rawBufferLoad mask in DXIL",
        ),
        (
            "dx.op.rawBufferLoad.i16",
            DXOP_RAW_BUFFER_LOAD,
            TypeSpec::Int(16),
            1i64,
            3i64,
            "unsupported rawBufferLoad alignment in DXIL",
        ),
        (
            "dx.op.rawBufferStore.i64",
            DXOP_RAW_BUFFER_STORE,
            TypeSpec::Int(64),
            1i64,
            2i64,
            "unsupported rawBufferStore.i64 alignment in DXIL",
        ),
    ] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i8_ty = m.add_type(TypeSpec::Int(8));
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let elem_ty = m.add_type(elem_spec.clone());
        let handle_ty = m.add_type(TypeSpec::Opaque);
        let res_ty = m.add_type(TypeSpec::Struct(vec![
            elem_ty, elem_ty, elem_ty, elem_ty, i32_ty,
        ]));
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let ch_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty], false);
        let op_ty = if opcode == DXOP_RAW_BUFFER_STORE {
            m.add_fn_type(
                void_ty,
                &[
                    i32_ty, handle_ty, i32_ty, i32_ty, elem_ty, elem_ty, elem_ty, elem_ty, i8_ty,
                    i32_ty,
                ],
                false,
            )
        } else {
            m.add_fn_type(
                res_ty,
                &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty],
                false,
            )
        };
        let ch_fn = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
        let op_fn = m.add_function(op_ty, true, Some(name));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        m.set_resources_metadata(i32_ty, &[(1, "buf", 0, 0, 0, 1, 11)]);
        let mut body = m.begin_body(main, 1);
        let c57 = body.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
        let cop = body.local_const(i32_ty, ConstSpec::Int(opcode as i64));
        let c1_i8 = body.local_const(i8_ty, ConstSpec::Int(1));
        let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
        let c_undef = body.local_const(i32_ty, ConstSpec::Undef);
        let ce_undef = body.local_const(elem_ty, ConstSpec::Undef);
        let c_mask = body.local_const(i8_ty, ConstSpec::Int(mask));
        let c_align = body.local_const(i32_ty, ConstSpec::Int(align));
        let h = body
            .call(ch_fn.val_id, &[c57, c1_i8, c0, c0, c0], true, None)
            .unwrap();
        if opcode == DXOP_RAW_BUFFER_STORE {
            body.call(
                op_fn.val_id,
                &[
                    cop, h, c0, c_undef, ce_undef, ce_undef, ce_undef, ce_undef, c_mask, c_align,
                ],
                false,
                None,
            );
        } else {
            body.call(
                op_fn.val_id,
                &[cop, h, c0, c_undef, c_mask, c_align],
                true,
                None,
            );
        }
        body.ret_void();
        m.attach(main, body);
        let err = compile_err(&m.finish_compute(), Some(&rs));
        assert!(
            matches!(err, ShaderBridgeError::UnsupportedDxil(msg) if msg == expected),
            "for {name} (mask={mask:#x}, align={align}): expected {expected:?}, got {err:?}"
        );
    }

    // Statically known odd byte offset on 16-bit rawBufferLoad/Store must fail closed
    // even when alignment is 0/undef, in both lowering and audit.
    for &(name, opcode, expected) in &[
        (
            "dx.op.rawBufferLoad.u16",
            DXOP_RAW_BUFFER_LOAD,
            "unsupported rawBufferLoad alignment in DXIL",
        ),
        (
            "dx.op.rawBufferStore.u16",
            DXOP_RAW_BUFFER_STORE,
            "unsupported rawBufferStore alignment in DXIL",
        ),
    ] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i8_ty = m.add_type(TypeSpec::Int(8));
        let i16_ty = m.add_type(TypeSpec::Int(16));
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let handle_ty = m.add_type(TypeSpec::Opaque);
        let res_ty = m.add_type(TypeSpec::Struct(vec![
            i16_ty, i16_ty, i16_ty, i16_ty, i32_ty,
        ]));
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let ch_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty], false);
        let op_ty = if opcode == DXOP_RAW_BUFFER_STORE {
            m.add_fn_type(
                void_ty,
                &[
                    i32_ty, handle_ty, i32_ty, i32_ty, i16_ty, i16_ty, i16_ty, i16_ty, i8_ty,
                    i32_ty,
                ],
                false,
            )
        } else {
            m.add_fn_type(
                res_ty,
                &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty],
                false,
            )
        };
        let ch_fn = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
        let op_fn = m.add_function(op_ty, true, Some(name));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        m.set_resources_metadata(i32_ty, &[(1, "buf", 0, 0, 0, 1, 11)]);
        let mut body = m.begin_body(main, 1);
        let c57 = body.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
        let cop = body.local_const(i32_ty, ConstSpec::Int(opcode as i64));
        let c1_i8 = body.local_const(i8_ty, ConstSpec::Int(1));
        let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
        let c1 = body.local_const(i32_ty, ConstSpec::Int(1));
        let c_undef = body.local_const(i32_ty, ConstSpec::Undef);
        let c16_undef = body.local_const(i16_ty, ConstSpec::Undef);
        let h = body
            .call(ch_fn.val_id, &[c57, c1_i8, c0, c0, c0], true, None)
            .unwrap();
        if opcode == DXOP_RAW_BUFFER_STORE {
            body.call(
                op_fn.val_id,
                &[
                    cop, h, c1, c_undef, c16_undef, c16_undef, c16_undef, c16_undef, c1_i8, c0,
                ],
                false,
                None,
            );
        } else {
            body.call(op_fn.val_id, &[cop, h, c1, c_undef, c1_i8, c0], true, None);
        }
        body.ret_void();
        m.attach(main, body);
        let dxbc = m.finish_compute();
        let err = compile_err(&dxbc, Some(&rs));
        assert!(
            matches!(err, ShaderBridgeError::UnsupportedDxil(msg) if msg == expected),
            "odd offset for {name}: expected {expected:?}, got {err:?}"
        );
        let summary = scan_dxbc(&dxbc);
        assert!(
            summary
                .unsupported_dxop_variants
                .iter()
                .any(|v| v.opcode == opcode && v.detail == "bad_alignment"),
            "odd offset audit missing for {name}: {:?}",
            summary.unsupported_dxop_variants
        );
    }
}

// ---------------------------------------------------------------------------
// 4. FUNC_CODE_INST_ATOMICRMW (record 38)
// ---------------------------------------------------------------------------

#[test]
fn atomicrmw_all_ops_and_orderings_on_tgsm_validate() {
    let ops = [
        (0u64, OP_ATOMIC_EXCHANGE),
        (1, OP_ATOMIC_I_ADD),
        (2, OP_ATOMIC_I_ADD),
        (3, OP_ATOMIC_AND),
        (4, OP_ATOMIC_COMPARE_EXCHANGE), // nand
        (5, OP_ATOMIC_OR),
        (6, OP_ATOMIC_XOR),
        (7, OP_ATOMIC_S_MAX),
        (8, OP_ATOMIC_S_MIN),
        (9, OP_ATOMIC_U_MAX),
        (10, OP_ATOMIC_U_MIN),
    ];
    for &(op_code, expected_spv_op) in &ops {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let arr_ty = m.add_type(TypeSpec::Array(8, i32_ty));
        let ptr_arr_ty = m.add_type(TypeSpec::Pointer(arr_ty, 3));
        let _ptr_i32_ty = m.add_type(TypeSpec::Pointer(i32_ty, 3));
        let gv = m.add_global(ptr_arr_ty, false, 0, 3);
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let mut body = m.begin_body(main, 1);
        let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
        let c3 = body.local_const(i32_ty, ConstSpec::Int(3));
        let elem_ptr = body.gep_inbounds(arr_ty, gv, &[c0, c3]);
        let _old = body.atomicrmw(elem_ptr, None, c3, op_code, false, 2, 1);
        body.ret_void();
        m.attach(main, body);
        let spv = compile_ok(&m.finish_compute(), None);
        let insts = iter_spv(&spv);
        assert!(count_op(&insts, expected_spv_op) >= 1, "op_code={op_code}");
    }

    // All orderings 2..=6 on nand (checks unequal_sem never has Release/AcquireRelease).
    for ordering in 2..=6u64 {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let ptr_i32_ty = m.add_type(TypeSpec::Pointer(i32_ty, 3));
        let gv = m.add_global(ptr_i32_ty, false, 0, 3);
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let mut body = m.begin_body(main, 1);
        let c7 = body.local_const(i32_ty, ConstSpec::Int(7));
        let _old = body.atomicrmw(gv, None, c7, 4, false, ordering, 1);
        body.ret_void();
        m.attach(main, body);
        let spv = compile_ok(&m.finish_compute(), None);
        let insts = iter_spv(&spv);
        assert_eq!(
            count_op(&insts, OP_ATOMIC_COMPARE_EXCHANGE),
            1,
            "ordering={ordering}"
        );
    }

    // atomicrmw inside an inlined helper function (tests inliner + substitute_value_in_inst).
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let ptr_i32_ty = m.add_type(TypeSpec::Pointer(i32_ty, 3));
        let gv = m.add_global(ptr_i32_ty, false, 0, 3);
        let helper_ty = m.add_fn_type(i32_ty, &[i32_ty], false);
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let helper = m.add_function(helper_ty, false, Some("helper_inc"));
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let mut hb = m.begin_body(helper, 1);
        let arg0 = hb.nv - 1;
        let old = hb.atomicrmw(gv, None, arg0, 1, false, 5, 1);
        hb.ret_val(old);
        m.attach(helper, hb);
        let mut mb = m.begin_body(main, 1);
        let c1 = mb.local_const(i32_ty, ConstSpec::Int(1));
        let _r = mb.call(helper.val_id, &[c1], true, None).unwrap();
        mb.ret_void();
        m.attach(main, mb);
        let spv = compile_ok(&m.finish_compute(), None);
        let insts = iter_spv(&spv);
        assert_eq!(count_op(&insts, OP_ATOMIC_I_ADD), 1);
    }
}

#[test]
fn atomicrmw_negative_cases_fail_closed() {
    // op_code == 11, ordering == 0, ordering == 7
    for &(op_code, ordering, expected) in &[
        (11u64, 2u64, "unsupported atomicrmw operation in DXIL"),
        (1, 0, "unsupported atomicrmw ordering in DXIL"),
        (1, 7, "unsupported atomicrmw ordering in DXIL"),
    ] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let ptr_i32_ty = m.add_type(TypeSpec::Pointer(i32_ty, 3));
        let gv = m.add_global(ptr_i32_ty, false, 0, 3);
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let mut body = m.begin_body(main, 1);
        let c1 = body.local_const(i32_ty, ConstSpec::Int(1));
        body.atomicrmw(gv, None, c1, op_code, false, ordering, 1);
        body.ret_void();
        m.attach(main, body);
        let err = compile_err(&m.finish_compute(), None);
        assert!(
            matches!(err, ShaderBridgeError::UnsupportedDxil(msg) if msg == expected),
            "expected {expected:?}, got {err:?}"
        );
    }

    // i64 and f32 pointee types
    for elem_spec in [TypeSpec::Int(64), TypeSpec::Float] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let elem_ty = m.add_type(elem_spec.clone());
        let ptr_elem_ty = m.add_type(TypeSpec::Pointer(elem_ty, 3));
        let gv = m.add_global(ptr_elem_ty, false, 0, 3);
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let mut body = m.begin_body(main, 1);
        let cv = body.local_const(
            elem_ty,
            if matches!(elem_spec, TypeSpec::Float) {
                ConstSpec::Float(1.0f32.to_bits())
            } else {
                ConstSpec::Int(1)
            },
        );
        body.atomicrmw(gv, None, cv, 1, false, 2, 1);
        body.ret_void();
        m.attach(main, body);
        let err = compile_err(&m.finish_compute(), None);
        assert!(
            matches!(
                err,
                ShaderBridgeError::UnsupportedDxil("unsupported atomicrmw type in DXIL")
            ),
            "expected type error, got {err:?}"
        );
    }

    // Read-only Private global (addrspace 0) and Function alloca
    {
        let mut m = ModuleBuilder::new();
        let void_ty = m.add_type(TypeSpec::Void);
        let i32_ty = m.add_type(TypeSpec::Int(32));
        let ptr_i32_ty = m.add_type(TypeSpec::Pointer(i32_ty, 0));
        let gv = m.add_global(ptr_i32_ty, true, 0, 0);
        let main_fn_ty = m.add_fn_type(void_ty, &[], false);
        let main = m.add_function(main_fn_ty, false, Some("main"));
        m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
        let mut body = m.begin_body(main, 1);
        let c1 = body.local_const(i32_ty, ConstSpec::Int(1));
        body.atomicrmw(gv, None, c1, 1, false, 2, 1);
        body.ret_void();
        m.attach(main, body);
        let err = compile_err(&m.finish_compute(), None);
        assert!(
            matches!(
                err,
                ShaderBridgeError::UnsupportedDxil("unsupported atomicrmw pointer in DXIL")
            ),
            "unexpected error: {err:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. Audit-sync tests
// ---------------------------------------------------------------------------

#[test]
fn audit_sync_matches_lowering() {
    // Clean module with new console intrinsics + rawBufferStore.f16 + TGSM atomicrmw.
    let mut m = ModuleBuilder::new();
    let void_ty = m.add_type(TypeSpec::Void);
    let i8_ty = m.add_type(TypeSpec::Int(8));
    let half_ty = m.add_type(TypeSpec::Half);
    let i32_ty = m.add_type(TypeSpec::Int(32));
    let i64_ty = m.add_type(TypeSpec::Int(64));
    let f32_ty = m.add_type(TypeSpec::Float);
    let handle_ty = m.add_type(TypeSpec::Opaque);
    let ptr_i32_ty = m.add_type(TypeSpec::Pointer(i32_ty, 3));
    let gv = m.add_global(ptr_i32_ty, false, 0, 3);
    let main_fn_ty = m.add_fn_type(void_ty, &[], false);
    let sload_ty = m.add_fn_type(i32_ty, &[i32_ty, i64_ty, i32_ty, i32_ty], false);
    let f_atom_ty = m.add_fn_type(f32_ty, &[i32_ty, i64_ty, f32_ty], false);
    let ch_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty], false);
    let st_ty = m.add_fn_type(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, half_ty, half_ty, half_ty, half_ty, i8_ty, i32_ty,
        ],
        false,
    );
    let sload = m.add_function(sload_ty, true, Some("xbox.s_load_dword_with_cache"));
    let fmax = m.add_function(f_atom_ty, true, Some("xbox.global_atomic_fmax"));
    let ch_fn = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
    let st_fn = m.add_function(st_ty, true, Some("dx.op.rawBufferStore.f16"));
    let main = m.add_function(main_fn_ty, false, Some("main"));
    m.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
    m.set_resources_metadata(i32_ty, &[(1, "buf", 0, 0, 0, 1, 11)]);
    let mut body = m.begin_body(main, 1);
    let c0 = body.local_const(i32_ty, ConstSpec::Int(0));
    let c57 = body.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let c140 = body.local_const(i32_ty, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
    let c1_i8 = body.local_const(i8_ty, ConstSpec::Int(1));
    let c_addr = body.local_const(i64_ty, ConstSpec::Int(0x1000));
    let cf = body.local_const(f32_ty, ConstSpec::Float(1.0f32.to_bits()));
    let ch = body.local_const(half_ty, ConstSpec::Float(0x3C00 /* f16 1.0 */));
    let c_undef = body.local_const(i32_ty, ConstSpec::Undef);
    let ch_undef = body.local_const(half_ty, ConstSpec::Undef);
    let c_mask = body.local_const(i8_ty, ConstSpec::Int(1));
    let c_align = body.local_const(i32_ty, ConstSpec::Int(2));
    body.call(sload.val_id, &[c0, c_addr, c0, c0], true, None);
    body.call(fmax.val_id, &[c0, c_addr, cf], true, None);
    let h = body
        .call(ch_fn.val_id, &[c57, c1_i8, c0, c0, c0], true, None)
        .unwrap();
    body.call(
        st_fn.val_id,
        &[
            c140, h, c0, c_undef, ch, ch_undef, ch_undef, ch_undef, c_mask, c_align,
        ],
        false,
        None,
    );
    body.atomicrmw(gv, None, c0, 4, false, 3, 1);
    body.ret_void();
    m.attach(main, body);
    let dxbc = m.finish_compute();
    let summary = scan_dxbc(&dxbc);
    assert_eq!(summary.containers_unique, 1, "{summary:?}");
    assert!(
        summary.unsupported_intrinsics.is_empty(),
        "{:?}",
        summary.unsupported_intrinsics
    );
    assert!(
        summary.unsupported_dxop_variants.is_empty(),
        "{:?}",
        summary.unsupported_dxop_variants
    );
    assert!(
        summary.unsupported_insts.is_empty(),
        "{:?}",
        summary.unsupported_insts
    );

    // Unsupported variants produce exact audit keys.
    let mut m2 = ModuleBuilder::new();
    let void_ty = m2.add_type(TypeSpec::Void);
    let i8_ty = m2.add_type(TypeSpec::Int(8));
    let i32_ty = m2.add_type(TypeSpec::Int(32));
    let i64_ty = m2.add_type(TypeSpec::Int(64));
    let dbl_ty = m2.add_type(TypeSpec::Double);
    let handle_ty = m2.add_type(TypeSpec::Opaque);
    let ptr_i64_ty = m2.add_type(TypeSpec::Pointer(i64_ty, 3));
    let gv64 = m2.add_global(ptr_i64_ty, false, 0, 3);
    let main_fn_ty = m2.add_fn_type(void_ty, &[], false);
    let ch_ty = m2.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty], false);
    let st_ty = m2.add_fn_type(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, dbl_ty, dbl_ty, dbl_ty, dbl_ty, i8_ty, i32_ty,
        ],
        false,
    );
    let ch_fn = m2.add_function(ch_ty, true, Some("dx.op.createHandle"));
    let st_fn = m2.add_function(st_ty, true, Some("dx.op.rawBufferStore.f64"));
    let main = m2.add_function(main_fn_ty, false, Some("main"));
    m2.set_entry_metadata(i32_ty, main.val_id, [1, 1, 1]);
    let mut body2 = m2.begin_body(main, 1);
    let c0 = body2.local_const(i32_ty, ConstSpec::Int(0));
    let c57 = body2.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let c140 = body2.local_const(i32_ty, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
    let c1_i8 = body2.local_const(i8_ty, ConstSpec::Int(1));
    let c_undef = body2.local_const(i32_ty, ConstSpec::Undef);
    let cd_undef = body2.local_const(dbl_ty, ConstSpec::Undef);
    let c64 = body2.local_const(i64_ty, ConstSpec::Int(1));
    let h = body2
        .call(ch_fn.val_id, &[c57, c1_i8, c0, c0, c0], true, None)
        .unwrap();
    body2.call(
        st_fn.val_id,
        &[
            c140, h, c0, c_undef, cd_undef, cd_undef, cd_undef, cd_undef, c1_i8, c0,
        ],
        false,
        None,
    );
    body2.atomicrmw(gv64, None, c64, 11, false, 1, 1);
    body2.ret_void();
    m2.attach(main, body2);
    let dxbc2 = m2.finish_compute();
    let summary2 = scan_dxbc(&dxbc2);
    assert!(
        summary2
            .unsupported_dxop_variants
            .iter()
            .any(|v| v.opcode == DXOP_RAW_BUFFER_STORE && v.detail == "unsupported_elem_type"),
        "{:?}",
        summary2.unsupported_dxop_variants
    );
    let keys: Vec<&str> = summary2
        .unsupported_insts
        .iter()
        .map(|i| i.key.as_str())
        .collect();
    assert!(keys.contains(&"atomicrmw_unsupported_op"), "{keys:?}");
    assert!(keys.contains(&"atomicrmw_unsupported_type"), "{keys:?}");
    assert!(keys.contains(&"atomicrmw_bad_ordering"), "{keys:?}");
}

// ---------------------------------------------------------------------------
// 6. Live Vulkan 1.3 compute E2E test (#[ignore], run under heavy.lock)
// ---------------------------------------------------------------------------

fn build_e2e_console_mem_dxbc() -> Vec<u8> {
    // One 64-thread workgroup testing:
    //  - b0 = 64-bit UAV base VA (split as c0=lo, c1=hi via rawBufferLoad.i32? No, uav u0 directly!)
    //  - u0 byte layout (256 bytes, pre-initialized by upload buffer):
    //      [0..4]    u32 atomic_add target (init 100)  -> + sum(0..64) = 100 + 2016 = 2116
    //      [4..8]    u32 atomic_sub target (init 5000) -> - sum(0..64) = 5000 - 2016 = 2984
    //      [8..12]   f32 atomic_fmax target (init -0.0)-> max with +0.0, NaN, (tid as f32) -> 63.0
    //      [12..16]  f32 atomic_fmin target (init +0.0)-> min with -0.0, NaN, -(tid as f32) -> -63.0
    //      [16..144] u16 race lanes (64 lanes * 2 bytes, adjacent pairs share u32 words!)
    //      [144..208] u8 race lanes (64 lanes * 1 byte, 4-tuples share u32 words!)
    //      [208..212] TGSM atomicrmw add reduction result -> sum(0..64) = 2016
    //      [212..216] TGSM atomicrmw max reduction result -> 63
    //      [216..220] TGSM atomicrmw nand result (init 0xFFFF_FFFF, thread 0 does nand 0x0F0F -> 0xFFFF_F0F0)
    //      [220..224] f16 round-trip readback of thread 1 (rawBufferStore.f16 + rawBufferLoad.f16 -> 1.5)
    //      [224..228] xbox.s_load_dword_with_cache readback of [0..4] after barrier (unused; tested on seed [228..232] = 0xCAFE_BABE)
    //      [228..232] seed = 0xCAFE_BABE (copied into [224..228] via s_load_dword_with_cache!)
    let mut m = ModuleBuilder::new();
    let void_ty = m.add_type(TypeSpec::Void);
    let i8_ty = m.add_type(TypeSpec::Int(8));
    let i16_ty = m.add_type(TypeSpec::Int(16));
    let half_ty = m.add_type(TypeSpec::Half);
    let i32_ty = m.add_type(TypeSpec::Int(32));
    let i64_ty = m.add_type(TypeSpec::Int(64));
    let f32_ty = m.add_type(TypeSpec::Float);
    let handle_ty = m.add_type(TypeSpec::Opaque);
    let rr_i32_ty = m.add_type(TypeSpec::Struct(vec![
        i32_ty, i32_ty, i32_ty, i32_ty, i32_ty,
    ]));
    let rr_f16_ty = m.add_type(TypeSpec::Struct(vec![
        half_ty, half_ty, half_ty, half_ty, i32_ty,
    ]));
    let ptr_tgsm_ty = m.add_type(TypeSpec::Pointer(i32_ty, 3));
    let tgsm_arr_ty = m.add_type(TypeSpec::Array(4, i32_ty));
    let ptr_tgsm_arr_ty = m.add_type(TypeSpec::Pointer(tgsm_arr_ty, 3));
    let _ = ptr_tgsm_ty;
    let tgsm = m.add_global(ptr_tgsm_arr_ty, false, 0, 3);

    let main_fn_ty = m.add_fn_type(void_ty, &[], false);
    let ch_ty = m.add_fn_type(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty], false);
    let tid_ty = m.add_fn_type(i32_ty, &[i32_ty, i32_ty], false);
    let bar_ty = m.add_fn_type(void_ty, &[i32_ty, i32_ty], false);
    let ld32_ty = m.add_fn_type(
        rr_i32_ty,
        &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty],
        false,
    );
    let ldf16_ty = m.add_fn_type(
        rr_f16_ty,
        &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty],
        false,
    );
    let st32_ty = m.add_fn_type(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty, i32_ty,
        ],
        false,
    );
    let st16_ty = m.add_fn_type(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i16_ty, i16_ty, i16_ty, i16_ty, i8_ty, i32_ty,
        ],
        false,
    );
    let stf16_ty = m.add_fn_type(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, half_ty, half_ty, half_ty, half_ty, i8_ty, i32_ty,
        ],
        false,
    );
    let st8_ty = m.add_fn_type(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i8_ty, i8_ty, i8_ty, i8_ty, i32_ty,
        ],
        false,
    );
    let sload_ty = m.add_fn_type(i32_ty, &[i32_ty, i64_ty, i32_ty, i32_ty], false);
    let iatom_ty = m.add_fn_type(i32_ty, &[i32_ty, i64_ty, i32_ty], false);
    let fatom_ty = m.add_fn_type(f32_ty, &[i32_ty, i64_ty, f32_ty], false);

    let ch_fn = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
    let tid_fn = m.add_function(tid_ty, true, Some("dx.op.threadId.i32"));
    let bar_fn = m.add_function(bar_ty, true, Some("dx.op.barrier"));
    let ld32_fn = m.add_function(ld32_ty, true, Some("dx.op.rawBufferLoad.i32"));
    let ldf16_fn = m.add_function(ldf16_ty, true, Some("dx.op.rawBufferLoad.f16"));
    let st32_fn = m.add_function(st32_ty, true, Some("dx.op.rawBufferStore.i32"));
    let st16_fn = m.add_function(st16_ty, true, Some("dx.op.rawBufferStore.i16"));
    let stf16_fn = m.add_function(stf16_ty, true, Some("dx.op.rawBufferStore.f16"));
    let st8_fn = m.add_function(st8_ty, true, Some("dx.op.rawBufferStore.i8"));
    let sload_fn = m.add_function(sload_ty, true, Some("xbox.s_load_dword_with_cache"));
    let gadd_fn = m.add_function(iatom_ty, true, Some("xbox.global_atomic_add"));
    let gsub_fn = m.add_function(iatom_ty, true, Some("xbox.global_atomic_sub"));
    let gfmax_fn = m.add_function(fatom_ty, true, Some("xbox.global_atomic_fmax"));
    let gfmin_fn = m.add_function(fatom_ty, true, Some("xbox.global_atomic_fmin"));
    let main = m.add_function(main_fn_ty, false, Some("main"));
    m.set_entry_metadata(i32_ty, main.val_id, [64, 1, 1]);
    // u0 = raw UAV buffer (base addr stored in [240..248] as lo/hi u32!)
    m.set_resources_metadata(i32_ty, &[(1, "buf", 0, 0, 0, 1, 11)]);

    let mut b = m.begin_body(main, 3);
    let c0 = b.local_const(i32_ty, ConstSpec::Int(0));
    let c1 = b.local_const(i32_ty, ConstSpec::Int(1));
    let c2 = b.local_const(i32_ty, ConstSpec::Int(2));
    let c4 = b.local_const(i32_ty, ConstSpec::Int(4));
    let c8 = b.local_const(i32_ty, ConstSpec::Int(8));
    let c12 = b.local_const(i32_ty, ConstSpec::Int(12));
    let c16 = b.local_const(i32_ty, ConstSpec::Int(16));
    let c32 = b.local_const(i32_ty, ConstSpec::Int(32));
    let c144 = b.local_const(i32_ty, ConstSpec::Int(144));
    let c208 = b.local_const(i32_ty, ConstSpec::Int(208));
    let c212 = b.local_const(i32_ty, ConstSpec::Int(212));
    let c216 = b.local_const(i32_ty, ConstSpec::Int(216));
    let c220 = b.local_const(i32_ty, ConstSpec::Int(220));
    let c224 = b.local_const(i32_ty, ConstSpec::Int(224));
    let c228 = b.local_const(i32_ty, ConstSpec::Int(228));
    let c240 = b.local_const(i32_ty, ConstSpec::Int(240));
    let c244 = b.local_const(i32_ty, ConstSpec::Int(244));
    let c57 = b.local_const(i32_ty, ConstSpec::Int(DXOP_CREATE_HANDLE as i64));
    let c80 = b.local_const(i32_ty, ConstSpec::Int(DXOP_BARRIER as i64));
    let c93 = b.local_const(i32_ty, ConstSpec::Int(DXOP_THREAD_ID as i64));
    let c139 = b.local_const(i32_ty, ConstSpec::Int(DXOP_RAW_BUFFER_LOAD as i64));
    let c140 = b.local_const(i32_ty, ConstSpec::Int(DXOP_RAW_BUFFER_STORE as i64));
    let c1_i8 = b.local_const(i8_ty, ConstSpec::Int(1));
    let c_undef32 = b.local_const(i32_ty, ConstSpec::Undef);
    let c_undef16 = b.local_const(i16_ty, ConstSpec::Undef);
    let c_undef_f16 = b.local_const(half_ty, ConstSpec::Undef);
    let c_undef8 = b.local_const(i8_ty, ConstSpec::Undef);
    let c_f16_1p5 = b.local_const(half_ty, ConstSpec::Float(0x3E00 /* f16 1.5 */));
    let c_nan = b.local_const(f32_ty, ConstSpec::Float(0x7FC0_0000));
    let c_0x100 = b.local_const(i32_ty, ConstSpec::Int(0x100));
    let c_0x0f0f = b.local_const(i32_ty, ConstSpec::Int(0x0F0F));
    let c_neg1 = b.local_const(i32_ty, ConstSpec::Int(-1));
    let c_fneg = b.local_const(f32_ty, ConstSpec::Float((-1.0f32).to_bits()));

    let h = b
        .call(ch_fn.val_id, &[c57, c1_i8, c0, c0, c0], true, None)
        .unwrap();
    let tid = b.call(tid_fn.val_id, &[c93, c0], true, None).unwrap();

    // Load 64-bit UAV base VA from [240..248] and pack into i64 via zext/shl/add.
    let lo_rr = b
        .call(
            ld32_fn.val_id,
            &[c139, h, c240, c_undef32, c1_i8, c4],
            true,
            None,
        )
        .unwrap();
    let hi_rr = b
        .call(
            ld32_fn.val_id,
            &[c139, h, c244, c_undef32, c1_i8, c4],
            true,
            None,
        )
        .unwrap();
    let lo32 = b.extractval(lo_rr, 0);
    let hi32 = b.extractval(hi_rr, 0);
    let lo64 = b.cast(lo32, i64_ty, CAST_ZEXT);
    let hi64 = b.cast(hi32, i64_ty, CAST_ZEXT);
    let c32_64 = b.cast(c32, i64_ty, CAST_ZEXT);
    let hi_sh = b.binop(hi64, c32_64, BINOP_SHL);
    let base64 = b.binop(lo64, hi_sh, BINOP_ADD);
    let c4_64 = b.cast(c4, i64_ty, CAST_ZEXT);
    let c8_64 = b.cast(c8, i64_ty, CAST_ZEXT);
    let c12_64 = b.cast(c12, i64_ty, CAST_ZEXT);
    let c228_64 = b.cast(c228, i64_ty, CAST_ZEXT);
    let addr_sub = b.binop(base64, c4_64, BINOP_ADD);
    let addr_fmax = b.binop(base64, c8_64, BINOP_ADD);
    let addr_fmin = b.binop(base64, c12_64, BINOP_ADD);
    let addr_seed = b.binop(base64, c228_64, BINOP_ADD);

    // Global atomics across 64 threads (including NaN check via fmax/fmin with NaN).
    b.call(gadd_fn.val_id, &[c0, base64, tid], true, None);
    b.call(gsub_fn.val_id, &[c0, addr_sub, tid], true, None);
    let tid_f = b.cast(tid, f32_ty, CAST_UITOF);
    let neg_tid_f = b.binop(tid_f, c_fneg, BINOP_MUL);
    b.call(gfmax_fn.val_id, &[c0, addr_fmax, tid_f], true, None);
    b.call(gfmax_fn.val_id, &[c0, addr_fmax, c_nan], true, None);
    b.call(gfmin_fn.val_id, &[c0, addr_fmin, neg_tid_f], true, None);
    b.call(gfmin_fn.val_id, &[c0, addr_fmin, c_nan], true, None);

    // Sub-dword race-free rawBufferStore: 64 threads write adjacent u16 and u8 lanes.
    let off16 = b.binop(tid, c2, BINOP_MUL);
    let addr16 = b.binop(c16, off16, BINOP_ADD);
    let val16_wide = b.binop(tid, c_0x100, BINOP_ADD);
    let val16 = b.cast(val16_wide, i16_ty, 0 /* Trunc */);
    b.call(
        st16_fn.val_id,
        &[
            c140, h, addr16, c_undef32, val16, c_undef16, c_undef16, c_undef16, c1_i8, c2,
        ],
        false,
        None,
    );

    let addr8 = b.binop(c144, tid, BINOP_ADD);
    let val8 = b.cast(tid, i8_ty, 0 /* Trunc */);
    b.call(
        st8_fn.val_id,
        &[
            c140, h, addr8, c_undef32, val8, c_undef8, c_undef8, c_undef8, c1_i8, c1,
        ],
        false,
        None,
    );

    // TGSM atomicrmw init by thread 0, barrier, reduce, barrier, thread 0 flush.
    let tg0 = b.gep_inbounds(tgsm_arr_ty, tgsm, &[c0, c0]);
    let tg1 = b.gep_inbounds(tgsm_arr_ty, tgsm, &[c0, c1]);
    let tg2 = b.gep_inbounds(tgsm_arr_ty, tgsm, &[c0, c2]);
    let is_t0 = b.icmp(tid, c0, ICMP_EQ);
    b.br_cond(is_t0, 1, 2);

    // bb1 (thread 0 only): init TGSM + test s_load_dword_with_cache + f16 round-trip
    b.store(tg0, c0);
    b.store(tg1, c0);
    b.store(tg2, c_neg1);
    let seed = b
        .call(sload_fn.val_id, &[c0, addr_seed, c0, c0], true, None)
        .unwrap();
    b.call(
        st32_fn.val_id,
        &[
            c140, h, c224, c_undef32, seed, c_undef32, c_undef32, c_undef32, c1_i8, c4,
        ],
        false,
        None,
    );
    b.call(
        stf16_fn.val_id,
        &[
            c140,
            h,
            c220,
            c_undef32,
            c_f16_1p5,
            c_undef_f16,
            c_undef_f16,
            c_undef_f16,
            c1_i8,
            c2,
        ],
        false,
        None,
    );
    let f16_rr = b
        .call(
            ldf16_fn.val_id,
            &[c139, h, c220, c_undef32, c1_i8, c2],
            true,
            None,
        )
        .unwrap();
    let f16_val = b.extractval(f16_rr, 0);
    let f16_bits = b.cast(f16_val, i32_ty, CAST_BITCAST);
    b.call(
        st32_fn.val_id,
        &[
            c140, h, c220, c_undef32, f16_bits, c_undef32, c_undef32, c_undef32, c1_i8, c4,
        ],
        false,
        None,
    );
    b.atomicrmw(tg2, None, c_0x0f0f, 4 /* nand */, false, 5, 1);
    b.br(2);

    // bb2: barrier -> all threads atomicrmw -> barrier -> flush via atomic add/max/load
    b.call(bar_fn.val_id, &[c80, c1], false, None);
    b.atomicrmw(tg0, None, tid, 1 /* add */, false, 2, 1);
    b.atomicrmw(tg1, None, tid, 7 /* smax */, false, 2, 1);
    b.call(bar_fn.val_id, &[c80, c1], false, None);
    let sum_tg = b.load(tg0);
    let max_tg = b.load(tg1);
    let nand_tg = b.load(tg2);
    b.call(
        st32_fn.val_id,
        &[
            c140, h, c208, c_undef32, sum_tg, c_undef32, c_undef32, c_undef32, c1_i8, c4,
        ],
        false,
        None,
    );
    b.call(
        st32_fn.val_id,
        &[
            c140, h, c212, c_undef32, max_tg, c_undef32, c_undef32, c_undef32, c1_i8, c4,
        ],
        false,
        None,
    );
    b.call(
        st32_fn.val_id,
        &[
            c140, h, c216, c_undef32, nand_tg, c_undef32, c_undef32, c_undef32, c1_i8, c4,
        ],
        false,
        None,
    );
    b.ret_void();
    m.attach(main, b);

    m.finish_compute()
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run locally under heavy.lock)"]
fn dxil_console_mem_live_vk_e2e() {
    let rs = uav_root_sig(0);
    let dxbc = build_e2e_console_mem_dxbc();
    let spv_words = compile_ok(&dxbc, Some(&rs));
    let spv_bytes: Vec<u8> = spv_words.iter().flat_map(|w| w.to_le_bytes()).collect();

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    const BYTES: u64 = 256;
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

        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        let mut upload_ptr: *mut c_void = std::ptr::null_mut();
        let mut uav_ptr: *mut c_void = std::ptr::null_mut();
        let mut readback_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &upload_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut upload_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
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
                &D3D12_RESOURCE_DESC::buffer(BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut readback_ptr
            ),
            S_OK
        );

        let uav_vt = &*(*(uav_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let uav_va = (uav_vt.get_gpu_virtual_address)(uav_ptr);

        let mut init = [0u32; 64];
        init[0] = 100; // global_atomic_add seed
        init[1] = 5000; // global_atomic_sub seed
        init[2] = (-0.0f32).to_bits(); // global_atomic_fmax seed (-0.0)
        init[3] = (0.0f32).to_bits(); // global_atomic_fmin seed (+0.0)
        init[57] = 0xCAFE_BABE; // [228..232] s_load_dword_with_cache seed
        init[60] = uav_va as u32; // [240..244]
        init[61] = (uav_va >> 32) as u32; // [244..248]

        let upload_vt = &*(*(upload_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut up_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (upload_vt.map)(upload_ptr, 0, std::ptr::null(), &mut up_map),
            S_OK
        );
        std::ptr::copy_nonoverlapping(
            init.as_ptr() as *const u8,
            up_map as *mut u8,
            BYTES as usize,
        );
        (upload_vt.unmap)(upload_ptr, 0, std::ptr::null());

        let nyrs = rs.encode();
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
                shader_bytecode: spv_bytes.as_ptr() as *const c_void,
                byte_length: spv_bytes.len(),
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
        let b_up = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_up.as_ptr());
        (cl_vt.copy_buffer_region)(cl_ptr, uav_ptr, 0, upload_ptr, 0, BYTES);
        let b_uav = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_uav.as_ptr());
        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, 0, uav_va);
        (cl_vt.dispatch)(cl_ptr, 1, 1, 1);
        let b_rb = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_rb.as_ptr());
        (cl_vt.copy_buffer_region)(cl_ptr, readback_ptr, 0, uav_ptr, 0, BYTES);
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
        let _ = host.wait_idle();

        let rb_vt = &*(*(readback_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut rb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rb_vt.map)(readback_ptr, 0, std::ptr::null(), &mut rb_map),
            S_OK
        );
        let mut out_bytes = [0u8; BYTES as usize];
        std::ptr::copy_nonoverlapping(rb_map as *const u8, out_bytes.as_mut_ptr(), BYTES as usize);
        (rb_vt.unmap)(readback_ptr, 0, std::ptr::null());

        let w = |byte_off: usize| -> u32 {
            u32::from_le_bytes(out_bytes[byte_off..byte_off + 4].try_into().unwrap())
        };
        assert_eq!(w(0), 100 + 2016, "global_atomic_add mismatch");
        assert_eq!(w(4), 5000 - 2016, "global_atomic_sub mismatch");
        assert_eq!(f32::from_bits(w(8)), 63.0f32, "global_atomic_fmax mismatch");
        assert_eq!(
            f32::from_bits(w(12)),
            -63.0f32,
            "global_atomic_fmin mismatch"
        );
        for lane in 0..64usize {
            let v16 =
                u16::from_le_bytes(out_bytes[16 + lane * 2..18 + lane * 2].try_into().unwrap());
            assert_eq!(
                v16,
                (lane as u16) + 0x100,
                "u16 race lost update at lane {lane}"
            );
            let v8 = out_bytes[144 + lane];
            assert_eq!(v8, lane as u8, "u8 race lost update at lane {lane}");
        }
        assert_eq!(w(208), 2016, "TGSM atomicrmw add mismatch");
        assert_eq!(w(212), 63, "TGSM atomicrmw smax mismatch");
        assert_eq!(w(216), 0xFFFF_F0F0, "TGSM atomicrmw nand mismatch");
        assert_eq!(
            f32::from_bits(w(220)),
            1.5f32,
            "f16 rawBufferStore/Load round-trip mismatch"
        );
        assert_eq!(w(224), 0xCAFE_BABE, "s_load_dword_with_cache mismatch");

        let errs = validation_errors().saturating_sub(baseline);
        println!(
            "dxil_console_mem_live_vk_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
        );
        assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
    }
}
