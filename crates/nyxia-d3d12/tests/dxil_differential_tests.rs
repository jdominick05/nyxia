//! CPU-vs-GPU differential numerical correctness suite for DXIL lowerings in `nyxia-d3d12`.
//!
//! Covers adversarial edge values across all four lowering modules:
//! 1. Standard `dx.op.*` + `llvm.copysign.f32` (`dxil_ops`):
//!    `countbits`, `firstbitLo`, `firstbitHi`, `ibfe`, `ubfe`,
//!    `legacyF32ToF16`, `legacyF16ToF32`, `copysign`.
//! 2. Console ALU / packed-F16 / bit ops (`dxil_console_alu`):
//!    `V_CNDMASK_B32`, `BFI`, `Min3`/`Max3`/`Med3` (`F32` & `U32`),
//!    `V_ALIGNBYTE_B32`, `V_PK_MAX_F16` / `V_PK_MIN_F16`, `S_BCNT1_U64`.
//! 3. Emulated 64-bit integer arithmetic (`dxil_i64`):
//!    `add`, `sub`, `mul`, `shl`/`lshr`/`ashr`, `and`/`or`/`xor`,
//!    all 10 `icmp` predicates, `iMin`/`iMax`/`uMin`/`uMax`, `firstbitHi.i64`,
//!    `Select`/`Phi` of `i64`, and `CbvSource::Buffer.i64` dynamic `regIndex`.
//! 4. Wave/lane ops (`dxil_console_alu` + `dxil_i64`):
//!    `GetLaneID`, `LaneSwizzle.i32`, `ReadLane.i32`, `MakeUniform.{i32,i64}`,
//!    `Ballot64`, `MBCNT64`, `WaveMin_U32`, `waveActiveOp.i64` (`Sum`/`Min`/`Max`),
//!    `waveActiveBit.i64` (`And`/`Or`/`Xor`).
//! 5. Contended 64-thread memory/CAS atomics & sub-word round-trips (`dxil_console_mem`):
//!    `global_atomic_{add,sub,fmax,fmin}` (including negative floats, signed zeros, NaN)
//!    and `rawBuffer` sub-word (`.u8`/`.i8`/`.u16`/`.i16`/`.f16`/`.i64`) round-trips
//!    across all byte/halfword lanes in a 32-bit word.
//!
//! Two test tiers are provided:
//! - Non-ignored CI tests: compile every differential shader, validate via
//!   `spirv-val --target-env vulkan1.3` (gracefully skipping on `ErrorKind::NotFound`),
//!   assert zero `Capability Int64` / `Capability Float16`, and self-check pure-Rust
//!   CPU reference implementations.
//! - `#[ignore]` live Vulkan 1.3 GPU differential tests: execute every shader on a
//!   real Vulkan device via Gantry `VkHost` with `validation_errors == 0` and verify
//!   every output lane/slot bit-for-bit against the CPU reference.
//!
//! All bitcode is synthesized cleanly in pure Rust from public LLVM 3.7 / DXIL /
//! SPIR-V specifications. No external compiler, fixtures, or title data are used.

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
use nyxia_d3d12::dxbc::compile_dxbc_to_spirv_with_root;
use nyxia_d3d12::dxil::LLVM_BITCODE_MAGIC;
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::shader::SPIRV_MAGIC;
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

// Standard DXIL opcodes.
const DXOP_COUNTBITS: u32 = 31;
const DXOP_FIRSTBIT_LO: u32 = 32;
const DXOP_FIRSTBIT_HI: u32 = 33;
const DXOP_IMAX: u32 = 37;
const DXOP_IMIN: u32 = 38;
const DXOP_UMAX: u32 = 39;
const DXOP_UMIN: u32 = 40;
const DXOP_IBFE: u32 = 51;
const DXOP_UBFE: u32 = 52;
const DXOP_CREATE_HANDLE: u32 = 57;
const DXOP_CBUFFER_LOAD_LEGACY: u32 = 59;
const DXOP_BARRIER: u32 = 80;
const DXOP_FLATTENED_THREAD_ID_IN_GROUP: u32 = 96;
const DXOP_WAVE_GET_LANE_COUNT: u32 = 112;
const DXOP_WAVE_ACTIVE_OP: u32 = 119;
const DXOP_WAVE_ACTIVE_BIT: u32 = 120;
const DXOP_LEGACY_F32_TO_F16: u32 = 130;
const DXOP_LEGACY_F16_TO_F32: u32 = 131;
const DXOP_RAW_BUFFER_LOAD: u32 = 139;
const DXOP_RAW_BUFFER_STORE: u32 = 140;

// LLVM 3.7 binary / cast / icmp opcodes.
const BINOP_ADD: u64 = 0;
const BINOP_SUB: u64 = 1;
const BINOP_MUL: u64 = 2;
const BINOP_SHL: u64 = 7;
const BINOP_LSHR: u64 = 8;
const BINOP_ASHR: u64 = 9;
const BINOP_AND: u64 = 10;
const BINOP_OR: u64 = 11;
const BINOP_XOR: u64 = 12;

const CAST_TRUNC: u64 = 0;
const CAST_ZEXT: u64 = 1;
const CAST_BITCAST: u64 = 11;

const ICMP_EQ: u64 = 32;
const ICMP_NE: u64 = 33;
const ICMP_UGT: u64 = 34;
const ICMP_UGE: u64 = 35;
const ICMP_ULT: u64 = 36;
const ICMP_ULE: u64 = 37;
const ICMP_SGT: u64 = 38;
const ICMP_SGE: u64 = 39;
const ICMP_SLT: u64 = 40;
const ICMP_SLE: u64 = 41;

const OP_CAPABILITY: u16 = 17;
const CAP_FLOAT16: u32 = 9;
const CAP_INT64: u32 = 11;

const LANES: usize = 64;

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
    } else if v == i64::MIN {
        1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn build_dxil_chunk(stage_kind: u16, major: u8, minor: u8, bitcode: &[u8]) -> Vec<u8> {
    let prog_ver = (u32::from(stage_kind) << 16) | (u32::from(major) << 4) | u32::from(minor);
    let padded_bc = (bitcode.len() + 3) & !3;
    let total_bytes = 24 + padded_bc;
    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&prog_ver.to_le_bytes());
    out.extend_from_slice(&((total_bytes / 4) as u32).to_le_bytes());
    out.extend_from_slice(&0x4C49_5844u32.to_le_bytes());
    out.extend_from_slice(&((u32::from(major) << 8) | u32::from(minor)).to_le_bytes());
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&(bitcode.len() as u32).to_le_bytes());
    out.extend_from_slice(bitcode);
    out.resize(total_bytes, 0);
    out
}

fn build_dxbc_container(parts: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header_len = 32 + 4 * parts.len();
    let mut offsets = Vec::with_capacity(parts.len());
    let mut cur = header_len;
    for &(_, body) in parts {
        offsets.push(cur as u32);
        cur += 8 + body.len();
    }
    let mut out = Vec::with_capacity(cur);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(cur as u32).to_le_bytes());
    out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    for &(tag, body) in parts {
        out.extend_from_slice(tag);
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(body);
    }
    out
}

#[derive(Clone)]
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

#[derive(Clone)]
enum ConstSpec {
    Undef { ty: usize },
    Int { ty: usize, val: i64 },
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

struct BodyBuilder {
    num_blocks: u64,
    insts: Vec<InstSpec>,
    next_val: usize,
}

impl BodyBuilder {
    fn new(start_val: usize, num_blocks: u64) -> Self {
        Self {
            num_blocks,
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
            produces_value: true,
        });
        id
    }

    fn call_void(&mut self, callee: usize, args: &[usize]) {
        self.insts.push(InstSpec::Call {
            callee,
            args: args.to_vec(),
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
}

#[derive(Clone, Copy)]
struct FuncHandle {
    idx: usize,
    val_id: usize,
}

enum MdItem {
    Value { val: usize },
    Str(String),
    Node(Vec<Option<usize>>),
}

struct ModuleBuilder {
    types: Vec<TypeSpec>,
    funcs: Vec<(usize, bool)>,
    next_module_value: usize,
    module_consts: Vec<ConstSpec>,
    value_names: Vec<(usize, String)>,
    md_items: Vec<MdItem>,
    md_named: Vec<(String, Vec<usize>)>,
    defined: Vec<Option<BodyBuilder>>,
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
        self.funcs.push((ty_id, is_proto));
        if let Some(n) = name
            && !n.is_empty()
        {
            self.value_names.push((val_id, n.to_string()));
        }
        let idx = self.defined.len();
        self.defined.push(None);
        FuncHandle { idx, val_id }
    }

    fn add_const_int(&mut self, ty: usize, v: i64) -> usize {
        let id = self.module_value_count();
        self.module_consts.push(ConstSpec::Int { ty, val: v });
        id
    }

    fn add_const_u64(&mut self, ty: usize, v: u64) -> usize {
        self.add_const_int(ty, v as i64)
    }

    fn add_const_f32_bits(&mut self, ty: usize, bits: u32) -> usize {
        let id = self.module_value_count();
        self.module_consts.push(ConstSpec::Float { ty, bits });
        id
    }

    fn add_const_undef(&mut self, ty: usize) -> usize {
        let id = self.module_value_count();
        self.module_consts.push(ConstSpec::Undef { ty });
        id
    }

    fn add_md_val(&mut self, val: usize) -> usize {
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

    fn set_entry_metadata(&mut self, i32_ty: usize, entry_val: usize, threadgroup: [u32; 3]) {
        let md_fn = self.add_md_val(entry_val);
        let c_tag = self.add_const_int(i32_ty, 4);
        let md_tag = self.add_md_val(c_tag);
        let mut dims = Vec::new();
        for v in threadgroup {
            let c = self.add_const_int(i32_ty, i64::from(v));
            dims.push(Some(self.add_md_val(c)));
        }
        let md_dims = self.add_md_node(dims);
        let md_props = self.add_md_node(vec![Some(md_tag), Some(md_dims)]);
        let md_ep = self.add_md_node(vec![Some(md_fn), None, None, None, Some(md_props)]);
        self.md_named
            .push(("dx.entryPoints".to_string(), vec![md_ep]));
    }

    fn set_resources_metadata(&mut self, i32_ty: usize, handle_ty: usize, with_cbv: bool) {
        let c0 = self.add_const_int(i32_ty, 0);
        let c1 = self.add_const_int(i32_ty, 1);
        let c11 = self.add_const_int(i32_ty, 11); // RawBuffer
        let cu = self.add_const_undef(handle_ty);
        let md_c0 = self.add_md_val(c0);
        let md_c1 = self.add_md_val(c1);
        let md_c11 = self.add_md_val(c11);
        let md_u = self.add_md_val(cu);
        let uav_name = self.add_md_str("uav0");
        let uav_node = self.add_md_node(vec![
            Some(md_c0),
            Some(md_u),
            Some(uav_name),
            Some(md_c0),
            Some(md_c0),
            Some(md_c1),
            Some(md_c11),
            Some(md_c0),
            Some(md_c0),
            Some(md_c0),
            None,
        ]);
        let uav_list = self.add_md_node(vec![Some(uav_node)]);
        let cbv_list = if with_cbv {
            let cbv_name = self.add_md_str("cb0");
            let cbv_node = self.add_md_node(vec![
                Some(md_c0),
                Some(md_u),
                Some(cbv_name),
                Some(md_c0),
                Some(md_c0),
                Some(md_c1),
                Some(md_c0),
                None,
            ]);
            Some(self.add_md_node(vec![Some(cbv_node)]))
        } else {
            None
        };
        let root = self.add_md_node(vec![None, Some(uav_list), cbv_list, None]);
        self.md_named.push(("dx.resources".to_string(), vec![root]));
    }

    fn begin_body(&self, num_blocks: u64) -> BodyBuilder {
        BodyBuilder::new(self.module_value_count(), num_blocks)
    }

    fn attach(&mut self, fh: FuncHandle, bb: BodyBuilder) {
        self.defined[fh.idx] = Some(bb);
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
        bw.end_block();

        for &(ty_id, is_proto) in &self.funcs {
            bw.unabbrev(8, &[ty_id as u64, 0, u64::from(is_proto), 0]);
        }

        if !self.module_consts.is_empty() {
            bw.enter_subblock(11, 4);
            let mut cur_ty: Option<usize> = None;
            for c in &self.module_consts {
                let ty = match *c {
                    ConstSpec::Undef { ty }
                    | ConstSpec::Int { ty, .. }
                    | ConstSpec::Float { ty, .. } => ty,
                };
                if cur_ty != Some(ty) {
                    bw.unabbrev(1, &[ty as u64]);
                    cur_ty = Some(ty);
                }
                match c {
                    ConstSpec::Undef { .. } => bw.unabbrev(3, &[]),
                    ConstSpec::Int { val, .. } => bw.unabbrev(4, &[encode_sign_rotated(*val)]),
                    ConstSpec::Float { bits, .. } => bw.unabbrev(6, &[u64::from(*bits)]),
                }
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
            let mut cur_val = start_val;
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
                        produces_value,
                    } => {
                        let mut ops = Vec::with_capacity(3 + args.len());
                        ops.push(0);
                        ops.push(0);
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
// SPIR-V inspection, validation, and root-sig helpers
// ---------------------------------------------------------------------------

fn validate_spv_and_no_i64_f16(dxbc: &[u8], rs: &NyrsRootSignature, label: &str) {
    let words = compile_dxbc_to_spirv_with_root(dxbc, ShaderStage::Compute, Some(rs))
        .unwrap_or_else(|e| panic!("{label}: compile failed: {e:?}"));
    assert!(words.len() >= 5, "{label}: bad spv len");
    assert_eq!(words[0], SPIRV_MAGIC, "{label}: bad SPIR-V magic");
    let spv_bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();

    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        assert!(wc >= 1 && i + wc <= words.len(), "{label}: truncated inst");
        if op == OP_CAPABILITY && wc >= 2 {
            let cap = words[i + 1];
            assert_ne!(cap, CAP_INT64, "{label}: forbidden Capability Int64");
            assert_ne!(cap, CAP_FLOAT16, "{label}: forbidden Capability Float16");
        }
        i += wc;
    }

    let mut child = match Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Err(e) => panic!("{label}: failed to spawn spirv-val: {e}"),
    };
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(&spv_bytes)
        .expect("write spv");
    let out = child.wait_with_output().expect("wait spirv-val");
    assert!(
        out.status.success(),
        "{label}: spirv-val failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn uav0_root_sig() -> NyrsRootSignature {
    let mut rs = NyrsRootSignature::default();
    rs.parameters.push(RootParamMeta::Uav {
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
// Live Vulkan 1.3 GPU compute runner via Gantry VkHost
// ---------------------------------------------------------------------------

unsafe fn com_release(ptr: *mut c_void) {
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) };
}

fn run_compute_dxbc(
    dxbc: &[u8],
    rs: &NyrsRootSignature,
    cbv_init: Option<&[u32]>,
    uav_init: &[u32],
    patch_uav_va_at_byte: Option<usize>,
    groups: [u32; 3],
) -> (String, Vec<u32>) {
    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    let uav_bytes = (uav_init.len() * 4) as u64;
    let mut got = vec![0u32; uav_init.len()];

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
                &D3D12_RESOURCE_DESC::buffer(uav_bytes, 0),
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
                &D3D12_RESOURCE_DESC::buffer(uav_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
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
                &D3D12_RESOURCE_DESC::buffer(uav_bytes, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut readback_ptr
            ),
            S_OK
        );

        let uav_vt = &*(*(uav_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let uav_va = (uav_vt.get_gpu_virtual_address)(uav_ptr);

        let mut uav_data = uav_init.to_vec();
        if let Some(byte_off) = patch_uav_va_at_byte {
            let idx = byte_off / 4;
            uav_data[idx] = uav_va as u32;
            uav_data[idx + 1] = (uav_va >> 32) as u32;
        }
        let up_vt = &*(*(upload_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut up_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (up_vt.map)(upload_ptr, 0, std::ptr::null(), &mut up_map),
            S_OK
        );
        std::ptr::copy_nonoverlapping(
            uav_data.as_ptr() as *const u8,
            up_map as *mut u8,
            uav_bytes as usize,
        );
        (up_vt.unmap)(upload_ptr, 0, std::ptr::null());

        let (cbv_ptr, cbv_va) = if let Some(cb_words) = cbv_init {
            let cb_bytes = (cb_words.len() * 4) as u64;
            let mut ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (dvt.create_committed_resource)(
                    dp,
                    &upload_hp,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC::buffer(cb_bytes, 0),
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut ptr
                ),
                S_OK
            );
            let vt = &*(*(ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let mut mapped: *mut c_void = std::ptr::null_mut();
            assert_eq!((vt.map)(ptr, 0, std::ptr::null(), &mut mapped), S_OK);
            std::ptr::copy_nonoverlapping(
                cb_words.as_ptr() as *const u8,
                mapped as *mut u8,
                cb_bytes as usize,
            );
            (vt.unmap)(ptr, 0, std::ptr::null());
            let va = (vt.get_gpu_virtual_address)(ptr);
            (Some(ptr), va)
        } else {
            (None, 0)
        };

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
                shader_bytecode: dxbc.as_ptr() as *const c_void,
                byte_length: dxbc.len(),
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
        let b_cd = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_cd.as_ptr());
        (cl_vt.copy_buffer_region)(cl_ptr, uav_ptr, 0, upload_ptr, 0, uav_bytes);
        let b_uav = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_uav.as_ptr());

        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        let uav_slot = if cbv_ptr.is_some() {
            (cl_vt.set_compute_root_constant_buffer_view)(cl_ptr, 0, cbv_va);
            1
        } else {
            0
        };
        (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, uav_slot, uav_va);
        (cl_vt.dispatch)(cl_ptr, groups[0], groups[1], groups[2]);

        let b_cs = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_cs.as_ptr());
        (cl_vt.copy_buffer_region)(cl_ptr, readback_ptr, 0, uav_ptr, 0, uav_bytes);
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
            uav_bytes as usize,
        );
        (rb_vt.unmap)(readback_ptr, 0, std::ptr::null());

        if let Some(p) = cbv_ptr {
            com_release(p);
        }
        com_release(pso_ptr);
        com_release(rs_ptr);
        com_release(readback_ptr);
        com_release(uav_ptr);
        com_release(upload_ptr);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
    }

    drop(dev);
    drop(host);

    let errs = validation_errors().saturating_sub(baseline);
    assert_eq!(
        errs, 0,
        "adapter={adapter_name}: expected 0 Vulkan validation errors, got {errs}"
    );
    (adapter_name, got)
}

// ---------------------------------------------------------------------------
// Pure-Rust CPU reference implementations
// ---------------------------------------------------------------------------

mod cpu_ref {
    pub fn is_nan_f32(bits: u32) -> bool {
        (bits & 0x7F80_0000) == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0
    }

    pub fn is_nan_f16(bits: u16) -> bool {
        (bits & 0x7C00) == 0x7C00 && (bits & 0x03FF) != 0
    }

    pub fn assert_f16_bits_eq(got: u16, exp: u16, allow_nan_payload: bool, ctx: &str) {
        if allow_nan_payload && is_nan_f16(exp) {
            assert!(
                is_nan_f16(got),
                "{ctx}: expected f16 NaN (ref {exp:#06x}), got non-NaN {got:#06x}"
            );
        } else {
            assert_eq!(got, exp, "{ctx}: got {got:#06x}, expected {exp:#06x}");
        }
    }

    pub fn countbits(v: u32) -> u32 {
        v.count_ones()
    }

    pub fn firstbit_lo(v: u32) -> u32 {
        if v == 0 { u32::MAX } else { v.trailing_zeros() }
    }

    pub fn firstbit_hi_u32(v: u32) -> u32 {
        if v == 0 { u32::MAX } else { v.leading_zeros() }
    }

    pub fn firstbit_hi_u64(v: u64) -> u32 {
        if v == 0 { u32::MAX } else { v.leading_zeros() }
    }

    pub fn ibfe(width: u32, offset: u32, val: u32) -> u32 {
        let w = width & 31;
        let o = offset & 31;
        if w == 0 {
            return 0;
        }
        let c = w.min(32 - o);
        let shifted = (val as i32) << (32 - o - c);
        (shifted >> (32 - c)) as u32
    }

    pub fn ubfe(width: u32, offset: u32, val: u32) -> u32 {
        let w = width & 31;
        let o = offset & 31;
        if w == 0 {
            return 0;
        }
        let c = w.min(32 - o);
        (val >> o) & if c == 32 { u32::MAX } else { (1u32 << c) - 1 }
    }

    /// IEEE 754 binary32 -> binary16 with round-to-nearest-even.
    pub fn f32_to_f16_rtne(bits: u32) -> u16 {
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;

        if exp == 0xFF {
            if mant == 0 {
                return sign | 0x7C00; // +-Inf
            }
            // Quiet NaN preserving non-zero payload.
            let payload = ((mant >> 13) as u16) | 0x0200;
            return sign | 0x7C00 | payload;
        }

        let unb = exp - 127;
        if unb > 15 {
            return sign | 0x7C00; // Overflow to +-Inf
        }
        if unb >= -14 {
            let h_exp = ((unb + 15) as u16) << 10;
            let h_mant = (mant >> 13) as u16;
            let rem = mant & 0x1FFF;
            let mut out = sign | h_exp | h_mant;
            if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
                out = out.wrapping_add(1);
            }
            return out;
        }
        if unb < -25 {
            return sign; // Underflow to +-0.0
        }
        // Subnormal binary16.
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unb + 13) as u32;
        let h_mant = (full_mant >> shift) as u16;
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let rem = full_mant & mask;
        let mut out = sign | h_mant;
        if rem > half || (rem == half && (h_mant & 1) != 0) {
            out = out.wrapping_add(1);
        }
        out
    }

    /// Exact IEEE 754 binary16 -> binary32 conversion.
    pub fn f16_to_f32_bits(h: u16) -> u32 {
        let sign = u32::from(h & 0x8000) << 16;
        let exp = (h >> 10) & 0x1F;
        let mant = u32::from(h & 0x03FF);
        if exp == 0 {
            if mant == 0 {
                return sign;
            }
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f_exp = ((e + 127) as u32) << 23;
            return sign | f_exp | (m << 13);
        }
        if exp == 0x1F {
            if mant == 0 {
                return sign | 0x7F80_0000;
            }
            return sign | 0x7FC0_0000 | (mant << 13);
        }
        let f_exp = (u32::from(exp) + 112) << 23;
        sign | f_exp | (mant << 13)
    }

    pub fn copysign_f32_bits(mag: u32, sgn: u32) -> u32 {
        (mag & 0x7FFF_FFFF) | (sgn & 0x8000_0000)
    }

    pub fn bfi(mask: u32, src1: u32, src2: u32) -> u32 {
        (mask & src1) | (!mask & src2)
    }

    pub fn alignbyte(hi: u32, lo: u32, sel: u32) -> u32 {
        let s = (sel & 3) * 8;
        let wide = (u64::from(hi) << 32) | u64::from(lo);
        (wide >> s) as u32
    }

    /// IEEE minNum / SPIR-V GLSL `FMin`: if one arg is NaN, return the other.
    pub fn fmin_f32_bits(a: u32, b: u32) -> u32 {
        let an = is_nan_f32(a);
        let bn = is_nan_f32(b);
        if an && bn {
            return a;
        }
        if an {
            return b;
        }
        if bn {
            return a;
        }
        let af = f32::from_bits(a);
        let bf = f32::from_bits(b);
        if af < bf {
            a
        } else if bf < af {
            b
        } else if a == 0x8000_0000 || b == 0x8000_0000 {
            0x8000_0000
        } else {
            a
        }
    }

    /// IEEE maxNum / SPIR-V GLSL `FMax`: if one arg is NaN, return the other.
    pub fn fmax_f32_bits(a: u32, b: u32) -> u32 {
        let an = is_nan_f32(a);
        let bn = is_nan_f32(b);
        if an && bn {
            return a;
        }
        if an {
            return b;
        }
        if bn {
            return a;
        }
        let af = f32::from_bits(a);
        let bf = f32::from_bits(b);
        if af > bf {
            a
        } else if bf > af {
            b
        } else if a == 0x0000_0000 || b == 0x0000_0000 {
            0x0000_0000
        } else {
            a
        }
    }

    pub fn min3_f32(a: u32, b: u32, c: u32) -> u32 {
        fmin_f32_bits(fmin_f32_bits(a, b), c)
    }

    pub fn max3_f32(a: u32, b: u32, c: u32) -> u32 {
        fmax_f32_bits(fmax_f32_bits(a, b), c)
    }

    pub fn med3_f32(a: u32, b: u32, c: u32) -> u32 {
        let lo = fmin_f32_bits(a, b);
        let hi = fmax_f32_bits(a, b);
        fmax_f32_bits(lo, fmin_f32_bits(hi, c))
    }

    pub fn med3_u32(a: u32, b: u32, c: u32) -> u32 {
        let lo = a.min(b);
        let hi = a.max(b);
        lo.max(hi.min(c))
    }

    pub fn cndmask_b32(mask: u64, src0_false: u32, src1_true: u32, lane: usize) -> u32 {
        if ((mask >> lane) & 1) != 0 {
            src1_true
        } else {
            src0_false
        }
    }

    pub fn mbcnt64(mask: u64, lane: usize) -> u32 {
        let lt_mask = if lane >= 64 {
            u64::MAX
        } else {
            (1u64 << lane) - 1
        };
        (mask & lt_mask).count_ones()
    }

    pub fn icmp_i64_mask(a: u64, b: u64) -> u32 {
        let mut m = 0u32;
        if a == b {
            m |= 1 << 0;
        }
        if a != b {
            m |= 1 << 1;
        }
        if a > b {
            m |= 1 << 2;
        }
        if a >= b {
            m |= 1 << 3;
        }
        if a < b {
            m |= 1 << 4;
        }
        if a <= b {
            m |= 1 << 5;
        }
        if (a as i64) > (b as i64) {
            m |= 1 << 6;
        }
        if (a as i64) >= (b as i64) {
            m |= 1 << 7;
        }
        if (a as i64) < (b as i64) {
            m |= 1 << 8;
        }
        if (a as i64) <= (b as i64) {
            m |= 1 << 9;
        }
        m
    }
}

// ---------------------------------------------------------------------------
// Helper to load/store rawBuffer i32 words in synthetic shaders
// ---------------------------------------------------------------------------

struct RawIo {
    ch_fn: usize,
    ld32_fn: usize,
    st32_fn: usize,
    tid_fn: usize,
    c_ch: usize,
    c_ld: usize,
    c_st: usize,
    c_tid: usize,
    c_1_i8: usize,
    c_0: usize,
    c_4: usize,
    c_undef: usize,
}

impl RawIo {
    fn emit_preamble(&self, b: &mut BodyBuilder) -> (usize, usize) {
        let h = b.call_val(
            self.ch_fn,
            &[self.c_ch, self.c_1_i8, self.c_0, self.c_0, self.c_0],
        );
        let tid = b.call_val(self.tid_fn, &[self.c_tid, self.c_0]);
        (h, tid)
    }

    fn load_u32(&self, b: &mut BodyBuilder, h: usize, byte_off: usize) -> usize {
        let rr = b.call_val(
            self.ld32_fn,
            &[self.c_ld, h, byte_off, self.c_undef, self.c_1_i8, self.c_4],
        );
        b.extractvalue(rr, 0)
    }

    fn store_u32(&self, b: &mut BodyBuilder, h: usize, byte_off: usize, val: usize) {
        b.call_void(
            self.st32_fn,
            &[
                self.c_st,
                h,
                byte_off,
                self.c_undef,
                val,
                self.c_undef,
                self.c_undef,
                self.c_undef,
                self.c_1_i8,
                self.c_4,
            ],
        );
    }
}

// ---------------------------------------------------------------------------
// Suite 1: Standard dx.op.* + llvm.copysign.f32 (dxil_ops)
// ---------------------------------------------------------------------------

const STD_IN_STRIDE: usize = 6; // [u32_val, bfe_width, bfe_offset, f32_mag, f32_sgn, h_raw]
const STD_OUT_STRIDE: usize = 8; // [countbits, firstbitLo, firstbitHi, ibfe, ubfe, f32_to_f16, f16_to_f32, copysign]
const STD_OUT_BASE_DWORDS: usize = LANES * STD_IN_STRIDE;

fn std_ops_inputs() -> Vec<u32> {
    let u32_vals: &[u32] = &[
        0,
        1,
        2,
        3,
        0x8000_0000,
        0x4000_0000,
        0x8000_0001,
        0x5555_5555,
        0xAAAA_AAAA,
        0x0F0F_0F0F,
        0xF0F0_F0F0,
        0xFFFF_FFFF,
        0x7FFF_FFFF,
        0x0001_0000,
        0xFFFF_0000,
        0x0000_FFFF,
    ];
    let bfe_cases: &[(u32, u32, u32)] = &[
        (0, 0, 0xFFFF_FFFF),
        (0, 15, 0xABCD_EF12),
        (32, 0, 0xFFFF_FFFF),
        (32, 8, 0x1234_5678),
        (1, 0, 0x0000_0001),
        (1, 31, 0x8000_0000),
        (1, 31, 0x7FFF_FFFF),
        (4, 4, 0x0000_00F0),
        (4, 4, 0x0000_0070),
        (8, 24, 0xFF00_0000),
        (8, 24, 0x7F00_0000),
        (16, 20, 0x89AB_CDEF),
        (16, 20, 0x79AB_CDEF),
        (31, 1, 0xFFFF_FFFE),
        (31, 31, 0x8000_0000),
        (33, 33, 0xFFFF_FFFF),
    ];
    let f32_vals: &[u32] = &[
        0x0000_0000,             // +0.0
        0x8000_0000,             // -0.0
        1.0f32.to_bits(),        // 1.0
        (-1.0f32).to_bits(),     // -1.0
        1.5f32.to_bits(),        // 1.5
        (-2.25f32).to_bits(),    // -2.25
        3.1415927f32.to_bits(),  // pi (RTNE rounding test)
        65504.0f32.to_bits(),    // max normal f16
        (-65504.0f32).to_bits(), // -max normal f16
        65536.0f32.to_bits(),    // overflow -> +Inf
        (-65536.0f32).to_bits(), // overflow -> -Inf
        0x7F80_0000,             // +Inf
        0xFF80_0000,             // -Inf
        0x7FC0_0000,             // qNaN
        0xFFC0_0001,             // -qNaN
        0x7F80_0001,             // sNaN
        0x3380_0000,             // smallest f16 subnormal (2^-24)
        0x387F_C000,             // largest f16 subnormal
        0x3880_0000,             // smallest f16 normal (2^-14)
        0x2E80_0000,             // tiny positive underflow -> +0.0
        0xAE80_0000,             // tiny negative underflow -> -0.0
    ];
    let sgn_vals: &[u32] = &[
        0x8000_0000, // -0.0
        0x0000_0000, // +0.0
        0xBF80_0000, // -1.0
        0x3F80_0000, // +1.0
        0xFF80_0000, // -Inf
        0x7F80_0000, // +Inf
    ];
    let h_vals: &[u32] = &[
        0x0000,      // +0.0
        0x8000,      // -0.0
        0x0001,      // min subnormal
        0x03FF,      // max subnormal
        0x8001,      // -min subnormal
        0x0400,      // min normal
        0x3C00,      // 1.0
        0xBC00,      // -1.0
        0x7BFF,      // 65504.0
        0xFBFF,      // -65504.0
        0x7C00,      // +Inf
        0xFC00,      // -Inf
        0x7E00,      // qNaN
        0xFE00,      // -qNaN
        0x7C01,      // sNaN
        0xDEAD_3C00, // upper-16 garbage with 1.0
        0xBEEF_8000, // upper-16 garbage with -0.0
    ];

    let mut data = vec![0u32; LANES * (STD_IN_STRIDE + STD_OUT_STRIDE)];
    for tid in 0..LANES {
        let base = tid * STD_IN_STRIDE;
        let bfe = bfe_cases[tid % bfe_cases.len()];
        let uval = if tid < u32_vals.len() {
            u32_vals[tid]
        } else if tid < 32 {
            bfe.2
        } else {
            1u32 << (tid & 31)
        };
        data[base] = uval;
        data[base + 1] = bfe.0;
        data[base + 2] = bfe.1;
        data[base + 3] = f32_vals[tid % f32_vals.len()];
        data[base + 4] = sgn_vals[tid % sgn_vals.len()];
        data[base + 5] = h_vals[tid % h_vals.len()];
    }
    data
}

fn build_std_ops_dxbc() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i8_ty = m.ty_i8();
    let i32_ty = m.ty_i32();
    let f32_ty = m.ty_f32();
    let handle_ty = m.ty_opaque();
    let rr_i32 = m.ty_struct(vec![i32_ty, i32_ty, i32_ty, i32_ty, i32_ty]);

    let main_ty = m.ty_fn(void_ty, &[]);
    let ch_ty = m.ty_fn(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
    let tid_ty = m.ty_fn(i32_ty, &[i32_ty]);
    let ld_ty = m.ty_fn(rr_i32, &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty]);
    let st_ty = m.ty_fn(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty, i32_ty,
        ],
    );
    let u1_ty = m.ty_fn(i32_ty, &[i32_ty, i32_ty]);
    let bfe_ty = m.ty_fn(i32_ty, &[i32_ty, i32_ty, i32_ty, i32_ty]);
    let f2h_ty = m.ty_fn(i32_ty, &[i32_ty, f32_ty]);
    let h2f_ty = m.ty_fn(f32_ty, &[i32_ty, i32_ty]);
    let cs_ty = m.ty_fn(f32_ty, &[f32_ty, f32_ty]);

    let fn_ch = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
    let fn_tid = m.add_function(tid_ty, true, Some("dx.op.flattenedThreadIdInGroup"));
    let fn_ld = m.add_function(ld_ty, true, Some("dx.op.rawBufferLoad.i32"));
    let fn_st = m.add_function(st_ty, true, Some("dx.op.rawBufferStore.i32"));
    let fn_cnt = m.add_function(u1_ty, true, Some("dx.op.countbits.i32"));
    let fn_flo = m.add_function(u1_ty, true, Some("dx.op.firstbitLo.i32"));
    let fn_fhi = m.add_function(u1_ty, true, Some("dx.op.firstbitHi.i32"));
    let fn_ibfe = m.add_function(bfe_ty, true, Some("dx.op.ibfe.i32"));
    let fn_ubfe = m.add_function(bfe_ty, true, Some("dx.op.ubfe.i32"));
    let fn_f2h = m.add_function(f2h_ty, true, Some("dx.op.legacyF32ToF16"));
    let fn_h2f = m.add_function(h2f_ty, true, Some("dx.op.legacyF16ToF32"));
    let fn_cs = m.add_function(cs_ty, true, Some("llvm.copysign.f32"));
    let main = m.add_function(main_ty, false, Some("main"));

    let c_ch = m.add_const_int(i32_ty, i64::from(DXOP_CREATE_HANDLE));
    let c_tid = m.add_const_int(i32_ty, i64::from(DXOP_FLATTENED_THREAD_ID_IN_GROUP));
    let c_ld = m.add_const_int(i32_ty, i64::from(DXOP_RAW_BUFFER_LOAD));
    let c_st = m.add_const_int(i32_ty, i64::from(DXOP_RAW_BUFFER_STORE));
    let c_cnt = m.add_const_int(i32_ty, i64::from(DXOP_COUNTBITS));
    let c_flo = m.add_const_int(i32_ty, i64::from(DXOP_FIRSTBIT_LO));
    let c_fhi = m.add_const_int(i32_ty, i64::from(DXOP_FIRSTBIT_HI));
    let c_ibfe = m.add_const_int(i32_ty, i64::from(DXOP_IBFE));
    let c_ubfe = m.add_const_int(i32_ty, i64::from(DXOP_UBFE));
    let c_f2h = m.add_const_int(i32_ty, i64::from(DXOP_LEGACY_F32_TO_F16));
    let c_h2f = m.add_const_int(i32_ty, i64::from(DXOP_LEGACY_F16_TO_F32));
    let c_1_i8 = m.add_const_int(i8_ty, 1);
    let c_0 = m.add_const_int(i32_ty, 0);
    let c_4 = m.add_const_int(i32_ty, 4);
    let c_in_stride_b = m.add_const_int(i32_ty, (STD_IN_STRIDE * 4) as i64);
    let c_out_stride_b = m.add_const_int(i32_ty, (STD_OUT_STRIDE * 4) as i64);
    let c_out_base_b = m.add_const_int(i32_ty, (STD_OUT_BASE_DWORDS * 4) as i64);
    let c_undef = m.add_const_undef(i32_ty);

    let offs: Vec<usize> = (0..8)
        .map(|k| m.add_const_int(i32_ty, (k * 4) as i64))
        .collect();

    m.set_entry_metadata(i32_ty, main.val_id, [LANES as u32, 1, 1]);
    m.set_resources_metadata(i32_ty, handle_ty, false);

    let io = RawIo {
        ch_fn: fn_ch.val_id,
        ld32_fn: fn_ld.val_id,
        st32_fn: fn_st.val_id,
        tid_fn: fn_tid.val_id,
        c_ch,
        c_ld,
        c_st,
        c_tid,
        c_1_i8,
        c_0,
        c_4,
        c_undef,
    };

    let mut b = m.begin_body(1);
    let (h, tid) = io.emit_preamble(&mut b);
    let in_base = b.binop(tid, c_in_stride_b, BINOP_MUL);
    let out_rel = b.binop(tid, c_out_stride_b, BINOP_MUL);
    let out_base = b.binop(out_rel, c_out_base_b, BINOP_ADD);

    let uval = io.load_u32(&mut b, h, in_base);
    let bfe_w_off = b.binop(in_base, offs[1], BINOP_ADD);
    let bfe_w = io.load_u32(&mut b, h, bfe_w_off);
    let bfe_o_off = b.binop(in_base, offs[2], BINOP_ADD);
    let bfe_o = io.load_u32(&mut b, h, bfe_o_off);
    let mag_off = b.binop(in_base, offs[3], BINOP_ADD);
    let mag_i = io.load_u32(&mut b, h, mag_off);
    let sgn_off = b.binop(in_base, offs[4], BINOP_ADD);
    let sgn_i = io.load_u32(&mut b, h, sgn_off);
    let h_off = b.binop(in_base, offs[5], BINOP_ADD);
    let h_raw = io.load_u32(&mut b, h, h_off);

    let mag_f = b.cast(mag_i, f32_ty, CAST_BITCAST);
    let sgn_f = b.cast(sgn_i, f32_ty, CAST_BITCAST);

    let r_cnt = b.call_val(fn_cnt.val_id, &[c_cnt, uval]);
    let r_flo = b.call_val(fn_flo.val_id, &[c_flo, uval]);
    let r_fhi = b.call_val(fn_fhi.val_id, &[c_fhi, uval]);
    let r_ibfe = b.call_val(fn_ibfe.val_id, &[c_ibfe, bfe_w, bfe_o, uval]);
    let r_ubfe = b.call_val(fn_ubfe.val_id, &[c_ubfe, bfe_w, bfe_o, uval]);
    let r_f2h = b.call_val(fn_f2h.val_id, &[c_f2h, mag_f]);
    let r_h2f = b.call_val(fn_h2f.val_id, &[c_h2f, h_raw]);
    let r_h2f_i = b.cast(r_h2f, i32_ty, CAST_BITCAST);
    let r_cs = b.call_val(fn_cs.val_id, &[mag_f, sgn_f]);
    let r_cs_i = b.cast(r_cs, i32_ty, CAST_BITCAST);

    let outs = [r_cnt, r_flo, r_fhi, r_ibfe, r_ubfe, r_f2h, r_h2f_i, r_cs_i];
    for (k, &val) in outs.iter().enumerate() {
        let addr = if k == 0 {
            out_base
        } else {
            b.binop(out_base, offs[k], BINOP_ADD)
        };
        io.store_u32(&mut b, h, addr, val);
    }
    b.ret_void();
    m.attach(main, b);
    m.finish_compute()
}

// ---------------------------------------------------------------------------
// Suite 2: Console ALU / packed-F16 / bit ops (dxil_console_alu)
// ---------------------------------------------------------------------------

// Input layout per lane (16 dwords):
// [0..2]  mask64 (lo, hi)
// [2]     bfi_mask
// [3]     bfi_src1
// [4]     bfi_src2
// [5..8]  f32 a, b, c
// [8..11] u32 a, b, c
// [11]    align_sel
// [12]    pk_lhs (lo16 | hi16<<16)
// [13]    pk_rhs (lo16 | hi16<<16)
// [14]    align_hi
// [15]    align_lo
const ALU_IN_STRIDE: usize = 16;
// Output layout per lane (16 dwords):
// [0] cndmask, [1] bfi, [2] min3_f32, [3] max3_f32, [4] med3_f32,
// [5] min3_u32, [6] max3_u32, [7] med3_u32, [8] alignbyte,
// [9] pk_max_lo_f16, [10] pk_max_hi_f16, [11] pk_min_lo_f16, [12] pk_min_hi_f16,
// [13] bcnt1_u64, [14] reserved, [15] reserved
const ALU_OUT_STRIDE: usize = 16;
const ALU_OUT_BASE_DWORDS: usize = LANES * ALU_IN_STRIDE;

fn console_alu_inputs() -> Vec<u32> {
    let masks: &[u64] = &[
        0x0000_0000_0000_0000,
        0xFFFF_FFFF_FFFF_FFFF,
        0x5555_5555_AAAA_AAAA,
        0xAAAA_AAAA_5555_5555,
        0x0000_0000_FFFF_FFFF,
        0xFFFF_FFFF_0000_0000,
        0x0000_0001_0000_0000,
        0x8000_0000_0000_0001,
    ];
    let f_triples: &[(u32, u32, u32)] = &[
        (0x0000_0000, 0x8000_0000, 1.0f32.to_bits()),
        (0x8000_0000, 0x0000_0000, (-1.0f32).to_bits()),
        ((-2.5f32).to_bits(), 0.5f32.to_bits(), 1.0f32.to_bits()),
        (1.0f32.to_bits(), (-2.5f32).to_bits(), 0.5f32.to_bits()),
        (0.5f32.to_bits(), 1.0f32.to_bits(), (-2.5f32).to_bits()),
        (0x7F80_0000, 0xFF80_0000, 0.0f32.to_bits()),
        (2.0f32.to_bits(), 2.0f32.to_bits(), 2.0f32.to_bits()),
        (0x7FC0_0000, 1.0f32.to_bits(), (-3.0f32).to_bits()), // NaN in a
        (1.0f32.to_bits(), 0x7FC0_0000, (-3.0f32).to_bits()), // NaN in b
        (1.0f32.to_bits(), (-3.0f32).to_bits(), 0x7FC0_0000), // NaN in c
        (0x7FC0_0000, 0xFFC0_0001, 5.0f32.to_bits()),         // two NaNs
        (0x7FC0_0000, 0xFFC0_0001, 0x7F80_0001),              // all NaNs
    ];
    let u_triples: &[(u32, u32, u32)] = &[
        (0, 1, 0xFFFF_FFFF),
        (0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF),
        (0xFFFF_FFFF, 0x8000_0000, 0x7FFF_FFFF),
        (0x8000_0000, 0x7FFF_FFFF, 0xFFFF_FFFF),
        (42, 42, 42),
        (42, 42, 100),
        (0, 0, 0xFFFF_FFFE),
        (0xDEAD_BEEF, 0xCAFE_BABE, 0x0123_4567),
    ];
    let align_sels: &[u32] = &[0, 1, 2, 3, 4, 5, 7, 8, 31, 0xFFFF_FFFC, 0xFFFF_FFFF];
    let pk_pairs: &[(u16, u16, u16, u16)] = &[
        (0x0000, 0x8000, 0x8000, 0x0000), // +0/-0 vs -0/+0
        (0x0001, 0x03FF, 0x0000, 0x0400), // subnormals vs 0/min_norm
        (0x3C00, 0xBC00, 0x4000, 0xC000), // 1/-1 vs 2/-2
        (0x7BFF, 0xFBFF, 0x7C00, 0xFC00), // max_norm vs +-Inf
        (0x7E00, 0x3C00, 0xC200, 0x7E00), // NaN in lo / NaN in hi
        (0x7E00, 0xFE00, 0x7C01, 0xFFFF), // both NaN
        (0x8001, 0x0001, 0x0001, 0x8001), // +-min_subnormal
    ];
    let bfi_masks: &[u32] = &[
        0x0000_0000,
        0xFFFF_FFFF,
        0x5555_5555,
        0xAAAA_AAAA,
        0x00FF_0F0F,
        0x8000_0001,
    ];

    let mut data = vec![0u32; LANES * (ALU_IN_STRIDE + ALU_OUT_STRIDE)];
    for tid in 0..LANES {
        let b = tid * ALU_IN_STRIDE;
        let m64 = masks[tid % masks.len()];
        let ft = f_triples[tid % f_triples.len()];
        let ut = u_triples[tid % u_triples.len()];
        let pk = pk_pairs[tid % pk_pairs.len()];
        data[b] = m64 as u32;
        data[b + 1] = (m64 >> 32) as u32;
        data[b + 2] = bfi_masks[tid % bfi_masks.len()];
        data[b + 3] = 0xABCD_1234u32.rotate_left(tid as u32);
        data[b + 4] = 0x5555_AAAAu32.rotate_right(tid as u32);
        data[b + 5] = ft.0;
        data[b + 6] = ft.1;
        data[b + 7] = ft.2;
        data[b + 8] = ut.0;
        data[b + 9] = ut.1;
        data[b + 10] = ut.2;
        data[b + 11] = align_sels[tid % align_sels.len()];
        data[b + 12] = u32::from(pk.0) | (u32::from(pk.1) << 16);
        data[b + 13] = u32::from(pk.2) | (u32::from(pk.3) << 16);
        data[b + 14] = 0x1122_3344u32 ^ (tid as u32 * 0x0102_0304);
        data[b + 15] = 0x5566_7788u32 ^ (tid as u32 * 0x0403_0201);
    }
    data
}

fn build_console_alu_dxbc() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i8_ty = m.ty_i8();
    let half_ty = m.ty_half();
    let i32_ty = m.ty_i32();
    let f32_ty = m.ty_f32();
    let handle_ty = m.ty_opaque();
    let i32_pair = m.ty_struct(vec![i32_ty, i32_ty]);
    let half_pair = m.ty_struct(vec![half_ty, half_ty]);
    let rr_i32 = m.ty_struct(vec![i32_ty, i32_ty, i32_ty, i32_ty, i32_ty]);
    let rr_f16 = m.ty_struct(vec![half_ty, half_ty, half_ty, half_ty, i32_ty]);

    let main_ty = m.ty_fn(void_ty, &[]);
    let ch_ty = m.ty_fn(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
    let tid_ty = m.ty_fn(i32_ty, &[i32_ty]);
    let ld32_ty = m.ty_fn(rr_i32, &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty]);
    let ldf16_ty = m.ty_fn(rr_f16, &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty]);
    let st32_ty = m.ty_fn(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty, i32_ty,
        ],
    );
    let stf16_ty = m.ty_fn(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, half_ty, half_ty, half_ty, half_ty, i8_ty, i32_ty,
        ],
    );

    let cnd_ty = m.ty_fn(i32_ty, &[i32_ty, i32_pair, i32_pair]);
    let bfi_ty = m.ty_fn(i32_ty, &[i32_ty, i32_ty, i32_ty, i32_ty]);
    let f3_ty = m.ty_fn(f32_ty, &[i32_ty, f32_ty, f32_ty, f32_ty]);
    let u3_ty = m.ty_fn(i32_ty, &[i32_ty, i32_ty, i32_ty, i32_ty]);
    let pk_ty = m.ty_fn(half_pair, &[i32_ty, half_pair, half_pair]);
    let bcnt_ty = m.ty_fn(i32_ty, &[i32_ty, i32_pair]);

    let fn_ch = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
    let fn_tid = m.add_function(tid_ty, true, Some("dx.op.flattenedThreadIdInGroup"));
    let fn_ld32 = m.add_function(ld32_ty, true, Some("dx.op.rawBufferLoad.i32"));
    let fn_ldf16 = m.add_function(ldf16_ty, true, Some("dx.op.rawBufferLoad.f16"));
    let fn_st32 = m.add_function(st32_ty, true, Some("dx.op.rawBufferStore.i32"));
    let fn_stf16 = m.add_function(stf16_ty, true, Some("dx.op.rawBufferStore.f16"));

    let fn_cnd = m.add_function(cnd_ty, true, Some("xbox.V_CNDMASK_B32"));
    let fn_bfi = m.add_function(bfi_ty, true, Some("xbox.BFI"));
    let fn_min3f = m.add_function(f3_ty, true, Some("xbox.Min3_F32"));
    let fn_max3f = m.add_function(f3_ty, true, Some("xbox.Max3_F32"));
    let fn_med3f = m.add_function(f3_ty, true, Some("xbox.Med3_F32"));
    let fn_min3u = m.add_function(u3_ty, true, Some("xbox.Min3_U32"));
    let fn_max3u = m.add_function(u3_ty, true, Some("xbox.Max3_U32"));
    let fn_med3u = m.add_function(u3_ty, true, Some("xbox.Med3_U32"));
    let fn_align = m.add_function(bfi_ty, true, Some("xbox.V_ALIGNBYTE_B32"));
    let fn_pkmax = m.add_function(pk_ty, true, Some("xbox.V_PK_MAX_F16"));
    let fn_pkmin = m.add_function(pk_ty, true, Some("xbox.V_PK_MIN_F16"));
    let fn_bcnt = m.add_function(bcnt_ty, true, Some("xbox.S_BCNT1_U64"));
    let main = m.add_function(main_ty, false, Some("main"));

    let c_ch = m.add_const_int(i32_ty, i64::from(DXOP_CREATE_HANDLE));
    let c_tid = m.add_const_int(i32_ty, i64::from(DXOP_FLATTENED_THREAD_ID_IN_GROUP));
    let c_ld = m.add_const_int(i32_ty, i64::from(DXOP_RAW_BUFFER_LOAD));
    let c_st = m.add_const_int(i32_ty, i64::from(DXOP_RAW_BUFFER_STORE));
    let c_1_i8 = m.add_const_int(i8_ty, 1);
    let c_3_i8 = m.add_const_int(i8_ty, 3);
    let c_0 = m.add_const_int(i32_ty, 0);
    let c_2 = m.add_const_int(i32_ty, 2);
    let c_4 = m.add_const_int(i32_ty, 4);
    let c_in_stride_b = m.add_const_int(i32_ty, (ALU_IN_STRIDE * 4) as i64);
    let c_out_stride_b = m.add_const_int(i32_ty, (ALU_OUT_STRIDE * 4) as i64);
    let c_out_base_b = m.add_const_int(i32_ty, (ALU_OUT_BASE_DWORDS * 4) as i64);
    let c_undef = m.add_const_undef(i32_ty);
    let c_undef_h = m.add_const_undef(half_ty);
    let c_undef_pair = m.add_const_undef(i32_pair);
    let c_undef_hp = m.add_const_undef(half_pair);
    let c_false_val = m.add_const_int(i32_ty, 0x1111_2222);
    let c_true_val = m.add_const_int(i32_ty, 0x3333_4444u32 as i64);
    let c_tag = m.add_const_int(i32_ty, 1);

    let offs: Vec<usize> = (0..16)
        .map(|k| m.add_const_int(i32_ty, (k * 4) as i64))
        .collect();

    m.set_entry_metadata(i32_ty, main.val_id, [LANES as u32, 1, 1]);
    m.set_resources_metadata(i32_ty, handle_ty, false);

    let io = RawIo {
        ch_fn: fn_ch.val_id,
        ld32_fn: fn_ld32.val_id,
        st32_fn: fn_st32.val_id,
        tid_fn: fn_tid.val_id,
        c_ch,
        c_ld,
        c_st,
        c_tid,
        c_1_i8,
        c_0,
        c_4,
        c_undef,
    };

    let mut b = m.begin_body(1);
    let (h, tid) = io.emit_preamble(&mut b);
    let in_base = b.binop(tid, c_in_stride_b, BINOP_MUL);
    let out_rel = b.binop(tid, c_out_stride_b, BINOP_MUL);
    let out_base = b.binop(out_rel, c_out_base_b, BINOP_ADD);

    let ld = |b: &mut BodyBuilder, k: usize| -> usize {
        let addr = if k == 0 {
            in_base
        } else {
            b.binop(in_base, offs[k], BINOP_ADD)
        };
        io.load_u32(b, h, addr)
    };

    let m_lo = ld(&mut b, 0);
    let m_hi = ld(&mut b, 1);
    let bfi_m = ld(&mut b, 2);
    let bfi_1 = ld(&mut b, 3);
    let bfi_2 = ld(&mut b, 4);
    let fa_i = ld(&mut b, 5);
    let fb_i = ld(&mut b, 6);
    let fc_i = ld(&mut b, 7);
    let ua = ld(&mut b, 8);
    let ub = ld(&mut b, 9);
    let uc = ld(&mut b, 10);
    let align_sel = ld(&mut b, 11);
    let align_hi = ld(&mut b, 14);
    let align_lo = ld(&mut b, 15);

    let fa = b.cast(fa_i, f32_ty, CAST_BITCAST);
    let fb = b.cast(fb_i, f32_ty, CAST_BITCAST);
    let fc = b.cast(fc_i, f32_ty, CAST_BITCAST);

    // Build { mask_lo, mask_hi } and { false_val, true_val }.
    let mask_p0 = b.insertvalue(c_undef_pair, m_lo, 0);
    let mask_pair = b.insertvalue(mask_p0, m_hi, 1);
    let src_p0 = b.insertvalue(c_undef_pair, c_false_val, 0);
    let src_pair = b.insertvalue(src_p0, c_true_val, 1);

    let r_cnd = b.call_val(fn_cnd.val_id, &[c_tag, mask_pair, src_pair]);
    let r_bfi = b.call_val(fn_bfi.val_id, &[c_tag, bfi_m, bfi_1, bfi_2]);
    let r_min3f = b.call_val(fn_min3f.val_id, &[c_tag, fa, fb, fc]);
    let r_max3f = b.call_val(fn_max3f.val_id, &[c_tag, fa, fb, fc]);
    let r_med3f = b.call_val(fn_med3f.val_id, &[c_tag, fa, fb, fc]);
    let r_min3f_i = b.cast(r_min3f, i32_ty, CAST_BITCAST);
    let r_max3f_i = b.cast(r_max3f, i32_ty, CAST_BITCAST);
    let r_med3f_i = b.cast(r_med3f, i32_ty, CAST_BITCAST);
    let r_min3u = b.call_val(fn_min3u.val_id, &[c_tag, ua, ub, uc]);
    let r_max3u = b.call_val(fn_max3u.val_id, &[c_tag, ua, ub, uc]);
    let r_med3u = b.call_val(fn_med3u.val_id, &[c_tag, ua, ub, uc]);
    let r_align = b.call_val(fn_align.val_id, &[c_tag, align_hi, align_lo, align_sel]);
    let r_bcnt = b.call_val(fn_bcnt.val_id, &[c_tag, mask_pair]);

    // Load dynamic { half, half } pairs via rawBufferLoad.f16 (mask 0x3, align 2).
    let pk_lhs_off = b.binop(in_base, offs[12], BINOP_ADD);
    let pk_rhs_off = b.binop(in_base, offs[13], BINOP_ADD);
    let pk_lhs_rr = b.call_val(
        fn_ldf16.val_id,
        &[c_ld, h, pk_lhs_off, c_undef, c_3_i8, c_2],
    );
    let pk_rhs_rr = b.call_val(
        fn_ldf16.val_id,
        &[c_ld, h, pk_rhs_off, c_undef, c_3_i8, c_2],
    );
    let lh0 = b.extractvalue(pk_lhs_rr, 0);
    let lh1 = b.extractvalue(pk_lhs_rr, 1);
    let rh0 = b.extractvalue(pk_rhs_rr, 0);
    let rh1 = b.extractvalue(pk_rhs_rr, 1);

    let lp0 = b.insertvalue(c_undef_hp, lh0, 0);
    let lpair = b.insertvalue(lp0, lh1, 1);
    let rp0 = b.insertvalue(c_undef_hp, rh0, 0);
    let rpair = b.insertvalue(rp0, rh1, 1);

    let pkmax = b.call_val(fn_pkmax.val_id, &[c_tag, lpair, rpair]);
    let pkmin = b.call_val(fn_pkmin.val_id, &[c_tag, lpair, rpair]);
    let pmax0 = b.extractvalue(pkmax, 0);
    let pmax1 = b.extractvalue(pkmax, 1);
    let pmin0 = b.extractvalue(pkmin, 0);
    let pmin1 = b.extractvalue(pkmin, 1);

    // Store outputs.
    let st = |b: &mut BodyBuilder, k: usize, val: usize| {
        let addr = if k == 0 {
            out_base
        } else {
            b.binop(out_base, offs[k], BINOP_ADD)
        };
        io.store_u32(b, h, addr, val);
    };
    st(&mut b, 0, r_cnd);
    st(&mut b, 1, r_bfi);
    st(&mut b, 2, r_min3f_i);
    st(&mut b, 3, r_max3f_i);
    st(&mut b, 4, r_med3f_i);
    st(&mut b, 5, r_min3u);
    st(&mut b, 6, r_max3u);
    st(&mut b, 7, r_med3u);
    st(&mut b, 8, r_align);
    st(&mut b, 13, r_bcnt);

    // Store pk_max and pk_min f16 results via rawBufferStore.f16 (exact 16-bit half patterns!).
    let stf16 = |b: &mut BodyBuilder, k: usize, hv: usize| {
        let addr = b.binop(out_base, offs[k], BINOP_ADD);
        b.call_void(
            fn_stf16.val_id,
            &[
                c_st, h, addr, c_undef, hv, c_undef_h, c_undef_h, c_undef_h, c_1_i8, c_2,
            ],
        );
    };
    stf16(&mut b, 9, pmax0);
    stf16(&mut b, 10, pmax1);
    stf16(&mut b, 11, pmin0);
    stf16(&mut b, 12, pmin1);

    b.ret_void();
    m.attach(main, b);
    m.finish_compute()
}

// ---------------------------------------------------------------------------
// Suite 3: Emulated 64-bit integer arithmetic (dxil_i64)
// ---------------------------------------------------------------------------

// Input per lane (8 dwords): [a.lo, a.hi, b.lo, b.hi, shift, reg_idx, reserved, reserved]
const I64_IN_STRIDE: usize = 8;
// Output per lane (32 dwords):
// [0..2]   add
// [2..4]   sub
// [4..6]   mul
// [6..8]   shl
// [8..10]  lshr
// [10..12] ashr
// [12..14] and
// [14..16] or
// [16..18] xor
// [18]     icmp 10-predicate bitmask
// [19..21] iMin
// [21..23] iMax
// [23..25] uMin
// [25..27] uMax
// [27]     firstbitHi.i64
// [28..30] select/phi result (select (a <s b) ? add : sub; phi even->add odd->sub)
//          Wait: let's store select in [28..30] and phi xor cbv in [30..32]!
// [30..32] (phi_i64 ^ cb0[reg_idx].0) ^ cb0[reg_idx].1
const I64_OUT_STRIDE: usize = 32;
const I64_OUT_BASE_DWORDS: usize = LANES * I64_IN_STRIDE;

fn i64_ops_inputs() -> (Vec<u32>, Vec<u32>) {
    let pairs: &[(u64, u64)] = &[
        (0x0000_0000_FFFF_FFFF, 1),                     // low-word carry
        (0xFFFF_FFFF_FFFF_FFFF, 1),                     // full wraparound
        (0, 1),                                         // low-word borrow
        (0x0000_0001_0000_0000, 1),                     // hi->lo borrow
        (0xFFFF_FFFF, 0xFFFF_FFFF),                     // mul max u32*u32
        (0x0000_0001_FFFF_FFFF, 0x0000_0001_FFFF_FFFF), // cross-term carry
        (0x8000_0000_0000_0000, u64::MAX),              // i64::MIN * -1 / add / cmp
        (0x7FFF_FFFF_FFFF_FFFF, 1),                     // i64::MAX + 1
        (0x8000_0000_0000_0000, 0x7FFF_FFFF_FFFF_FFFF), // opposite signed/unsigned hi
        (0xFFFF_FFFF_0000_0001, 0xFFFF_FFFF_FFFF_FFFF), // equal hi, diff lo
        (0x1234_5678_9ABC_DEF0, 0xFEDC_BA98_7654_3210), // arbitrary mixed
        (0x0000_0000_0000_0000, 0x0000_0000_0000_0000), // zero tie
        (0x8000_0000_0000_0001, 0x0000_0000_0000_0000), // negative ashr
        (0x0000_0000_8000_0000, 0x0000_0000_8000_0000), // 1<<31
        (0x0000_0001_0000_0000, 0x0000_0001_0000_0000), // 1<<32
        (0x8000_0000_0000_0000, 0x8000_0000_0000_0000), // 1<<63 tie
    ];
    let shifts: &[u32] = &[0, 1, 7, 15, 31, 32, 33, 48, 62, 63];

    let mut uav = vec![0u32; LANES * (I64_IN_STRIDE + I64_OUT_STRIDE)];
    for tid in 0..LANES {
        let b = tid * I64_IN_STRIDE;
        let (a, bv) = pairs[tid % pairs.len()];
        let sh = shifts[tid % shifts.len()];
        let reg_idx = (tid ^ 0x15) as u32;
        uav[b] = a as u32;
        uav[b + 1] = (a >> 32) as u32;
        uav[b + 2] = bv as u32;
        uav[b + 3] = (bv >> 32) as u32;
        uav[b + 4] = sh;
        uav[b + 5] = reg_idx;
    }

    // 64 rows of { i64, i64 } (4 dwords per row = 256 dwords = 1024 bytes).
    let mut cbv = vec![0u32; LANES * 4];
    for r in 0..LANES {
        let x0 = 0x1020_3040_5060_7080u64.wrapping_add((r as u64) * 0x0101_0001_0001_0003);
        let x1 = 0xF0E0_D0C0_B0A0_9080u64.wrapping_sub((r as u64) * 0x0002_0003_0005_0007);
        cbv[r * 4] = x0 as u32;
        cbv[r * 4 + 1] = (x0 >> 32) as u32;
        cbv[r * 4 + 2] = x1 as u32;
        cbv[r * 4 + 3] = (x1 >> 32) as u32;
    }
    (cbv, uav)
}

fn build_i64_ops_dxbc() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i1_ty = m.ty_i1();
    let i8_ty = m.ty_i8();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let handle_ty = m.ty_opaque();
    let rr_i32 = m.ty_struct(vec![i32_ty, i32_ty, i32_ty, i32_ty, i32_ty]);
    let rr_i64 = m.ty_struct(vec![i64_ty, i64_ty, i64_ty, i64_ty, i32_ty]);
    let cb_i64 = m.ty_struct(vec![i64_ty, i64_ty]);

    let main_ty = m.ty_fn(void_ty, &[]);
    let ch_ty = m.ty_fn(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
    let tid_ty = m.ty_fn(i32_ty, &[i32_ty]);
    let ld32_ty = m.ty_fn(rr_i32, &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty]);
    let ld64_ty = m.ty_fn(rr_i64, &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty]);
    let st64_ty = m.ty_fn(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i64_ty, i64_ty, i64_ty, i64_ty, i8_ty, i32_ty,
        ],
    );
    let st32_ty = m.ty_fn(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty, i32_ty,
        ],
    );
    let cb_ty = m.ty_fn(cb_i64, &[i32_ty, handle_ty, i32_ty]);
    let mm_ty = m.ty_fn(i64_ty, &[i32_ty, i64_ty, i64_ty]);
    let fb_ty = m.ty_fn(i32_ty, &[i32_ty, i64_ty]);

    let fn_ch = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
    let fn_tid = m.add_function(tid_ty, true, Some("dx.op.flattenedThreadIdInGroup"));
    let fn_ld32 = m.add_function(ld32_ty, true, Some("dx.op.rawBufferLoad.i32"));
    let fn_ld64 = m.add_function(ld64_ty, true, Some("dx.op.rawBufferLoad.i64"));
    let fn_st64 = m.add_function(st64_ty, true, Some("dx.op.rawBufferStore.i64"));
    let fn_st32 = m.add_function(st32_ty, true, Some("dx.op.rawBufferStore.i32"));
    let fn_cb = m.add_function(cb_ty, true, Some("dx.op.cbufferLoadLegacy.i64"));
    let fn_imin = m.add_function(mm_ty, true, Some("dx.op.iMin.i64"));
    let fn_imax = m.add_function(mm_ty, true, Some("dx.op.iMax.i64"));
    let fn_umin = m.add_function(mm_ty, true, Some("dx.op.uMin.i64"));
    let fn_umax = m.add_function(mm_ty, true, Some("dx.op.uMax.i64"));
    let fn_fbhi = m.add_function(fb_ty, true, Some("dx.op.firstbitHi.i64"));
    let main = m.add_function(main_ty, false, Some("main"));

    let c_ch = m.add_const_int(i32_ty, i64::from(DXOP_CREATE_HANDLE));
    let c_tid = m.add_const_int(i32_ty, i64::from(DXOP_FLATTENED_THREAD_ID_IN_GROUP));
    let c_ld = m.add_const_int(i32_ty, i64::from(DXOP_RAW_BUFFER_LOAD));
    let c_st = m.add_const_int(i32_ty, i64::from(DXOP_RAW_BUFFER_STORE));
    let c_cb = m.add_const_int(i32_ty, i64::from(DXOP_CBUFFER_LOAD_LEGACY));
    let c_imin = m.add_const_int(i32_ty, i64::from(DXOP_IMIN));
    let c_imax = m.add_const_int(i32_ty, i64::from(DXOP_IMAX));
    let c_umin = m.add_const_int(i32_ty, i64::from(DXOP_UMIN));
    let c_umax = m.add_const_int(i32_ty, i64::from(DXOP_UMAX));
    let c_fbhi = m.add_const_int(i32_ty, i64::from(DXOP_FIRSTBIT_HI));
    let c_uav_cls = m.add_const_int(i8_ty, 1);
    let c_cbv_cls = m.add_const_int(i8_ty, 2);
    let c_0 = m.add_const_int(i32_ty, 0);
    let c_1 = m.add_const_int(i32_ty, 1);
    let c_4 = m.add_const_int(i32_ty, 4);
    let c_8 = m.add_const_int(i32_ty, 8);
    let c_16 = m.add_const_int(i32_ty, 16);
    let c_20 = m.add_const_int(i32_ty, 20);
    let c_in_stride_b = m.add_const_int(i32_ty, (I64_IN_STRIDE * 4) as i64);
    let c_out_stride_b = m.add_const_int(i32_ty, (I64_OUT_STRIDE * 4) as i64);
    let c_out_base_b = m.add_const_int(i32_ty, (I64_OUT_BASE_DWORDS * 4) as i64);
    let c_undef32 = m.add_const_undef(i32_ty);
    let c_undef64 = m.add_const_undef(i64_ty);
    let bit_consts: Vec<usize> = (0..10).map(|k| m.add_const_int(i32_ty, 1 << k)).collect();
    let offs: Vec<usize> = (0..32)
        .map(|k| m.add_const_int(i32_ty, (k * 4) as i64))
        .collect();

    m.set_entry_metadata(i32_ty, main.val_id, [LANES as u32, 1, 1]);
    m.set_resources_metadata(i32_ty, handle_ty, true);

    // 4 blocks: entry(0), even(1), odd(2), merge(3) for i64 Phi differential test.
    let mut b = m.begin_body(4);
    let h_uav = b.call_val(fn_ch.val_id, &[c_ch, c_uav_cls, c_0, c_0, c_0]);
    let h_cbv = b.call_val(fn_ch.val_id, &[c_ch, c_cbv_cls, c_0, c_0, c_0]);
    let tid = b.call_val(fn_tid.val_id, &[c_tid]);

    let in_base = b.binop(tid, c_in_stride_b, BINOP_MUL);
    let out_rel = b.binop(tid, c_out_stride_b, BINOP_MUL);
    let out_base = b.binop(out_rel, c_out_base_b, BINOP_ADD);

    let a_rr = b.call_val(
        fn_ld64.val_id,
        &[c_ld, h_uav, in_base, c_undef32, c_uav_cls, c_4],
    );
    let a = b.extractvalue(a_rr, 0);
    let b_off = b.binop(in_base, c_8, BINOP_ADD);
    let b_rr = b.call_val(
        fn_ld64.val_id,
        &[c_ld, h_uav, b_off, c_undef32, c_uav_cls, c_4],
    );
    let bv = b.extractvalue(b_rr, 0);
    let sh_off = b.binop(in_base, c_16, BINOP_ADD);
    let sh_rr = b.call_val(
        fn_ld32.val_id,
        &[c_ld, h_uav, sh_off, c_undef32, c_uav_cls, c_4],
    );
    let sh32 = b.extractvalue(sh_rr, 0);
    let sh64 = b.cast(sh32, i64_ty, CAST_ZEXT);
    let reg_off = b.binop(in_base, c_20, BINOP_ADD);
    let reg_rr = b.call_val(
        fn_ld32.val_id,
        &[c_ld, h_uav, reg_off, c_undef32, c_uav_cls, c_4],
    );
    let reg_idx = b.extractvalue(reg_rr, 0);

    let r_add = b.binop(a, bv, BINOP_ADD);
    let r_sub = b.binop(a, bv, BINOP_SUB);
    let r_mul = b.binop(a, bv, BINOP_MUL);
    let r_shl = b.binop(a, sh64, BINOP_SHL);
    let r_lshr = b.binop(a, sh64, BINOP_LSHR);
    let r_ashr = b.binop(a, sh64, BINOP_ASHR);
    let r_and = b.binop(a, bv, BINOP_AND);
    let r_or = b.binop(a, bv, BINOP_OR);
    let r_xor = b.binop(a, bv, BINOP_XOR);

    let preds = [
        ICMP_EQ, ICMP_NE, ICMP_UGT, ICMP_UGE, ICMP_ULT, ICMP_ULE, ICMP_SGT, ICMP_SGE, ICMP_SLT,
        ICMP_SLE,
    ];
    let mut cmp_mask = c_0;
    let mut cond_slt = c_0;
    for (k, &pred) in preds.iter().enumerate() {
        let p = b.cmp(a, bv, pred);
        if pred == ICMP_SLT {
            cond_slt = p;
        }
        let bit = b.select(bit_consts[k], c_0, p);
        cmp_mask = b.binop(cmp_mask, bit, BINOP_OR);
    }

    let r_imin = b.call_val(fn_imin.val_id, &[c_imin, a, bv]);
    let r_imax = b.call_val(fn_imax.val_id, &[c_imax, a, bv]);
    let r_umin = b.call_val(fn_umin.val_id, &[c_umin, a, bv]);
    let r_umax = b.call_val(fn_umax.val_id, &[c_umax, a, bv]);
    let r_fbhi = b.call_val(fn_fbhi.val_id, &[c_fbhi, a]);
    let r_sel = b.select(r_add, r_sub, cond_slt);

    // Dynamic CbvSource::Buffer.i64 load!
    let cb_row = b.call_val(fn_cb.val_id, &[c_cb, h_cbv, reg_idx]);
    let cb0 = b.extractvalue(cb_row, 0);
    let cb1 = b.extractvalue(cb_row, 1);

    let tid_bit = b.binop(tid, c_1, BINOP_AND);
    let is_odd = b.cmp(tid_bit, c_0, ICMP_NE);
    b.br_cond(2, 1, is_odd);

    // BB 1 (even): pass r_add
    b.br(3);
    // BB 2 (odd): pass r_sub
    b.br(3);
    // BB 3 (merge): phi of i64
    let phi_val = b.phi(i64_ty, &[(r_add, 1), (r_sub, 2)]);
    let _ = i1_ty;
    let phi_cb0 = b.binop(phi_val, cb0, BINOP_XOR);
    let phi_cb = b.binop(phi_cb0, cb1, BINOP_XOR);

    let st64 = |b: &mut BodyBuilder, k: usize, val: usize| {
        let addr = if k == 0 {
            out_base
        } else {
            b.binop(out_base, offs[k], BINOP_ADD)
        };
        b.call_void(
            fn_st64.val_id,
            &[
                c_st, h_uav, addr, c_undef32, val, c_undef64, c_undef64, c_undef64, c_uav_cls, c_4,
            ],
        );
    };
    let st32 = |b: &mut BodyBuilder, k: usize, val: usize| {
        let addr = b.binop(out_base, offs[k], BINOP_ADD);
        b.call_void(
            fn_st32.val_id,
            &[
                c_st, h_uav, addr, c_undef32, val, c_undef32, c_undef32, c_undef32, c_uav_cls, c_4,
            ],
        );
    };

    st64(&mut b, 0, r_add);
    st64(&mut b, 2, r_sub);
    st64(&mut b, 4, r_mul);
    st64(&mut b, 6, r_shl);
    st64(&mut b, 8, r_lshr);
    st64(&mut b, 10, r_ashr);
    st64(&mut b, 12, r_and);
    st64(&mut b, 14, r_or);
    st64(&mut b, 16, r_xor);
    st32(&mut b, 18, cmp_mask);
    st64(&mut b, 19, r_imin);
    st64(&mut b, 21, r_imax);
    st64(&mut b, 23, r_umin);
    st64(&mut b, 25, r_umax);
    st32(&mut b, 27, r_fbhi);
    st64(&mut b, 28, r_sel);
    st64(&mut b, 30, phi_cb);

    b.ret_void();
    m.attach(main, b);
    m.finish_compute()
}

// ---------------------------------------------------------------------------
// Suite 4: Wave / lane ops (dxil_console_alu + dxil_i64)
// ---------------------------------------------------------------------------

// Output per lane (32 dwords):
// [0]     sg_size
// [1]     GetLaneID
// [2]     LaneSwizzle XOR 1
// [3]     LaneSwizzle XOR 5
// [4]     LaneSwizzle BitMode (and=0x1C, or=0x02, xor=0x00)
// [5]     ReadLane.i32 dynamic (lane + 3) & 31
// [6]     MakeUniform.i32
// [7..9]  MakeUniform.i64
// [9..11] Ballot64 ((tid % 3 == 0) || lane == 31 || lane == 63)
// [11]    MBCNT64(all-ones)
// [12]    MBCNT64(0x5555_5555_AAAA_AAAA)
// [13]    MBCNT64(0xFFFF_0000_0000_0000)
// [14]    WaveMin_U32
// [15..17] waveActiveOp.i64 Sum
// [17..19] waveActiveOp.i64 iMin (sop=0)
// [19..21] waveActiveOp.i64 iMax (sop=0)
// [21..23] waveActiveOp.i64 uMin (sop=1)
// [23..25] waveActiveOp.i64 uMax (sop=1)
// [25..27] waveActiveBit.i64 And
// [27..29] waveActiveBit.i64 Or
// [29..31] waveActiveBit.i64 Xor
const WAVE_OUT_STRIDE: usize = 32;
// Input per lane (4 dwords): [wave_i64.lo, wave_i64.hi, wave_u32, ballot_pred]
const WAVE_IN_STRIDE: usize = 4;
const WAVE_OUT_BASE_DWORDS: usize = LANES * WAVE_IN_STRIDE;

fn wave_ops_inputs() -> Vec<u32> {
    let mut data = vec![0u32; LANES * (WAVE_IN_STRIDE + WAVE_OUT_STRIDE)];
    for tid in 0..LANES {
        let b = tid * WAVE_IN_STRIDE;
        // Crafted 64-bit values: trigger low-word carry in Sum and sign flip between signed/unsigned Min/Max!
        let lo = 0x4000_0000u32.wrapping_add((tid as u32).wrapping_mul(0x0501_0011));
        let hi = if tid == 5 || tid == 37 {
            0x8000_0000u32
        } else if tid == 11 || tid == 43 {
            0x7FFF_FFFFu32
        } else if tid == 17 || tid == 49 {
            0xFFFF_FFFFu32
        } else {
            (tid as u32) * 3
        };
        data[b] = lo;
        data[b + 1] = hi;
        data[b + 2] = match tid % 4 {
            0 => 0xFFFF_FFFF,
            1 => 0x8000_0000 + tid as u32,
            2 => 0x7FFF_FFFF - tid as u32,
            _ => 0x9000_0000 + tid as u32,
        };
        data[b + 3] = u32::from(tid % 3 == 0 || tid == 31 || tid == 63);
    }
    data
}

fn build_wave_ops_dxbc() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i8_ty = m.ty_i8();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let handle_ty = m.ty_opaque();
    let i32_pair = m.ty_struct(vec![i32_ty, i32_ty]);
    let rr_i32 = m.ty_struct(vec![i32_ty, i32_ty, i32_ty, i32_ty, i32_ty]);
    let rr_i64 = m.ty_struct(vec![i64_ty, i64_ty, i64_ty, i64_ty, i32_ty]);

    let main_ty = m.ty_fn(void_ty, &[]);
    let ch_ty = m.ty_fn(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
    let tid_ty = m.ty_fn(i32_ty, &[i32_ty]);
    let ld32_ty = m.ty_fn(rr_i32, &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty]);
    let ld64_ty = m.ty_fn(rr_i64, &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty]);
    let st32_ty = m.ty_fn(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty, i32_ty,
        ],
    );
    let st64_ty = m.ty_fn(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i64_ty, i64_ty, i64_ty, i64_ty, i8_ty, i32_ty,
        ],
    );
    let getlane_ty = m.ty_fn(i32_ty, &[i32_ty]);
    let i32_2_ty = m.ty_fn(i32_ty, &[i32_ty, i32_ty]);
    let i32_3_ty = m.ty_fn(i32_ty, &[i32_ty, i32_ty, i32_ty]);
    let mu64_ty = m.ty_fn(i64_ty, &[i32_ty, i64_ty]);
    let ballot_ty = m.ty_fn(i32_pair, &[i32_ty, i32_ty]);
    let mbcnt_ty = m.ty_fn(i32_ty, &[i32_ty, i32_pair]);
    let wa_ty = m.ty_fn(i64_ty, &[i32_ty, i64_ty, i8_ty, i8_ty]);
    let wb_ty = m.ty_fn(i64_ty, &[i32_ty, i64_ty, i8_ty]);

    let fn_ch = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
    let fn_tid = m.add_function(tid_ty, true, Some("dx.op.flattenedThreadIdInGroup"));
    let fn_wlc = m.add_function(tid_ty, true, Some("dx.op.waveGetLaneCount"));
    let fn_ld32 = m.add_function(ld32_ty, true, Some("dx.op.rawBufferLoad.i32"));
    let fn_ld64 = m.add_function(ld64_ty, true, Some("dx.op.rawBufferLoad.i64"));
    let fn_st32 = m.add_function(st32_ty, true, Some("dx.op.rawBufferStore.i32"));
    let fn_st64 = m.add_function(st64_ty, true, Some("dx.op.rawBufferStore.i64"));

    let fn_gl = m.add_function(getlane_ty, true, Some("xbox.GetLaneID"));
    let fn_swz = m.add_function(i32_3_ty, true, Some("xbox.LaneSwizzle.i32"));
    let fn_rdl = m.add_function(i32_3_ty, true, Some("xbox.ReadLane.i32"));
    let fn_mu32 = m.add_function(i32_2_ty, true, Some("xbox.MakeUniform.i32"));
    let fn_mu64 = m.add_function(mu64_ty, true, Some("xbox.MakeUniform.i64"));
    let fn_bal = m.add_function(ballot_ty, true, Some("xbox.Ballot64"));
    let fn_mb = m.add_function(mbcnt_ty, true, Some("xbox.MBCNT64"));
    let fn_wmin = m.add_function(i32_2_ty, true, Some("xbox.WaveMin_U32"));
    let fn_wa = m.add_function(wa_ty, true, Some("dx.op.waveActiveOp.i64"));
    let fn_wb = m.add_function(wb_ty, true, Some("dx.op.waveActiveBit.i64"));
    let main = m.add_function(main_ty, false, Some("main"));

    let c_ch = m.add_const_int(i32_ty, i64::from(DXOP_CREATE_HANDLE));
    let c_tid = m.add_const_int(i32_ty, i64::from(DXOP_FLATTENED_THREAD_ID_IN_GROUP));
    let c_wlc = m.add_const_int(i32_ty, i64::from(DXOP_WAVE_GET_LANE_COUNT));
    let c_ld = m.add_const_int(i32_ty, i64::from(DXOP_RAW_BUFFER_LOAD));
    let c_st = m.add_const_int(i32_ty, i64::from(DXOP_RAW_BUFFER_STORE));
    let c_wa = m.add_const_int(i32_ty, i64::from(DXOP_WAVE_ACTIVE_OP));
    let c_wb = m.add_const_int(i32_ty, i64::from(DXOP_WAVE_ACTIVE_BIT));
    let c_1_i8 = m.add_const_int(i8_ty, 1);
    let c_0_i8 = m.add_const_int(i8_ty, 0);
    let c_2_i8 = m.add_const_int(i8_ty, 2);
    let c_3_i8 = m.add_const_int(i8_ty, 3);
    let c_0 = m.add_const_int(i32_ty, 0);
    let c_3 = m.add_const_int(i32_ty, 3);
    let c_4 = m.add_const_int(i32_ty, 4);
    let c_8 = m.add_const_int(i32_ty, 8);
    let c_12 = m.add_const_int(i32_ty, 12);
    let c_31 = m.add_const_int(i32_ty, 31);
    let c_100 = m.add_const_int(i32_ty, 100);
    let c_tag = m.add_const_int(i32_ty, 1);
    let c_swz_xor1 = m.add_const_int(i32_ty, (1 << 10) | 0x1F);
    let c_swz_xor5 = m.add_const_int(i32_ty, (5 << 10) | 0x1F);
    let c_swz_bm = m.add_const_int(i32_ty, (0x02 << 5) | 0x1C);
    let c_all = m.add_const_int(i32_ty, u32::MAX as i64);
    let c_alt_lo = m.add_const_int(i32_ty, 0xAAAA_AAAAu32 as i64);
    let c_alt_hi = m.add_const_int(i32_ty, 0x5555_5555);
    let c_hi_only = m.add_const_int(i32_ty, 0xFFFF_0000u32 as i64);
    let c_in_stride_b = m.add_const_int(i32_ty, (WAVE_IN_STRIDE * 4) as i64);
    let c_out_stride_b = m.add_const_int(i32_ty, (WAVE_OUT_STRIDE * 4) as i64);
    let c_out_base_b = m.add_const_int(i32_ty, (WAVE_OUT_BASE_DWORDS * 4) as i64);
    let c_undef32 = m.add_const_undef(i32_ty);
    let c_undef64 = m.add_const_undef(i64_ty);
    let c_undef_pair = m.add_const_undef(i32_pair);
    let offs: Vec<usize> = (0..32)
        .map(|k| m.add_const_int(i32_ty, (k * 4) as i64))
        .collect();

    m.set_entry_metadata(i32_ty, main.val_id, [LANES as u32, 1, 1]);
    m.set_resources_metadata(i32_ty, handle_ty, false);

    let mut b = m.begin_body(1);
    let h = b.call_val(fn_ch.val_id, &[c_ch, c_1_i8, c_0, c_0, c_0]);
    let tid = b.call_val(fn_tid.val_id, &[c_tid]);
    let sg_size = b.call_val(fn_wlc.val_id, &[c_wlc]);

    let in_base = b.binop(tid, c_in_stride_b, BINOP_MUL);
    let out_rel = b.binop(tid, c_out_stride_b, BINOP_MUL);
    let out_base = b.binop(out_rel, c_out_base_b, BINOP_ADD);

    let v64_rr = b.call_val(fn_ld64.val_id, &[c_ld, h, in_base, c_undef32, c_1_i8, c_4]);
    let v64 = b.extractvalue(v64_rr, 0);
    let wu_off = b.binop(in_base, c_8, BINOP_ADD);
    let wu_rr = b.call_val(fn_ld32.val_id, &[c_ld, h, wu_off, c_undef32, c_1_i8, c_4]);
    let wu32 = b.extractvalue(wu_rr, 0);
    let bp_off = b.binop(in_base, c_12, BINOP_ADD);
    let bp_rr = b.call_val(fn_ld32.val_id, &[c_ld, h, bp_off, c_undef32, c_1_i8, c_4]);
    let bpred = b.extractvalue(bp_rr, 0);

    let lane = b.call_val(fn_gl.val_id, &[c_tag]);
    let swz1 = b.call_val(fn_swz.val_id, &[c_tag, tid, c_swz_xor1]);
    let swz5 = b.call_val(fn_swz.val_id, &[c_tag, tid, c_swz_xor5]);
    let swz_bm = b.call_val(fn_swz.val_id, &[c_tag, tid, c_swz_bm]);

    let lp3 = b.binop(lane, c_3, BINOP_ADD);
    let dyn_lane = b.binop(lp3, c_31, BINOP_AND);
    let rdl_src = b.binop(tid, c_100, BINOP_ADD);
    let rdl = b.call_val(fn_rdl.val_id, &[c_tag, rdl_src, dyn_lane]);
    let mu32 = b.call_val(fn_mu32.val_id, &[c_tag, rdl_src]);
    let mu64 = b.call_val(fn_mu64.val_id, &[c_tag, v64]);

    let bal = b.call_val(fn_bal.val_id, &[c_tag, bpred]);
    let bal_lo = b.extractvalue(bal, 0);
    let bal_hi = b.extractvalue(bal, 1);

    let mp_all0 = b.insertvalue(c_undef_pair, c_all, 0);
    let mp_all = b.insertvalue(mp_all0, c_all, 1);
    let mp_alt0 = b.insertvalue(c_undef_pair, c_alt_lo, 0);
    let mp_alt = b.insertvalue(mp_alt0, c_alt_hi, 1);
    let mp_hi0 = b.insertvalue(c_undef_pair, c_0, 0);
    let mp_hi = b.insertvalue(mp_hi0, c_hi_only, 1);

    let mb_all = b.call_val(fn_mb.val_id, &[c_tag, mp_all]);
    let mb_alt = b.call_val(fn_mb.val_id, &[c_tag, mp_alt]);
    let mb_hi = b.call_val(fn_mb.val_id, &[c_tag, mp_hi]);
    let wmin = b.call_val(fn_wmin.val_id, &[c_tag, wu32]);

    let wa_sum = b.call_val(fn_wa.val_id, &[c_wa, v64, c_0_i8, c_1_i8]);
    let wa_imin = b.call_val(fn_wa.val_id, &[c_wa, v64, c_2_i8, c_0_i8]);
    let wa_imax = b.call_val(fn_wa.val_id, &[c_wa, v64, c_3_i8, c_0_i8]);
    let wa_umin = b.call_val(fn_wa.val_id, &[c_wa, v64, c_2_i8, c_1_i8]);
    let wa_umax = b.call_val(fn_wa.val_id, &[c_wa, v64, c_3_i8, c_1_i8]);

    let wb_and = b.call_val(fn_wb.val_id, &[c_wb, v64, c_0_i8]);
    let wb_or = b.call_val(fn_wb.val_id, &[c_wb, v64, c_1_i8]);
    let wb_xor = b.call_val(fn_wb.val_id, &[c_wb, v64, c_2_i8]);

    let st32 = |b: &mut BodyBuilder, k: usize, val: usize| {
        let addr = if k == 0 {
            out_base
        } else {
            b.binop(out_base, offs[k], BINOP_ADD)
        };
        b.call_void(
            fn_st32.val_id,
            &[
                c_st, h, addr, c_undef32, val, c_undef32, c_undef32, c_undef32, c_1_i8, c_4,
            ],
        );
    };
    let st64 = |b: &mut BodyBuilder, k: usize, val: usize| {
        let addr = b.binop(out_base, offs[k], BINOP_ADD);
        b.call_void(
            fn_st64.val_id,
            &[
                c_st, h, addr, c_undef32, val, c_undef64, c_undef64, c_undef64, c_1_i8, c_4,
            ],
        );
    };

    st32(&mut b, 0, sg_size);
    st32(&mut b, 1, lane);
    st32(&mut b, 2, swz1);
    st32(&mut b, 3, swz5);
    st32(&mut b, 4, swz_bm);
    st32(&mut b, 5, rdl);
    st32(&mut b, 6, mu32);
    st64(&mut b, 7, mu64);
    st32(&mut b, 9, bal_lo);
    st32(&mut b, 10, bal_hi);
    st32(&mut b, 11, mb_all);
    st32(&mut b, 12, mb_alt);
    st32(&mut b, 13, mb_hi);
    st32(&mut b, 14, wmin);
    st64(&mut b, 15, wa_sum);
    st64(&mut b, 17, wa_imin);
    st64(&mut b, 19, wa_imax);
    st64(&mut b, 21, wa_umin);
    st64(&mut b, 23, wa_umax);
    st64(&mut b, 25, wb_and);
    st64(&mut b, 27, wb_or);
    st64(&mut b, 29, wb_xor);

    b.ret_void();
    m.attach(main, b);
    m.finish_compute()
}

// ---------------------------------------------------------------------------
// Suite 5: Contended 64-thread atomics + rawBuffer sub-word round-trips
// ---------------------------------------------------------------------------

// Memory layout (dwords, total = 512 dwords = 2048 bytes):
// [0]       global_atomic_add target (init 0x1234)
// [1]       global_atomic_sub target (init 0x0010_0000)
// [2]       fmax mixed (init -1000.0)
// [3]       fmax all-neg (init -1000.0)
// [4]       fmax -0.0 vs +0.0 (init -0.0)
// [5]       fmax all -0.0 (init -0.0)
// [6]       fmax init NaN replaced by neg floats (init 0x7FC0_0000)
// [7]       fmin mixed (init +1000.0)
// [8]       fmin all-pos (init +1000.0)
// [9]       fmin +0.0 vs -0.0 (init +0.0)
// [10]      fmin all +0.0 (init +0.0)
// [11]      fmin init NaN replaced by pos floats (init 0x7FC0_0000)
// [12..14]  base UAV VA (patched by host before upload)
// [16..32]  byte CAS race buffer (64 lanes * 1 byte = 16 dwords, byte offset 64..128)
// [32..64]  halfword CAS race buffer (64 lanes * 2 bytes = 32 dwords, byte offset 128..256)
// [64..96]  f16 CAS race buffer (64 lanes * 2 bytes = 32 dwords, byte offset 256..384)
// [96..160] .u8 loadback per lane (64 dwords, byte offset 384..640)
// [160..224] .i8 loadback per lane (64 dwords, byte offset 640..896)
// [224..288] .u16 loadback per lane (64 dwords, byte offset 896..1152)
// [288..352] .i16 loadback per lane (64 dwords, byte offset 1152..1408)
// [352..384] .f16 loadback per lane (64 * 2 bytes = 32 dwords, byte offset 1408..1536)
// [384..512] .i64 round-trip per lane (64 * 8 bytes = 128 dwords, byte offset 1536..2048)
const MEM_TOTAL_DWORDS: usize = 512;

fn mem_byte_val(tid: usize) -> u8 {
    match tid % 6 {
        0 => 0x00,
        1 => 0x7F,
        2 => 0x80,
        3 => 0xFF,
        4 => 0x5A,
        _ => 0xA5,
    }
}

fn mem_u16_val(tid: usize) -> u16 {
    match tid % 6 {
        0 => 0x0000,
        1 => 0x7FFF,
        2 => 0x8000,
        3 => 0xFFFF,
        4 => 0x1234,
        _ => 0xABCD,
    }
}

fn mem_f16_val(tid: usize) -> u16 {
    const TABLE: &[u16] = &[
        0x0000, // +0.0
        0x8000, // -0.0
        0x0001, // min subnormal
        0x03FF, // max subnormal
        0x3C00, // 1.0
        0xC100, // -2.5
        0x7BFF, // 65504.0
        0x7C00, // +Inf
        0xFC00, // -Inf
        0x7E00, // qNaN
    ];
    TABLE[tid % TABLE.len()]
}

fn mem_i64_val(tid: usize) -> u64 {
    match tid % 5 {
        0 => 0x0123_4567_89AB_CDEF,
        1 => 0xDEAD_BEEF_CAFE_BABE,
        2 => 0x8000_0000_0000_0000,
        3 => 0xFFFF_FFFF_FFFF_FFFF,
        _ => (tid as u64) * 0x0001_0001_0000_0003,
    }
}

fn mem_atomics_init() -> Vec<u32> {
    let mut uav = vec![0u32; MEM_TOTAL_DWORDS];
    uav[0] = 0x1234;
    uav[1] = 0x0010_0000;
    uav[2] = (-1000.0f32).to_bits();
    uav[3] = (-1000.0f32).to_bits();
    uav[4] = 0x8000_0000; // -0.0
    uav[5] = 0x8000_0000; // -0.0
    uav[6] = 0x7FC0_0000; // NaN
    uav[7] = 1000.0f32.to_bits();
    uav[8] = 1000.0f32.to_bits();
    uav[9] = 0x0000_0000; // +0.0
    uav[10] = 0x0000_0000; // +0.0
    uav[11] = 0x7FC0_0000; // NaN

    // Seed input values for .u8/.i8, .u16/.i16, .f16, .i64 in a temporary region?
    // Even simpler: store thread values directly from pre-seeded words in the loadback slots,
    // which the shader reads first before overwriting — wait, no, to avoid any race, write
    // directly into the CAS target words from a separate input pattern? Wait: using
    // uav[384..512] as the .i64 source works directly since each lane owns its own 8 bytes!
    for tid in 0..LANES {
        let v = mem_i64_val(tid);
        uav[384 + tid * 2] = v as u32;
        uav[384 + tid * 2 + 1] = (v >> 32) as u32;
        // Pre-fill sub-word source values in the loadback slots (each lane owns its own dword
        // before barrier, reads it, stores via sub-word CAS into race buf, barrier, loads back!).
        uav[96 + tid] = u32::from(mem_byte_val(tid));
        uav[224 + tid] = u32::from(mem_u16_val(tid));
        uav[288 + tid] = u32::from(mem_f16_val(tid)); // temporarily holds f16 bits to store via .f16
    }
    uav
}

fn build_mem_atomics_dxbc() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i8_ty = m.ty_i8();
    let i16_ty = m.ty_i16();
    let half_ty = m.ty_half();
    let i32_ty = m.ty_i32();
    let i64_ty = m.ty_i64();
    let f32_ty = m.ty_f32();
    let handle_ty = m.ty_opaque();
    let rr_i32 = m.ty_struct(vec![i32_ty, i32_ty, i32_ty, i32_ty, i32_ty]);
    let rr_i16 = m.ty_struct(vec![i16_ty, i16_ty, i16_ty, i16_ty, i32_ty]);
    let rr_i8 = m.ty_struct(vec![i8_ty, i8_ty, i8_ty, i8_ty, i32_ty]);
    let rr_f16 = m.ty_struct(vec![half_ty, half_ty, half_ty, half_ty, i32_ty]);
    let rr_i64 = m.ty_struct(vec![i64_ty, i64_ty, i64_ty, i64_ty, i32_ty]);

    let main_ty = m.ty_fn(void_ty, &[]);
    let ch_ty = m.ty_fn(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i32_ty]);
    let tid_ty = m.ty_fn(i32_ty, &[i32_ty]);
    let bar_ty = m.ty_fn(void_ty, &[i32_ty, i32_ty]);
    let ld32_ty = m.ty_fn(rr_i32, &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty]);
    let ld16_ty = m.ty_fn(rr_i16, &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty]);
    let ld8_ty = m.ty_fn(rr_i8, &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty]);
    let ldf16_ty = m.ty_fn(rr_f16, &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty]);
    let ld64_ty = m.ty_fn(rr_i64, &[i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty]);
    let st32_ty = m.ty_fn(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty, i32_ty,
        ],
    );
    let st16_ty = m.ty_fn(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i16_ty, i16_ty, i16_ty, i16_ty, i8_ty, i32_ty,
        ],
    );
    let st8_ty = m.ty_fn(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i8_ty, i8_ty, i8_ty, i8_ty, i32_ty,
        ],
    );
    let stf16_ty = m.ty_fn(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, half_ty, half_ty, half_ty, half_ty, i8_ty, i32_ty,
        ],
    );
    let st64_ty = m.ty_fn(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i64_ty, i64_ty, i64_ty, i64_ty, i8_ty, i32_ty,
        ],
    );
    let iatom_ty = m.ty_fn(i32_ty, &[i32_ty, i64_ty, i32_ty]);
    let fatom_ty = m.ty_fn(f32_ty, &[i32_ty, i64_ty, f32_ty]);

    let fn_ch = m.add_function(ch_ty, true, Some("dx.op.createHandle"));
    let fn_tid = m.add_function(tid_ty, true, Some("dx.op.flattenedThreadIdInGroup"));
    let fn_bar = m.add_function(bar_ty, true, Some("dx.op.barrier"));
    let fn_ld32 = m.add_function(ld32_ty, true, Some("dx.op.rawBufferLoad.i32"));
    let fn_ldu16 = m.add_function(ld16_ty, true, Some("dx.op.rawBufferLoad.u16"));
    let fn_ldi16 = m.add_function(ld16_ty, true, Some("dx.op.rawBufferLoad.i16"));
    let fn_ldu8 = m.add_function(ld8_ty, true, Some("dx.op.rawBufferLoad.u8"));
    let fn_ldi8 = m.add_function(ld8_ty, true, Some("dx.op.rawBufferLoad.i8"));
    let fn_ldf16 = m.add_function(ldf16_ty, true, Some("dx.op.rawBufferLoad.f16"));
    let fn_ld64 = m.add_function(ld64_ty, true, Some("dx.op.rawBufferLoad.i64"));
    let fn_st32 = m.add_function(st32_ty, true, Some("dx.op.rawBufferStore.i32"));
    let fn_stu16 = m.add_function(st16_ty, true, Some("dx.op.rawBufferStore.u16"));
    let fn_stu8 = m.add_function(st8_ty, true, Some("dx.op.rawBufferStore.u8"));
    let fn_stf16 = m.add_function(stf16_ty, true, Some("dx.op.rawBufferStore.f16"));
    let fn_st64 = m.add_function(st64_ty, true, Some("dx.op.rawBufferStore.i64"));
    let fn_add = m.add_function(iatom_ty, true, Some("xbox.global_atomic_add"));
    let fn_sub = m.add_function(iatom_ty, true, Some("xbox.global_atomic_sub"));
    let fn_fmax = m.add_function(fatom_ty, true, Some("xbox.global_atomic_fmax"));
    let fn_fmin = m.add_function(fatom_ty, true, Some("xbox.global_atomic_fmin"));
    let main = m.add_function(main_ty, false, Some("main"));

    let c_ch = m.add_const_int(i32_ty, i64::from(DXOP_CREATE_HANDLE));
    let c_tid = m.add_const_int(i32_ty, i64::from(DXOP_FLATTENED_THREAD_ID_IN_GROUP));
    let c_bar = m.add_const_int(i32_ty, i64::from(DXOP_BARRIER));
    let c_ld = m.add_const_int(i32_ty, i64::from(DXOP_RAW_BUFFER_LOAD));
    let c_st = m.add_const_int(i32_ty, i64::from(DXOP_RAW_BUFFER_STORE));
    let c_1_i8 = m.add_const_int(i8_ty, 1);
    let c_0 = m.add_const_int(i32_ty, 0);
    let c_1 = m.add_const_int(i32_ty, 1);
    let c_2 = m.add_const_int(i32_ty, 2);
    let c_3 = m.add_const_int(i32_ty, 3);
    let c_4 = m.add_const_int(i32_ty, 4);
    let c_5 = m.add_const_int(i32_ty, 5);
    let c_8 = m.add_const_int(i32_ty, 8);
    let c_17 = m.add_const_int(i32_ty, 17);
    let c_0x100 = m.add_const_int(i32_ty, 0x100);
    let c_bar_mode = m.add_const_int(i32_ty, 3); // Device + TGSM
    let c_tag = m.add_const_int(i32_ty, 1);
    let c_undef32 = m.add_const_undef(i32_ty);
    let c_undef16 = m.add_const_undef(i16_ty);
    let c_undef8 = m.add_const_undef(i8_ty);
    let c_undef_h = m.add_const_undef(half_ty);
    let c_undef64 = m.add_const_undef(i64_ty);

    let c_pos0 = m.add_const_f32_bits(f32_ty, 0x0000_0000);
    let c_neg0 = m.add_const_f32_bits(f32_ty, 0x8000_0000);
    let c_fmax_mixed_a = m.add_const_f32_bits(f32_ty, (-100.0f32).to_bits());
    let c_fmax_mixed_b = m.add_const_f32_bits(f32_ty, 42.5f32.to_bits());
    let c_fmax_neg_a = m.add_const_f32_bits(f32_ty, (-50.0f32).to_bits());
    let c_fmax_neg_b = m.add_const_f32_bits(f32_ty, (-0.25f32).to_bits());
    let c_fmax_nan_a = m.add_const_f32_bits(f32_ty, (-5.0f32).to_bits());
    let c_fmax_nan_b = m.add_const_f32_bits(f32_ty, (-1.0f32).to_bits());
    let c_fmin_mixed_a = m.add_const_f32_bits(f32_ty, (-77.25f32).to_bits());
    let c_fmin_mixed_b = m.add_const_f32_bits(f32_ty, 100.0f32.to_bits());
    let c_fmin_pos_a = m.add_const_f32_bits(f32_ty, 0.5f32.to_bits());
    let c_fmin_pos_b = m.add_const_f32_bits(f32_ty, 50.0f32.to_bits());
    let c_fmin_nan_a = m.add_const_f32_bits(f32_ty, 1.0f32.to_bits());
    let c_fmin_nan_b = m.add_const_f32_bits(f32_ty, 5.0f32.to_bits());

    let c_b_va = m.add_const_int(i32_ty, 48); // slot 12
    let c_b_u8_race = m.add_const_int(i32_ty, 64);
    let c_b_u16_race = m.add_const_int(i32_ty, 128);
    let c_b_f16_race = m.add_const_int(i32_ty, 256);
    let c_b_u8_out = m.add_const_int(i32_ty, 384);
    let c_b_i8_out = m.add_const_int(i32_ty, 640);
    let c_b_u16_out = m.add_const_int(i32_ty, 896);
    let c_b_i16_out = m.add_const_int(i32_ty, 1152);
    let c_b_f16_out = m.add_const_int(i32_ty, 1408);
    let c_b_i64 = m.add_const_int(i32_ty, 1536);

    let addr_offs: Vec<usize> = (1..12)
        .map(|k| m.add_const_u64(i64_ty, (k * 4) as u64))
        .collect();

    m.set_entry_metadata(i32_ty, main.val_id, [LANES as u32, 1, 1]);
    m.set_resources_metadata(i32_ty, handle_ty, false);

    let mut b = m.begin_body(1);
    let h = b.call_val(fn_ch.val_id, &[c_ch, c_1_i8, c_0, c_0, c_0]);
    let tid = b.call_val(fn_tid.val_id, &[c_tid]);
    let tid_x4 = b.binop(tid, c_4, BINOP_MUL);
    let tid_x2 = b.binop(tid, c_2, BINOP_MUL);
    let tid_x8 = b.binop(tid, c_8, BINOP_MUL);
    let tid_b0 = b.binop(tid, c_1, BINOP_AND);
    let is_odd = b.cmp(tid_b0, c_0, ICMP_NE);

    // Load 64-bit UAV base VA from byte offset 48.
    let va_rr = b.call_val(fn_ld64.val_id, &[c_ld, h, c_b_va, c_undef32, c_1_i8, c_4]);
    let base_va = b.extractvalue(va_rr, 0);

    // --- Part A: contended 64-thread global_atomic_{add,sub,fmax,fmin} ---
    let tp1 = b.binop(tid, c_1, BINOP_ADD);
    let add_v0 = b.binop(tp1, c_0x100, BINOP_MUL);
    let add_v = b.binop(add_v0, c_3, BINOP_ADD);
    let _ = b.call_val(fn_add.val_id, &[c_tag, base_va, add_v]);

    let sub_v0 = b.binop(tid, c_17, BINOP_MUL);
    let sub_v = b.binop(sub_v0, c_5, BINOP_ADD);
    let a_sub = b.binop(base_va, addr_offs[0], BINOP_ADD);
    let _ = b.call_val(fn_sub.val_id, &[c_tag, a_sub, sub_v]);

    let v_fmax_mix = b.select(c_fmax_mixed_b, c_fmax_mixed_a, is_odd);
    let v_fmax_neg = b.select(c_fmax_neg_b, c_fmax_neg_a, is_odd);
    let v_fmax_sz = b.select(c_pos0, c_neg0, is_odd);
    let v_fmax_nan = b.select(c_fmax_nan_b, c_fmax_nan_a, is_odd);
    let a_fmax_mix = b.binop(base_va, addr_offs[1], BINOP_ADD);
    let _ = b.call_val(fn_fmax.val_id, &[c_tag, a_fmax_mix, v_fmax_mix]);
    let a_fmax_neg = b.binop(base_va, addr_offs[2], BINOP_ADD);
    let _ = b.call_val(fn_fmax.val_id, &[c_tag, a_fmax_neg, v_fmax_neg]);
    let a_fmax_sz = b.binop(base_va, addr_offs[3], BINOP_ADD);
    let _ = b.call_val(fn_fmax.val_id, &[c_tag, a_fmax_sz, v_fmax_sz]);
    let a_fmax_n0 = b.binop(base_va, addr_offs[4], BINOP_ADD);
    let _ = b.call_val(fn_fmax.val_id, &[c_tag, a_fmax_n0, c_neg0]);
    let a_fmax_nan = b.binop(base_va, addr_offs[5], BINOP_ADD);
    let _ = b.call_val(fn_fmax.val_id, &[c_tag, a_fmax_nan, v_fmax_nan]);

    let v_fmin_mix = b.select(c_fmin_mixed_b, c_fmin_mixed_a, is_odd);
    let v_fmin_pos = b.select(c_fmin_pos_b, c_fmin_pos_a, is_odd);
    let v_fmin_sz = b.select(c_neg0, c_pos0, is_odd);
    let v_fmin_nan = b.select(c_fmin_nan_b, c_fmin_nan_a, is_odd);
    let a_fmin_mix = b.binop(base_va, addr_offs[6], BINOP_ADD);
    let _ = b.call_val(fn_fmin.val_id, &[c_tag, a_fmin_mix, v_fmin_mix]);
    let a_fmin_pos = b.binop(base_va, addr_offs[7], BINOP_ADD);
    let _ = b.call_val(fn_fmin.val_id, &[c_tag, a_fmin_pos, v_fmin_pos]);
    let a_fmin_sz = b.binop(base_va, addr_offs[8], BINOP_ADD);
    let _ = b.call_val(fn_fmin.val_id, &[c_tag, a_fmin_sz, v_fmin_sz]);
    let a_fmin_p0 = b.binop(base_va, addr_offs[9], BINOP_ADD);
    let _ = b.call_val(fn_fmin.val_id, &[c_tag, a_fmin_p0, c_pos0]);
    let a_fmin_nan = b.binop(base_va, addr_offs[10], BINOP_ADD);
    let _ = b.call_val(fn_fmin.val_id, &[c_tag, a_fmin_nan, v_fmin_nan]);

    // --- Part B: sub-word rawBuffer round-trips across all byte/halfword lanes ---
    let u8_src_off = b.binop(c_b_u8_out, tid_x4, BINOP_ADD);
    let u8_src_rr = b.call_val(
        fn_ld32.val_id,
        &[c_ld, h, u8_src_off, c_undef32, c_1_i8, c_4],
    );
    let u8_src = b.extractvalue(u8_src_rr, 0);
    let u8_val = b.cast(u8_src, i8_ty, CAST_TRUNC);
    let u8_race_off = b.binop(c_b_u8_race, tid, BINOP_ADD);
    b.call_void(
        fn_stu8.val_id,
        &[
            c_st,
            h,
            u8_race_off,
            c_undef32,
            u8_val,
            c_undef8,
            c_undef8,
            c_undef8,
            c_1_i8,
            c_1,
        ],
    );

    let u16_src_off = b.binop(c_b_u16_out, tid_x4, BINOP_ADD);
    let u16_src_rr = b.call_val(
        fn_ld32.val_id,
        &[c_ld, h, u16_src_off, c_undef32, c_1_i8, c_4],
    );
    let u16_src = b.extractvalue(u16_src_rr, 0);
    let u16_val = b.cast(u16_src, i16_ty, CAST_TRUNC);
    let u16_race_off = b.binop(c_b_u16_race, tid_x2, BINOP_ADD);
    b.call_void(
        fn_stu16.val_id,
        &[
            c_st,
            h,
            u16_race_off,
            c_undef32,
            u16_val,
            c_undef16,
            c_undef16,
            c_undef16,
            c_1_i8,
            c_2,
        ],
    );

    let f16_seed_off = b.binop(c_b_i16_out, tid_x4, BINOP_ADD);
    let f16_seed_rr = b.call_val(
        fn_ldf16.val_id,
        &[c_ld, h, f16_seed_off, c_undef32, c_1_i8, c_2],
    );
    let f16_val = b.extractvalue(f16_seed_rr, 0);
    let f16_race_off = b.binop(c_b_f16_race, tid_x2, BINOP_ADD);
    b.call_void(
        fn_stf16.val_id,
        &[
            c_st,
            h,
            f16_race_off,
            c_undef32,
            f16_val,
            c_undef_h,
            c_undef_h,
            c_undef_h,
            c_1_i8,
            c_2,
        ],
    );

    // .i64 round-trip (load then store back XOR 0 — verifies both load & store preserve all 64 bits).
    let i64_off = b.binop(c_b_i64, tid_x8, BINOP_ADD);
    let i64_rr = b.call_val(fn_ld64.val_id, &[c_ld, h, i64_off, c_undef32, c_1_i8, c_4]);
    let i64_v = b.extractvalue(i64_rr, 0);

    b.call_void(fn_bar.val_id, &[c_bar, c_bar_mode]);

    b.call_void(
        fn_st64.val_id,
        &[
            c_st, h, i64_off, c_undef32, i64_v, c_undef64, c_undef64, c_undef64, c_1_i8, c_4,
        ],
    );

    // Read back all sub-word lanes from shared CAS buffers and store widened results.
    let ru8_rr = b.call_val(
        fn_ldu8.val_id,
        &[c_ld, h, u8_race_off, c_undef32, c_1_i8, c_1],
    );
    let ru8 = b.extractvalue(ru8_rr, 0);
    let ri8_rr = b.call_val(
        fn_ldi8.val_id,
        &[c_ld, h, u8_race_off, c_undef32, c_1_i8, c_1],
    );
    let ri8 = b.extractvalue(ri8_rr, 0);
    let ru16_rr = b.call_val(
        fn_ldu16.val_id,
        &[c_ld, h, u16_race_off, c_undef32, c_1_i8, c_2],
    );
    let ru16 = b.extractvalue(ru16_rr, 0);
    let ri16_rr = b.call_val(
        fn_ldi16.val_id,
        &[c_ld, h, u16_race_off, c_undef32, c_1_i8, c_2],
    );
    let ri16 = b.extractvalue(ri16_rr, 0);
    let rf16_rr = b.call_val(
        fn_ldf16.val_id,
        &[c_ld, h, f16_race_off, c_undef32, c_1_i8, c_2],
    );
    let rf16 = b.extractvalue(rf16_rr, 0);

    let i8_out_off = b.binop(c_b_i8_out, tid_x4, BINOP_ADD);
    let f16_out_off = b.binop(c_b_f16_out, tid_x2, BINOP_ADD);
    b.call_void(
        fn_st32.val_id,
        &[
            c_st, h, u8_src_off, c_undef32, ru8, c_undef32, c_undef32, c_undef32, c_1_i8, c_4,
        ],
    );
    b.call_void(
        fn_st32.val_id,
        &[
            c_st, h, i8_out_off, c_undef32, ri8, c_undef32, c_undef32, c_undef32, c_1_i8, c_4,
        ],
    );
    b.call_void(
        fn_st32.val_id,
        &[
            c_st,
            h,
            u16_src_off,
            c_undef32,
            ru16,
            c_undef32,
            c_undef32,
            c_undef32,
            c_1_i8,
            c_4,
        ],
    );
    b.call_void(
        fn_st32.val_id,
        &[
            c_st,
            h,
            f16_seed_off,
            c_undef32,
            ri16,
            c_undef32,
            c_undef32,
            c_undef32,
            c_1_i8,
            c_4,
        ],
    );
    b.call_void(
        fn_stf16.val_id,
        &[
            c_st,
            h,
            f16_out_off,
            c_undef32,
            rf16,
            c_undef_h,
            c_undef_h,
            c_undef_h,
            c_1_i8,
            c_2,
        ],
    );

    b.ret_void();
    m.attach(main, b);
    m.finish_compute()
}

// ---------------------------------------------------------------------------
// Tier 1 (CI): compile + spirv-val + zero Int64/Float16 + CPU ref self-check
// ---------------------------------------------------------------------------

#[test]
fn diff_ci_all_shaders_compile_validate_and_no_i64_f16() {
    let uav0 = uav0_root_sig();
    let cbv0_uav0 = cbv0_uav0_root_sig();
    validate_spv_and_no_i64_f16(&build_std_ops_dxbc(), &uav0, "std_ops");
    validate_spv_and_no_i64_f16(&build_console_alu_dxbc(), &uav0, "console_alu");
    validate_spv_and_no_i64_f16(&build_i64_ops_dxbc(), &cbv0_uav0, "i64_ops");
    validate_spv_and_no_i64_f16(&build_wave_ops_dxbc(), &uav0, "wave_ops");
    validate_spv_and_no_i64_f16(&build_mem_atomics_dxbc(), &uav0, "mem_atomics");
}

#[test]
fn diff_ci_cpu_ref_self_consistency() {
    assert_eq!(cpu_ref::countbits(0), 0);
    assert_eq!(cpu_ref::countbits(0xFFFF_FFFF), 32);
    assert_eq!(cpu_ref::firstbit_lo(0), u32::MAX);
    assert_eq!(cpu_ref::firstbit_lo(0x8000_0000), 31);
    assert_eq!(cpu_ref::firstbit_hi_u32(0), u32::MAX);
    assert_eq!(cpu_ref::firstbit_hi_u32(1), 31);
    assert_eq!(cpu_ref::firstbit_hi_u32(0x8000_0000), 0);
    assert_eq!(cpu_ref::firstbit_hi_u64(0), u32::MAX);
    assert_eq!(cpu_ref::firstbit_hi_u64(1), 63);
    assert_eq!(cpu_ref::firstbit_hi_u64(1u64 << 32), 31);
    assert_eq!(cpu_ref::firstbit_hi_u64(1u64 << 63), 0);
    assert_eq!(cpu_ref::ibfe(32, 0, 0xFFFF_FFFF), 0);
    assert_eq!(cpu_ref::ibfe(4, 4, 0x0000_00F0), 0xFFFF_FFFF);
    assert_eq!(cpu_ref::ubfe(4, 4, 0x0000_00F0), 0xF);
    assert_eq!(cpu_ref::f32_to_f16_rtne(0x0000_0000), 0x0000);
    assert_eq!(cpu_ref::f32_to_f16_rtne(0x8000_0000), 0x8000);
    assert_eq!(cpu_ref::f32_to_f16_rtne(65504.0f32.to_bits()), 0x7BFF);
    assert_eq!(cpu_ref::f32_to_f16_rtne(65536.0f32.to_bits()), 0x7C00);
    assert_eq!(cpu_ref::f16_to_f32_bits(0x3C00), 1.0f32.to_bits());
    assert_eq!(cpu_ref::f16_to_f32_bits(0x0001), 0x3380_0000);
    assert_eq!(cpu_ref::alignbyte(0x1122_3344, 0x5566_7788, 1), 0x4455_6677);
    assert_eq!(cpu_ref::alignbyte(0x1122_3344, 0x5566_7788, 4), 0x5566_7788);
    assert_eq!(
        cpu_ref::bfi(0x00FF_0F0F, 0xABCD_1234, 0x5555_AAAA),
        0x55CD_A2A4
    );
    assert_eq!(
        cpu_ref::med3_u32(0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF),
        0x8000_0000
    );
    assert_eq!(cpu_ref::mbcnt64(0xFFFF_FFFF_FFFF_FFFF, 40), 40);
    assert_eq!(
        cpu_ref::icmp_i64_mask(0x8000_0000_0000_0000, 0x7FFF_FFFF_FFFF_FFFF),
        (1 << 1) | (1 << 2) | (1 << 3) | (1 << 8) | (1 << 9)
    );
}

// ---------------------------------------------------------------------------
// Tier 2 (#[ignore]): Live Vulkan 1.3 GPU differential tests
// ---------------------------------------------------------------------------

#[test]
#[ignore = "requires live Vulkan 1.3 GPU (run with --ignored --test-threads=1)"]
fn diff_gpu_std_ops() {
    let inputs = std_ops_inputs();
    let (adapter, got) = run_compute_dxbc(
        &build_std_ops_dxbc(),
        &uav0_root_sig(),
        None,
        &inputs,
        None,
        [1, 1, 1],
    );

    let mut checked = 0usize;
    let mut diffs = Vec::new();
    for tid in 0..LANES {
        let ib = tid * STD_IN_STRIDE;
        let ob = STD_OUT_BASE_DWORDS + tid * STD_OUT_STRIDE;
        let uval = inputs[ib];
        let bw = inputs[ib + 1];
        let bo = inputs[ib + 2];
        let mag = inputs[ib + 3];
        let sgn = inputs[ib + 4];
        let h_raw = inputs[ib + 5];

        if got[ob] != cpu_ref::countbits(uval) {
            diffs.push(format!(
                "tid {tid} countbits: got {:#x}, exp {:#x}",
                got[ob],
                cpu_ref::countbits(uval)
            ));
        }
        if got[ob + 1] != cpu_ref::firstbit_lo(uval) {
            diffs.push(format!(
                "tid {tid} firstbitLo: got {:#x}, exp {:#x}",
                got[ob + 1],
                cpu_ref::firstbit_lo(uval)
            ));
        }
        if got[ob + 2] != cpu_ref::firstbit_hi_u32(uval) {
            diffs.push(format!(
                "tid {tid} firstbitHi: got {:#x}, exp {:#x}",
                got[ob + 2],
                cpu_ref::firstbit_hi_u32(uval)
            ));
        }
        if got[ob + 3] != cpu_ref::ibfe(bw, bo, uval) {
            diffs.push(format!(
                "tid {tid} ibfe({bw},{bo},{uval:#x}): got {:#x}, exp {:#x}",
                got[ob + 3],
                cpu_ref::ibfe(bw, bo, uval)
            ));
        }
        if got[ob + 4] != cpu_ref::ubfe(bw, bo, uval) {
            diffs.push(format!(
                "tid {tid} ubfe({bw},{bo},{uval:#x}): got {:#x}, exp {:#x}",
                got[ob + 4],
                cpu_ref::ubfe(bw, bo, uval)
            ));
        }
        let exp_f2h = cpu_ref::f32_to_f16_rtne(mag);
        let got_f2h = got[ob + 5] as u16;
        // GLSL.std.450 PackHalf2x16 leaves rounding/overflow mode implementation-defined:
        // IEEE RTNE produces ±Inf (0x7C00/0xFC00), while hardware RTZ (e.g. AMD
        // V_CVT_PKRTZ_F16_F32) clamps finite overflow (> 65504.0) to ±max normal (0x7BFF/0xFBFF).
        let is_finite_overflow =
            f32::from_bits(mag).is_finite() && f32::from_bits(mag).abs() > 65504.0;
        let overflow_ok = is_finite_overflow
            && ((mag & 0x8000_0000 == 0 && (got_f2h == 0x7BFF || got_f2h == 0x7C00))
                || (mag & 0x8000_0000 != 0 && (got_f2h == 0xFBFF || got_f2h == 0xFC00)));
        if !overflow_ok
            && !(cpu_ref::is_nan_f16(exp_f2h) && cpu_ref::is_nan_f16(got_f2h))
            && got_f2h != exp_f2h
        {
            diffs.push(format!(
                "tid {tid} legacyF32ToF16({mag:#010x}): got {got_f2h:#06x}, exp {exp_f2h:#06x}"
            ));
        }
        if got[ob + 5] >> 16 != 0 {
            diffs.push(format!(
                "tid {tid} legacyF32ToF16 hi16: got {:#06x}",
                got[ob + 5] >> 16
            ));
        }
        let exp_h2f = cpu_ref::f16_to_f32_bits(h_raw as u16);
        if !(cpu_ref::is_nan_f32(exp_h2f) && cpu_ref::is_nan_f32(got[ob + 6]))
            && got[ob + 6] != exp_h2f
        {
            diffs.push(format!(
                "tid {tid} legacyF16ToF32({h_raw:#010x}): got {:#010x}, exp {exp_h2f:#010x}",
                got[ob + 6]
            ));
        }
        let exp_cs = cpu_ref::copysign_f32_bits(mag, sgn);
        if cpu_ref::is_nan_f32(exp_cs) {
            if !cpu_ref::is_nan_f32(got[ob + 7]) || ((got[ob + 7] ^ exp_cs) & 0x8000_0000) != 0 {
                diffs.push(format!(
                    "tid {tid} copysign NaN({mag:#010x},{sgn:#010x}): got {:#010x}, exp {exp_cs:#010x}",
                    got[ob + 7]
                ));
            }
        } else if got[ob + 7] != exp_cs {
            diffs.push(format!(
                "tid {tid} copysign({mag:#010x},{sgn:#010x}): got {:#010x}, exp {exp_cs:#010x}",
                got[ob + 7]
            ));
        }
        checked += 8;
    }
    assert!(
        diffs.is_empty(),
        "std_ops diffs ({}):\n{}",
        diffs.len(),
        diffs.join("\n")
    );
    println!("diff_gpu_std_ops PASS: adapter={adapter} lanes={LANES} slots={checked}");
}

#[test]
#[ignore = "requires live Vulkan 1.3 GPU (run with --ignored --test-threads=1)"]
fn diff_gpu_console_alu() {
    let inputs = console_alu_inputs();
    let (adapter, got) = run_compute_dxbc(
        &build_console_alu_dxbc(),
        &uav0_root_sig(),
        None,
        &inputs,
        None,
        [1, 1, 1],
    );

    let mut checked = 0usize;
    let mut diffs = Vec::new();
    for tid in 0..LANES {
        let ib = tid * ALU_IN_STRIDE;
        let ob = ALU_OUT_BASE_DWORDS + tid * ALU_OUT_STRIDE;
        let mask64 = u64::from(inputs[ib]) | (u64::from(inputs[ib + 1]) << 32);
        let bfi_m = inputs[ib + 2];
        let bfi_1 = inputs[ib + 3];
        let bfi_2 = inputs[ib + 4];
        let (fa, fb, fc) = (inputs[ib + 5], inputs[ib + 6], inputs[ib + 7]);
        let (ua, ub, uc) = (inputs[ib + 8], inputs[ib + 9], inputs[ib + 10]);
        let sel = inputs[ib + 11];
        let lh0 = inputs[ib + 12] as u16;
        let lh1 = (inputs[ib + 12] >> 16) as u16;
        let rh0 = inputs[ib + 13] as u16;
        let rh1 = (inputs[ib + 13] >> 16) as u16;
        let a_hi = inputs[ib + 14];
        let a_lo = inputs[ib + 15];

        let cmp_f = |name: &str, g: u32, e: u32, diffs: &mut Vec<String>| {
            if cpu_ref::is_nan_f32(e) {
                if !cpu_ref::is_nan_f32(g) {
                    diffs.push(format!(
                        "tid {tid} {name}({fa:#010x},{fb:#010x},{fc:#010x}): got {g:#010x}, exp NaN({e:#010x})"
                    ));
                }
            } else if (e == 0 || e == 0x8000_0000) && (g == 0 || g == 0x8000_0000) {
            } else if g != e {
                diffs.push(format!(
                    "tid {tid} {name}({fa:#010x},{fb:#010x},{fc:#010x}): got {g:#010x}, exp {e:#010x}"
                ));
            }
        };
        let cmp_h = |name: &str, g: u16, e: u16, diffs: &mut Vec<String>| {
            if cpu_ref::is_nan_f16(e) {
                if !cpu_ref::is_nan_f16(g) {
                    diffs.push(format!("tid {tid} {name}: got {g:#06x}, exp NaN({e:#06x})"));
                }
            } else if (e == 0 || e == 0x8000) && (g == 0 || g == 0x8000) {
            } else if g != e {
                diffs.push(format!("tid {tid} {name}: got {g:#06x}, exp {e:#06x}"));
            }
        };

        if got[ob] != cpu_ref::cndmask_b32(mask64, 0x1111_2222, 0x3333_4444, tid) {
            diffs.push(format!("tid {tid} V_CNDMASK_B32"));
        }
        if got[ob + 1] != cpu_ref::bfi(bfi_m, bfi_1, bfi_2) {
            diffs.push(format!("tid {tid} BFI"));
        }
        cmp_f(
            "Min3_F32",
            got[ob + 2],
            cpu_ref::min3_f32(fa, fb, fc),
            &mut diffs,
        );
        cmp_f(
            "Max3_F32",
            got[ob + 3],
            cpu_ref::max3_f32(fa, fb, fc),
            &mut diffs,
        );
        let nan_count = usize::from(cpu_ref::is_nan_f32(fa))
            + usize::from(cpu_ref::is_nan_f32(fb))
            + usize::from(cpu_ref::is_nan_f32(fc));
        if nan_count == 1 {
            // Hardware compilers may fuse `FMax(FMin(a,b), FMin(FMax(a,b), c))` into native
            // `V_MED3_F32`, which returns `min(non_nan)` on single-NaN inputs (vs `max(non_nan)`
            // for expanded IEEE minNum/maxNum ops). Accept either exact non-NaN operand only.
            let non_nan_min = cpu_ref::min3_f32(fa, fb, fc);
            let non_nan_max = cpu_ref::max3_f32(fa, fb, fc);
            if got[ob + 4] != non_nan_min && got[ob + 4] != non_nan_max {
                diffs.push(format!(
                    "tid {tid} Med3_F32({fa:#010x},{fb:#010x},{fc:#010x}): got {:#010x}, exp one of [{non_nan_min:#010x}, {non_nan_max:#010x}]",
                    got[ob + 4]
                ));
            }
        } else {
            cmp_f(
                "Med3_F32",
                got[ob + 4],
                cpu_ref::med3_f32(fa, fb, fc),
                &mut diffs,
            );
        }
        if got[ob + 5] != ua.min(ub).min(uc) {
            diffs.push(format!("tid {tid} Min3_U32"));
        }
        if got[ob + 6] != ua.max(ub).max(uc) {
            diffs.push(format!("tid {tid} Max3_U32"));
        }
        if got[ob + 7] != cpu_ref::med3_u32(ua, ub, uc) {
            diffs.push(format!("tid {tid} Med3_U32"));
        }
        if got[ob + 8] != cpu_ref::alignbyte(a_hi, a_lo, sel) {
            diffs.push(format!("tid {tid} V_ALIGNBYTE_B32"));
        }

        let exp_pmax0 = cpu_ref::f32_to_f16_rtne(cpu_ref::fmax_f32_bits(
            cpu_ref::f16_to_f32_bits(lh0),
            cpu_ref::f16_to_f32_bits(rh0),
        ));
        let exp_pmax1 = cpu_ref::f32_to_f16_rtne(cpu_ref::fmax_f32_bits(
            cpu_ref::f16_to_f32_bits(lh1),
            cpu_ref::f16_to_f32_bits(rh1),
        ));
        let exp_pmin0 = cpu_ref::f32_to_f16_rtne(cpu_ref::fmin_f32_bits(
            cpu_ref::f16_to_f32_bits(lh0),
            cpu_ref::f16_to_f32_bits(rh0),
        ));
        let exp_pmin1 = cpu_ref::f32_to_f16_rtne(cpu_ref::fmin_f32_bits(
            cpu_ref::f16_to_f32_bits(lh1),
            cpu_ref::f16_to_f32_bits(rh1),
        ));
        cmp_h("V_PK_MAX_F16.0", got[ob + 9] as u16, exp_pmax0, &mut diffs);
        cmp_h("V_PK_MAX_F16.1", got[ob + 10] as u16, exp_pmax1, &mut diffs);
        cmp_h("V_PK_MIN_F16.0", got[ob + 11] as u16, exp_pmin0, &mut diffs);
        cmp_h("V_PK_MIN_F16.1", got[ob + 12] as u16, exp_pmin1, &mut diffs);
        if got[ob + 13] != mask64.count_ones() {
            diffs.push(format!("tid {tid} S_BCNT1_U64"));
        }
        checked += 14;
    }
    assert!(
        diffs.is_empty(),
        "console_alu diffs ({}):\n{}",
        diffs.len(),
        diffs.join("\n")
    );
    println!("diff_gpu_console_alu PASS: adapter={adapter} lanes={LANES} slots={checked}");
}

#[test]
#[ignore = "requires live Vulkan 1.3 GPU (run with --ignored --test-threads=1)"]
fn diff_gpu_i64_ops() {
    let (cbv, uav) = i64_ops_inputs();
    let (adapter, got) = run_compute_dxbc(
        &build_i64_ops_dxbc(),
        &cbv0_uav0_root_sig(),
        Some(&cbv),
        &uav,
        None,
        [1, 1, 1],
    );

    let read64 = |idx: usize| -> u64 { u64::from(got[idx]) | (u64::from(got[idx + 1]) << 32) };
    let mut checked = 0usize;
    for tid in 0..LANES {
        let ib = tid * I64_IN_STRIDE;
        let ob = I64_OUT_BASE_DWORDS + tid * I64_OUT_STRIDE;
        let a = u64::from(uav[ib]) | (u64::from(uav[ib + 1]) << 32);
        let bv = u64::from(uav[ib + 2]) | (u64::from(uav[ib + 3]) << 32);
        let sh = uav[ib + 4] & 63;
        let reg = uav[ib + 5] as usize;
        let cb0 = u64::from(cbv[reg * 4]) | (u64::from(cbv[reg * 4 + 1]) << 32);
        let cb1 = u64::from(cbv[reg * 4 + 2]) | (u64::from(cbv[reg * 4 + 3]) << 32);

        let exp_add = a.wrapping_add(bv);
        let exp_sub = a.wrapping_sub(bv);
        let exp_sel = if (a as i64) < (bv as i64) {
            exp_add
        } else {
            exp_sub
        };
        let exp_phi = if (tid & 1) != 0 { exp_sub } else { exp_add };

        assert_eq!(read64(ob), exp_add, "tid {tid} i64 add");
        assert_eq!(read64(ob + 2), exp_sub, "tid {tid} i64 sub");
        assert_eq!(read64(ob + 4), a.wrapping_mul(bv), "tid {tid} i64 mul");
        assert_eq!(
            read64(ob + 6),
            a.wrapping_shl(sh),
            "tid {tid} i64 shl({sh})"
        );
        assert_eq!(
            read64(ob + 8),
            a.wrapping_shr(sh),
            "tid {tid} i64 lshr({sh})"
        );
        assert_eq!(
            read64(ob + 10),
            ((a as i64).wrapping_shr(sh)) as u64,
            "tid {tid} i64 ashr({sh})"
        );
        assert_eq!(read64(ob + 12), a & bv, "tid {tid} i64 and");
        assert_eq!(read64(ob + 14), a | bv, "tid {tid} i64 or");
        assert_eq!(read64(ob + 16), a ^ bv, "tid {tid} i64 xor");
        assert_eq!(
            got[ob + 18],
            cpu_ref::icmp_i64_mask(a, bv),
            "tid {tid} i64 icmp(10 preds)"
        );
        assert_eq!(
            read64(ob + 19),
            (a as i64).min(bv as i64) as u64,
            "tid {tid} iMin.i64"
        );
        assert_eq!(
            read64(ob + 21),
            (a as i64).max(bv as i64) as u64,
            "tid {tid} iMax.i64"
        );
        assert_eq!(read64(ob + 23), a.min(bv), "tid {tid} uMin.i64");
        assert_eq!(read64(ob + 25), a.max(bv), "tid {tid} uMax.i64");
        assert_eq!(
            got[ob + 27],
            cpu_ref::firstbit_hi_u64(a),
            "tid {tid} firstbitHi.i64"
        );
        assert_eq!(read64(ob + 28), exp_sel, "tid {tid} i64 select");
        assert_eq!(
            read64(ob + 30),
            exp_phi ^ cb0 ^ cb1,
            "tid {tid} i64 phi ^ cbv[dyn]"
        );
        checked += 17;
    }
    println!("diff_gpu_i64_ops PASS: adapter={adapter} lanes={LANES} slots={checked}");
}

#[test]
#[ignore = "requires live Vulkan 1.3 GPU (run with --ignored --test-threads=1)"]
fn diff_gpu_wave_ops() {
    let inputs = wave_ops_inputs();
    let (adapter, got) = run_compute_dxbc(
        &build_wave_ops_dxbc(),
        &uav0_root_sig(),
        None,
        &inputs,
        None,
        [1, 1, 1],
    );

    let sg_size = got[WAVE_OUT_BASE_DWORDS] as usize;
    assert!(
        sg_size >= 4 && sg_size <= 64 && sg_size.is_power_of_two(),
        "unexpected subgroup size {sg_size}"
    );

    let read64 = |idx: usize| -> u64 { u64::from(got[idx]) | (u64::from(got[idx + 1]) << 32) };
    let in64 = |t: usize| -> u64 {
        u64::from(inputs[t * WAVE_IN_STRIDE]) | (u64::from(inputs[t * WAVE_IN_STRIDE + 1]) << 32)
    };

    let mut checked = 0usize;
    for tid in 0..LANES {
        let ob = WAVE_OUT_BASE_DWORDS + tid * WAVE_OUT_STRIDE;
        let lane = tid % sg_size;
        let gbase = tid - lane;
        let gend = (gbase + sg_size).min(LANES);

        let mut exp_bal = 0u64;
        let mut exp_wmin = u32::MAX;
        let mut exp_sum = 0u64;
        let mut exp_imin = i64::MAX;
        let mut exp_imax = i64::MIN;
        let mut exp_umin = u64::MAX;
        let mut exp_umax = 0u64;
        let mut exp_band = u64::MAX;
        let mut exp_bor = 0u64;
        let mut exp_bxor = 0u64;
        for t in gbase..gend {
            let l = t - gbase;
            let v64 = in64(t);
            if inputs[t * WAVE_IN_STRIDE + 3] != 0 {
                exp_bal |= 1u64 << l;
            }
            exp_wmin = exp_wmin.min(inputs[t * WAVE_IN_STRIDE + 2]);
            exp_sum = exp_sum.wrapping_add(v64);
            exp_imin = exp_imin.min(v64 as i64);
            exp_imax = exp_imax.max(v64 as i64);
            exp_umin = exp_umin.min(v64);
            exp_umax = exp_umax.max(v64);
            exp_band &= v64;
            exp_bor |= v64;
            exp_bxor ^= v64;
        }

        let dyn_lane = (lane + 3) & 31;
        let swz_bm_src = (lane & 0x20) | ((lane & 0x1C) | 0x02);

        assert_eq!(got[ob] as usize, sg_size, "tid {tid} sg_size");
        assert_eq!(got[ob + 1] as usize, lane, "tid {tid} GetLaneID");
        assert_eq!(got[ob + 2] as usize, tid ^ 1, "tid {tid} LaneSwizzle XOR 1");
        assert_eq!(got[ob + 3] as usize, tid ^ 5, "tid {tid} LaneSwizzle XOR 5");
        assert_eq!(
            got[ob + 4] as usize,
            gbase + swz_bm_src,
            "tid {tid} LaneSwizzle BitMode"
        );
        assert_eq!(
            got[ob + 5] as usize,
            gbase + dyn_lane + 100,
            "tid {tid} ReadLane.i32"
        );
        assert_eq!(
            got[ob + 6] as usize,
            gbase + 100,
            "tid {tid} MakeUniform.i32"
        );
        assert_eq!(read64(ob + 7), in64(gbase), "tid {tid} MakeUniform.i64");
        assert_eq!(read64(ob + 9), exp_bal, "tid {tid} Ballot64");
        assert_eq!(got[ob + 11], lane as u32, "tid {tid} MBCNT64(all)");
        assert_eq!(
            got[ob + 12],
            cpu_ref::mbcnt64(0x5555_5555_AAAA_AAAA, lane),
            "tid {tid} MBCNT64(alt)"
        );
        assert_eq!(
            got[ob + 13],
            cpu_ref::mbcnt64(0xFFFF_0000_0000_0000, lane),
            "tid {tid} MBCNT64(hi)"
        );
        assert_eq!(got[ob + 14], exp_wmin, "tid {tid} WaveMin_U32");
        assert_eq!(read64(ob + 15), exp_sum, "tid {tid} waveActiveOp.i64 Sum");
        assert_eq!(
            read64(ob + 17),
            exp_imin as u64,
            "tid {tid} waveActiveOp.i64 iMin"
        );
        assert_eq!(
            read64(ob + 19),
            exp_imax as u64,
            "tid {tid} waveActiveOp.i64 iMax"
        );
        assert_eq!(read64(ob + 21), exp_umin, "tid {tid} waveActiveOp.i64 uMin");
        assert_eq!(read64(ob + 23), exp_umax, "tid {tid} waveActiveOp.i64 uMax");
        assert_eq!(read64(ob + 25), exp_band, "tid {tid} waveActiveBit.i64 And");
        assert_eq!(read64(ob + 27), exp_bor, "tid {tid} waveActiveBit.i64 Or");
        assert_eq!(read64(ob + 29), exp_bxor, "tid {tid} waveActiveBit.i64 Xor");
        checked += 22;
    }
    println!(
        "diff_gpu_wave_ops PASS: adapter={adapter} sg_size={sg_size} lanes={LANES} slots={checked}"
    );
}

#[test]
#[ignore = "requires live Vulkan 1.3 GPU (run with --ignored --test-threads=1)"]
fn diff_gpu_mem_atomics_and_subword() {
    let init = mem_atomics_init();
    let (adapter, got) = run_compute_dxbc(
        &build_mem_atomics_dxbc(),
        &uav0_root_sig(),
        None,
        &init,
        Some(48),
        [1, 1, 1],
    );

    let mut exp_add = 0x1234u32;
    let mut exp_sub = 0x0010_0000u32;
    for tid in 0..LANES as u32 {
        exp_add = exp_add.wrapping_add((tid + 1) * 0x100 + 3);
        exp_sub = exp_sub.wrapping_sub(tid * 17 + 5);
    }

    assert_eq!(got[0], exp_add, "global_atomic_add");
    assert_eq!(got[1], exp_sub, "global_atomic_sub");
    assert_eq!(got[2], 42.5f32.to_bits(), "global_atomic_fmax mixed");
    assert_eq!(got[3], (-0.25f32).to_bits(), "global_atomic_fmax all-neg");
    assert_eq!(
        got[4], 0x0000_0000,
        "global_atomic_fmax -0.0 vs +0.0 -> +0.0"
    );
    assert_eq!(got[5], 0x8000_0000, "global_atomic_fmax all -0.0 -> -0.0");
    assert_eq!(
        got[6],
        (-1.0f32).to_bits(),
        "global_atomic_fmax NaN replaced by -1.0"
    );
    assert_eq!(got[7], (-77.25f32).to_bits(), "global_atomic_fmin mixed");
    assert_eq!(got[8], 0.5f32.to_bits(), "global_atomic_fmin all-pos");
    assert_eq!(
        got[9], 0x8000_0000,
        "global_atomic_fmin +0.0 vs -0.0 -> -0.0"
    );
    assert_eq!(got[10], 0x0000_0000, "global_atomic_fmin all +0.0 -> +0.0");
    assert_eq!(
        got[11],
        1.0f32.to_bits(),
        "global_atomic_fmin NaN replaced by 1.0"
    );

    let mut checked = 12usize;
    for tid in 0..LANES {
        let bv = mem_byte_val(tid);
        let uv = mem_u16_val(tid);
        let fv = mem_f16_val(tid);
        let iv = mem_i64_val(tid);

        // Verify raw CAS-packed race buffers across all 4 byte / 2 halfword lanes!
        let packed_b = (got[16 + tid / 4] >> ((tid % 4) * 8)) as u8;
        let packed_u = (got[32 + tid / 2] >> ((tid % 2) * 16)) as u16;
        let packed_f = (got[64 + tid / 2] >> ((tid % 2) * 16)) as u16;
        assert_eq!(packed_b, bv, "tid {tid} packed .u8 lane {}", tid % 4);
        assert_eq!(packed_u, uv, "tid {tid} packed .u16 lane {}", tid % 2);
        cpu_ref::assert_f16_bits_eq(
            packed_f,
            fv,
            true,
            &format!("tid {tid} packed .f16 lane {}", tid % 2),
        );

        // Verify widened loadback results.
        assert_eq!(got[96 + tid], u32::from(bv), "tid {tid} .u8 loadback");
        assert_eq!(
            got[160 + tid],
            (bv as i8 as i32) as u32,
            "tid {tid} .i8 loadback"
        );
        assert_eq!(got[224 + tid], u32::from(uv), "tid {tid} .u16 loadback");
        assert_eq!(
            got[288 + tid],
            (uv as i16 as i32) as u32,
            "tid {tid} .i16 loadback"
        );

        let out_f16 = (got[352 + tid / 2] >> ((tid % 2) * 16)) as u16;
        cpu_ref::assert_f16_bits_eq(out_f16, fv, true, &format!("tid {tid} .f16 loadback"));

        let out_i64 = u64::from(got[384 + tid * 2]) | (u64::from(got[384 + tid * 2 + 1]) << 32);
        assert_eq!(out_i64, iv, "tid {tid} .i64 round-trip");
        checked += 9;
    }
    println!(
        "diff_gpu_mem_atomics_and_subword PASS: adapter={adapter} lanes={LANES} slots={checked}"
    );
}
