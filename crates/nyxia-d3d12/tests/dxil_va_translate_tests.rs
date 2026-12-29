//! Clean-room unit, structural-admission, and host-sync tests for `#934` (`N-RT-4`):
//! shared `DontInline` SPIR-V VA->BDA translation pass for unrooted DXIL compute memory ops.

#[path = "support/spirv_interp.rs"]
mod spirv_interp;

use std::collections::HashMap;
use std::ffi::c_void;
use std::io::Write;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::command::{CommandListKind, DispatchArgs, RootConstants, SubmitDesc};
use gantry_host_api::descriptor::SamplerDesc;
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{ShaderStage, StaticSampler};
use gantry_host_api::resource::MappedRange;
use gantry_host_api::{GpuResult, HostGpu};

use nyxia_d3d12::com::{
    IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12COMMAND_QUEUE, IID_ID3D12DEVICE,
    IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12PIPELINE_STATE, IID_ID3D12RESOURCE,
    IID_ID3D12ROOT_SIGNATURE, IUnknownVtbl, S_OK,
};
use nyxia_d3d12::dxil::{DXIL_MAGIC, LLVM_BITCODE_MAGIC, compile_dxil_to_spirv};
use nyxia_d3d12::pipeline::parse_compute_spirv_meta_with_roots;
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::trace::snapshot_dxil_va_pass_metrics;
use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_QUEUE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, D3D12_SHADER_BYTECODE,
};
use nyxia_d3d12::{D3D12RuntimeContext, FrameSink, ID3D12Device, win64_d3d12_xbox_create_device};

const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_ENTRY_POINT: u16 = 15;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_FUNCTION_CALL: u16 = 57;
const OP_VARIABLE: u16 = 59;
const OP_STORE: u16 = 62;
const OP_BITCAST: u16 = 124;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const FUNC_CONTROL_DONT_INLINE: u32 = 2;
const CAP_INT64: u32 = 11;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_PSB: u32 = 5349;

const DXOP_CREATE_HANDLE: u32 = 57;
const DXOP_RAW_BUFFER_LOAD: u32 = 139;
const DXOP_RAW_BUFFER_STORE: u32 = 140;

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

fn sign_rot(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn build_dxbc(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header_size = 32 + 4 * chunks.len();
    let mut offsets = Vec::with_capacity(chunks.len());
    let mut cur = header_size;
    for (_, data) in chunks {
        offsets.push(cur as u32);
        cur += 8 + data.len();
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
    for (tag, data) in chunks {
        out.extend_from_slice(*tag);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
    out
}

fn build_dxil_chunk(bitcode: &[u8]) -> Vec<u8> {
    let prog_ver = (5u32 << 16) | (6u32 << 4);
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

#[derive(Clone)]
enum TypeSpec {
    Void,
    Float,
    Int(u32),
    Opaque,
    Struct(Vec<usize>),
    Fn { ret: usize, params: Vec<usize> },
}

#[derive(Clone)]
enum ConstSpec {
    Int(i64),
    Float(u32),
    Undef,
    Aggregate(Vec<usize>),
}

struct FnDef {
    ty_id: usize,
    is_proto: bool,
    name: Option<String>,
    val_id: usize,
    body: Option<FnBody>,
}

struct FnBody {
    num_blocks: u64,
    consts: Vec<(usize, ConstSpec)>,
    insts: Vec<(u64, Vec<u64>)>,
    nv: usize,
}

impl FnBody {
    fn new(start_nv: usize, num_blocks: u64) -> Self {
        Self {
            num_blocks,
            consts: Vec::new(),
            insts: Vec::new(),
            nv: start_nv,
        }
    }

    fn local_const(&mut self, ty_id: usize, spec: ConstSpec) -> usize {
        let id = self.nv;
        self.consts.push((ty_id, spec));
        self.nv += 1;
        id
    }

    fn rel(&self, target: usize) -> u64 {
        (self.nv - target) as u64
    }

    fn call(&mut self, callee_val: usize, args: &[usize], has_result: bool) -> Option<usize> {
        let mut ops = vec![0u64, 0, self.rel(callee_val)];
        for &a in args {
            ops.push(self.rel(a));
        }
        self.insts.push((34, ops));
        if has_result {
            let id = self.nv;
            self.nv += 1;
            Some(id)
        } else {
            None
        }
    }

    fn extractval(&mut self, agg: usize, idx: u64) -> usize {
        let ops = vec![self.rel(agg), idx];
        self.insts.push((26, ops));
        let id = self.nv;
        self.nv += 1;
        id
    }

    fn ret_void(&mut self) {
        self.insts.push((10, vec![]));
    }
}

struct ModuleBuilder {
    types: Vec<TypeSpec>,
    funcs: Vec<FnDef>,
    global_consts: Vec<(usize, ConstSpec)>,
    next_global_val: usize,
    entry_md: Option<(usize, usize, [u32; 3], Vec<(i64, usize)>)>,
    uav_res: bool,
}

impl ModuleBuilder {
    fn new() -> Self {
        Self {
            types: Vec::new(),
            funcs: Vec::new(),
            global_consts: Vec::new(),
            next_global_val: 0,
            entry_md: None,
            uav_res: false,
        }
    }

    fn add_type(&mut self, spec: TypeSpec) -> usize {
        let id = self.types.len();
        self.types.push(spec);
        id
    }

    fn add_function(&mut self, ty_id: usize, is_proto: bool, name: Option<&str>) -> usize {
        let val_id = self.next_global_val;
        self.next_global_val += 1;
        self.funcs.push(FnDef {
            ty_id,
            is_proto,
            name: name.map(str::to_string),
            val_id,
            body: None,
        });
        val_id
    }

    fn add_const(&mut self, ty_id: usize, spec: ConstSpec) -> usize {
        let val_id = self.next_global_val;
        self.next_global_val += 1;
        self.global_consts.push((ty_id, spec));
        val_id
    }

    fn set_entry_metadata(&mut self, i32_ty: usize, main_val: usize, tg: [u32; 3]) {
        let mut md_consts = Vec::new();
        for v in [
            0i64,
            1,
            4,
            11,
            i64::from(tg[0]),
            i64::from(tg[1]),
            i64::from(tg[2]),
        ] {
            let vid = self.add_const(i32_ty, ConstSpec::Int(v));
            md_consts.push((v, vid));
        }
        self.entry_md = Some((i32_ty, main_val, tg, md_consts));
    }

    fn begin_body(&self, num_blocks: u64) -> FnBody {
        FnBody::new(self.next_global_val, num_blocks)
    }

    fn attach(&mut self, fn_val_id: usize, body: FnBody) {
        let f = self
            .funcs
            .iter_mut()
            .find(|f| f.val_id == fn_val_id)
            .expect("function");
        f.body = Some(body);
    }

    fn finish_compute(self) -> Vec<u8> {
        let mut bw = BitWriter::new();
        bw.enter_subblock(8, 4);

        bw.enter_subblock(17, 4);
        for t in &self.types {
            match t {
                TypeSpec::Void => bw.unabbrev(2, &[]),
                TypeSpec::Float => bw.unabbrev(3, &[]),
                TypeSpec::Int(bits) => bw.unabbrev(7, &[u64::from(*bits)]),
                TypeSpec::Opaque => bw.unabbrev(6, &[]),
                TypeSpec::Struct(fields) => {
                    let mut ops = vec![0u64];
                    ops.extend(fields.iter().map(|&f| f as u64));
                    bw.unabbrev(18, &ops);
                }
                TypeSpec::Fn { ret, params } => {
                    let mut ops = vec![0u64, *ret as u64];
                    ops.extend(params.iter().map(|&p| p as u64));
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
            let mut cur_ty = usize::MAX;
            for (ty_id, spec) in &self.global_consts {
                if *ty_id != cur_ty {
                    bw.unabbrev(1, &[*ty_id as u64]);
                    cur_ty = *ty_id;
                }
                match spec {
                    ConstSpec::Int(v) => bw.unabbrev(4, &[sign_rot(*v)]),
                    ConstSpec::Float(bits) => bw.unabbrev(6, &[u64::from(*bits)]),
                    ConstSpec::Undef => bw.unabbrev(3, &[]),
                    ConstSpec::Aggregate(elems) => {
                        let ops: Vec<u64> = elems.iter().map(|&e| e as u64).collect();
                        bw.unabbrev(7, &ops);
                    }
                }
            }
            bw.end_block();
        }

        bw.enter_subblock(14, 4);
        for f in &self.funcs {
            if let Some(ref name) = f.name {
                bw.unabbrev_str(1, &[f.val_id as u64], name);
            }
        }
        bw.end_block();

        if let Some((i32_ty, main_val, tg, ref md_consts)) = self.entry_md {
            let find_c = |v: i64| md_consts.iter().find(|&&(x, _)| x == v).unwrap().1 as u64;
            bw.enter_subblock(15, 4);
            let i32_t = i32_ty as u64;
            let main_t = self
                .funcs
                .iter()
                .find(|f| f.val_id == main_val)
                .unwrap()
                .ty_id as u64;
            bw.unabbrev_str(1, &[], "main"); // md 0
            bw.unabbrev(2, &[i32_t, find_c(4)]); // md 1: tag 4 (numThreads)
            bw.unabbrev(2, &[i32_t, find_c(i64::from(tg[0]))]); // md 2
            bw.unabbrev(2, &[i32_t, find_c(i64::from(tg[1]))]); // md 3
            bw.unabbrev(2, &[i32_t, find_c(i64::from(tg[2]))]); // md 4
            bw.unabbrev(3, &[3, 4, 5]); // md 5: [x,y,z]
            bw.unabbrev(3, &[2, 6]); // md 6: props
            bw.unabbrev(2, &[main_t, main_val as u64]); // md 7: main fn
            bw.unabbrev(3, &[8, 1, 0, 0, 7]); // md 8: entryPoint
            bw.unabbrev_str(4, &[], "dx.entryPoints");
            bw.unabbrev(10, &[8]);
            if self.uav_res {
                bw.unabbrev_str(1, &[], "u0"); // md 9
                bw.unabbrev(2, &[i32_t, find_c(0)]); // md 10: 0
                bw.unabbrev(2, &[i32_t, find_c(1)]); // md 11: 1
                bw.unabbrev(2, &[i32_t, find_c(11)]); // md 12: RawBuffer kind 11
                bw.unabbrev(3, &[11, 0, 10, 11, 11, 12, 13, 0, 0]); // md 13: uav desc
                bw.unabbrev(3, &[14]); // md 14: uav list
                bw.unabbrev(3, &[0, 15, 0, 0]); // md 15: dx.resources
                bw.unabbrev_str(4, &[], "dx.resources");
                bw.unabbrev(10, &[15]);
            }
            bw.end_block();
        }

        for f in &self.funcs {
            if let Some(ref body) = f.body {
                bw.enter_subblock(12, 4);
                bw.unabbrev(1, &[body.num_blocks]);
                if !body.consts.is_empty() {
                    bw.enter_subblock(11, 4);
                    let mut cur_ty = usize::MAX;
                    for (ty_id, spec) in &body.consts {
                        if *ty_id != cur_ty {
                            bw.unabbrev(1, &[*ty_id as u64]);
                            cur_ty = *ty_id;
                        }
                        match spec {
                            ConstSpec::Int(v) => bw.unabbrev(4, &[sign_rot(*v)]),
                            ConstSpec::Float(bits) => bw.unabbrev(6, &[u64::from(*bits)]),
                            ConstSpec::Undef => bw.unabbrev(3, &[]),
                            ConstSpec::Aggregate(elems) => {
                                let ops: Vec<u64> = elems.iter().map(|&e| e as u64).collect();
                                bw.unabbrev(7, &ops);
                            }
                        }
                    }
                    bw.end_block();
                }
                for (code, ops) in &body.insts {
                    bw.unabbrev(*code, ops);
                }
                bw.end_block();
            }
        }

        bw.end_block();
        let dxil = build_dxil_chunk(&bw.finish());
        build_dxbc(&[(b"DXIL", &dxil)])
    }
}

// ---------------------------------------------------------------------------
// SPIR-V inspection & `spirv-val` helper
// ---------------------------------------------------------------------------

struct SpvInst {
    word_idx: usize,
    op: u16,
    ops: Vec<u32>,
}

fn iter_spv(words: &[u32]) -> Vec<SpvInst> {
    assert!(words.len() >= 5 && words[0] == SPIRV_MAGIC);
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        assert!(wc >= 1 && i + wc <= words.len());
        out.push(SpvInst {
            word_idx: i,
            op,
            ops: words[i + 1..i + wc].to_vec(),
        });
        i += wc;
    }
    out
}

fn validate_spirv_vulkan13(words: &[u32]) {
    let mut tmp = std::env::temp_dir();
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    tmp.push(format!("nyxia_va_test_{}_{seq}.spv", std::process::id()));
    {
        let mut f = std::fs::File::create(&tmp).expect("create temp spv");
        for &w in words {
            f.write_all(&w.to_le_bytes()).expect("write spv");
        }
    }
    let output = Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg(&tmp)
        .output();
    let _ = std::fs::remove_file(&tmp);
    match output {
        Ok(out) => {
            assert!(
                out.status.success(),
                "spirv-val --target-env vulkan1.3 failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => panic!("failed to invoke spirv-val: {e}"),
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

/// Build a clean-room DXIL compute shader exercising ALL unrooted console memory producers
/// (`global_load_dword`, `global_load_dwordx4`, `s_load_dword`, `global_store_dword`,
/// `global_store_dwordx3`, `global_store_dwordx4`, `global_atomic_add/sub/fmax/fmin`, and
/// non-TGSM `atomicrmw`) via second-order guest VAs read from root UAV `u0`.
fn build_all_producers_va_dxbc() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    m.uav_res = true;
    let void_ty = m.add_type(TypeSpec::Void);
    let i1_ty = m.add_type(TypeSpec::Int(1));
    let i8_ty = m.add_type(TypeSpec::Int(8));
    let i32_ty = m.add_type(TypeSpec::Int(32));
    let i64_ty = m.add_type(TypeSpec::Int(64));
    let f32_ty = m.add_type(TypeSpec::Float);
    let handle_ty = m.add_type(TypeSpec::Opaque);
    let res_i64x4 = m.add_type(TypeSpec::Struct(vec![
        i64_ty, i64_ty, i64_ty, i64_ty, i32_ty,
    ]));
    let s3_i32 = m.add_type(TypeSpec::Struct(vec![i32_ty, i32_ty, i32_ty]));
    let s4_i32 = m.add_type(TypeSpec::Struct(vec![i32_ty, i32_ty, i32_ty, i32_ty]));

    let main_ty = m.add_type(TypeSpec::Fn {
        ret: void_ty,
        params: vec![],
    });
    let create_h_ty = m.add_type(TypeSpec::Fn {
        ret: handle_ty,
        params: vec![i32_ty, i8_ty, i32_ty, i32_ty, i1_ty],
    });
    let raw_ld64_ty = m.add_type(TypeSpec::Fn {
        ret: res_i64x4,
        params: vec![i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty],
    });
    let raw_st32_ty = m.add_type(TypeSpec::Fn {
        ret: void_ty,
        params: vec![
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty, i32_ty,
        ],
    });
    let gload1_ty = m.add_type(TypeSpec::Fn {
        ret: i32_ty,
        params: vec![i32_ty, i64_ty, i32_ty, i32_ty],
    });
    let gload4_ty = m.add_type(TypeSpec::Fn {
        ret: s4_i32,
        params: vec![i32_ty, i64_ty, i32_ty, i32_ty],
    });
    let sload1_ty = m.add_type(TypeSpec::Fn {
        ret: i32_ty,
        params: vec![i32_ty, i64_ty, i32_ty, i32_ty],
    });
    let gstore1_ty = m.add_type(TypeSpec::Fn {
        ret: void_ty,
        params: vec![i32_ty, i64_ty, i32_ty, i32_ty, i32_ty],
    });
    let gstore3_ty = m.add_type(TypeSpec::Fn {
        ret: void_ty,
        params: vec![i32_ty, i64_ty, s3_i32, i32_ty, i32_ty],
    });
    let gstore4_ty = m.add_type(TypeSpec::Fn {
        ret: void_ty,
        params: vec![i32_ty, i64_ty, s4_i32, i32_ty, i32_ty],
    });
    let gatom_i_ty = m.add_type(TypeSpec::Fn {
        ret: i32_ty,
        params: vec![i32_ty, i64_ty, i32_ty],
    });
    let gatom_f_ty = m.add_type(TypeSpec::Fn {
        ret: f32_ty,
        params: vec![i32_ty, i64_ty, f32_ty],
    });

    let fn_main = m.add_function(main_ty, false, Some("main"));
    let fn_ch = m.add_function(create_h_ty, true, Some("dx.op.createHandle"));
    let fn_rld64 = m.add_function(raw_ld64_ty, true, Some("dx.op.rawBufferLoad.i64"));
    let fn_rst32 = m.add_function(raw_st32_ty, true, Some("dx.op.rawBufferStore.i32"));
    let fn_gld1 = m.add_function(gload1_ty, true, Some("xbox.global_load_dword_with_cache"));
    let fn_gld4 = m.add_function(gload4_ty, true, Some("xbox.global_load_dwordx4_with_cache"));
    let fn_sld1 = m.add_function(sload1_ty, true, Some("xbox.s_load_dword_with_cache"));
    let fn_gst1 = m.add_function(gstore1_ty, true, Some("xbox.global_store_dword_with_cache"));
    let fn_gst3 = m.add_function(
        gstore3_ty,
        true,
        Some("xbox.global_store_dwordx3_with_cache"),
    );
    let fn_gst4 = m.add_function(
        gstore4_ty,
        true,
        Some("xbox.global_store_dwordx4_with_cache"),
    );
    let fn_aadd = m.add_function(gatom_i_ty, true, Some("xbox.global_atomic_add"));
    let fn_asub = m.add_function(gatom_i_ty, true, Some("xbox.global_atomic_sub"));
    let fn_afmax = m.add_function(gatom_f_ty, true, Some("xbox.global_atomic_fmax"));
    let fn_afmin = m.add_function(gatom_f_ty, true, Some("xbox.global_atomic_fmin"));

    let c10 = m.add_const(i32_ty, ConstSpec::Int(10));
    let c20 = m.add_const(i32_ty, ConstSpec::Int(20));
    let c30 = m.add_const(i32_ty, ConstSpec::Int(30));
    let c40 = m.add_const(i32_ty, ConstSpec::Int(40));
    let c_s3 = m.add_const(s3_i32, ConstSpec::Aggregate(vec![c10, c20, c30]));
    let c_s4 = m.add_const(s4_i32, ConstSpec::Aggregate(vec![c10, c20, c30, c40]));

    m.set_entry_metadata(i32_ty, fn_main, [1, 1, 1]);

    let mut b = m.begin_body(1);
    let c0 = b.local_const(i32_ty, ConstSpec::Int(0));
    let c4 = b.local_const(i32_ty, ConstSpec::Int(4));
    let c8 = b.local_const(i32_ty, ConstSpec::Int(8));
    let c57 = b.local_const(i32_ty, ConstSpec::Int(i64::from(DXOP_CREATE_HANDLE)));
    let c139 = b.local_const(i32_ty, ConstSpec::Int(i64::from(DXOP_RAW_BUFFER_LOAD)));
    let c140 = b.local_const(i32_ty, ConstSpec::Int(i64::from(DXOP_RAW_BUFFER_STORE)));
    let c_uav_i8 = b.local_const(i8_ty, ConstSpec::Int(1));
    let c_false = b.local_const(i1_ty, ConstSpec::Int(0));
    let c_undef32 = b.local_const(i32_ty, ConstSpec::Undef);
    let cf1 = b.local_const(f32_ty, ConstSpec::Float(1.0f32.to_bits()));

    let h = b
        .call(fn_ch, &[c57, c_uav_i8, c0, c0, c_false], true)
        .unwrap();
    let ptr_res = b
        .call(fn_rld64, &[c139, h, c0, c_undef32, c_uav_i8, c8], true)
        .unwrap();
    let va = b.extractval(ptr_res, 0);

    let v1 = b.call(fn_gld1, &[c0, va, c0, c0], true).unwrap();
    let v4 = b.call(fn_gld4, &[c0, va, c0, c0], true).unwrap();
    let _v4_0 = b.extractval(v4, 0);
    let _vs = b.call(fn_sld1, &[c0, va, c0, c0], true).unwrap();
    b.call(fn_gst1, &[c0, va, v1, c0, c0], false);
    b.call(fn_gst3, &[c0, va, c_s3, c0, c0], false);
    b.call(fn_gst4, &[c0, va, c_s4, c0, c0], false);
    let _a1 = b.call(fn_aadd, &[c0, va, c4], true).unwrap();
    let _a2 = b.call(fn_asub, &[c0, va, c4], true).unwrap();
    let _a3 = b.call(fn_afmax, &[c0, va, cf1], true).unwrap();
    let _a4 = b.call(fn_afmin, &[c0, va, cf1], true).unwrap();

    b.call(
        fn_rst32,
        &[
            c140, h, c8, c_undef32, v1, c_undef32, c_undef32, c_undef32, c_uav_i8, c4,
        ],
        false,
    );
    b.ret_void();
    m.attach(fn_main, b);
    m.finish_compute()
}

/// Build a simple DXIL compute shader using a single `xbox.global_load_dword_with_cache` +
/// `xbox.global_store_dword_with_cache` + `xbox.global_atomic_add`.
fn build_minimal_va_dxbc() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    m.uav_res = true;
    let void_ty = m.add_type(TypeSpec::Void);
    let i1_ty = m.add_type(TypeSpec::Int(1));
    let i8_ty = m.add_type(TypeSpec::Int(8));
    let i32_ty = m.add_type(TypeSpec::Int(32));
    let i64_ty = m.add_type(TypeSpec::Int(64));
    let handle_ty = m.add_type(TypeSpec::Opaque);
    let res_i64x4 = m.add_type(TypeSpec::Struct(vec![
        i64_ty, i64_ty, i64_ty, i64_ty, i32_ty,
    ]));

    let main_ty = m.add_type(TypeSpec::Fn {
        ret: void_ty,
        params: vec![],
    });
    let create_h_ty = m.add_type(TypeSpec::Fn {
        ret: handle_ty,
        params: vec![i32_ty, i8_ty, i32_ty, i32_ty, i1_ty],
    });
    let raw_ld64_ty = m.add_type(TypeSpec::Fn {
        ret: res_i64x4,
        params: vec![i32_ty, handle_ty, i32_ty, i32_ty, i8_ty, i32_ty],
    });
    let gload1_ty = m.add_type(TypeSpec::Fn {
        ret: i32_ty,
        params: vec![i32_ty, i64_ty, i32_ty, i32_ty],
    });
    let gstore1_ty = m.add_type(TypeSpec::Fn {
        ret: void_ty,
        params: vec![i32_ty, i64_ty, i32_ty, i32_ty, i32_ty],
    });
    let gatom_i_ty = m.add_type(TypeSpec::Fn {
        ret: i32_ty,
        params: vec![i32_ty, i64_ty, i32_ty],
    });

    let fn_main = m.add_function(main_ty, false, Some("main"));
    let fn_ch = m.add_function(create_h_ty, true, Some("dx.op.createHandle"));
    let fn_rld64 = m.add_function(raw_ld64_ty, true, Some("dx.op.rawBufferLoad.i64"));
    let fn_gld1 = m.add_function(gload1_ty, true, Some("xbox.global_load_dword_with_cache"));
    let fn_gst1 = m.add_function(gstore1_ty, true, Some("xbox.global_store_dword_with_cache"));
    let fn_aadd = m.add_function(gatom_i_ty, true, Some("xbox.global_atomic_add"));

    m.set_entry_metadata(i32_ty, fn_main, [1, 1, 1]);

    let mut b = m.begin_body(1);
    let c0 = b.local_const(i32_ty, ConstSpec::Int(0));
    let c4 = b.local_const(i32_ty, ConstSpec::Int(4));
    let c8 = b.local_const(i32_ty, ConstSpec::Int(8));
    let c57 = b.local_const(i32_ty, ConstSpec::Int(i64::from(DXOP_CREATE_HANDLE)));
    let c139 = b.local_const(i32_ty, ConstSpec::Int(i64::from(DXOP_RAW_BUFFER_LOAD)));
    let c_uav_i8 = b.local_const(i8_ty, ConstSpec::Int(1));
    let c_false = b.local_const(i1_ty, ConstSpec::Int(0));
    let c_undef32 = b.local_const(i32_ty, ConstSpec::Undef);

    let h = b
        .call(fn_ch, &[c57, c_uav_i8, c0, c0, c_false], true)
        .unwrap();
    let ptr_res = b
        .call(fn_rld64, &[c139, h, c0, c_undef32, c_uav_i8, c8], true)
        .unwrap();
    let va = b.extractval(ptr_res, 0);
    let v = b.call(fn_gld1, &[c0, va, c0, c0], true).unwrap();
    b.call(fn_gst1, &[c0, va, v, c0, c0], false);
    let _old = b.call(fn_aadd, &[c0, va, c4], true).unwrap();
    b.ret_void();
    m.attach(fn_main, b);
    m.finish_compute()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn dxil_va_helper_shared_dont_inline_under_2000_words_and_validates() {
    let rs = uav_root_sig();
    let before = snapshot_dxil_va_pass_metrics();
    let dxbc = build_all_producers_va_dxbc();
    let spv = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, Some(&rs))
        .expect("compile all-producers VA compute shader");
    validate_spirv_vulkan13(&spv);

    let after = snapshot_dxil_va_pass_metrics();
    assert!(
        after.modules_translated > before.modules_translated,
        "translation pass metrics must record translated module"
    );

    let insts = iter_spv(&spv);
    assert!(
        !insts
            .iter()
            .any(|i| i.op == OP_CAPABILITY && i.ops == [CAP_INT64]),
        "VA helper must never emit Int64 capability"
    );

    // Count functions and verify exactly ONE `DontInline` VA helper exists (never inlined per call site).
    let mut fn_spans: Vec<(u32, u32, usize, usize)> = Vec::new();
    let mut cur: Option<(u32, u32, usize)> = None;
    for inst in &insts {
        if inst.op == OP_FUNCTION {
            cur = Some((inst.ops[1], inst.ops[2], inst.word_idx));
        } else if inst.op == OP_FUNCTION_END
            && let Some((fid, fctl, start)) = cur.take()
        {
            fn_spans.push((fid, fctl, start, inst.word_idx + 1));
        }
    }
    let dont_inline_fns: Vec<_> = fn_spans
        .iter()
        .filter(|&&(_, fctl, _, _)| (fctl & FUNC_CONTROL_DONT_INLINE) != 0)
        .collect();
    assert_eq!(
        dont_inline_fns.len(),
        2,
        "expected one shared DontInline VA helper function and its miss helper"
    );
    let &(helper_id, _, h_start, h_end) = dont_inline_fns[0];
    let helper_words = h_end - h_start;
    assert!(
        helper_words < 2000,
        "shared DontInline VA helper ({helper_words} words) must stay strictly under 2,000 words"
    );
    println!(
        "dxil_va_helper_words={helper_words} (all-producers total_module_words={})",
        spv.len()
    );
    // Helper must be strictly read-only (zero OpStore instructions).
    let helper_stores = insts
        .iter()
        .filter(|i| i.word_idx >= h_start && i.word_idx < h_end && i.op == OP_STORE)
        .count();
    assert_eq!(helper_stores, 0, "VA helper must contain zero OpStore ops");

    // Verify all 18 per-dword/atomic call sites call the single shared helper:
    // global_load(1) + global_loadx4(4) + s_load(1) + global_store(1) + global_storex3(3)
    // + global_storex4(4) + atomic_add(1) + atomic_sub(1) + atomic_fmax(1) + atomic_fmin(1) = 18.
    let helper_calls = insts
        .iter()
        .filter(|i| i.op == OP_FUNCTION_CALL && i.ops.get(2) == Some(&helper_id))
        .count();
    assert_eq!(
        helper_calls, 18,
        "expected all 18 unrooted sites to call the single helper"
    );

    let meta = parse_compute_spirv_meta_with_roots(&spv, Some(&rs.parameters));
    assert!(
        !meta.uses_unrooted_bda,
        "fully-guarded DXIL compute must be admitted"
    );
    assert!(
        meta.uses_va_translated_bda,
        "must report uses_va_translated_bda=true"
    );
    assert_eq!(
        meta.va_table_root_param,
        Some(rs.parameters.len() as u32),
        "private VA-table parameter must sit immediately after guest root params"
    );
    assert!(!meta.uses_unguarded_psb_bitcast);

    // Also verify PushConstant block layout when guest root signature carries static samplers:
    // 8 VA-table `u32` members sit strictly after guest parameters and BEFORE the trailing `uvec2`.
    let rs_with_sampler = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: vec![StaticSampler {
            shader_register: 0,
            register_space: 0,
            desc: SamplerDesc::default(),
        }],
    };
    let spv_s = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, Some(&rs_with_sampler))
        .expect("compile with static sampler");
    validate_spirv_vulkan13(&spv_s);
    let meta_s = parse_compute_spirv_meta_with_roots(&spv_s, Some(&rs_with_sampler.parameters));
    assert!(!meta_s.uses_unrooted_bda);
    assert!(meta_s.uses_va_translated_bda);
    assert_eq!(meta_s.va_table_root_param, Some(1));
    // Verify the PushConstant struct has shape `{ uvec4, u32 x 8, uvec2 }` (10 members total).
    let s_insts = iter_spv(&spv_s);
    let mut ptr_to_pointee = HashMap::new();
    let mut structs = HashMap::new();
    let mut int_tys = HashMap::new();
    let mut vec_tys = HashMap::new();
    let mut pc_struct_ty = None;
    for inst in &s_insts {
        match inst.op {
            OP_TYPE_INT => {
                int_tys.insert(inst.ops[0], (inst.ops[1], inst.ops[2]));
            }
            OP_TYPE_VECTOR => {
                vec_tys.insert(inst.ops[0], (inst.ops[1], inst.ops[2]));
            }
            OP_TYPE_STRUCT => {
                structs.insert(inst.ops[0], inst.ops[1..].to_vec());
            }
            OP_TYPE_POINTER => {
                ptr_to_pointee.insert(inst.ops[0], (inst.ops[1], inst.ops[2]));
            }
            OP_VARIABLE if inst.ops.get(2) == Some(&SC_PUSH_CONSTANT) => {
                pc_struct_ty = ptr_to_pointee.get(&inst.ops[0]).map(|&(_, pt)| pt);
            }
            _ => {}
        }
    }
    let members = structs
        .get(&pc_struct_ty.expect("PushConstant struct"))
        .expect("members");
    assert_eq!(members.len(), 1 + 8 + 1);
    assert_eq!(vec_tys.get(&members[0]).map(|&(_, n)| n), Some(4));
    for &m in &members[1..9] {
        assert_eq!(int_tys.get(&m), Some(&(32, 0)));
    }
    assert_eq!(vec_tys.get(&members[9]).map(|&(_, n)| n), Some(2));
}

#[test]
fn psb_analysis_structural_admission_admits_guarded_and_refuses_tampered() {
    let rs = uav_root_sig();
    let dxbc = build_minimal_va_dxbc();
    let spv = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, Some(&rs))
        .expect("compile minimal VA shader");
    validate_spirv_vulkan13(&spv);

    // 1. Valid module with guest root_params -> ADMITTED.
    let valid_meta = parse_compute_spirv_meta_with_roots(&spv, Some(&rs.parameters));
    assert!(!valid_meta.uses_unrooted_bda);
    assert!(valid_meta.uses_va_translated_bda);
    assert_eq!(valid_meta.va_table_root_param, Some(1));

    // 2. Without root_params -> REFUSED (cannot prove push constants are private).
    let no_roots = parse_compute_spirv_meta_with_roots(&spv, None);
    assert!(no_roots.uses_unrooted_bda);
    assert!(!no_roots.uses_va_translated_bda);
    assert_eq!(no_roots.va_table_root_param, None);

    // 3. Wrong root_params (claiming those 8 u32 push constants are guest constants!) -> REFUSED.
    let guest_claimed_roots = [
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 8,
        },
    ];
    let claimed = parse_compute_spirv_meta_with_roots(&spv, Some(&guest_claimed_roots));
    assert!(claimed.uses_unrooted_bda);
    assert!(!claimed.uses_va_translated_bda);

    // Locate bool true/false IDs and helper call sites in `spv`.
    let insts = iter_spv(&spv);
    let c_true = insts
        .iter()
        .find(|i| i.op == OP_CONSTANT_TRUE)
        .expect("true")
        .ops[1];
    let c_false = insts
        .iter()
        .find(|i| i.op == OP_CONSTANT_FALSE)
        .expect("false")
        .ops[1];
    let helper_id = insts
        .iter()
        .find(|i| i.op == OP_FUNCTION && (i.ops[2] & FUNC_CONTROL_DONT_INLINE) != 0)
        .expect("helper")
        .ops[1];
    let calls: Vec<_> = insts
        .iter()
        .filter(|i| i.op == OP_FUNCTION_CALL && i.ops.get(2) == Some(&helper_id))
        .collect();
    assert_eq!(
        calls.len(),
        3,
        "expected load + store + atomic helper calls"
    );

    // 4. Flipping the LOAD call's `is_write` from `false` to `true` -> REFUSED!
    {
        let mut tampered = spv.clone();
        let load_call = calls[0];
        assert_eq!(load_call.ops[5], c_false);
        tampered[load_call.word_idx + 1 + 5] = c_true;
        let meta = parse_compute_spirv_meta_with_roots(&tampered, Some(&rs.parameters));
        assert!(
            meta.uses_unrooted_bda,
            "load using is_write=true must be refused"
        );
        assert!(!meta.uses_va_translated_bda);
    }

    // 5. Flipping the STORE call's `is_write` from `true` to `false` -> REFUSED!
    {
        let mut tampered = spv.clone();
        let store_call = calls[1];
        assert_eq!(store_call.ops[5], c_true);
        tampered[store_call.word_idx + 1 + 5] = c_false;
        let meta = parse_compute_spirv_meta_with_roots(&tampered, Some(&rs.parameters));
        assert!(
            meta.uses_unrooted_bda,
            "store using is_write=false must be refused"
        );
        assert!(!meta.uses_va_translated_bda);
    }

    // 6. Breaking the atomic's `valid_id` selection guard (branching on `c_true` instead of
    //    `valid_id`) -> REFUSED!
    {
        let mut tampered = spv.clone();
        let main_id = insts
            .iter()
            .find(|i| i.op == OP_ENTRY_POINT)
            .expect("entry")
            .ops[1];
        let main_start = insts
            .iter()
            .find(|i| i.op == OP_FUNCTION && i.ops[1] == main_id)
            .expect("main fn")
            .word_idx;
        let atomic_br = insts
            .iter()
            .rev()
            .find(|i| i.word_idx > main_start && i.op == OP_BRANCH_CONDITIONAL)
            .expect("atomic selection branch");
        tampered[atomic_br.word_idx + 1] = c_true;
        let meta = parse_compute_spirv_meta_with_roots(&tampered, Some(&rs.parameters));
        assert!(meta.uses_unrooted_bda, "unguarded atomic must be refused");
        assert!(!meta.uses_va_translated_bda);
    }

    // 7. Partially-guarded module: inject ONE extra unguarded raw `OpBitcast` to `ptr PSB u32`
    //    from an unrooted `uvec2` inside `main` -> REFUSED!
    {
        let mut tampered = spv.clone();
        let ptr_psb_u32 = insts
            .iter()
            .find(|i| {
                i.op == OP_TYPE_POINTER && i.ops[1] == SC_PSB && {
                    let pt = i.ops[2];
                    insts.iter().any(|t| t.op == OP_TYPE_INT && t.ops[0] == pt)
                }
            })
            .expect("ptr psb u32")
            .ops[0];
        let guest_va_uvec2 = calls[0].ops[3];
        let main_id = insts
            .iter()
            .find(|i| i.op == OP_ENTRY_POINT)
            .expect("entry")
            .ops[1];
        let main_start = insts
            .iter()
            .find(|i| i.op == OP_FUNCTION && i.ops[1] == main_id)
            .expect("main fn")
            .word_idx;
        // Find the OpReturn at the end of main and insert an unguarded OpBitcast before it.
        let ret_inst = insts
            .iter()
            .rev()
            .find(|i| i.word_idx > main_start && i.op == 253)
            .expect("main OpReturn");
        let fresh_id = tampered[3];
        tampered[3] = fresh_id + 1;
        let raw_bitcast = [
            (4u32 << 16) | u32::from(OP_BITCAST),
            ptr_psb_u32,
            fresh_id,
            guest_va_uvec2,
        ];
        tampered.splice(ret_inst.word_idx..ret_inst.word_idx, raw_bitcast);
        let meta = parse_compute_spirv_meta_with_roots(&tampered, Some(&rs.parameters));
        assert!(
            meta.uses_unrooted_bda,
            "partially-guarded module must fail closed"
        );
        assert!(!meta.uses_va_translated_bda);
        assert!(meta.uses_unguarded_psb_bitcast);
    }

    // 8. Forged helper with `OpName "va_translate"` (not structurally valid) -> REFUSED!
    {
        let mut tampered = spv.clone();
        // Replace helper's `DontInline` control mask with `0` (None) — structurally invalid!
        let helper_fn_inst = insts
            .iter()
            .find(|i| i.op == OP_FUNCTION && i.ops[1] == helper_id)
            .expect("helper");
        tampered[helper_fn_inst.word_idx + 1 + 2] = 0;
        let meta = parse_compute_spirv_meta_with_roots(&tampered, Some(&rs.parameters));
        assert!(
            meta.uses_unrooted_bda,
            "non-DontInline helper must be refused"
        );
        assert!(!meta.uses_va_translated_bda);
    }

    // 9. Guest-derived table index bypass (`table_bda + (guest_lo << 5, guest_lo >> 27)`) AND
    //    mismatched shift operands (`(guest_lo << 5, mid >> 27)`) inside the helper -> REFUSED!
    {
        let helper_fn_inst = insts
            .iter()
            .find(|i| i.op == OP_FUNCTION && i.ops[1] == helper_id)
            .expect("helper");
        let helper_end_idx = insts
            .iter()
            .find(|i| i.word_idx > helper_fn_inst.word_idx && i.op == OP_FUNCTION_END)
            .expect("helper end")
            .word_idx;
        let p_guest_va = insts
            .iter()
            .find(|i| {
                i.word_idx > helper_fn_inst.word_idx && i.word_idx < helper_end_idx && i.op == 55
            })
            .expect("p_guest_va")
            .ops[1];
        let guest_lo = insts
            .iter()
            .find(|i| {
                i.word_idx > helper_fn_inst.word_idx
                    && i.word_idx < helper_end_idx
                    && i.op == 81
                    && i.ops.get(2) == Some(&p_guest_va)
                    && i.ops.get(3) == Some(&0)
            })
            .expect("guest_lo")
            .ops[1];
        // First `OpShiftLeftLogical` (196) and matching `OpShiftRightLogical` (194) in the helper
        // compute `(mid << 5, mid >> 27)`.
        let shl_inst = insts
            .iter()
            .find(|i| {
                i.word_idx > helper_fn_inst.word_idx && i.word_idx < helper_end_idx && i.op == 196
            })
            .expect("helper shl << 5");
        let mid_id = shl_inst.ops[2];
        let shr_inst = insts
            .iter()
            .find(|i| {
                i.word_idx > shl_inst.word_idx
                    && i.word_idx < helper_end_idx
                    && i.op == 194
                    && i.ops.get(2) == Some(&mid_id)
            })
            .expect("helper shr >> 27");

        // (a) Both shift operands replaced with `guest_lo` (unbounded guest-derived table index!).
        let mut tampered_both = spv.clone();
        tampered_both[shl_inst.word_idx + 1 + 2] = guest_lo;
        tampered_both[shr_inst.word_idx + 1 + 2] = guest_lo;
        let meta_both = parse_compute_spirv_meta_with_roots(&tampered_both, Some(&rs.parameters));
        assert!(
            meta_both.uses_unrooted_bda,
            "guest-derived table index `(guest_lo << 5, guest_lo >> 27)` must be refused"
        );
        assert!(!meta_both.uses_va_translated_bda);

        // (b) Only `<< 5` operand replaced with `guest_lo` (mismatched shift operands!).
        let mut tampered_shl = spv.clone();
        tampered_shl[shl_inst.word_idx + 1 + 2] = guest_lo;
        let meta_shl = parse_compute_spirv_meta_with_roots(&tampered_shl, Some(&rs.parameters));
        assert!(
            meta_shl.uses_unrooted_bda,
            "mismatched shift operands `(guest_lo << 5, mid >> 27)` must be refused"
        );
        assert!(!meta_shl.uses_va_translated_bda);
    }

    // 10. Bypassing the `VA_ENTRY_FLAG_WRITE_PROTECTED` check inside the DXIL helper (`#1051`)
    //     by replacing `p_is_write` in `write_denied = OpLogicalAnd(p_is_write, is_wp)` with
    //     `c_false` -> REFUSED!
    {
        let helper_fn_inst = insts
            .iter()
            .find(|i| i.op == OP_FUNCTION && i.ops[1] == helper_id)
            .expect("helper");
        let helper_end_idx = insts
            .iter()
            .find(|i| i.word_idx > helper_fn_inst.word_idx && i.op == OP_FUNCTION_END)
            .expect("helper end")
            .word_idx;
        let helper_params: Vec<_> = insts
            .iter()
            .filter(|i| {
                i.word_idx > helper_fn_inst.word_idx && i.word_idx < helper_end_idx && i.op == 55
            })
            .collect();
        assert_eq!(helper_params.len(), 3);
        let p_is_write = helper_params[2].ops[1];
        let write_denied = insts
            .iter()
            .find(|i| {
                i.word_idx > helper_fn_inst.word_idx
                    && i.word_idx < helper_end_idx
                    && i.op == 167 // OpLogicalAnd
                    && (i.ops.get(2) == Some(&p_is_write) || i.ops.get(3) == Some(&p_is_write))
            })
            .expect("write_denied OpLogicalAnd");
        let mut tampered_wp = spv.clone();
        if write_denied.ops[2] == p_is_write {
            tampered_wp[write_denied.word_idx + 1 + 2] = c_false;
        } else {
            tampered_wp[write_denied.word_idx + 1 + 3] = c_false;
        }
        let meta_wp = parse_compute_spirv_meta_with_roots(&tampered_wp, Some(&rs.parameters));
        assert!(
            meta_wp.uses_unrooted_bda,
            "DXIL helper bypassing VA_ENTRY_FLAG_WRITE_PROTECTED must be refused"
        );
        assert!(!meta_wp.uses_va_translated_bda);
    }
}

/// Wrapper around `MockHost` that counts `dispatch` calls and records `set_root_constants`
/// pushes without requiring Vulkan.
struct CountingMockHost {
    inner: MockHost,
    features: Features,
    dispatches: AtomicUsize,
    root_constants: Mutex<Vec<(u32, Vec<u32>)>>,
    global_barriers_count: AtomicUsize,
}

impl CountingMockHost {
    fn new() -> Self {
        let inner = MockHost::new();
        let mut features = inner.features().clone();
        features.global_barriers = true;
        Self {
            inner,
            features,
            dispatches: AtomicUsize::new(0),
            root_constants: Mutex::new(Vec::new()),
            global_barriers_count: AtomicUsize::new(0),
        }
    }

    fn dispatch_count(&self) -> usize {
        self.dispatches.load(Ordering::Relaxed)
    }
}

impl HostGpu for CountingMockHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
    }
    fn features(&self) -> &Features {
        &self.features
    }
    fn create_buffer(
        &self,
        desc: &gantry_host_api::resource::BufferDesc,
    ) -> GpuResult<gantry_host_api::BufferId> {
        self.inner.create_buffer(desc)
    }
    fn buffer_desc(
        &self,
        id: gantry_host_api::BufferId,
    ) -> GpuResult<gantry_host_api::resource::BufferDesc> {
        self.inner.buffer_desc(id)
    }
    fn buffer_address(&self, id: gantry_host_api::BufferId) -> GpuResult<u64> {
        self.inner.buffer_address(id)
    }
    fn map_buffer(
        &self,
        id: gantry_host_api::BufferId,
        offset: u64,
        size: u64,
    ) -> GpuResult<MappedRange<'_>> {
        self.inner.map_buffer(id, offset, size)
    }
    fn unmap_buffer(&self, mapped: MappedRange) {
        self.inner.unmap_buffer(mapped)
    }
    fn destroy_buffer(&self, id: gantry_host_api::BufferId) {
        self.inner.destroy_buffer(id)
    }
    fn create_texture(
        &self,
        desc: &gantry_host_api::resource::TextureDesc,
    ) -> GpuResult<gantry_host_api::TextureId> {
        self.inner.create_texture(desc)
    }
    fn texture_desc(
        &self,
        id: gantry_host_api::TextureId,
    ) -> GpuResult<gantry_host_api::resource::TextureDesc> {
        self.inner.texture_desc(id)
    }
    fn destroy_texture(&self, id: gantry_host_api::TextureId) {
        self.inner.destroy_texture(id)
    }
    fn create_texture_view(
        &self,
        desc: &gantry_host_api::resource::TextureViewDesc,
    ) -> GpuResult<gantry_host_api::TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, id: gantry_host_api::TextureViewId) {
        self.inner.destroy_texture_view(id)
    }
    fn create_descriptor_heap(
        &self,
        desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
    ) -> GpuResult<gantry_host_api::DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn write_descriptors(
        &self,
        heap: gantry_host_api::DescriptorHeapId,
        first: u32,
        descriptors: &[gantry_host_api::descriptor::Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
    }
    fn copy_descriptors(
        &self,
        copies: &[gantry_host_api::descriptor::DescriptorCopy],
    ) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
        self.inner.descriptors_written(range)
    }
    fn destroy_descriptor_heap(&self, id: gantry_host_api::DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(id)
    }
    fn create_root_signature(
        &self,
        desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
    ) -> GpuResult<gantry_host_api::RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, id: gantry_host_api::RootSignatureId) {
        self.inner.destroy_root_signature(id)
    }
    fn create_compute_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
    ) -> GpuResult<gantry_host_api::ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, id: gantry_host_api::ComputePipelineId) {
        self.inner.destroy_compute_pipeline(id)
    }
    fn create_graphics_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
    ) -> GpuResult<gantry_host_api::GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, id: gantry_host_api::GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(id)
    }
    fn create_command_list(
        &self,
        kind: CommandListKind,
    ) -> GpuResult<gantry_host_api::CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn begin_command_list(&self, id: gantry_host_api::CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(id)
    }
    fn end_command_list(&self, id: gantry_host_api::CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(id)
    }
    fn reset_command_list(&self, id: gantry_host_api::CommandListId) -> GpuResult<()> {
        self.inner.reset_command_list(id)
    }
    fn destroy_command_list(&self, id: gantry_host_api::CommandListId) {
        self.inner.destroy_command_list(id)
    }
    fn barriers(
        &self,
        cmd: gantry_host_api::CommandListId,
        barriers: &[gantry_host_api::command::Barrier],
    ) -> GpuResult<()> {
        self.inner.barriers(cmd, barriers)
    }
    fn global_barriers(
        &self,
        _cmd: gantry_host_api::CommandListId,
        _barriers: &[gantry_host_api::execution::GlobalBarrier],
    ) -> GpuResult<()> {
        self.global_barriers_count.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn copy_buffer(
        &self,
        cmd: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferCopy,
    ) -> GpuResult<()> {
        self.inner.copy_buffer(cmd, copy)
    }
    fn copy_texture(
        &self,
        cmd: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::TextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture(cmd, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        cmd: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_buffer_to_texture(cmd, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        cmd: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture_to_buffer(cmd, copy)
    }
    fn fill_buffer(
        &self,
        cmd: gantry_host_api::CommandListId,
        fill: &gantry_host_api::command::BufferFill,
    ) -> GpuResult<()> {
        self.inner.fill_buffer(cmd, fill)
    }
    fn clear_color_texture(
        &self,
        cmd: gantry_host_api::CommandListId,
        texture: gantry_host_api::TextureId,
        subresource: gantry_host_api::resource::SubresourceRange,
        color: gantry_host_api::command::ClearColor,
    ) -> GpuResult<()> {
        self.inner
            .clear_color_texture(cmd, texture, subresource, color)
    }
    fn clear_render_target(
        &self,
        cmd: gantry_host_api::CommandListId,
        view: gantry_host_api::TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(cmd, view, color)
    }
    fn clear_depth_stencil(
        &self,
        cmd: gantry_host_api::CommandListId,
        view: gantry_host_api::TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(cmd, view, depth, stencil)
    }
    fn resolve_texture(
        &self,
        cmd: gantry_host_api::CommandListId,
        resolve: &gantry_host_api::command::TextureResolve,
    ) -> GpuResult<()> {
        self.inner.resolve_texture(cmd, resolve)
    }
    fn begin_render_pass(
        &self,
        cmd: gantry_host_api::CommandListId,
        desc: &gantry_host_api::command::RenderPassDesc<'_>,
    ) -> GpuResult<()> {
        self.inner.begin_render_pass(cmd, desc)
    }
    fn end_render_pass(&self, cmd: gantry_host_api::CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(cmd)
    }
    fn set_descriptor_heaps(
        &self,
        cmd: gantry_host_api::CommandListId,
        heaps: &[gantry_host_api::DescriptorHeapId],
    ) -> GpuResult<()> {
        self.inner.set_descriptor_heaps(cmd, heaps)
    }
    fn bind_graphics_pipeline(
        &self,
        cmd: gantry_host_api::CommandListId,
        pipeline: gantry_host_api::GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_graphics_pipeline(cmd, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        cmd: gantry_host_api::CommandListId,
        pipeline: gantry_host_api::ComputePipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_compute_pipeline(cmd, pipeline)
    }
    fn set_root_constants(
        &self,
        cmd: gantry_host_api::CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.root_constants
            .lock()
            .unwrap()
            .push((constants.parameter, constants.data.to_vec()));
        self.inner.set_root_constants(cmd, constants)
    }
    fn set_root_descriptor(
        &self,
        cmd: gantry_host_api::CommandListId,
        descriptor: gantry_host_api::command::RootDescriptor,
    ) -> GpuResult<()> {
        self.inner.set_root_descriptor(cmd, descriptor)
    }
    fn set_descriptor_table(
        &self,
        cmd: gantry_host_api::CommandListId,
        table: gantry_host_api::command::DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.inner.set_descriptor_table(cmd, table)
    }
    fn set_viewports(
        &self,
        cmd: gantry_host_api::CommandListId,
        viewports: &[gantry_host_api::command::Viewport],
    ) -> GpuResult<()> {
        self.inner.set_viewports(cmd, viewports)
    }
    fn set_scissors(
        &self,
        cmd: gantry_host_api::CommandListId,
        scissors: &[gantry_host_api::command::ScissorRect],
    ) -> GpuResult<()> {
        self.inner.set_scissors(cmd, scissors)
    }
    fn set_vertex_buffers(
        &self,
        cmd: gantry_host_api::CommandListId,
        first_slot: u32,
        views: &[gantry_host_api::command::VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(cmd, first_slot, views)
    }
    fn set_index_buffer(
        &self,
        cmd: gantry_host_api::CommandListId,
        view: gantry_host_api::command::IndexBufferView,
    ) -> GpuResult<()> {
        self.inner.set_index_buffer(cmd, view)
    }
    fn draw(
        &self,
        cmd: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DrawArgs,
    ) -> GpuResult<()> {
        self.inner.draw(cmd, args)
    }
    fn draw_indexed(
        &self,
        cmd: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DrawIndexedArgs,
    ) -> GpuResult<()> {
        self.inner.draw_indexed(cmd, args)
    }
    fn dispatch(&self, cmd: gantry_host_api::CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.dispatches.fetch_add(1, Ordering::Relaxed);
        self.inner.dispatch(cmd, args)
    }
    fn draw_indirect(
        &self,
        cmd: gantry_host_api::CommandListId,
        args: gantry_host_api::command::IndirectArgs,
    ) -> GpuResult<()> {
        self.inner.draw_indirect(cmd, args)
    }
    fn draw_indexed_indirect(
        &self,
        cmd: gantry_host_api::CommandListId,
        args: gantry_host_api::command::IndirectArgs,
    ) -> GpuResult<()> {
        self.inner.draw_indexed_indirect(cmd, args)
    }
    fn dispatch_indirect(
        &self,
        cmd: gantry_host_api::CommandListId,
        address: u64,
    ) -> GpuResult<()> {
        self.dispatches.fetch_add(1, Ordering::Relaxed);
        self.inner.dispatch_indirect(cmd, address)
    }
    fn create_fence(&self, initial_value: u64) -> GpuResult<gantry_host_api::FenceId> {
        self.inner.create_fence(initial_value)
    }
    fn fence_value(&self, id: gantry_host_api::FenceId) -> GpuResult<u64> {
        self.inner.fence_value(id)
    }
    fn wait_fence(
        &self,
        id: gantry_host_api::FenceId,
        value: u64,
        timeout_ns: Option<u64>,
    ) -> GpuResult<()> {
        self.inner.wait_fence(id, value, timeout_ns)
    }
    fn signal_fence(&self, id: gantry_host_api::FenceId, value: u64) -> GpuResult<()> {
        self.inner.signal_fence(id, value)
    }
    fn destroy_fence(&self, id: gantry_host_api::FenceId) {
        self.inner.destroy_fence(id)
    }
    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        self.inner.submit(desc)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.inner.wait_idle()
    }
    fn create_swapchain(
        &self,
        desc: &gantry_host_api::swapchain::SwapchainDesc,
    ) -> GpuResult<gantry_host_api::SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, id: gantry_host_api::SwapchainId) {
        self.inner.destroy_swapchain(id)
    }
    fn swapchain_info(
        &self,
        id: gantry_host_api::SwapchainId,
    ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.swapchain_info(id)
    }
    fn acquire_next_image(
        &self,
        id: gantry_host_api::SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
        self.inner.acquire_next_image(id, timeout_ns)
    }
    fn present(
        &self,
        id: gantry_host_api::SwapchainId,
        image: gantry_host_api::swapchain::AcquiredImage,
    ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
        self.inner.present(id, image)
    }
    fn resize_swapchain(
        &self,
        id: gantry_host_api::SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.resize_swapchain(id, width, height)
    }
}

unsafe fn com_release(ptr: *mut c_void) {
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) };
}

#[test]
fn xbox_va_translated_compute_admits_syncs_at_submit_and_resubmits_while_unrooted_stays_blocked() {
    let counting = Arc::new(CountingMockHost::new());
    let host: Arc<dyn HostGpu> = counting.clone();
    let rt_ctx = D3D12RuntimeContext::new(Arc::clone(&host), Arc::new(FrameSink::new()), None);
    let _rt_guard = rt_ctx.enter();

    let mut riid_bytes = [0u8; 16];
    riid_bytes[0..4].copy_from_slice(&IID_ID3D12DEVICE.data1.to_le_bytes());
    riid_bytes[4..6].copy_from_slice(&IID_ID3D12DEVICE.data2.to_le_bytes());
    riid_bytes[6..8].copy_from_slice(&IID_ID3D12DEVICE.data3.to_le_bytes());
    riid_bytes[8..16].copy_from_slice(&IID_ID3D12DEVICE.data4);
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &riid_bytes,
                &mut dev_ptr,
            )
        },
        S_OK
    );
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };

    let rs = uav_root_sig();
    let nyrs = rs.encode();
    let dxbc = build_minimal_va_dxbc();

    // Build an unguarded raw SPIR-V compute module simulating an unrooted FSSM/GFX10 shader (#935).
    let unguarded_spv: Vec<u32> = vec![
        SPIRV_MAGIC,
        0x0001_0600,
        0,
        20,
        0,
        (2 << 16) | 17,
        1, // Capability Shader
        (2 << 16) | 17,
        5347, // Capability PhysicalStorageBufferAddresses
        (3 << 16) | 14,
        2,
        1, // MemoryModel PhysicalStorageBuffer64 GLSL450
        (5 << 16) | 15,
        5,
        1,
        u32::from_le_bytes(*b"main"),
        0, // OpEntryPoint GLCompute %1 "main"
        (6 << 16) | 16,
        1,
        17,
        1,
        1,
        1, // LocalSize 1,1,1
        (2 << 16) | 19,
        2, // %2 = void
        (3 << 16) | 33,
        3,
        2, // %3 = fn() -> void
        (4 << 16) | 21,
        4,
        32,
        0, // %4 = u32
        (4 << 16) | 23,
        5,
        4,
        2, // %5 = uvec2
        (4 << 16) | 32,
        6,
        SC_PSB,
        4, // %6 = ptr PSB u32
        (4 << 16) | 43,
        4,
        7,
        0x1000, // %7 = 0x1000
        (5 << 16) | 44,
        5,
        8,
        7,
        7, // %8 = uvec2(0x1000, 0x1000)
        (5 << 16) | 54,
        2,
        1,
        0,
        3, // OpFunction %1
        (2 << 16) | 248,
        9, // OpLabel %9
        (4 << 16) | 124,
        6,
        10,
        8, // OpBitcast %6 %10 %8 (UNROOTED!)
        (6 << 16) | 61,
        4,
        11,
        10,
        2,
        4,               // OpLoad
        (1 << 16) | 253, // OpReturn
        (1 << 16) | 56,  // OpFunctionEnd
    ];
    let unguarded_bytes: Vec<u8> = unguarded_spv.iter().flat_map(|w| w.to_le_bytes()).collect();

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev_ptr;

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
        let mut buf_ptr: *mut c_void = std::ptr::null_mut();
        let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut buf_ptr
            ),
            S_OK
        );
        let buf_va = ((*(*(buf_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl)
            .get_gpu_virtual_address)(buf_ptr);

        // Create VA-translated DXIL compute PSO (deferred on Xbox -> resolves on first bind!).
        let va_pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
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
        let mut va_pso: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_compute_pipeline_state)(
                dp,
                &va_pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut va_pso
            ),
            S_OK
        );

        // Create unguarded raw SPIR-V compute PSO (simulating #935 unrooted FSSM/GFX10).
        let unguarded_pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: unguarded_bytes.as_ptr() as *const c_void,
                byte_length: unguarded_bytes.len(),
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        let mut unguarded_pso: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_compute_pipeline_state)(
                dp,
                &unguarded_pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut unguarded_pso
            ),
            S_OK
        );

        // Xbox command list uses XBOX_CMDLIST_VTBL; use desktop vtable wrappers only for non-shifted
        // slots, or invoke via the Xbox vtable directly!
        let xvt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let xvt_xbox =
            &*(xvt as *const _ as *const nyxia_d3d12::cmdlist::ID3D12XboxGraphicsCommandListVtbl);

        // 1. Record VA-translated dispatch, Close, and Reset WITHOUT submitting:
        //    `current_va_table_binding()` MUST remain `None` (strict #933 P1 contract)!
        (xvt_xbox.set_pipeline_state)(cl_ptr, va_pso);
        (xvt_xbox.set_compute_root_signature)(cl_ptr, rs_ptr);
        (xvt_xbox.set_compute_root_unordered_access_view)(cl_ptr, 0, buf_va);
        (xvt_xbox.dispatch)(cl_ptr, 1, 1, 1);
        assert_eq!(
            counting.dispatch_count(),
            1,
            "VA-translated DXIL compute must be admitted on Xbox"
        );
        assert!(
            dev.state.va_table.current_va_table_binding().is_none(),
            "VA table must NOT be published before ExecuteCommandLists!"
        );
        assert_eq!((xvt_xbox.close)(cl_ptr), S_OK);
        assert!(
            dev.state.va_table.current_va_table_binding().is_none(),
            "VA table must NOT be published on Close() alone!"
        );
        assert_eq!(
            (xvt_xbox.reset)(cl_ptr, alloc_ptr, std::ptr::null_mut()),
            S_OK
        );
        assert!(
            dev.state.va_table.current_va_table_binding().is_none(),
            "Reset() without submit must discard upload without publishing!"
        );

        // 2. Record VA-translated dispatch, re-bind compute root signature (must clear
        //    `bound_va_table_state` and re-push VA-table root constants on the next dispatch even
        //    without a PSO or table-version change!), then unguarded dispatch (which MUST skip!),
        //    Close, and Submit via ExecuteCommandLists!
        let va_pc_before = counting
            .root_constants
            .lock()
            .unwrap()
            .iter()
            .filter(|(param, data)| *param == 1 && data.len() == 8)
            .count();
        (xvt_xbox.set_pipeline_state)(cl_ptr, va_pso);
        (xvt_xbox.set_compute_root_signature)(cl_ptr, rs_ptr);
        (xvt_xbox.set_compute_root_unordered_access_view)(cl_ptr, 0, buf_va);
        (xvt_xbox.dispatch)(cl_ptr, 1, 1, 1);
        assert_eq!(counting.dispatch_count(), 2);

        // Re-setting the compute root signature invalidates `bound_va_table_state` so the next
        // dispatch re-pushes parameter 1 (`8` dwords) even though PSO and table version are unchanged.
        (xvt_xbox.set_compute_root_signature)(cl_ptr, rs_ptr);
        (xvt_xbox.set_compute_root_unordered_access_view)(cl_ptr, 0, buf_va);
        (xvt_xbox.dispatch)(cl_ptr, 1, 1, 1);
        assert_eq!(counting.dispatch_count(), 3);
        let va_pc_after = counting
            .root_constants
            .lock()
            .unwrap()
            .iter()
            .filter(|(param, data)| *param == 1 && data.len() == 8)
            .count();
        assert_eq!(
            va_pc_after - va_pc_before,
            2,
            "SetComputeRootSignature must clear bound_va_table_state and re-push VA root constants"
        );

        (xvt_xbox.set_pipeline_state)(cl_ptr, unguarded_pso);
        (xvt_xbox.dispatch)(cl_ptr, 1, 1, 1);
        assert_eq!(
            counting.dispatch_count(),
            3,
            "unguarded/unrooted compute PSO MUST remain strictly fail-closed on Xbox!"
        );
        assert_eq!((xvt_xbox.close)(cl_ptr), S_OK);
        assert!(dev.state.va_table.current_va_table_binding().is_none());

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());

        // NOW active VA table MUST be published!
        let binding = dev
            .state
            .va_table
            .current_va_table_binding()
            .expect("VA table must be published strictly after ExecuteCommandLists succeeds");
        assert!(binding.header.entry_count >= 1);
        assert_ne!(binding.header.table_bda, 0);
        assert_ne!(binding.header.zero_sentinel_bda, 0);
        assert_ne!(binding.header.sink_sentinel_bda, 0);

        // Verify the recorded host commands carried SetRootConstants(param=1, 8 dwords) and a
        // global upload visibility barrier.
        let saw_va_pc = counting
            .root_constants
            .lock()
            .unwrap()
            .iter()
            .any(|(param, data)| *param == 1 && data.len() == 8);
        assert!(
            saw_va_pc,
            "expected private 8-dword VA-table root constants at parameter 1"
        );
        assert!(
            counting.global_barriers_count.load(Ordering::Relaxed) >= 1,
            "expected transfer->compute global barrier for VA table upload"
        );

        // 3. Closed command-list resubmission (second ExecuteCommandLists without Reset) must
        //    replay cleanly with live VA-table root constants and execute the 2 VA dispatches again!
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!(
            counting.dispatch_count(),
            5,
            "resubmitted closed VA-translated command list must replay and dispatch cleanly"
        );

        com_release(unguarded_pso);
        com_release(va_pso);
        com_release(buf_ptr);
        com_release(rs_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
        com_release(dev_ptr);
    }
}

/// The DXIL translate helper records what misses like the FSSM one: a load, a store and an atomic
/// add through one address.
#[test]
fn dxil_translate_helper_records_the_accesses_that_miss() {
    use nyxia_d3d12::cmdlist::va_table::{VA_ENTRY_FLAG_WRITE_PROTECTED, VaTableEntry};
    use spirv_interp::MissRecord;
    use std::collections::BTreeMap;

    let rs = uav_root_sig();
    let words = compile_dxil_to_spirv(&build_minimal_va_dxbc(), ShaderStage::Compute, Some(&rs))
        .expect("compile");
    validate_spirv_vulkan13(&words);

    const GUEST: u64 = 0x0000_0009_0000_0000;
    const HOST: u64 = 0x0000_0020_0000_0000;
    const UAV: u64 = 0x0000_0001_0000_0000;
    const TABLE: u64 = 0x0000_0002_0000_0000;
    const ZERO: u64 = 0x0000_0003_0000_0000;
    const SINK: u64 = 0x0000_0003_8000_0000;
    // Region 0x12_3456, slot 0x56.
    const FAR: u64 = 0x0000_0012_3456_7890;

    let run = |va: u64, flags: u64| {
        let mut memory = BTreeMap::new();
        let mut put = |address: u64, values: &[u32]| {
            for (i, &value) in (0u64..).zip(values) {
                memory.insert(address + 4 * i, value);
            }
        };
        let entry = VaTableEntry {
            guest_va_start: GUEST,
            byte_len: 0x1000,
            host_bda_start: HOST,
            flags,
        };
        let entry: Vec<u32> = entry
            .to_le_bytes()
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        put(TABLE, &entry);
        put(UAV, &[va as u32, (va >> 32) as u32]);
        let push: [u32; 12] = [
            UAV as u32,
            (UAV >> 32) as u32,
            4096,
            0,
            TABLE as u32,
            (TABLE >> 32) as u32,
            1,
            0,
            ZERO as u32,
            (ZERO >> 32) as u32,
            SINK as u32,
            (SINK >> 32) as u32,
        ];
        spirv_interp::run(&words, &push, &mut memory);
        spirv_interp::miss_record(&memory, SINK)
    };

    assert_eq!(run(GUEST + 0x40, 0), MissRecord::default(), "hit");
    assert_eq!(run(0, 0), MissRecord::default(), "null address");
    assert_eq!(
        run(FAR, 0),
        MissRecord {
            reads: 1,
            writes: 2,
            read_regions: vec![(0x56, 0x12_3456)],
            write_regions: vec![(0x56, 0x12_3456)],
        },
        "one read miss, two write misses"
    );
    assert_eq!(
        run(GUEST + 0x40, VA_ENTRY_FLAG_WRITE_PROTECTED),
        MissRecord {
            writes: 2,
            write_regions: vec![(0, 0x9_0000)],
            ..MissRecord::default()
        },
        "write-protected"
    );
}
