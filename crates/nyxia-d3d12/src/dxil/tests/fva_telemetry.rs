//! Clean-room unit tests for `#1136`: opt-in `F_va` telemetry counters in the DXIL
//! shared `DontInline` VA->BDA translation helper.

use std::collections::HashMap;
use std::io::Write;
use std::process::Command;

use gantry_host_api::descriptor::SamplerDesc;
use gantry_host_api::pipeline::{ShaderStage, StaticSampler};

use super::*;
use crate::dxbc::{SpvBuilder, compile_dxbc_to_spirv_with_root_options_meta};
use crate::pipeline::parse_compute_spirv_meta_with_roots;
use crate::pipeline::scan_mutating_va_sources;
use crate::root_sig::{NyrsRootSignature, RootParamMeta};
use crate::shader::{ShaderCompileOptions, compile_shader_blob_with_root_options_meta};

const OP_TYPE_INT: u16 = 21;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_POINTER: u16 = 32;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_CONVERT_U_TO_PTR: u16 = 120;
const OP_ATOMIC_I_ADD: u16 = 234;
const CAP_INT64: u32 = 11;
const FUNC_CONTROL_DONT_INLINE: u32 = 2;
const SC_PUSH_CONSTANT: u32 = 9;
const DEC_OFFSET: u32 = 35;
const OP_MEMBER_DECORATE: u16 = 72;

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
    Int(u32),
    Opaque,
    Struct(Vec<usize>),
    Fn { ret: usize, params: Vec<usize> },
}

#[derive(Clone)]
enum ConstSpec {
    Int(i64),
    Undef,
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

type EntryMd = (usize, usize, [u32; 3], Vec<(i64, usize)>);
type TypeInfoMap = HashMap<u32, (u32, u32)>;

struct ModuleBuilder {
    types: Vec<TypeSpec>,
    funcs: Vec<FnDef>,
    global_consts: Vec<(usize, ConstSpec)>,
    next_global_val: usize,
    entry_md: Option<EntryMd>,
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
                    ConstSpec::Undef => bw.unabbrev(3, &[]),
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
            bw.unabbrev(2, &[i32_t, find_c(4)]); // md 1
            bw.unabbrev(2, &[i32_t, find_c(i64::from(tg[0]))]); // md 2
            bw.unabbrev(2, &[i32_t, find_c(i64::from(tg[1]))]); // md 3
            bw.unabbrev(2, &[i32_t, find_c(i64::from(tg[2]))]); // md 4
            bw.unabbrev(3, &[3, 4, 5]); // md 5
            bw.unabbrev(3, &[2, 6]); // md 6
            bw.unabbrev(2, &[main_t, main_val as u64]); // md 7
            bw.unabbrev(3, &[8, 1, 0, 0, 7]); // md 8
            bw.unabbrev_str(4, &[], "dx.entryPoints");
            bw.unabbrev(10, &[8]);
            if self.uav_res {
                bw.unabbrev_str(1, &[], "u0"); // md 9
                bw.unabbrev(2, &[i32_t, find_c(0)]); // md 10
                bw.unabbrev(2, &[i32_t, find_c(1)]); // md 11
                bw.unabbrev(2, &[i32_t, find_c(11)]); // md 12
                bw.unabbrev(3, &[11, 0, 10, 11, 11, 12, 13, 0, 0]); // md 13
                bw.unabbrev(3, &[14]); // md 14
                bw.unabbrev(3, &[0, 15, 0, 0]); // md 15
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
                            ConstSpec::Undef => bw.unabbrev(3, &[]),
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

struct SpvInst {
    op: u16,
    ops: Vec<u32>,
}

fn iter_spv(words: &[u32]) -> Vec<SpvInst> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let head = words[i];
        let wc = (head >> 16) as usize;
        let op = (head & 0xFFFF) as u16;
        assert!(wc >= 1 && i + wc <= words.len());
        out.push(SpvInst {
            op,
            ops: words[i + 1..i + wc].to_vec(),
        });
        i += wc;
    }
    out
}

fn validate_spirv_vulkan13(words: &[u32]) {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let tmp = std::env::temp_dir().join(format!(
        "nyxia_dxil_fva_telem_{}_{}.spv",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::File::create(&tmp)
        .unwrap()
        .write_all(&bytes)
        .unwrap();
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

fn uav_root_sig_with_static_sampler() -> NyrsRootSignature {
    NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: vec![StaticSampler {
            shader_register: 0,
            register_space: 0,
            desc: SamplerDesc::default(),
        }],
    }
}

/// Build a clean-room DXIL compute shader reading a 64-bit guest VA from `u0` and issuing
/// `xbox.global_load_dword_with_cache`, `xbox.global_store_dword_with_cache`, and
/// `xbox.global_atomic_add`.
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
    let c57 = b.local_const(i32_ty, ConstSpec::Int(57));
    let c139 = b.local_const(i32_ty, ConstSpec::Int(139));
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

/// Build a clean-room DXIL compute shader reading a 64-bit guest VA from root constants `b0`
/// via `dx.op.cbufferLoadLegacy.i64` and issuing `xbox.global_store_dword_with_cache`.
fn build_cbv_va_dxbc() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let void_ty = m.add_type(TypeSpec::Void);
    let i1_ty = m.add_type(TypeSpec::Int(1));
    let i8_ty = m.add_type(TypeSpec::Int(8));
    let i32_ty = m.add_type(TypeSpec::Int(32));
    let i64_ty = m.add_type(TypeSpec::Int(64));
    let handle_ty = m.add_type(TypeSpec::Opaque);
    let pair_i64 = m.add_type(TypeSpec::Struct(vec![i64_ty, i64_ty]));

    let main_ty = m.add_type(TypeSpec::Fn {
        ret: void_ty,
        params: vec![],
    });
    let create_h_ty = m.add_type(TypeSpec::Fn {
        ret: handle_ty,
        params: vec![i32_ty, i8_ty, i32_ty, i32_ty, i1_ty],
    });
    let cb_ld_ty = m.add_type(TypeSpec::Fn {
        ret: pair_i64,
        params: vec![i32_ty, handle_ty, i32_ty],
    });
    let gstore1_ty = m.add_type(TypeSpec::Fn {
        ret: void_ty,
        params: vec![i32_ty, i64_ty, i32_ty, i32_ty, i32_ty],
    });

    let fn_main = m.add_function(main_ty, false, Some("main"));
    let fn_ch = m.add_function(create_h_ty, true, Some("dx.op.createHandle"));
    let fn_cbld = m.add_function(cb_ld_ty, true, Some("dx.op.cbufferLoadLegacy.i64"));
    let fn_gst1 = m.add_function(gstore1_ty, true, Some("xbox.global_store_dword_with_cache"));

    m.set_entry_metadata(i32_ty, fn_main, [1, 1, 1]);

    let mut b = m.begin_body(1);
    let c0 = b.local_const(i32_ty, ConstSpec::Int(0));
    let c57 = b.local_const(i32_ty, ConstSpec::Int(57));
    let c59 = b.local_const(i32_ty, ConstSpec::Int(59));
    let c_cbv_i8 = b.local_const(i8_ty, ConstSpec::Int(2));
    let c_false = b.local_const(i1_ty, ConstSpec::Int(0));

    let h = b
        .call(fn_ch, &[c57, c_cbv_i8, c0, c0, c_false], true)
        .unwrap();
    let pair = b.call(fn_cbld, &[c59, h, c0], true).unwrap();
    let va = b.extractval(pair, 0);
    b.call(fn_gst1, &[c0, va, c0, c0, c0], false);
    b.ret_void();
    m.attach(fn_main, b);
    m.finish_compute()
}

/// Build a clean-room DXIL compute shader using a constant 64-bit guest VA and no root bindings.
fn build_const_va_no_root_dxbc() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let void_ty = m.add_type(TypeSpec::Void);
    let i32_ty = m.add_type(TypeSpec::Int(32));
    let i64_ty = m.add_type(TypeSpec::Int(64));
    let main_ty = m.add_type(TypeSpec::Fn {
        ret: void_ty,
        params: vec![],
    });
    let gstore1_ty = m.add_type(TypeSpec::Fn {
        ret: void_ty,
        params: vec![i32_ty, i64_ty, i32_ty, i32_ty, i32_ty],
    });
    let fn_main = m.add_function(main_ty, false, Some("main"));
    let fn_gst1 = m.add_function(gstore1_ty, true, Some("xbox.global_store_dword_with_cache"));
    m.set_entry_metadata(i32_ty, fn_main, [1, 1, 1]);
    let mut b = m.begin_body(1);
    let c0 = b.local_const(i32_ty, ConstSpec::Int(0));
    let c_va = b.local_const(i64_ty, ConstSpec::Int(0x1000));
    b.call(fn_gst1, &[c0, c_va, c0, c0, c0], false);
    b.ret_void();
    m.attach(fn_main, b);
    m.finish_compute()
}

/// Build a clean-room DXIL compute shader with NO unrooted console memory operations.
fn build_non_va_compute_dxbc() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    m.uav_res = true;
    let void_ty = m.add_type(TypeSpec::Void);
    let i32_ty = m.add_type(TypeSpec::Int(32));
    let main_ty = m.add_type(TypeSpec::Fn {
        ret: void_ty,
        params: vec![],
    });
    let fn_main = m.add_function(main_ty, false, Some("main"));
    m.set_entry_metadata(i32_ty, fn_main, [1, 1, 1]);
    let mut b = m.begin_body(1);
    b.ret_void();
    m.attach(fn_main, b);
    m.finish_compute()
}

fn inspect_pc_struct(words: &[u32]) -> (Vec<u32>, Vec<u32>, TypeInfoMap, TypeInfoMap) {
    let insts = iter_spv(words);
    let mut ptr_to_pointee = HashMap::new();
    let mut structs = HashMap::new();
    let mut member_offsets: HashMap<(u32, u32), u32> = HashMap::new();
    let mut int_tys = HashMap::new();
    let mut vec_tys = HashMap::new();
    let mut pc_struct_ty = None;
    for inst in &insts {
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
            OP_MEMBER_DECORATE if inst.ops.len() == 4 && inst.ops[2] == DEC_OFFSET => {
                member_offsets.insert((inst.ops[0], inst.ops[1]), inst.ops[3]);
            }
            OP_VARIABLE if inst.ops.get(2) == Some(&SC_PUSH_CONSTANT) => {
                pc_struct_ty = ptr_to_pointee.get(&inst.ops[0]).map(|&(_, pt)| pt);
            }
            _ => {}
        }
    }
    let st_ty = pc_struct_ty.expect("PushConstant struct");
    let members = structs.get(&st_ty).expect("PushConstant members").clone();
    let offsets = (0..members.len())
        .map(|i| *member_offsets.get(&(st_ty, i as u32)).expect("offset"))
        .collect();
    (members, offsets, int_tys, vec_tys)
}

#[test]
fn dxil_fva_telemetry_disabled_is_byte_identical_and_zero_overhead() {
    let rs = uav_root_sig();
    let dxbc = build_minimal_va_dxbc();

    let spv_default =
        compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, Some(&rs)).expect("default compile");
    let spv_dxbc = compile_dxbc_to_spirv_with_root_options_meta(
        &dxbc,
        ShaderStage::Compute,
        Some(&rs),
        ShaderCompileOptions::default(),
    )
    .expect("dxbc compile")
    .words;
    let spv_blob = compile_shader_blob_with_root_options_meta(
        &dxbc,
        ShaderStage::Compute,
        Some(&rs),
        ShaderCompileOptions::default(),
    )
    .expect("blob compile")
    .words;

    assert_eq!(spv_default, spv_dxbc);
    assert_eq!(spv_default, spv_blob);

    let insts = iter_spv(&spv_default);
    assert!(
        !insts
            .iter()
            .any(|i| i.op == OP_CAPABILITY && i.ops == [CAP_INT64]),
        "default emission must not emit OpCapability Int64"
    );
    assert!(
        !insts.iter().any(|i| i.op == OP_CONVERT_U_TO_PTR),
        "default emission must not emit OpConvertUToPtr"
    );
    let dont_inline_count = insts
        .iter()
        .filter(|i| i.op == OP_FUNCTION && (i.ops[2] & FUNC_CONTROL_DONT_INLINE) != 0)
        .count();
    assert_eq!(
        dont_inline_count, 2,
        "the translate helper and its miss helper"
    );

    let meta = parse_compute_spirv_meta_with_roots(&spv_default, Some(&rs.parameters));
    assert!(!meta.uses_unrooted_bda);
    assert!(meta.uses_va_translated_bda);
    assert!(meta.mutating_va_translated);
    assert_eq!(meta.va_table_root_param, Some(1));
    assert_eq!(meta.bvh_telemetry_root_param, None);
}

#[test]
fn dxil_fva_telemetry_enabled_validates_and_matches_guards_with_and_without_static_sampler() {
    let dxbc = build_minimal_va_dxbc();
    let opts = ShaderCompileOptions {
        bvh_telemetry: true,
        ..ShaderCompileOptions::default()
    };

    // Case 1: no static samplers -> { uvec4, u32 x 8, u32 x 2 }
    let rs = uav_root_sig();
    let spv =
        compile_shader_blob_with_root_options_meta(&dxbc, ShaderStage::Compute, Some(&rs), opts)
            .expect("compile with bvh_telemetry")
            .words;
    validate_spirv_vulkan13(&spv);

    let insts = iter_spv(&spv);
    assert!(
        insts
            .iter()
            .any(|i| i.op == OP_CAPABILITY && i.ops == [CAP_INT64]),
        "telemetry emission must declare OpCapability Int64"
    );
    let dont_inline_count = insts
        .iter()
        .filter(|i| i.op == OP_FUNCTION && (i.ops[2] & FUNC_CONTROL_DONT_INLINE) != 0)
        .count();
    assert_eq!(
        dont_inline_count, 4,
        "expected guarded_phys_atomic_helper, guarded_fva_miss_sample_helper, F_va and its miss \
         helper"
    );
    assert!(
        insts.iter().any(|i| i.op == OP_CONVERT_U_TO_PTR),
        "expected OpConvertUToPtr in guarded_phys_atomic_helper"
    );
    assert!(
        insts.iter().any(|i| i.op == OP_ATOMIC_I_ADD),
        "expected OpAtomicIAdd in guarded_phys_atomic_helper"
    );
    assert!(insts.iter().any(|i| i.op == OP_FUNCTION_END));

    let (members, offsets, int_tys, vec_tys) = inspect_pc_struct(&spv);
    assert_eq!(members.len(), 1 + 8 + 2);
    assert_eq!(vec_tys.get(&members[0]).map(|&(_, n)| n), Some(4));
    for &m in &members[1..11] {
        assert_eq!(int_tys.get(&m), Some(&(32, 0)));
    }
    assert_eq!(offsets[9], 16 + 8 * 4);
    assert_eq!(offsets[10], 16 + 9 * 4);

    let meta = parse_compute_spirv_meta_with_roots(&spv, Some(&rs.parameters));
    assert!(!meta.uses_unrooted_bda);
    assert!(meta.uses_va_translated_bda);
    assert!(meta.mutating_va_translated);
    assert!(!meta.uses_unguarded_psb_bitcast);
    assert_eq!(meta.va_table_root_param, Some(1));
    assert_eq!(meta.bvh_telemetry_root_param, Some(2));

    // Also verify `scan_mutating_va_sources` still recognizes `F_va` and returns the exact
    // mutating root-constant VA pair when `bvh_telemetry: true` is active.
    let cbv_dxbc = build_cbv_va_dxbc();
    let rs_cbv = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        }],
        static_samplers: Vec::new(),
    };
    let spv_cbv_off = compile_dxbc_to_spirv_with_root_options_meta(
        &cbv_dxbc,
        ShaderStage::Compute,
        Some(&rs_cbv),
        ShaderCompileOptions::default(),
    )
    .expect("cbv va off")
    .words;
    let spv_cbv_on = compile_dxbc_to_spirv_with_root_options_meta(
        &cbv_dxbc,
        ShaderStage::Compute,
        Some(&rs_cbv),
        opts,
    )
    .expect("cbv va on")
    .words;
    validate_spirv_vulkan13(&spv_cbv_on);
    let scan_off = scan_mutating_va_sources(&spv_cbv_off, &rs_cbv.parameters);
    let scan_on = scan_mutating_va_sources(&spv_cbv_on, &rs_cbv.parameters);
    assert_eq!(scan_off, scan_on);
    assert_eq!(scan_on.root_const_va_pairs.len(), 1);
    assert_eq!(scan_on.root_const_va_pairs[0].lo_param, 0);
    assert_eq!(scan_on.root_const_va_pairs[0].lo_dword, 0);
    assert_eq!(scan_on.root_const_va_pairs[0].hi_param, 0);
    assert_eq!(scan_on.root_const_va_pairs[0].hi_dword, 1);
    let meta_cbv_on = parse_compute_spirv_meta_with_roots(&spv_cbv_on, Some(&rs_cbv.parameters));
    assert!(meta_cbv_on.uses_va_translated_bda);
    assert!(meta_cbv_on.mutating_va_translated);
    assert_eq!(meta_cbv_on.va_table_root_param, Some(1));
    assert_eq!(meta_cbv_on.bvh_telemetry_root_param, Some(2));

    // Case 2: with trailing static sampler -> { uvec4, u32 x 8, u32 x 2, uvec2 }
    let rs_samp = uav_root_sig_with_static_sampler();
    let spv_samp = compile_dxbc_to_spirv_with_root_options_meta(
        &dxbc,
        ShaderStage::Compute,
        Some(&rs_samp),
        opts,
    )
    .expect("compile with static sampler and bvh_telemetry")
    .words;
    validate_spirv_vulkan13(&spv_samp);

    let (members_s, offsets_s, int_tys_s, vec_tys_s) = inspect_pc_struct(&spv_samp);
    assert_eq!(members_s.len(), 1 + 8 + 2 + 1);
    assert_eq!(vec_tys_s.get(&members_s[0]).map(|&(_, n)| n), Some(4));
    for &m in &members_s[1..11] {
        assert_eq!(int_tys_s.get(&m), Some(&(32, 0)));
    }
    assert_eq!(vec_tys_s.get(&members_s[11]).map(|&(_, n)| n), Some(2));
    assert_eq!(offsets_s[9], 48);
    assert_eq!(offsets_s[10], 52);
    assert_eq!(offsets_s[11], 56);
    assert_eq!(offsets_s[11] % 8, 0);

    let meta_s = parse_compute_spirv_meta_with_roots(&spv_samp, Some(&rs_samp.parameters));
    assert!(!meta_s.uses_unrooted_bda);
    assert!(meta_s.uses_va_translated_bda);
    assert!(meta_s.mutating_va_translated);
    assert_eq!(meta_s.va_table_root_param, Some(1));
    assert_eq!(meta_s.bvh_telemetry_root_param, Some(2));
}

#[test]
fn dxil_fva_telemetry_skipped_for_non_va_and_unrooted_compute() {
    let opts_on = ShaderCompileOptions {
        bvh_telemetry: true,
        ..ShaderCompileOptions::default()
    };
    let opts_off = ShaderCompileOptions::default();
    let rs = uav_root_sig();

    // Non-VA compute shader with root signature: untouched when bvh_telemetry == true.
    let non_va = build_non_va_compute_dxbc();
    let spv_non_va_off = compile_dxbc_to_spirv_with_root_options_meta(
        &non_va,
        ShaderStage::Compute,
        Some(&rs),
        opts_off,
    )
    .expect("non-va off")
    .words;
    let spv_non_va_on = compile_dxbc_to_spirv_with_root_options_meta(
        &non_va,
        ShaderStage::Compute,
        Some(&rs),
        opts_on,
    )
    .expect("non-va on")
    .words;
    assert_eq!(spv_non_va_off, spv_non_va_on);
    let insts_non_va = iter_spv(&spv_non_va_on);
    assert!(
        !insts_non_va
            .iter()
            .any(|i| i.op == OP_CAPABILITY && i.ops == [CAP_INT64])
    );
    let meta_non_va = parse_compute_spirv_meta_with_roots(&spv_non_va_on, Some(&rs.parameters));
    assert!(!meta_non_va.uses_va_translated_bda);
    assert_eq!(meta_non_va.bvh_telemetry_root_param, None);

    // Odd guest root-constant count + VA table + telemetry + trailing static sampler alignment.
    let mut b = SpvBuilder::new();
    let ty_u32 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_INT, &[ty_u32, 32, 0]);
    let ty_v2u32 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v2u32, ty_u32, 2]);
    let ty_v4u32 = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v4u32, ty_u32, 4]);
    let rs_odd = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        }],
        static_samplers: vec![StaticSampler {
            shader_register: 0,
            register_space: 0,
            desc: SamplerDesc::default(),
        }],
    };
    let mut iface = Vec::new();
    let root = emit::build_root_block_with_va_table(
        &mut b,
        ty_u32,
        ty_v2u32,
        ty_v4u32,
        true,
        Some(&rs_odd),
        true,
        true,
        &mut iface,
    );
    assert_eq!(root.va_table_member_base, Some(1));
    assert_eq!(root.bvh_telemetry_member_base, Some(9));
    // PushConstant struct with 1 + 8 + 2 = 11 u32s (44 bytes) -> static_sampler uvec2 aligned to 48 bytes.
    let off_words = b.decorations.clone();
    let mut saw_sampler_off_48 = false;
    let mut i = 0;
    while i < off_words.len() {
        let wc = (off_words[i] >> 16) as usize;
        let op = (off_words[i] & 0xFFFF) as u16;
        if op == OP_MEMBER_DECORATE
            && wc == 5
            && off_words[i + 2] == 11
            && off_words[i + 3] == DEC_OFFSET
        {
            assert_eq!(off_words[i + 4], 48);
            saw_sampler_off_48 = true;
        }
        i += wc;
    }
    assert!(saw_sampler_off_48);

    // Unrooted DXIL VA shader (root_sig = None): untouched when bvh_telemetry == true.
    let va_dxbc = build_const_va_no_root_dxbc();
    let spv_unrooted_off = compile_dxbc_to_spirv_with_root_options_meta(
        &va_dxbc,
        ShaderStage::Compute,
        None,
        opts_off,
    )
    .expect("unrooted off")
    .words;
    let spv_unrooted_on =
        compile_dxbc_to_spirv_with_root_options_meta(&va_dxbc, ShaderStage::Compute, None, opts_on)
            .expect("unrooted on")
            .words;
    assert_eq!(spv_unrooted_off, spv_unrooted_on);
    let insts_unrooted = iter_spv(&spv_unrooted_on);
    assert!(
        !insts_unrooted
            .iter()
            .any(|i| i.op == OP_CAPABILITY && i.ops == [CAP_INT64])
    );
    let meta_unrooted = parse_compute_spirv_meta_with_roots(&spv_unrooted_on, None);
    assert_eq!(meta_unrooted.bvh_telemetry_root_param, None);
}

/// Digests of the telemetry-off SPIR-V, which sample tags and site indices do not touch. A
/// deliberate change to untelemetered emission updates them.
#[test]
fn dxil_telemetry_off_spirv_is_unchanged_by_sample_tags() {
    let rs = uav_root_sig();
    let rs_sampler = uav_root_sig_with_static_sampler();
    let mut got = Vec::new();
    let mut want = Vec::new();
    for (name, dxbc, rs, expected) in [
        (
            "va_uav",
            build_minimal_va_dxbc(),
            Some(&rs),
            "bd84aa9bbd96f4fc4f753ce79579466d2166ce94aa83aaf39ac09ae39560b54b",
        ),
        (
            "va_uav_sampler",
            build_minimal_va_dxbc(),
            Some(&rs_sampler),
            "155b32d5a31921cf41695f6e1f59cb3ff9b593c10bc2e098551f4750d8edb848",
        ),
        (
            "va_no_root",
            build_const_va_no_root_dxbc(),
            None,
            "9d4c4ab7a76b37a004e883c12a1ac3e75cc01a01f06c58c900a5c1f89a049fb7",
        ),
        (
            "no_va",
            build_non_va_compute_dxbc(),
            Some(&rs),
            "12990c21147265e52001d6254ea3c6f30a4d419a05eeb82629cfdd9cd8f48db8",
        ),
    ] {
        let words = compile_shader_blob_with_root_options_meta(
            &dxbc,
            ShaderStage::Compute,
            rs,
            ShaderCompileOptions::default(),
        )
        .expect("compile")
        .words;
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        got.push((name, blake3::hash(&bytes).to_hex().to_string()));
        want.push((name, expected.to_string()));
    }
    assert_eq!(got, want);
}

#[test]
fn dxil_fva_samples_carry_the_shader_tag_and_numbered_call_sites() {
    const OP_CONSTANT: u16 = 43;
    const OP_FUNCTION_CALL: u16 = 57;
    const OP_STORE: u16 = 62;

    let dxbc = build_minimal_va_dxbc();
    let rs = uav_root_sig();
    let compile = |telemetry: bool| {
        compile_shader_blob_with_root_options_meta(
            &dxbc,
            ShaderStage::Compute,
            Some(&rs),
            ShaderCompileOptions {
                bvh_telemetry: telemetry,
                ..ShaderCompileOptions::default()
            },
        )
        .expect("compile")
        .words
    };
    let spv = compile(true);
    validate_spirv_vulkan13(&spv);
    let insts = iter_spv(&spv);
    let constants: HashMap<u32, u32> = insts
        .iter()
        .filter(|i| i.op == OP_CONSTANT && i.ops.len() == 3)
        .map(|i| (i.ops[1], i.ops[2]))
        .collect();

    let tag = crate::rt_control::shader_sample_tag(&dxbc);
    assert_eq!(
        format!("{tag:08x}"),
        blake3::hash(&dxbc).to_hex()[..8],
        "the tag starts the printed pso_hash"
    );
    assert_eq!(
        insts
            .iter()
            .filter(|i| i.op == OP_STORE && constants.get(&i.ops[1]) == Some(&tag))
            .count(),
        1,
        "the sample helper stores the tag"
    );

    // Calls of the four-argument helper number its sites from 1 in module order.
    let sites: Vec<u32> = insts
        .iter()
        // The miss helper also takes four arguments; its last one is no constant.
        .filter(|i| i.op == OP_FUNCTION_CALL && i.ops.len() == 7)
        .filter_map(|i| constants.get(&i.ops[6]).copied())
        .collect();
    assert!(!sites.is_empty());
    assert_eq!(sites, (1..=sites.len() as u32).collect::<Vec<_>>());

    // The verifiers still recognise both helpers: the analysis result matches the untelemetered
    // module in everything but the telemetry parameter.
    let on = parse_compute_spirv_meta_with_roots(&spv, Some(&rs.parameters));
    let off = parse_compute_spirv_meta_with_roots(&compile(false), Some(&rs.parameters));
    assert_eq!(on.bvh_telemetry_root_param, Some(2));
    assert_eq!(on.uses_va_translated_bda, off.uses_va_translated_bda);
    assert_eq!(on.mutating_va_translated, off.mutating_va_translated);
    assert_eq!(on.uses_unrooted_bda, off.uses_unrooted_bda);
    assert_eq!(
        on.uses_unguarded_psb_bitcast,
        off.uses_unguarded_psb_bitcast
    );
    assert_eq!(
        on.uses_guarded_mutating_psb_bitcast,
        off.uses_guarded_mutating_psb_bitcast
    );
    assert_eq!(on.mutating_root_param_mask, off.mutating_root_param_mask);
    assert_eq!(on.mutating_unknown_root, off.mutating_unknown_root);
}
