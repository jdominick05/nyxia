#![allow(dead_code)]

//! Clean-room synthetic LLVM 3.7 bitcode tests for multi-function DXIL modules and
//! internal function call translation (helper inlining before SPIR-V emission).
//!
//! All bitcode here is built by hand from public LLVM 3.7 bitcode/DXIL record
//! layouts. No external compiler, fixture bytes, or title data is used.

use std::collections::HashMap;

use gantry_host_api::pipeline::ShaderStage;
use nyxia_d3d12::dxbc::{DXBC_MAGIC, compile_dxbc_to_spirv_with_root};
use nyxia_d3d12::dxil::{DXIL_MAGIC, LLVM_BITCODE_MAGIC, compile_dxil_to_spirv};
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::shader::{SPIRV_MAGIC, ShaderBridgeError, ShaderCache};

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
    Float(u32),
    Aggregate(Vec<usize>),
    Data(Vec<u64>),
    CeGep { ptr: usize, indices: Vec<usize> },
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
    Alias {
        ty_id: usize,
        aliasee: usize,
    },
    Raw {
        code: u64,
        ops: Vec<u64>,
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
    local_symtab: Vec<(usize, String)>,
    records: Vec<(u64, Vec<u64>)>,
}

impl FunctionBody {
    fn new(base_val: usize, param_count: usize, blocks: usize) -> Self {
        Self {
            base_val,
            nv: base_val + param_count,
            blocks,
            local_consts: Vec::new(),
            local_symtab: Vec::new(),
            records: Vec::new(),
        }
    }

    fn param(&self, index: usize) -> usize {
        self.base_val + index
    }

    fn next_val(&self) -> usize {
        self.nv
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

    fn nested_symtab(&mut self, entries: &[(usize, &str)]) {
        for &(vid, name) in entries {
            self.local_symtab.push((vid, name.to_string()));
        }
    }

    fn raw(&mut self, code: u64, ops: &[u64]) {
        self.records.push((code, ops.to_vec()));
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

    fn cmp(&mut self, lhs: usize, rhs: usize, pred: u64) -> usize {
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

    fn extractval(&mut self, agg: usize, idx: usize) -> usize {
        let ops = vec![self.rel(agg), idx as u64];
        let id = self.nv;
        self.nv += 1;
        self.records.push((26, ops));
        id
    }

    fn gep(&mut self, pointee_ty: usize, ptr: usize, indices: &[usize]) -> usize {
        let mut ops = vec![0, pointee_ty as u64, self.rel(ptr)];
        for &idx in indices {
            ops.push(self.rel(idx));
        }
        let id = self.nv;
        self.nv += 1;
        self.records.push((43, ops));
        id
    }

    fn load(&mut self, ptr: usize, ty: usize) -> usize {
        let ops = vec![self.rel(ptr), ty as u64, 0, 0];
        let id = self.nv;
        self.nv += 1;
        self.records.push((20, ops));
        id
    }

    fn store(&mut self, ptr: usize, val: usize) {
        let ops = vec![self.rel(ptr), self.rel(val), 0, 0];
        self.records.push((44, ops));
    }

    fn phi(&mut self, ty: usize, incoming: &[(usize, usize)]) -> usize {
        let mut ops = vec![ty as u64];
        for &(val, pred) in incoming {
            ops.push(encode_sign_rotated(self.nv as i64 - val as i64));
            ops.push(pred as u64);
        }
        let id = self.nv;
        self.nv += 1;
        self.records.push((16, ops));
        id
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

    fn unreachable(&mut self) {
        self.records.push((15, Vec::new()));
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
    extra_bodies: Vec<FunctionBody>,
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
            extra_bodies: Vec::new(),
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
    fn ty_f32(&mut self) -> usize {
        self.add_type(TypeSpec::Float)
    }
    fn ty_i32(&mut self) -> usize {
        self.add_type(TypeSpec::Int(32))
    }
    fn ty_i8(&mut self) -> usize {
        self.add_type(TypeSpec::Int(8))
    }
    fn ty_i1(&mut self) -> usize {
        self.add_type(TypeSpec::Int(1))
    }
    fn ty_opaque(&mut self) -> usize {
        self.add_type(TypeSpec::Opaque)
    }
    fn ty_metadata(&mut self) -> usize {
        self.add_type(TypeSpec::Metadata)
    }
    fn ty_label(&mut self) -> usize {
        self.add_type(TypeSpec::Label)
    }
    fn ty_int(&mut self, bits: u32) -> usize {
        self.add_type(TypeSpec::Int(bits))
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

    fn add_alias(&mut self, ty_id: usize, aliasee: usize) -> usize {
        assert!(
            self.module_consts.is_empty(),
            "module records must be added before module constants"
        );
        let val_id = self.next_module_value;
        self.next_module_value += 1;
        self.recs.push(ModuleRec::Alias { ty_id, aliasee });
        val_id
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

    fn push_raw_module_record(&mut self, code: u64, ops: &[u64]) {
        self.recs.push(ModuleRec::Raw {
            code,
            ops: ops.to_vec(),
        });
    }

    fn add_const(&mut self, ty: usize, spec: ConstSpec) -> usize {
        let id = self.next_module_value + self.module_consts.len();
        self.module_consts.push((ty, spec));
        id
    }

    fn add_value_name(&mut self, vid: usize, name: &str) {
        self.value_names.push((vid, name.to_string()));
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

    fn attach_extra_body(&mut self, body: FunctionBody) {
        self.extra_bodies.push(body);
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
                let list_md = self.md_node(items);
                classes_md.push(Some(list_md));
            }
        }
        let root = self.md_node(classes_md);
        self.md_named("dx.resources", vec![root]);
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
                ModuleRec::Alias { ty_id, aliasee } => {
                    bw.unabbrev(9, &[*ty_id as u64, *aliasee as u64, 0, 0, 0]);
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
                ModuleRec::Raw { code, ops } => {
                    bw.unabbrev(*code, ops);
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
        for body in &self.extra_bodies {
            emit_function_block(&mut bw, body);
        }

        bw.end_block(); // MODULE_BLOCK
        bw.finish()
    }

    fn finish_dxbc(self, kind: u16, major: u8, minor: u8) -> Vec<u8> {
        let bitcode = self.finish();
        let dxil = build_dxil_chunk(kind, major, minor, &bitcode);
        build_dxbc_container(&[(b"DXIL", &dxil)])
    }

    fn finish_compute(self) -> Vec<u8> {
        self.finish_dxbc(5, 6, 0)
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
        ConstSpec::Float(bits) => bw.unabbrev(6, &[u64::from(*bits)]),
        ConstSpec::Aggregate(ids) => {
            let ops: Vec<u64> = ids.iter().map(|&id| id as u64).collect();
            bw.unabbrev(7, &ops);
        }
        ConstSpec::Data(words) => bw.unabbrev(22, words),
        ConstSpec::CeGep { ptr, indices } => {
            // Accepted parser layout: odd length, ptr=[2], indices at even slots >=4.
            let mut ops = vec![0, 0, *ptr as u64];
            for &idx in indices {
                ops.push(0);
                ops.push(idx as u64);
            }
            bw.unabbrev(12, &ops);
        }
    }
}

fn emit_function_block(bw: &mut BitWriter, body: &FunctionBody) {
    bw.enter_subblock(12, 4); // FUNCTION_BLOCK_ID
    bw.unabbrev(1, &[body.blocks as u64]); // DECLAREBLOCKS
    if !body.local_consts.is_empty() {
        bw.enter_subblock(11, 4); // function-local CONSTANTS_BLOCK_ID
        for (ty, spec) in &body.local_consts {
            bw.unabbrev(1, &[*ty as u64]); // SETTYPE
            emit_const(bw, spec);
        }
        bw.end_block();
    }
    if !body.local_symtab.is_empty() {
        bw.enter_subblock(14, 4); // function-scope VALUE_SYMTAB (must be ignored by parser)
        for (vid, name) in &body.local_symtab {
            bw.unabbrev_str(1, &[*vid as u64], name);
        }
        bw.end_block();
    }
    for (code, ops) in &body.records {
        bw.unabbrev(*code, ops);
    }
    bw.end_block();
}

#[derive(Clone, Copy)]
struct CoreTypes {
    void_ty: usize,
    i32_ty: usize,
    f32_ty: usize,
    i8_ty: usize,
    i1_ty: usize,
    handle_ty: usize,
    thread_id_fn: usize,
    create_handle_fn: usize,
    raw_store_fn: usize,
    raw_load_fn: usize,
    struct4_ty: usize,
}

fn add_core_types(m: &mut ModuleBuilder) -> CoreTypes {
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let f32_ty = m.ty_f32();
    let i8_ty = m.ty_i8();
    let i1_ty = m.ty_i1();
    let handle_ty = m.ty_opaque();
    let struct4_ty = m.ty_struct(vec![i32_ty, i32_ty, i32_ty, i32_ty]);
    let thread_id_fn = m.ty_fn(i32_ty, &[i32_ty, i32_ty]);
    let create_handle_fn = m.ty_fn(handle_ty, &[i32_ty, i8_ty, i32_ty, i32_ty, i1_ty]);
    let raw_store_fn = m.ty_fn(
        void_ty,
        &[
            i32_ty, handle_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty,
        ],
    );
    let raw_load_fn = m.ty_fn(struct4_ty, &[i32_ty, handle_ty, i32_ty, i32_ty, i32_ty]);
    CoreTypes {
        void_ty,
        i32_ty,
        f32_ty,
        i8_ty,
        i1_ty,
        handle_ty,
        thread_id_fn,
        create_handle_fn,
        raw_store_fn,
        raw_load_fn,
        struct4_ty,
    }
}

struct IoConsts {
    zero_i32: usize,
    zero_i1: usize,
    one_i8: usize,
    undef_i32: usize,
    op_thread_id: usize,
    op_create_handle: usize,
    op_raw_store: usize,
    op_raw_load: usize,
}

fn add_io_consts(m: &mut ModuleBuilder, ct: CoreTypes) -> IoConsts {
    IoConsts {
        zero_i32: m.add_const(ct.i32_ty, ConstSpec::Int(0)),
        zero_i1: m.add_const(ct.i1_ty, ConstSpec::Int(0)),
        one_i8: m.add_const(ct.i8_ty, ConstSpec::Int(1)),
        undef_i32: m.add_const(ct.i32_ty, ConstSpec::Undef),
        op_thread_id: m.add_const(ct.i32_ty, ConstSpec::Int(93)),
        op_create_handle: m.add_const(ct.i32_ty, ConstSpec::Int(57)),
        op_raw_store: m.add_const(ct.i32_ty, ConstSpec::Int(140)),
        op_raw_load: m.add_const(ct.i32_ty, ConstSpec::Int(139)),
    }
}

fn emit_thread_id(b: &mut FunctionBody, callee: usize, c_op: usize, c_zero: usize) -> usize {
    b.call(callee, &[c_op, c_zero], true, None)
        .expect("threadId returns i32")
}

fn emit_create_handle(
    b: &mut FunctionBody,
    callee: usize,
    c_op: usize,
    c_class: usize,
    c_zero: usize,
    c_zero_i1: usize,
) -> usize {
    b.call(
        callee,
        &[c_op, c_class, c_zero, c_zero, c_zero_i1],
        true,
        None,
    )
    .expect("createHandle returns handle")
}

fn emit_raw_store(
    b: &mut FunctionBody,
    callee: usize,
    c_op: usize,
    handle: usize,
    index: usize,
    c_zero: usize,
    c_undef: usize,
    value: usize,
    c_mask: usize,
) {
    b.call(
        callee,
        &[
            c_op, handle, index, c_undef, value, c_zero, c_zero, c_zero, c_mask,
        ],
        false,
        None,
    );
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

fn scan_spv_opcodes(spv: &[u32]) -> Vec<u16> {
    let mut ops = Vec::new();
    let mut i = 5usize;
    while i < spv.len() {
        let wc = (spv[i] >> 16) as usize;
        let op = (spv[i] & 0xFFFF) as u16;
        ops.push(op);
        i += wc.max(1);
    }
    ops
}

fn validate_spirv_if_available(name: &str, spv: &[u32]) {
    if let Ok(status) = std::process::Command::new("spirv-val")
        .arg("--version")
        .status()
    {
        if status.success() {
            let path = std::env::temp_dir().join(format!("nyxia_calls_{name}.spv"));
            let bytes: Vec<u8> = spv.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(&path, bytes).expect("write spv");
            let out = std::process::Command::new("spirv-val")
                .arg("--target-env")
                .arg("vulkan1.3")
                .arg(&path)
                .output()
                .expect("run spirv-val");
            assert!(
                out.status.success(),
                "spirv-val failed for {name}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}

fn expect_unsupported(err: ShaderBridgeError, expected: &'static str) {
    match err {
        ShaderBridgeError::UnsupportedDxil(msg) => {
            assert_eq!(msg, expected);
            assert!(
                !msg.contains("add_bias")
                    && !msg.contains("multi_ptr")
                    && !msg.contains("multi_struct")
                    && !msg.contains("out_buf")
                    && !msg.contains("main"),
                "static diagnostic leaked synthetic name: {msg}"
            );
        }
        other => panic!("expected UnsupportedDxil({expected}), got {other:?}"),
    }
}

fn expect_malformed(err: ShaderBridgeError, expected: &'static str) {
    match err {
        ShaderBridgeError::Malformed(msg) => {
            assert_eq!(msg, expected);
            assert!(
                !msg.contains("add_bias")
                    && !msg.contains("multi_ptr")
                    && !msg.contains("multi_struct")
                    && !msg.contains("out_buf")
                    && !msg.contains("main"),
                "static diagnostic leaked synthetic name: {msg}"
            );
        }
        other => panic!("expected Malformed({expected}), got {other:?}"),
    }
}

fn compile_compute(
    dxbc: &[u8],
    root: Option<&NyrsRootSignature>,
) -> Result<Vec<u32>, ShaderBridgeError> {
    compile_dxil_to_spirv(dxbc, ShaderStage::Compute, root)
}

#[test]
fn dxil_direct_helper_call_scalar_args_and_constants_compile() {
    let mut m = ModuleBuilder::new();
    let ct = add_core_types(&mut m);
    let helper_fn = m.ty_fn(ct.i32_ty, &[ct.i32_ty, ct.i32_ty]);
    let main_fn = m.ty_fn(ct.void_ty, &[]);
    let main = m.add_function(main_fn, false, Some("main"));
    let decl_tid = m.add_function(ct.thread_id_fn, true, Some("dx.op.threadId.i32"));
    let decl_create = m.add_function(ct.create_handle_fn, true, Some("dx.op.createHandle"));
    let decl_store = m.add_function(ct.raw_store_fn, true, Some("dx.op.rawBufferStore.i32"));
    let helper = m.add_function(helper_fn, false, Some("add_bias"));
    let io = add_io_consts(&mut m, ct);
    let c_seven = m.add_const(ct.i32_ty, ConstSpec::Int(7));
    let c_nineteen = m.add_const(ct.i32_ty, ConstSpec::Int(19));
    m.set_resources_metadata(ct.i32_ty, &[(1, "out_buf", 0, 0, 0, 1)]);
    m.set_entry_metadata(ct.i32_ty, main.val_id, [8, 1, 1]);

    let mut hb = m.begin_body(helper, 1);
    let local_five = hb.local_const(ct.i32_ty, ConstSpec::Int(5));
    let sum_args = hb.binop(hb.param(0), hb.param(1), 0);
    let out = hb.binop(sum_args, local_five, 0);
    hb.ret_val(ct.i32_ty, out);
    m.attach(helper, hb);

    let mut mb = m.begin_body(main, 1);
    let tid = emit_thread_id(&mut mb, decl_tid.val_id, io.op_thread_id, io.zero_i32);
    let r1 = mb
        .call(helper.val_id, &[tid, c_seven], true, None)
        .expect("i32 helper result");
    let r2 = mb
        .call(helper.val_id, &[tid, c_nineteen], true, None)
        .expect("i32 helper result");
    let sum = mb.binop(r1, r2, 0);
    let handle = emit_create_handle(
        &mut mb,
        decl_create.val_id,
        io.op_create_handle,
        io.one_i8,
        io.zero_i32,
        io.zero_i1,
    );
    emit_raw_store(
        &mut mb,
        decl_store.val_id,
        io.op_raw_store,
        handle,
        tid,
        io.zero_i32,
        io.undef_i32,
        sum,
        io.one_i8,
    );
    mb.ret_void();
    m.attach(main, mb);

    let dxbc = m.finish_compute();
    let root = uav_root_sig();
    let spv = compile_compute(&dxbc, Some(&root)).expect("compile direct helper call");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert_eq!(spv[1], 0x0001_0600);
    let ops = scan_spv_opcodes(&spv);
    assert!(ops.contains(&128), "missing OpIAdd");
    assert!(!ops.contains(&57), "OpFunctionCall must not be emitted");
    assert_eq!(
        ops.iter().filter(|&&o| o == 54).count(),
        1,
        "single OpFunction"
    );
    assert_eq!(
        ops.iter().filter(|&&o| o == 56).count(),
        1,
        "single OpFunctionEnd"
    );
    validate_spirv_if_available("direct_helper_scalar", &spv);
}

#[test]
fn dxil_void_helper_call_with_entry_created_handle_compiles() {
    let mut m = ModuleBuilder::new();
    let ct = add_core_types(&mut m);
    let helper_fn = m.ty_fn(ct.void_ty, &[ct.handle_ty, ct.i32_ty]);
    let main_fn = m.ty_fn(ct.void_ty, &[]);
    let main = m.add_function(main_fn, false, Some("main"));
    let decl_tid = m.add_function(ct.thread_id_fn, true, Some("dx.op.threadId.i32"));
    let decl_create = m.add_function(ct.create_handle_fn, true, Some("dx.op.createHandle"));
    let decl_store = m.add_function(ct.raw_store_fn, true, Some("dx.op.rawBufferStore.i32"));
    let helper = m.add_function(helper_fn, false, Some("do_store"));
    let io = add_io_consts(&mut m, ct);
    m.set_resources_metadata(ct.i32_ty, &[(1, "out_buf", 0, 0, 0, 1)]);
    m.set_entry_metadata(ct.i32_ty, main.val_id, [8, 1, 1]);

    let mut hb = m.begin_body(helper, 1);
    let hp0 = hb.param(0);
    let hp1 = hb.param(1);
    emit_raw_store(
        &mut hb,
        decl_store.val_id,
        io.op_raw_store,
        hp0,
        hp1,
        io.zero_i32,
        io.undef_i32,
        hp1,
        io.one_i8,
    );
    hb.ret_void();
    m.attach(helper, hb);

    let mut mb = m.begin_body(main, 1);
    let tid = emit_thread_id(&mut mb, decl_tid.val_id, io.op_thread_id, io.zero_i32);
    let handle = emit_create_handle(
        &mut mb,
        decl_create.val_id,
        io.op_create_handle,
        io.one_i8,
        io.zero_i32,
        io.zero_i1,
    );
    assert!(
        mb.call(helper.val_id, &[handle, tid], false, None)
            .is_none()
    );
    mb.ret_void();
    m.attach(main, mb);

    let dxbc = m.finish_compute();
    let root = uav_root_sig();
    let spv = compile_compute(&dxbc, Some(&root)).expect("compile void helper call");
    assert_eq!(spv[0], SPIRV_MAGIC);
    let ops = scan_spv_opcodes(&spv);
    assert!(ops.contains(&62), "missing OpStore from helper dx.op store");
    assert!(!ops.contains(&57), "OpFunctionCall must not be emitted");
    assert!(
        !ops.contains(&245),
        "void helper call must not create a result phi"
    );
    validate_spirv_if_available("void_helper", &spv);
}

#[test]
fn dxil_nested_and_diamond_helper_calls_compile() {
    let mut m = ModuleBuilder::new();
    let ct = add_core_types(&mut m);
    let unary_fn = m.ty_fn(ct.i32_ty, &[ct.i32_ty]);
    let main_fn = m.ty_fn(ct.void_ty, &[]);
    let main = m.add_function(main_fn, false, Some("main"));
    let decl_tid = m.add_function(ct.thread_id_fn, true, Some("dx.op.threadId.i32"));
    let decl_create = m.add_function(ct.create_handle_fn, true, Some("dx.op.createHandle"));
    let decl_store = m.add_function(ct.raw_store_fn, true, Some("dx.op.rawBufferStore.i32"));
    let leaf = m.add_function(unary_fn, false, Some("leaf"));
    let inner = m.add_function(unary_fn, false, Some("inner"));
    let outer = m.add_function(unary_fn, false, Some("outer"));
    let diamond = m.add_function(unary_fn, false, Some("diamond"));
    let io = add_io_consts(&mut m, ct);
    let c_three = m.add_const(ct.i32_ty, ConstSpec::Int(3));
    let c_one = m.add_const(ct.i32_ty, ConstSpec::Int(1));
    let c_two = m.add_const(ct.i32_ty, ConstSpec::Int(2));
    m.set_resources_metadata(ct.i32_ty, &[(1, "out_buf", 0, 0, 0, 1)]);
    m.set_entry_metadata(ct.i32_ty, main.val_id, [8, 1, 1]);

    let mut lb = m.begin_body(leaf, 1);
    let leaf_v = lb.binop(lb.param(0), c_three, 0);
    lb.ret_val(ct.i32_ty, leaf_v);
    m.attach(leaf, lb);

    let mut ib = m.begin_body(inner, 1);
    let arg_a = ib.binop(ib.param(0), c_one, 0);
    let i1 = ib
        .call(leaf.val_id, &[arg_a], true, None)
        .expect("leaf result");
    let i2 = ib
        .call(leaf.val_id, &[ib.param(0)], true, None)
        .expect("leaf result");
    let sum = ib.binop(i1, i2, 0);
    ib.ret_val(ct.i32_ty, sum);
    m.attach(inner, ib);

    let mut ob = m.begin_body(outer, 1);
    let x = ob
        .call(inner.val_id, &[ob.param(0)], true, None)
        .expect("inner result");
    let scaled = ob.binop(x, c_two, 2);
    ob.ret_val(ct.i32_ty, scaled);
    m.attach(outer, ob);

    let mut db = m.begin_body(diamond, 1);
    let a = db
        .call(leaf.val_id, &[db.param(0)], true, None)
        .expect("leaf result");
    let b = db
        .call(inner.val_id, &[db.param(0)], true, None)
        .expect("inner result");
    let total = db.binop(a, b, 0);
    db.ret_val(ct.i32_ty, total);
    m.attach(diamond, db);

    let mut mb = m.begin_body(main, 1);
    let tid = emit_thread_id(&mut mb, decl_tid.val_id, io.op_thread_id, io.zero_i32);
    let n = mb
        .call(outer.val_id, &[tid], true, None)
        .expect("outer result");
    let d = mb
        .call(diamond.val_id, &[n], true, None)
        .expect("diamond result");
    let handle = emit_create_handle(
        &mut mb,
        decl_create.val_id,
        io.op_create_handle,
        io.one_i8,
        io.zero_i32,
        io.zero_i1,
    );
    emit_raw_store(
        &mut mb,
        decl_store.val_id,
        io.op_raw_store,
        handle,
        tid,
        io.zero_i32,
        io.undef_i32,
        d,
        io.one_i8,
    );
    mb.ret_void();
    m.attach(main, mb);

    let dxbc = m.finish_compute();
    let root = uav_root_sig();
    let spv = compile_compute(&dxbc, Some(&root)).expect("compile nested/diamond helper calls");
    assert_eq!(spv[0], SPIRV_MAGIC);
    let ops = scan_spv_opcodes(&spv);
    assert!(ops.contains(&128), "missing OpIAdd");
    assert!(ops.contains(&132), "missing OpIMul");
    assert!(!ops.contains(&57), "OpFunctionCall must not be emitted");
    assert_eq!(
        ops.iter().filter(|&&o| o == 54).count(),
        1,
        "single OpFunction"
    );
    validate_spirv_if_available("nested_diamond", &spv);
}

#[test]
fn dxil_helper_call_inside_loop_and_after_loop_compiles() {
    let mut m = ModuleBuilder::new();
    let ct = add_core_types(&mut m);
    let unary_fn = m.ty_fn(ct.i32_ty, &[ct.i32_ty]);
    let main_fn = m.ty_fn(ct.void_ty, &[]);
    let main = m.add_function(main_fn, false, Some("main"));
    let decl_tid = m.add_function(ct.thread_id_fn, true, Some("dx.op.threadId.i32"));
    let decl_create = m.add_function(ct.create_handle_fn, true, Some("dx.op.createHandle"));
    let decl_store = m.add_function(ct.raw_store_fn, true, Some("dx.op.rawBufferStore.i32"));
    let add_one = m.add_function(unary_fn, false, Some("add_one"));
    let io = add_io_consts(&mut m, ct);
    let c_one = m.add_const(ct.i32_ty, ConstSpec::Int(1));
    let c_four = m.add_const(ct.i32_ty, ConstSpec::Int(4));
    m.set_resources_metadata(ct.i32_ty, &[(1, "out_buf", 0, 0, 0, 1)]);
    m.set_entry_metadata(ct.i32_ty, main.val_id, [8, 1, 1]);

    let mut ab = m.begin_body(add_one, 1);
    let out = ab.binop(ab.param(0), c_one, 0);
    ab.ret_val(ct.i32_ty, out);
    m.attach(add_one, ab);

    let mut mb = m.begin_body(main, 1);
    // BB0
    let tid = emit_thread_id(&mut mb, decl_tid.val_id, io.op_thread_id, io.zero_i32);
    let _ = tid;
    mb.br(1);
    // BB1: phis for i and acc (future values are in BB3)
    let phi_base = mb.next_val();
    let fut_next_acc = phi_base + 4;
    let fut_inc = phi_base + 5;
    let i_phi = mb.phi(ct.i32_ty, &[(io.zero_i32, 0), (fut_inc, 3)]);
    assert_eq!(i_phi, phi_base);
    let acc_phi = mb.phi(ct.i32_ty, &[(io.zero_i32, 0), (fut_next_acc, 3)]);
    assert_eq!(acc_phi, phi_base + 1);
    let cond = mb.cmp(i_phi, c_four, 36);
    assert_eq!(cond, phi_base + 2);
    mb.br_cond(2, 4, cond);
    // BB2: helper call inside loop
    let step = mb
        .call(add_one.val_id, &[i_phi], true, None)
        .expect("helper result");
    assert_eq!(step, phi_base + 3);
    mb.br(3);
    // BB3: loop latch
    let next_acc = mb.binop(acc_phi, step, 0);
    assert_eq!(next_acc, fut_next_acc);
    let inc = mb.binop(i_phi, c_one, 0);
    assert_eq!(inc, fut_inc);
    mb.br(1);
    // BB4: helper call after loop
    let after = mb
        .call(add_one.val_id, &[acc_phi], true, None)
        .expect("helper result");
    let handle = emit_create_handle(
        &mut mb,
        decl_create.val_id,
        io.op_create_handle,
        io.one_i8,
        io.zero_i32,
        io.zero_i1,
    );
    emit_raw_store(
        &mut mb,
        decl_store.val_id,
        io.op_raw_store,
        handle,
        io.zero_i32,
        io.zero_i32,
        io.undef_i32,
        after,
        io.one_i8,
    );
    mb.ret_void();
    m.attach(main, mb);

    let dxbc = m.finish_compute();
    let root = uav_root_sig();
    let spv = compile_compute(&dxbc, Some(&root)).expect("compile helper calls in/after loop");
    assert_eq!(spv[0], SPIRV_MAGIC);
    let ops = scan_spv_opcodes(&spv);
    assert!(ops.contains(&246), "missing OpLoopMerge");
    assert!(ops.contains(&245), "missing OpPhi");
    assert!(ops.contains(&250), "missing OpBranchConditional");
    assert!(ops.contains(&249), "missing OpBranch");
    assert!(!ops.contains(&57), "OpFunctionCall must not be emitted");
    validate_spirv_if_available("loop_helper_call", &spv);
}

#[test]
fn dxil_helper_float_bool_and_multiple_call_sites_compile() {
    let mut m = ModuleBuilder::new();
    let ct = add_core_types(&mut m);
    let scale_fn = m.ty_fn(ct.f32_ty, &[ct.f32_ty]);
    let positive_fn = m.ty_fn(ct.i1_ty, &[ct.i32_ty]);
    let main_fn = m.ty_fn(ct.void_ty, &[]);
    let main = m.add_function(main_fn, false, Some("main"));
    let decl_tid = m.add_function(ct.thread_id_fn, true, Some("dx.op.threadId.i32"));
    let decl_create = m.add_function(ct.create_handle_fn, true, Some("dx.op.createHandle"));
    let decl_store = m.add_function(ct.raw_store_fn, true, Some("dx.op.rawBufferStore.i32"));
    let scale = m.add_function(scale_fn, false, Some("scale"));
    let is_pos = m.add_function(positive_fn, false, Some("is_positive"));
    let io = add_io_consts(&mut m, ct);
    let c_f1_5 = m.add_const(ct.f32_ty, ConstSpec::Float(1.5f32.to_bits()));
    m.set_resources_metadata(ct.i32_ty, &[(1, "out_buf", 0, 0, 0, 1)]);
    m.set_entry_metadata(ct.i32_ty, main.val_id, [8, 1, 1]);

    let mut sb = m.begin_body(scale, 1);
    let local_two = sb.local_const(ct.f32_ty, ConstSpec::Float(2.0f32.to_bits()));
    let scaled = sb.binop(sb.param(0), local_two, 2);
    sb.ret_val(ct.f32_ty, scaled);
    m.attach(scale, sb);

    let mut pb = m.begin_body(is_pos, 1);
    let cond = pb.cmp(pb.param(0), io.zero_i32, 38);
    pb.ret_val(ct.i1_ty, cond);
    m.attach(is_pos, pb);

    let mut mb = m.begin_body(main, 1);
    let f1 = mb
        .call(scale.val_id, &[c_f1_5], true, None)
        .expect("scale result");
    let f2 = mb
        .call(scale.val_id, &[f1], true, None)
        .expect("scale result");
    let tid = emit_thread_id(&mut mb, decl_tid.val_id, io.op_thread_id, io.zero_i32);
    let pos = mb
        .call(is_pos.val_id, &[tid], true, None)
        .expect("i1 helper result");
    let flag = mb.cast(pos, ct.i32_ty, 1);
    let fsum = mb.binop(f1, f2, 0);
    let fbits = mb.cast(fsum, ct.i32_ty, 3);
    let combined = mb.binop(fbits, flag, 0);
    let handle = emit_create_handle(
        &mut mb,
        decl_create.val_id,
        io.op_create_handle,
        io.one_i8,
        io.zero_i32,
        io.zero_i1,
    );
    emit_raw_store(
        &mut mb,
        decl_store.val_id,
        io.op_raw_store,
        handle,
        tid,
        io.zero_i32,
        io.undef_i32,
        combined,
        io.one_i8,
    );
    mb.ret_void();
    m.attach(main, mb);

    let dxbc = m.finish_compute();
    let root = uav_root_sig();
    let spv = compile_compute(&dxbc, Some(&root)).expect("compile float/bool helper calls");
    assert_eq!(spv[0], SPIRV_MAGIC);
    let ops = scan_spv_opcodes(&spv);
    assert!(ops.contains(&129), "missing OpFAdd");
    assert!(ops.contains(&133), "missing OpFMul");
    assert!(ops.contains(&109), "missing OpConvertFToU");
    assert!(!ops.contains(&57), "OpFunctionCall must not be emitted");
    validate_spirv_if_available("float_bool_helpers", &spv);
}

#[test]
fn dxil_helper_control_flow_phi_loop_and_multi_return_compile() {
    let mut m = ModuleBuilder::new();
    let ct = add_core_types(&mut m);
    let unary_fn = m.ty_fn(ct.i32_ty, &[ct.i32_ty]);
    let main_fn = m.ty_fn(ct.void_ty, &[]);
    let main = m.add_function(main_fn, false, Some("main"));
    let decl_tid = m.add_function(ct.thread_id_fn, true, Some("dx.op.threadId.i32"));
    let decl_create = m.add_function(ct.create_handle_fn, true, Some("dx.op.createHandle"));
    let decl_store = m.add_function(ct.raw_store_fn, true, Some("dx.op.rawBufferStore.i32"));
    let select_parity = m.add_function(unary_fn, false, Some("select_parity"));
    let sum_loop = m.add_function(unary_fn, false, Some("sum_loop"));
    let branch_ret = m.add_function(unary_fn, false, Some("branch_ret"));
    let io = add_io_consts(&mut m, ct);
    let c_one = m.add_const(ct.i32_ty, ConstSpec::Int(1));
    let c_four = m.add_const(ct.i32_ty, ConstSpec::Int(4));
    let c_ten = m.add_const(ct.i32_ty, ConstSpec::Int(10));
    let c_twenty = m.add_const(ct.i32_ty, ConstSpec::Int(20));
    let c_hundred = m.add_const(ct.i32_ty, ConstSpec::Int(100));
    m.set_resources_metadata(ct.i32_ty, &[(1, "out_buf", 0, 0, 0, 1)]);
    m.set_entry_metadata(ct.i32_ty, main.val_id, [8, 1, 1]);

    // Helper 1: if/else with phi merge.
    let mut sp = m.begin_body(select_parity, 4);
    let parity = sp.binop(sp.param(0), c_one, 10);
    let cond = sp.cmp(parity, io.zero_i32, 32);
    sp.br_cond(1, 2, cond);
    let a = sp.binop(sp.param(0), c_ten, 0);
    sp.br(3);
    let b = sp.binop(sp.param(0), c_twenty, 0);
    sp.br(3);
    let merged = sp.phi(ct.i32_ty, &[(a, 1), (b, 2)]);
    sp.ret_val(ct.i32_ty, merged);
    m.attach(select_parity, sp);

    // Helper 2: structured single-latch loop with header phi.
    let mut lp = m.begin_body(sum_loop, 4);
    lp.br(1);
    let phi_base = lp.next_val();
    let fut_next_i = phi_base + 2;
    let i_phi = lp.phi(ct.i32_ty, &[(io.zero_i32, 0), (fut_next_i, 2)]);
    assert_eq!(i_phi, phi_base);
    let cmp_loop = lp.cmp(i_phi, c_four, 36);
    lp.br_cond(2, 3, cmp_loop);
    let next_i = lp.binop(i_phi, c_one, 0);
    assert_eq!(next_i, fut_next_i);
    lp.br(1);
    lp.ret_val(ct.i32_ty, i_phi);
    m.attach(sum_loop, lp);

    // Helper 3: multiple return blocks (if/else early returns).
    let mut bp = m.begin_body(branch_ret, 3);
    let cond_br = bp.cmp(bp.param(0), c_four, 36);
    bp.br_cond(1, 2, cond_br);
    let r1 = bp.binop(bp.param(0), c_ten, 0);
    bp.ret_val(ct.i32_ty, r1);
    bp.ret_val(ct.i32_ty, c_hundred);
    m.attach(branch_ret, bp);

    let mut mb = m.begin_body(main, 1);
    let tid = emit_thread_id(&mut mb, decl_tid.val_id, io.op_thread_id, io.zero_i32);
    let r1 = mb
        .call(select_parity.val_id, &[tid], true, None)
        .expect("select_parity result");
    let r2 = mb
        .call(sum_loop.val_id, &[r1], true, None)
        .expect("sum_loop result");
    let r3 = mb
        .call(branch_ret.val_id, &[r2], true, None)
        .expect("branch_ret result");
    let handle = emit_create_handle(
        &mut mb,
        decl_create.val_id,
        io.op_create_handle,
        io.one_i8,
        io.zero_i32,
        io.zero_i1,
    );
    emit_raw_store(
        &mut mb,
        decl_store.val_id,
        io.op_raw_store,
        handle,
        io.zero_i32,
        io.zero_i32,
        io.undef_i32,
        r3,
        io.one_i8,
    );
    mb.ret_void();
    m.attach(main, mb);

    let dxbc = m.finish_compute();
    let root = uav_root_sig();
    let spv =
        compile_compute(&dxbc, Some(&root)).expect("compile helper CFG/phi/loop/multi-return");
    assert_eq!(spv[0], SPIRV_MAGIC);
    let ops = scan_spv_opcodes(&spv);
    assert!(ops.contains(&247), "missing OpSelectionMerge");
    assert!(ops.contains(&246), "missing OpLoopMerge");
    assert!(ops.contains(&245), "missing OpPhi");
    assert!(ops.contains(&250), "missing OpBranchConditional");
    assert!(ops.contains(&249), "missing OpBranch");
    assert!(!ops.contains(&57), "OpFunctionCall must not be emitted");
    assert_eq!(
        ops.iter().filter(|&&o| o == 54).count(),
        1,
        "single OpFunction"
    );
    validate_spirv_if_available("helper_cfg_phi_loop", &spv);
}

#[test]
fn dxil_helper_uses_dxop_intrinsics_and_creates_handle_compile() {
    let mut m = ModuleBuilder::new();
    let ct = add_core_types(&mut m);
    let main_fn = m.ty_fn(ct.void_ty, &[]);
    let helper_fn = m.ty_fn(ct.void_ty, &[]);
    let main = m.add_function(main_fn, false, Some("main"));
    let decl_tid = m.add_function(ct.thread_id_fn, true, Some("dx.op.threadId.i32"));
    let decl_create = m.add_function(ct.create_handle_fn, true, Some("dx.op.createHandle"));
    let decl_store = m.add_function(ct.raw_store_fn, true, Some("dx.op.rawBufferStore.i32"));
    let helper = m.add_function(helper_fn, false, Some("helper_emit"));
    let io = add_io_consts(&mut m, ct);
    m.set_resources_metadata(ct.i32_ty, &[(1, "out_buf", 0, 0, 0, 1)]);
    m.set_entry_metadata(ct.i32_ty, main.val_id, [8, 1, 1]);

    let mut hb = m.begin_body(helper, 1);
    let tid = emit_thread_id(&mut hb, decl_tid.val_id, io.op_thread_id, io.zero_i32);
    let handle = emit_create_handle(
        &mut hb,
        decl_create.val_id,
        io.op_create_handle,
        io.one_i8,
        io.zero_i32,
        io.zero_i1,
    );
    emit_raw_store(
        &mut hb,
        decl_store.val_id,
        io.op_raw_store,
        handle,
        tid,
        io.zero_i32,
        io.undef_i32,
        tid,
        io.one_i8,
    );
    hb.ret_void();
    m.attach(helper, hb);

    let mut mb = m.begin_body(main, 1);
    assert!(mb.call(helper.val_id, &[], false, None).is_none());
    mb.ret_void();
    m.attach(main, mb);

    let dxbc = m.finish_compute();
    let root = uav_root_sig();
    let spv = compile_compute(&dxbc, Some(&root)).expect("compile helper with dx.op intrinsics");
    assert_eq!(spv[0], SPIRV_MAGIC);
    let ops = scan_spv_opcodes(&spv);
    assert!(ops.contains(&62), "missing OpStore");
    // Usage scan after inlining must discover threadId in the helper and declare
    // the GlobalInvocationId builtin.
    let mut has_global_invocation = false;
    let mut i = 5usize;
    while i < spv.len() {
        let wc = (spv[i] >> 16) as usize;
        let op = (spv[i] & 0xFFFF) as u16;
        if op == 71 && wc == 4 && spv[i + 2] == 11 && spv[i + 3] == 28 {
            has_global_invocation = true;
        }
        i += wc.max(1);
    }
    assert!(
        has_global_invocation,
        "helper threadId use must create GlobalInvocationId builtin"
    );
    validate_spirv_if_available("helper_dxop_resources", &spv);
}

#[test]
fn dxil_helper_pointer_gep_parameter_compiles_and_nested_gep_refused() {
    // Positive case: entry computes a 2-index GEP into a global f32 array and
    // passes the pointer to a helper that loads through the pointer parameter.
    let mut m = ModuleBuilder::new();
    let ct = add_core_types(&mut m);
    let arr_ty = m.ty_array(ct.f32_ty, 4);
    let ptr_arr_ty = m.ty_ptr(arr_ty);
    let ptr_f32_ty = m.ty_ptr(ct.f32_ty);
    let load_fn = m.ty_fn(ct.f32_ty, &[ptr_f32_ty]);
    let main_fn = m.ty_fn(ct.void_ty, &[]);
    let main = m.add_function(main_fn, false, Some("main"));
    let decl_tid = m.add_function(ct.thread_id_fn, true, Some("dx.op.threadId.i32"));
    let decl_create = m.add_function(ct.create_handle_fn, true, Some("dx.op.createHandle"));
    let decl_store = m.add_function(ct.raw_store_fn, true, Some("dx.op.rawBufferStore.i32"));
    let load_elem = m.add_function(load_fn, false, Some("load_elem"));
    // Global array: element floats first (ordinals 0..3), aggregate ordinal 4.
    let global_arr = m.add_global_var(ptr_arr_ty, 0, Some(4));
    let c_f1 = m.add_const(ct.f32_ty, ConstSpec::Float(1.5f32.to_bits()));
    let c_f2 = m.add_const(ct.f32_ty, ConstSpec::Float(2.5f32.to_bits()));
    let c_f3 = m.add_const(ct.f32_ty, ConstSpec::Float(3.5f32.to_bits()));
    let c_f4 = m.add_const(ct.f32_ty, ConstSpec::Float(4.5f32.to_bits()));
    let _ = m.add_const(arr_ty, ConstSpec::Aggregate(vec![c_f1, c_f2, c_f3, c_f4]));
    let io = add_io_consts(&mut m, ct);
    let c_three = m.add_const(ct.i32_ty, ConstSpec::Int(3));
    m.set_resources_metadata(ct.i32_ty, &[(1, "out_buf", 0, 0, 0, 1)]);
    m.set_entry_metadata(ct.i32_ty, main.val_id, [8, 1, 1]);

    let mut lb = m.begin_body(load_elem, 1);
    let val = lb.load(lb.param(0), ct.f32_ty);
    lb.ret_val(ct.f32_ty, val);
    m.attach(load_elem, lb);

    let mut mb = m.begin_body(main, 1);
    let tid = emit_thread_id(&mut mb, decl_tid.val_id, io.op_thread_id, io.zero_i32);
    let idx = mb.binop(tid, c_three, 10);
    let ptr = mb.gep(arr_ty, global_arr, &[io.zero_i32, idx]);
    let loaded = mb
        .call(load_elem.val_id, &[ptr], true, None)
        .expect("f32 load_elem result");
    let handle = emit_create_handle(
        &mut mb,
        decl_create.val_id,
        io.op_create_handle,
        io.one_i8,
        io.zero_i32,
        io.zero_i1,
    );
    emit_raw_store(
        &mut mb,
        decl_store.val_id,
        io.op_raw_store,
        handle,
        tid,
        io.zero_i32,
        io.undef_i32,
        loaded,
        io.one_i8,
    );
    mb.ret_void();
    m.attach(main, mb);

    let root = uav_root_sig();
    let spv = compile_compute(&m.finish_dxbc(5, 6, 0), Some(&root))
        .expect("compile pointer helper parameter");
    assert_eq!(spv[0], SPIRV_MAGIC);
    let ops = scan_spv_opcodes(&spv);
    assert!(ops.contains(&65), "missing OpAccessChain");
    assert!(ops.contains(&61), "missing OpLoad");
    assert!(!ops.contains(&57), "OpFunctionCall must not be emitted");
    validate_spirv_if_available("helper_pointer_gep", &spv);

    // Negative case: helper performs its own GEP on a pointer parameter; the
    // existing translator does not support nested pointer GEPs and must return
    // an explicit error rather than miscompiling.
    let mut m2 = ModuleBuilder::new();
    let ct2 = add_core_types(&mut m2);
    let arr2 = m2.ty_array(ct2.f32_ty, 4);
    let ptr_arr2 = m2.ty_ptr(arr2);
    let ptr_f32_2 = m2.ty_ptr(ct2.f32_ty);
    let nested_fn = m2.ty_fn(ct2.f32_ty, &[ptr_f32_2]);
    let main2_fn = m2.ty_fn(ct2.void_ty, &[]);
    let main2 = m2.add_function(main2_fn, false, Some("main"));
    let nested = m2.add_function(nested_fn, false, Some("nested_load"));
    let global_arr2 = m2.add_global_var(ptr_arr2, 0, Some(2));
    let c_a = m2.add_const(ct2.f32_ty, ConstSpec::Float(1.0f32.to_bits()));
    let c_b = m2.add_const(ct2.f32_ty, ConstSpec::Float(2.0f32.to_bits()));
    let _ = m2.add_const(arr2, ConstSpec::Aggregate(vec![c_a, c_b]));
    let io2 = add_io_consts(&mut m2, ct2);
    m2.set_entry_metadata(ct2.i32_ty, main2.val_id, [8, 1, 1]);

    let mut nb = m2.begin_body(nested, 1);
    let sub = nb.gep(ct2.f32_ty, nb.param(0), &[io2.zero_i32, io2.zero_i32]);
    let nload = nb.load(sub, ct2.f32_ty);
    nb.ret_val(ct2.f32_ty, nload);
    m2.attach(nested, nb);

    let mut mb2 = m2.begin_body(main2, 1);
    let ptr2 = mb2.gep(arr2, global_arr2, &[io2.zero_i32, io2.zero_i32]);
    let _res = mb2
        .call(nested.val_id, &[ptr2], true, None)
        .expect("nested result");
    mb2.ret_void();
    m2.attach(main2, mb2);

    let err = compile_compute(&m2.finish_dxbc(5, 6, 0), None)
        .expect_err("nested pointer GEP must be refused");
    assert!(matches!(err, ShaderBridgeError::UnsupportedDxil(_)));
}

#[test]
fn dxil_aggregate_helper_parameter_and_return_compile() {
    let mut m = ModuleBuilder::new();
    let ct = add_core_types(&mut m);
    let id_struct_fn = m.ty_fn(ct.struct4_ty, &[ct.struct4_ty]);
    let main_fn = m.ty_fn(ct.void_ty, &[]);
    let main = m.add_function(main_fn, false, Some("main"));
    let decl_tid = m.add_function(ct.thread_id_fn, true, Some("dx.op.threadId.i32"));
    let decl_create = m.add_function(ct.create_handle_fn, true, Some("dx.op.createHandle"));
    let decl_store = m.add_function(ct.raw_store_fn, true, Some("dx.op.rawBufferStore.i32"));
    let decl_load = m.add_function(ct.raw_load_fn, true, Some("dx.op.rawBufferLoad.i32"));
    let id_struct = m.add_function(id_struct_fn, false, Some("id_struct"));
    let io = add_io_consts(&mut m, ct);
    let c_one_i32 = m.add_const(ct.i32_ty, ConstSpec::Int(1));
    m.set_resources_metadata(ct.i32_ty, &[(1, "out_buf", 0, 0, 0, 1)]);
    m.set_entry_metadata(ct.i32_ty, main.val_id, [8, 1, 1]);

    let mut ib = m.begin_body(id_struct, 1);
    ib.ret_val(ct.struct4_ty, ib.param(0));
    m.attach(id_struct, ib);

    let mut mb = m.begin_body(main, 1);
    let tid = emit_thread_id(&mut mb, decl_tid.val_id, io.op_thread_id, io.zero_i32);
    let handle = emit_create_handle(
        &mut mb,
        decl_create.val_id,
        io.op_create_handle,
        io.one_i8,
        io.zero_i32,
        io.zero_i1,
    );
    let raw_vec = mb
        .call(
            decl_load.val_id,
            &[io.op_raw_load, handle, tid, io.undef_i32, c_one_i32],
            true,
            None,
        )
        .expect("rawBufferLoad result aggregate");
    let returned = mb
        .call(id_struct.val_id, &[raw_vec], true, None)
        .expect("aggregate helper result");
    let elem0 = mb.extractval(returned, 0);
    emit_raw_store(
        &mut mb,
        decl_store.val_id,
        io.op_raw_store,
        handle,
        tid,
        io.zero_i32,
        io.undef_i32,
        elem0,
        io.one_i8,
    );
    mb.ret_void();
    m.attach(main, mb);

    let root = uav_root_sig();
    let spv = compile_compute(&m.finish_dxbc(5, 6, 0), Some(&root))
        .expect("compile aggregate helper call");
    assert_eq!(spv[0], SPIRV_MAGIC);
    let ops = scan_spv_opcodes(&spv);
    assert!(ops.contains(&61), "missing OpLoad");
    assert!(ops.contains(&62), "missing OpStore");
    assert!(!ops.contains(&57), "OpFunctionCall must not be emitted");
    validate_spirv_if_available("helper_aggregate", &spv);
}

#[test]
fn dxil_multi_return_non_scalar_helper_calls_are_refused() {
    // Pointer return across two return blocks.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let f32_ty = m.ty_f32();
    let i1_ty = m.ty_i1();
    let ptr_f32 = m.ty_ptr(f32_ty);
    let helper_fn = m.ty_fn(ptr_f32, &[i1_ty, ptr_f32]);
    let main_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(main_fn, false, Some("main"));
    let helper = m.add_function(helper_fn, false, Some("multi_ptr"));
    let c_false = m.add_const(i1_ty, ConstSpec::Int(0));
    let c_null_ptr = m.add_const(ptr_f32, ConstSpec::Null);
    let i32_ty = m.ty_i32();
    m.set_entry_metadata(i32_ty, main.val_id, [8, 1, 1]);

    let mut hb = m.begin_body(helper, 3);
    hb.br_cond(1, 2, hb.param(0));
    hb.ret_val(ptr_f32, hb.param(1));
    hb.ret_val(ptr_f32, hb.param(1));
    m.attach(helper, hb);
    let mut mb = m.begin_body(main, 1);
    let _ = mb.call(helper.val_id, &[c_false, c_null_ptr], true, None);
    mb.ret_void();
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None)
        .expect_err("pointer multi-return must be refused");
    expect_unsupported(err, "multi-return non-scalar helper call in DXIL");

    // Aggregate return across two return blocks.
    let mut m2 = ModuleBuilder::new();
    let void2 = m2.ty_void();
    let i32_2 = m2.ty_i32();
    let i1_2 = m2.ty_i1();
    let struct2 = m2.ty_struct(vec![i32_2, i32_2]);
    let helper2_fn = m2.ty_fn(struct2, &[i1_2, struct2]);
    let main2_fn = m2.ty_fn(void2, &[]);
    let main2 = m2.add_function(main2_fn, false, Some("main"));
    let helper2 = m2.add_function(helper2_fn, false, Some("multi_struct"));
    let c_false2 = m2.add_const(i1_2, ConstSpec::Int(0));
    let c_null_struct = m2.add_const(struct2, ConstSpec::Null);
    m2.set_entry_metadata(i32_2, main2.val_id, [8, 1, 1]);
    let mut hb2 = m2.begin_body(helper2, 3);
    hb2.br_cond(1, 2, hb2.param(0));
    hb2.ret_val(struct2, hb2.param(1));
    hb2.ret_val(struct2, hb2.param(1));
    m2.attach(helper2, hb2);
    let mut mb2 = m2.begin_body(main2, 1);
    let _ = mb2.call(helper2.val_id, &[c_false2, c_null_struct], true, None);
    mb2.ret_void();
    m2.attach(main2, mb2);
    let err2 = compile_compute(&m2.finish_dxbc(5, 6, 0), None)
        .expect_err("aggregate multi-return must be refused");
    expect_unsupported(err2, "multi-return non-scalar helper call in DXIL");
}

fn build_call_graph_module(edges: &[Vec<usize>]) -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let fn_ty = m.ty_fn(void_ty, &[]);
    let handles: Vec<FuncHandle> = (0..edges.len())
        .map(|i| {
            let name = if i == 0 {
                "main".to_string()
            } else {
                format!("helper_{i}")
            };
            m.add_function(fn_ty, false, Some(&name))
        })
        .collect();
    for (i, targets) in edges.iter().enumerate() {
        let mut b = m.begin_body(handles[i], 1);
        for &target in targets {
            assert!(b.call(handles[target].val_id, &[], false, None).is_none());
        }
        b.ret_void();
        m.attach(handles[i], b);
    }
    m.finish_dxbc(5, 6, 0)
}

#[test]
fn dxil_recursive_or_cyclic_helper_calls_are_refused() {
    let cyclic = "recursive or cyclic function call graph in DXIL";
    // Direct self-recursion from entry.
    let err = compile_compute(&build_call_graph_module(&[vec![0]]), None)
        .expect_err("entry self recursion");
    expect_unsupported(err, cyclic);
    // Helper self-recursion reached from entry.
    let err = compile_compute(&build_call_graph_module(&[vec![1], vec![1]]), None)
        .expect_err("helper self recursion");
    expect_unsupported(err, cyclic);
    // Mutual recursion helper_a <-> helper_b.
    let err = compile_compute(&build_call_graph_module(&[vec![1], vec![2], vec![1]]), None)
        .expect_err("mutual helper recursion");
    expect_unsupported(err, cyclic);
    // Helper calls back into entry.
    let err = compile_compute(&build_call_graph_module(&[vec![1], vec![0]]), None)
        .expect_err("helper recursion through entry");
    expect_unsupported(err, cyclic);
    // Acyclic chain remains compilable.
    let spv = compile_compute(&build_call_graph_module(&[vec![1], vec![2], vec![]]), None)
        .expect("acyclic call chain");
    assert_eq!(spv[0], SPIRV_MAGIC);
    validate_spirv_if_available("acyclic_void_chain", &spv);
}

#[test]
fn dxil_undefined_defined_intrinsic_alias_and_indirect_calls_are_refused() {
    // Undefined external prototype declaration.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let ext_fn = m.ty_fn(i32_ty, &[i32_ty]);
    let main_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(main_fn, false, Some("main"));
    let _ext = m.add_function(ext_fn, true, Some("external"));
    m.add_const(i32_ty, ConstSpec::Int(0));
    let mut mb = m.begin_body(main, 1);
    let _ = mb.call(_ext.val_id, &[], true, None);
    mb.ret_void();
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("undefined prototype call");
    expect_unsupported(err, "call to function without a body in DXIL");

    // Defined function carrying the reserved dx.op.* name.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let void_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(void_fn, false, Some("main"));
    let defined_intrinsic = m.add_function(void_fn, false, Some("dx.op.custom"));
    let mut ib = m.begin_body(defined_intrinsic, 1);
    ib.ret_void();
    m.attach(defined_intrinsic, ib);
    let mut mb = m.begin_body(main, 1);
    assert!(
        mb.call(defined_intrinsic.val_id, &[], false, None)
            .is_none()
    );
    mb.ret_void();
    m.attach(main, mb);
    let err =
        compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("defined dx.op function call");
    expect_unsupported(err, "defined dx.op intrinsic in DXIL");

    // Alias callee.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let void_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(void_fn, false, Some("main"));
    let target = m.add_function(void_fn, false, Some("helper_target"));
    let alias = m.add_alias(void_fn, target.val_id);
    let mut tb = m.begin_body(target, 1);
    tb.ret_void();
    m.attach(target, tb);
    let mut mb = m.begin_body(main, 1);
    assert!(mb.call(alias, &[], false, None).is_none());
    mb.ret_void();
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("alias callee");
    expect_unsupported(err, "aliased function call in DXIL");

    // Alias slot before a valid defined helper keeps module value numbering aligned.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let void_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(void_fn, false, Some("main"));
    let alias = m.add_alias(void_fn, main.val_id);
    let helper = m.add_function(void_fn, false, Some("helper_ok"));
    assert_eq!(helper.val_id, alias + 1);
    let mut hb = m.begin_body(helper, 1);
    hb.ret_void();
    m.attach(helper, hb);
    let mut mb = m.begin_body(main, 1);
    assert!(mb.call(helper.val_id, &[], false, None).is_none());
    mb.ret_void();
    m.attach(main, mb);
    let spv = compile_compute(&m.finish_dxbc(5, 6, 0), None)
        .expect("valid helper after alias value slot");
    assert_eq!(spv[0], SPIRV_MAGIC);

    // Indirect call through a module-level function-pointer constant.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let void_fn = m.ty_fn(void_ty, &[]);
    let ptr_fn = m.ty_ptr(void_fn);
    let main = m.add_function(void_fn, false, Some("main"));
    let null_fn_ptr = m.add_const(ptr_fn, ConstSpec::Null);
    let mut mb = m.begin_body(main, 1);
    assert!(mb.call(null_fn_ptr, &[], false, None).is_none());
    mb.ret_void();
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None)
        .expect_err("indirect global constant callee");
    expect_unsupported(err, "indirect or non-function call in DXIL");

    // Indirect call through a local parameter value inside a reachable helper.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let helper_fn = m.ty_fn(void_ty, &[i32_ty]);
    let main_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(main_fn, false, Some("main"));
    let helper = m.add_function(helper_fn, false, Some("local_indirect"));
    let c_zero = m.add_const(i32_ty, ConstSpec::Int(0));
    let mut hb = m.begin_body(helper, 1);
    assert!(hb.call(hb.param(0), &[], false, None).is_none());
    hb.ret_void();
    m.attach(helper, hb);
    let mut mb = m.begin_body(main, 1);
    assert!(mb.call(helper.val_id, &[c_zero], false, None).is_none());
    mb.ret_void();
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("indirect local callee");
    expect_unsupported(err, "indirect or non-function call in DXIL");

    // Dangling local callee value id (LLVM 3.7 forward-ref value-type pair) -> Malformed.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let void_fn = m.ty_fn(void_ty, &[]);
    let void_fn_ptr = m.ty_ptr(void_fn);
    let main = m.add_function(void_fn, false, Some("main"));
    let mut mb = m.begin_body(main, 1);
    mb.raw(34, &[0, 0, 0, void_fn_ptr as u64]);
    mb.ret_void();
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("dangling local callee");
    expect_malformed(err, "DXIL call callee value out of bounds");
}

#[test]
fn dxil_helper_side_effect_order_and_multiplicity_preserved() {
    let mut m = ModuleBuilder::new();
    let ct = add_core_types(&mut m);
    let helper_fn = m.ty_fn(ct.void_ty, &[ct.handle_ty, ct.i32_ty]);
    let main_fn = m.ty_fn(ct.void_ty, &[]);
    let main = m.add_function(main_fn, false, Some("main"));
    let decl_tid = m.add_function(ct.thread_id_fn, true, Some("dx.op.threadId.i32"));
    let decl_create = m.add_function(ct.create_handle_fn, true, Some("dx.op.createHandle"));
    let decl_store = m.add_function(ct.raw_store_fn, true, Some("dx.op.rawBufferStore.i32"));
    let helper = m.add_function(helper_fn, false, Some("store_three"));
    let io = add_io_consts(&mut m, ct);
    let c_one = m.add_const(ct.i32_ty, ConstSpec::Int(1));
    let c_two = m.add_const(ct.i32_ty, ConstSpec::Int(2));
    m.set_resources_metadata(ct.i32_ty, &[(1, "out_buf", 0, 0, 0, 1)]);
    m.set_entry_metadata(ct.i32_ty, main.val_id, [8, 1, 1]);

    let mut hb = m.begin_body(helper, 1);
    let h_handle = hb.param(0);
    let h_val = hb.param(1);
    emit_raw_store(
        &mut hb,
        decl_store.val_id,
        io.op_raw_store,
        h_handle,
        io.zero_i32,
        io.zero_i32,
        io.undef_i32,
        h_val,
        io.one_i8,
    );
    let plus_one = hb.binop(h_val, c_one, 0);
    emit_raw_store(
        &mut hb,
        decl_store.val_id,
        io.op_raw_store,
        h_handle,
        io.zero_i32,
        io.zero_i32,
        io.undef_i32,
        plus_one,
        io.one_i8,
    );
    let plus_two = hb.binop(h_val, c_two, 0);
    emit_raw_store(
        &mut hb,
        decl_store.val_id,
        io.op_raw_store,
        h_handle,
        io.zero_i32,
        io.zero_i32,
        io.undef_i32,
        plus_two,
        io.one_i8,
    );
    hb.ret_void();
    m.attach(helper, hb);

    let mut mb = m.begin_body(main, 1);
    let tid = emit_thread_id(&mut mb, decl_tid.val_id, io.op_thread_id, io.zero_i32);
    let handle = emit_create_handle(
        &mut mb,
        decl_create.val_id,
        io.op_create_handle,
        io.one_i8,
        io.zero_i32,
        io.zero_i1,
    );
    // Store before, two helper calls (each expands to three stores), store after.
    emit_raw_store(
        &mut mb,
        decl_store.val_id,
        io.op_raw_store,
        handle,
        io.zero_i32,
        io.zero_i32,
        io.undef_i32,
        tid,
        io.one_i8,
    );
    assert!(
        mb.call(helper.val_id, &[handle, tid], false, None)
            .is_none()
    );
    assert!(
        mb.call(helper.val_id, &[handle, tid], false, None)
            .is_none()
    );
    emit_raw_store(
        &mut mb,
        decl_store.val_id,
        io.op_raw_store,
        handle,
        io.zero_i32,
        io.zero_i32,
        io.undef_i32,
        tid,
        io.one_i8,
    );
    mb.ret_void();
    m.attach(main, mb);

    let root = uav_root_sig();
    let spv =
        compile_compute(&m.finish_dxbc(5, 6, 0), Some(&root)).expect("compile helper side effects");
    assert_eq!(spv[0], SPIRV_MAGIC);

    // Collect side-effect stores in emitted order.
    let mut store_objects: Vec<u32> = Vec::new();
    let mut def_opcode: HashMap<u32, u16> = HashMap::new();
    let mut i = 5usize;
    while i < spv.len() {
        let wc = (spv[i] >> 16) as usize;
        let op = (spv[i] & 0xFFFF) as u16;
        assert!(wc >= 1, "invalid SPIR-V word count");
        if op == 62 {
            assert_eq!(wc, 5, "rawBufferStore should emit a single OpStore");
            store_objects.push(spv[i + 2]);
        }
        if wc >= 3 {
            // Result id is word 2 for value-producing arithmetic/load ops.
            if matches!(op, 61 | 128 | 129 | 132 | 133) {
                def_opcode.insert(spv[i + 2], op);
            }
        }
        i += wc;
    }
    assert_eq!(
        store_objects.len(),
        8,
        "expected 1 + 3 + 3 + 1 side-effect stores, got {store_objects:?}"
    );
    let tid_store = store_objects[0];
    assert_eq!(store_objects[1], tid_store);
    assert_eq!(store_objects[4], tid_store);
    assert_eq!(store_objects[7], tid_store);
    for &fresh in &[
        store_objects[2],
        store_objects[3],
        store_objects[5],
        store_objects[6],
    ] {
        assert_ne!(fresh, tid_store);
    }
    // Each call site must keep its own fresh +1 and +2 values (no DCE/CSE).
    assert_ne!(store_objects[2], store_objects[5]);
    assert_ne!(store_objects[3], store_objects[6]);
    for &id in &[
        store_objects[2],
        store_objects[3],
        store_objects[5],
        store_objects[6],
    ] {
        assert_eq!(
            def_opcode.get(&id).copied(),
            Some(128),
            "expected OpIAdd producer"
        );
    }
    validate_spirv_if_available("helper_side_effect_order", &spv);
}

#[test]
fn dxil_unreachable_zero_return_helpers_emit_valid_spirv() {
    for returns_i32 in [true, false] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let helper_ret = if returns_i32 { i32_ty } else { void_ty };
        let helper_fn = m.ty_fn(helper_ret, &[]);
        let main_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(main_fn, false, Some("main"));
        let helper = m.add_function(helper_fn, false, Some("never_returns"));

        let mut hb = m.begin_body(helper, 1);
        hb.unreachable();
        m.attach(helper, hb);

        let mut mb = m.begin_body(main, 1);
        if returns_i32 {
            let _r = mb.call(helper.val_id, &[], true, None);
        } else {
            assert!(mb.call(helper.val_id, &[], false, None).is_none());
        }
        mb.ret_void();
        m.attach(main, mb);

        let spv =
            compile_compute(&m.finish_dxbc(5, 6, 0), None).expect("unreachable helper compiles");
        assert_eq!(spv[0], SPIRV_MAGIC);
        let ops = scan_spv_opcodes(&spv);
        assert!(ops.contains(&255), "missing OpUnreachable");
        assert!(!ops.contains(&57), "OpFunctionCall must not be emitted");
        assert_eq!(ops.iter().filter(|&&o| o == 54).count(), 1);
        validate_spirv_if_available(
            if returns_i32 {
                "zero_return_unreachable_i32"
            } else {
                "zero_return_unreachable_void"
            },
            &spv,
        );
    }
}

#[test]
fn dxil_deep_helper_chain_is_processed_iteratively() {
    const DEPTH: usize = 900;
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let main_fn = m.ty_fn(void_ty, &[]);
    let unary_fn = m.ty_fn(i32_ty, &[i32_ty]);
    let main = m.add_function(main_fn, false, Some("main"));
    let mut chain = Vec::with_capacity(DEPTH);
    for i in 0..DEPTH {
        let name = format!("step_{i}");
        chain.push(m.add_function(unary_fn, false, Some(&name)));
    }
    let c_zero = m.add_const(i32_ty, ConstSpec::Int(0));
    let c_one = m.add_const(i32_ty, ConstSpec::Int(1));

    let mut last = m.begin_body(chain[DEPTH - 1], 1);
    let last_v = last.binop(last.param(0), c_one, 0);
    last.ret_val(i32_ty, last_v);
    m.attach(chain[DEPTH - 1], last);
    for i in (0..DEPTH - 1).rev() {
        let mut b = m.begin_body(chain[i], 1);
        let p = b.param(0);
        let next = b
            .call(chain[i + 1].val_id, &[p], true, None)
            .expect("chain call result");
        b.ret_val(i32_ty, next);
        m.attach(chain[i], b);
    }
    let mut mb = m.begin_body(main, 1);
    let _ = mb.call(chain[0].val_id, &[c_zero], true, None);
    mb.ret_void();
    m.attach(main, mb);

    let spv =
        compile_compute(&m.finish_dxbc(5, 6, 0), None).expect("deep acyclic helper chain compiles");
    assert_eq!(spv[0], SPIRV_MAGIC);
    let ops = scan_spv_opcodes(&spv);
    assert!(ops.contains(&128), "missing OpIAdd");
    assert!(!ops.contains(&57), "OpFunctionCall must not be emitted");
    assert_eq!(ops.iter().filter(|&&o| o == 54).count(), 1);
}

#[test]
fn dxil_cyclic_type_checks_are_bounded_and_refused() {
    // Mutually recursive struct types.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let cyc_a = m.add_type(TypeSpec::Struct(vec![1]));
    let _cyc_b = m.add_type(TypeSpec::Struct(vec![0]));
    let helper_fn = m.ty_fn(cyc_a, &[cyc_a]);
    let main_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(main_fn, false, Some("main"));
    let helper = m.add_function(helper_fn, false, Some("cyclic_struct"));
    let c_null = m.add_const(cyc_a, ConstSpec::Null);
    let mut hb = m.begin_body(helper, 1);
    hb.ret_val(cyc_a, hb.param(0));
    m.attach(helper, hb);
    let mut mb = m.begin_body(main, 1);
    let _ = mb.call(helper.val_id, &[c_null], true, None);
    mb.ret_void();
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None)
        .expect_err("cyclic struct signature must be refused");
    expect_unsupported(err, "unsupported function signature type in DXIL");

    // Self-referential pointer type.
    let mut m2 = ModuleBuilder::new();
    let self_ptr = m2.add_type(TypeSpec::Pointer(0));
    let void2 = m2.ty_void();
    let helper2_fn = m2.ty_fn(void2, &[self_ptr]);
    let main2_fn = m2.ty_fn(void2, &[]);
    let main2 = m2.add_function(main2_fn, false, Some("main"));
    let helper2 = m2.add_function(helper2_fn, false, Some("cyclic_ptr"));
    let c_null_ptr = m2.add_const(self_ptr, ConstSpec::Null);
    let mut hb2 = m2.begin_body(helper2, 1);
    hb2.ret_void();
    m2.attach(helper2, hb2);
    let mut mb2 = m2.begin_body(main2, 1);
    assert!(
        mb2.call(helper2.val_id, &[c_null_ptr], false, None)
            .is_none()
    );
    mb2.ret_void();
    m2.attach(main2, mb2);
    let err2 = compile_compute(&m2.finish_dxbc(5, 6, 0), None)
        .expect_err("cyclic pointer signature must be refused");
    expect_unsupported(err2, "unsupported function signature type in DXIL");
}

#[test]
fn dxil_varargs_mismatches_unsupported_signatures_and_entry_contract_refused() {
    // Vararg helper definition called directly.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let vararg_fn = m.ty_fn_vararg(i32_ty, &[i32_ty]);
    let main_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(main_fn, false, Some("main"));
    let helper = m.add_function(vararg_fn, false, Some("vararg_helper"));
    let c_zero = m.add_const(i32_ty, ConstSpec::Int(0));
    let mut hb = m.begin_body(helper, 1);
    hb.ret_val(i32_ty, c_zero);
    m.attach(helper, hb);
    let mut mb = m.begin_body(main, 1);
    let _ = mb.call(helper.val_id, &[c_zero], true, None);
    mb.ret_void();
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("vararg callee");
    expect_unsupported(err, "varargs function call in DXIL");

    // Explicit call-site function type marked vararg.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let helper_fn = m.ty_fn(i32_ty, &[i32_ty]);
    let vararg_fnty = m.ty_fn_vararg(i32_ty, &[i32_ty]);
    let main_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(main_fn, false, Some("main"));
    let helper = m.add_function(helper_fn, false, Some("normal_helper"));
    let c_zero = m.add_const(i32_ty, ConstSpec::Int(0));
    let mut hb = m.begin_body(helper, 1);
    hb.ret_val(i32_ty, hb.param(0));
    m.attach(helper, hb);
    let mut mb = m.begin_body(main, 1);
    let _ = mb.call(helper.val_id, &[c_zero], true, Some(vararg_fnty));
    mb.ret_void();
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("vararg explicit type");
    expect_unsupported(err, "varargs function call in DXIL");

    // Vararg entry-point definition.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let vararg_fn = m.ty_fn_vararg(void_ty, &[]);
    let main = m.add_function(vararg_fn, false, Some("main"));
    let mut mb = m.begin_body(main, 1);
    mb.ret_void();
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("vararg entry");
    expect_unsupported(err, "varargs function in DXIL");

    // Arity mismatch.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let helper_fn = m.ty_fn(i32_ty, &[i32_ty]);
    let main_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(main_fn, false, Some("main"));
    let helper = m.add_function(helper_fn, false, Some("arity_helper"));
    let mut hb = m.begin_body(helper, 1);
    hb.ret_val(i32_ty, hb.param(0));
    m.attach(helper, hb);
    let mut mb = m.begin_body(main, 1);
    let _ = mb.call(helper.val_id, &[], true, None);
    mb.ret_void();
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("arity mismatch");
    expect_unsupported(err, "mismatched function call signature in DXIL");

    // Argument type mismatch.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let f32_ty = m.ty_f32();
    let helper_fn = m.ty_fn(i32_ty, &[i32_ty]);
    let main_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(main_fn, false, Some("main"));
    let helper = m.add_function(helper_fn, false, Some("type_helper"));
    let c_f = m.add_const(f32_ty, ConstSpec::Float(1.0f32.to_bits()));
    let mut hb = m.begin_body(helper, 1);
    hb.ret_val(i32_ty, hb.param(0));
    m.attach(helper, hb);
    let mut mb = m.begin_body(main, 1);
    let _ = mb.call(helper.val_id, &[c_f], true, None);
    mb.ret_void();
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("arg type mismatch");
    expect_unsupported(err, "mismatched function call signature in DXIL");

    // Explicit call-site function type mismatch.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let f32_ty = m.ty_f32();
    let helper_fn = m.ty_fn(i32_ty, &[i32_ty]);
    let wrong_fnty = m.ty_fn(i32_ty, &[f32_ty]);
    let main_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(main_fn, false, Some("main"));
    let helper = m.add_function(helper_fn, false, Some("explicit_fnty_helper"));
    let c_f = m.add_const(f32_ty, ConstSpec::Float(1.0f32.to_bits()));
    let mut hb = m.begin_body(helper, 1);
    hb.ret_val(i32_ty, hb.param(0));
    m.attach(helper, hb);
    let mut mb = m.begin_body(main, 1);
    let _ = mb.call(helper.val_id, &[c_f], true, Some(wrong_fnty));
    mb.ret_void();
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("explicit fnty mismatch");
    expect_unsupported(err, "mismatched function call signature in DXIL");

    // Unsupported callable signature types: vector, array, metadata, label,
    // function pointer.
    for kind in 0..5 {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let i32_ty = m.ty_i32();
        let f32_ty = m.ty_f32();
        let bad_ty = match kind {
            0 => m.ty_vector(f32_ty),
            1 => m.ty_array(i32_ty, 4),
            2 => m.ty_metadata(),
            3 => m.ty_label(),
            _ => {
                let fn_void = m.ty_fn(void_ty, &[]);
                m.ty_ptr(fn_void)
            }
        };
        let helper_fn = m.ty_fn(void_ty, &[bad_ty]);
        let main_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(main_fn, false, Some("main"));
        let helper = m.add_function(helper_fn, false, Some("sig_helper"));
        let c_null = m.add_const(bad_ty, ConstSpec::Null);
        let mut hb = m.begin_body(helper, 1);
        hb.ret_void();
        m.attach(helper, hb);
        let mut mb = m.begin_body(main, 1);
        assert!(mb.call(helper.val_id, &[c_null], false, None).is_none());
        mb.ret_void();
        m.attach(main, mb);
        let err = compile_compute(&m.finish_dxbc(5, 6, 0), None)
            .expect_err("unsupported callable signature");
        expect_unsupported(err, "unsupported function signature type in DXIL");
    }

    // Entry with parameters.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let entry_fn = m.ty_fn(void_ty, &[i32_ty]);
    let main = m.add_function(entry_fn, false, Some("main"));
    let mut mb = m.begin_body(main, 1);
    mb.ret_void();
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("entry params");
    expect_unsupported(err, "entry function parameters are not supported in DXIL");

    // Non-void entry.
    let mut m = ModuleBuilder::new();
    let i32_ty = m.ty_i32();
    let entry_fn = m.ty_fn(i32_ty, &[]);
    let main = m.add_function(entry_fn, false, Some("main"));
    let mut mb = m.begin_body(main, 1);
    mb.ret_void();
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("non-void entry");
    expect_unsupported(err, "non-void entry return in DXIL");

    // Entry metadata pointing at a non-function module value.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let entry_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(entry_fn, false, Some("main"));
    let c_one = m.add_const(i32_ty, ConstSpec::Int(1));
    m.set_entry_metadata(i32_ty, c_one, [8, 1, 1]);
    let mut mb = m.begin_body(main, 1);
    mb.ret_void();
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None)
        .expect_err("entry metadata non-function value");
    expect_malformed(err, "DXIL module missing entry function");
}

#[test]
fn dxil_malformed_parser_and_unsupported_records_never_panic() {
    // Defined function without a body block.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let void_fn = m.ty_fn(void_ty, &[]);
    let _main = m.add_function(void_fn, false, Some("main"));
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("missing body");
    expect_malformed(err, "DXIL defined function missing body block");

    // Extra function block with no matching defined declaration.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let void_fn = m.ty_fn(void_ty, &[]);
    let _proto = m.add_function(void_fn, true, Some("dx.op.unused"));
    let mut extra = FunctionBody::new(m.module_value_count(), 0, 1);
    extra.ret_void();
    m.attach_extra_body(extra);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("extra body");
    expect_malformed(
        err,
        "DXIL function block has no matching function declaration",
    );

    // MODULE_CODE_PURGEVALS is explicitly unsupported.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let void_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(void_fn, false, Some("main"));
    m.push_raw_module_record(10, &[1]);
    let mut mb = m.begin_body(main, 1);
    mb.ret_void();
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("purgevals");
    expect_unsupported(err, "module value purge record is not supported in DXIL");

    // Truncated call and BINOP records.
    for (code, ops, expected) in [
        (34u64, vec![0u64, 0u64], "truncated DXIL call record"),
        (34, vec![0], "truncated DXIL call record"),
        (2, vec![0, 1], "truncated DXIL BINOP record"),
    ] {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let mut mb = m.begin_body(main, 1);
        mb.raw(code, &ops);
        mb.ret_void();
        m.attach(main, mb);
        let err = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("truncated record");
        expect_malformed(err, expected);
    }

    // Helper block with no terminator is refused explicitly.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let void_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(void_fn, false, Some("main"));
    let helper = m.add_function(void_fn, false, Some("unterminated_helper"));
    let hb = m.begin_body(helper, 1);
    m.attach(helper, hb);
    let mut mb = m.begin_body(main, 1);
    assert!(mb.call(helper.val_id, &[], false, None).is_none());
    mb.ret_void();
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("unterminated helper");
    expect_malformed(err, "DXIL helper block missing terminator");

    // Entry void function returning a value is malformed during validation.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let void_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(void_fn, false, Some("main"));
    let c_zero = m.add_const(i32_ty, ConstSpec::Int(0));
    let mut mb = m.begin_body(main, 1);
    mb.ret_val(i32_ty, c_zero);
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("void ret value");
    expect_malformed(err, "void DXIL function returns a value");

    // Explicitly refused instruction records.
    let refused: &[(u64, &'static str)] = &[
        (4, "unsupported GEP record in DXIL"),
        (30, "unsupported GEP record in DXIL"),
        (5, "unsupported SELECT record in DXIL"),
        (6, "unsupported vector element record in DXIL"),
        (7, "unsupported vector element record in DXIL"),
        (8, "unsupported vector shuffle record in DXIL"),
        (9, "unsupported CMP record in DXIL"),
        (13, "unsupported INVOKE record in DXIL"),
        (23, "unsupported VAARG record in DXIL"),
        (31, "unsupported INDIRECTBR record in DXIL"),
        (36, "unsupported FENCE record in DXIL"),
        (37, "unsupported atomic record in DXIL"),
        (41, "unsupported atomic record in DXIL"),
        (42, "unsupported atomic record in DXIL"),
        (45, "unsupported atomic record in DXIL"),
        (46, "unsupported atomic record in DXIL"),
        (39, "unsupported exception record in DXIL"),
        (40, "unsupported exception record in DXIL"),
        (47, "unsupported exception record in DXIL"),
        (99, "unsupported DXIL function record"),
    ];
    for &(code, expected) in refused {
        let mut m = ModuleBuilder::new();
        let void_ty = m.ty_void();
        let void_fn = m.ty_fn(void_ty, &[]);
        let main = m.add_function(void_fn, false, Some("main"));
        let mut mb = m.begin_body(main, 1);
        mb.raw(code, &[]);
        mb.ret_void();
        m.attach(main, mb);
        let err = compile_compute(&m.finish_dxbc(5, 6, 0), None)
            .expect_err("unsupported function record");
        expect_unsupported(err, expected);
    }

    // Truncated switch record fails closed as Malformed.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let void_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(void_fn, false, Some("main"));
    let mut mb = m.begin_body(main, 1);
    mb.raw(12, &[0, 0]);
    mb.ret_void();
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("truncated switch record");
    assert!(
        matches!(
            err,
            ShaderBridgeError::Malformed("truncated DXIL switch record")
        ),
        "expected truncated switch Malformed, got: {err:?}"
    );

    // Historical SWITCH_INST_MAGIC (0x4B5 << 16) case-range header fails closed as UnsupportedDxil.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let void_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(void_fn, false, Some("main"));
    let mut mb = m.begin_body(main, 1);
    mb.raw(12, &[(0x4B5u64 << 16) | i32_ty as u64, 0, 0]);
    mb.ret_void();
    m.attach(main, mb);
    let err = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect_err("magic switch record");
    expect_unsupported(err, "switch case-range format is not supported in DXIL");

    // Harmless DEBUG_LOC records are ignored without shifting value numbering.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let void_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(void_fn, false, Some("main"));
    let c_zero = m.add_const(i32_ty, ConstSpec::Int(0));
    let c_one = m.add_const(i32_ty, ConstSpec::Int(1));
    let mut mb = m.begin_body(main, 1);
    mb.raw(35, &[1, 1, 1, 1]);
    mb.raw(33, &[]);
    let r = mb.binop(c_zero, c_one, 0);
    let _ = r;
    mb.ret_void();
    m.attach(main, mb);
    let spv = compile_compute(&m.finish_dxbc(5, 6, 0), None).expect("debug loc records ignored");
    assert_eq!(spv[0], SPIRV_MAGIC);

    // Function-scope symtab entries must not overwrite module function names.
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let i32_ty = m.ty_i32();
    let helper_fn = m.ty_fn(i32_ty, &[i32_ty]);
    let void_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(void_fn, false, Some("main"));
    let helper = m.add_function(helper_fn, false, Some("helper_ok"));
    let c_zero = m.add_const(i32_ty, ConstSpec::Int(0));
    let mut hb = m.begin_body(helper, 1);
    hb.nested_symtab(&[
        (helper.val_id, "dx.op.overwritten"),
        (main.val_id, "dx.op.overwritten_too"),
    ]);
    hb.ret_val(i32_ty, hb.param(0));
    m.attach(helper, hb);
    let mut mb = m.begin_body(main, 1);
    let _ = mb.call(helper.val_id, &[c_zero], true, None);
    mb.ret_void();
    m.attach(main, mb);
    let spv = compile_compute(&m.finish_dxbc(5, 6, 0), None)
        .expect("module-scope function names must survive function-local symtab");
    assert_eq!(spv[0], SPIRV_MAGIC);
}

#[test]
fn dxil_multifunction_shader_cache_miss_then_hit() {
    let mut m = ModuleBuilder::new();
    let void_ty = m.ty_void();
    let void_fn = m.ty_fn(void_ty, &[]);
    let main = m.add_function(void_fn, false, Some("main"));
    let helper = m.add_function(void_fn, false, Some("helper_void"));
    let mut hb = m.begin_body(helper, 1);
    hb.ret_void();
    m.attach(helper, hb);
    let mut mb = m.begin_body(main, 1);
    assert!(mb.call(helper.val_id, &[], false, None).is_none());
    mb.ret_void();
    m.attach(main, mb);
    let dxbc = m.finish_dxbc(5, 6, 0);
    let root = uav_root_sig();
    let cache = ShaderCache::new();
    let spv1 = cache
        .get_or_compile_with_root(&dxbc, ShaderStage::Compute, Some(&root))
        .expect("multi-function cache miss");
    let spv2 = cache
        .get_or_compile_with_root(&dxbc, ShaderStage::Compute, Some(&root))
        .expect("multi-function cache hit");
    assert_eq!(cache.hits(), 1);
    assert_eq!(spv1, spv2);
    assert_eq!(spv1[0], SPIRV_MAGIC);
    let direct = compile_dxbc_to_spirv_with_root(&dxbc, ShaderStage::Compute, Some(&root))
        .expect("direct multi-function compile");
    assert_eq!(spv1.as_slice(), direct.as_slice());
}

#[test]
fn dxil_helper_raw_buffer_load_and_store_multiple_calls_compile() {
    let mut m = ModuleBuilder::new();
    let ct = add_core_types(&mut m);
    let helper_fn = m.ty_fn(ct.void_ty, &[ct.handle_ty, ct.i32_ty]);
    let main_fn = m.ty_fn(ct.void_ty, &[]);
    let main = m.add_function(main_fn, false, Some("main"));
    let decl_tid = m.add_function(ct.thread_id_fn, true, Some("dx.op.threadId.i32"));
    let decl_create = m.add_function(ct.create_handle_fn, true, Some("dx.op.createHandle"));
    let decl_store = m.add_function(ct.raw_store_fn, true, Some("dx.op.rawBufferStore.i32"));
    let decl_load = m.add_function(ct.raw_load_fn, true, Some("dx.op.rawBufferLoad.i32"));
    let helper = m.add_function(helper_fn, false, Some("copy_word"));
    let io = add_io_consts(&mut m, ct);
    let c_one_i32 = m.add_const(ct.i32_ty, ConstSpec::Int(1));
    m.set_resources_metadata(ct.i32_ty, &[(1, "out_buf", 0, 0, 0, 1)]);
    m.set_entry_metadata(ct.i32_ty, main.val_id, [8, 1, 1]);

    let mut hb = m.begin_body(helper, 1);
    let h_handle = hb.param(0);
    let h_index = hb.param(1);
    let loaded = hb
        .call(
            decl_load.val_id,
            &[io.op_raw_load, h_handle, h_index, io.undef_i32, c_one_i32],
            true,
            None,
        )
        .expect("rawBufferLoad aggregate");
    let elem0 = hb.extractval(loaded, 0);
    emit_raw_store(
        &mut hb,
        decl_store.val_id,
        io.op_raw_store,
        h_handle,
        h_index,
        io.zero_i32,
        io.undef_i32,
        elem0,
        io.one_i8,
    );
    hb.ret_void();
    m.attach(helper, hb);

    let mut mb = m.begin_body(main, 1);
    let tid = emit_thread_id(&mut mb, decl_tid.val_id, io.op_thread_id, io.zero_i32);
    let handle = emit_create_handle(
        &mut mb,
        decl_create.val_id,
        io.op_create_handle,
        io.one_i8,
        io.zero_i32,
        io.zero_i1,
    );
    assert!(
        mb.call(helper.val_id, &[handle, tid], false, None)
            .is_none()
    );
    assert!(
        mb.call(helper.val_id, &[handle, tid], false, None)
            .is_none()
    );
    mb.ret_void();
    m.attach(main, mb);

    let root = uav_root_sig();
    let spv = compile_compute(&m.finish_dxbc(5, 6, 0), Some(&root))
        .expect("compile helper rawBufferLoad/rawBufferStore");
    assert_eq!(spv[0], SPIRV_MAGIC);
    let ops = scan_spv_opcodes(&spv);
    assert_eq!(
        ops.iter().filter(|&&o| o == 62).count(),
        2,
        "one OpStore per inlined helper call"
    );
    assert!(ops.contains(&61), "missing OpLoad from rawBufferLoad");
    assert!(!ops.contains(&57), "OpFunctionCall must not be emitted");
    validate_spirv_if_available("helper_raw_load_store", &spv);
}
