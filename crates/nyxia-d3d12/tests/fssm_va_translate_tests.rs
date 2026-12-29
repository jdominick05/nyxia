//! Clean-room unit, SPIR-V validation, and negative tamper-matrix tests for `#935` (`N-RT-5`):
//! post-emission FSSM SPIR-V Guest-VA -> Host-BDA & `gantry_bvh_translate_va` translation pass.

#[path = "support/spirv_interp.rs"]
mod spirv_interp;

use std::io::Write as _;
use std::process::{Command, Stdio};

use flate2::Compression;
use flate2::write::ZlibEncoder;
use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::pipeline::{ShaderStage, TableRange};
use gfx10_spv::io::{Input, Io};
use gfx10_spv::ir::{self, Reg};
use gfx10_spv::spirv::{
    BvhAddressMode, BvhMode, BvhSpec, EmitOptions, RootBlock, RootShape, SgprBinding,
    emit_compute_root_with,
};

use nyxia_d3d12::dxbc::parse_dxbc_container;
use nyxia_d3d12::nobc_fssm::{
    FSSM_MAGIC, FSSM_VERSION, NOBC_MAGIC, S_ENDPGM, XBCH_HEADER_BYTES, XBCH_MAGIC, XBCH_VERSION,
    compile_nobc_fssm_to_spirv_with_meta, compile_nobc_fssm_to_spirv_with_options_meta,
};
use nyxia_d3d12::pipeline::{
    FssmVaRewriteOutcome, MAX_FSSM_VA_HELPER_WORDS, parse_compute_spirv_meta_with_roots,
    rewrite_fssm_compute_va_table,
};
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::shader::ShaderCompileOptions;

const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_CAPABILITY: u32 = 17;
const OP_EXTENSION: u32 = 10;
const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT_TRUE: u32 = 41;
const OP_CONSTANT_FALSE: u32 = 42;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_PARAMETER: u32 = 55;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_U_CONVERT: u32 = 113;
const OP_CONVERT_PTR_TO_U: u32 = 117;
const OP_BITCAST: u32 = 124;
const OP_I_ADD: u32 = 128;
const OP_SELECT: u32 = 169;
const OP_I_NOT_EQUAL: u32 = 171;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_ATOMIC_I_ADD: u32 = 234;
const OP_LABEL: u32 = 248;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_RETURN: u32 = 253;
const OP_RETURN_VALUE: u32 = 254;
const FUNC_CONTROL_DONT_INLINE: u32 = 2;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_PSB: u32 = 5349;

// ---------------------------------------------------------------------------
// Clean-room GFX10.3 instruction encoders & NOBC+FSSM compute container builder
// ---------------------------------------------------------------------------

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// `buffer_load_dword vdst, voffset, srsrc, null offen offset:imm` (GFX10 op=0x0C)
fn enc_mubuf_load(vdst: u32, voff: u32, srsrc: u32, offset: u32) -> [u32; 2] {
    let w0 = 0xE000_0000 | (0x0C << 18) | (1 << 12) | (offset & 0xFFF);
    let w1 = (125 << 24) | ((srsrc >> 2) << 16) | (vdst << 8) | voff;
    [w0, w1]
}

/// `buffer_store_dword vdata, voffset, srsrc, null offen offset:imm` (GFX10 op=0x1C)
fn enc_mubuf_store(vdata: u32, voff: u32, srsrc: u32, offset: u32) -> [u32; 2] {
    let w0 = 0xE000_0000 | (0x1C << 18) | (1 << 12) | (offset & 0xFFF);
    let w1 = (125 << 24) | ((srsrc >> 2) << 16) | (vdata << 8) | voff;
    [w0, w1]
}

/// `buffer_load_format_xyzw v[vdst:vdst+3], voffset, srsrc, null offen offset:imm` (GFX10 op=0x03)
fn enc_mubuf_load_format_xyzw(vdst: u32, voff: u32, srsrc: u32, offset: u32) -> [u32; 2] {
    let w0 = 0xE000_0000 | (0x03 << 18) | (1 << 12) | (offset & 0xFFF);
    let w1 = (125 << 24) | ((srsrc >> 2) << 16) | (vdst << 8) | voff;
    [w0, w1]
}

/// `buffer_load_ushort vdst, voffset, srsrc, null offen offset:imm` (GFX10 op=0x0A)
fn enc_mubuf_load_ushort(vdst: u32, voff: u32, srsrc: u32, offset: u32) -> [u32; 2] {
    let w0 = 0xE000_0000 | (0x0A << 18) | (1 << 12) | (offset & 0xFFF);
    let w1 = (125 << 24) | ((srsrc >> 2) << 16) | (vdst << 8) | voff;
    [w0, w1]
}

/// `buffer_store_short vdata, voffset, srsrc, null offen offset:imm` (GFX10 op=0x1A)
fn enc_mubuf_store_short(vdata: u32, voff: u32, srsrc: u32, offset: u32) -> [u32; 2] {
    let w0 = 0xE000_0000 | (0x1A << 18) | (1 << 12) | (offset & 0xFFF);
    let w1 = (125 << 24) | ((srsrc >> 2) << 16) | (vdata << 8) | voff;
    [w0, w1]
}

/// `s_buffer_load_dwordx4 s[sdst:sdst+3], s[sbase:sbase+3], offset` (SMEM op=0x0A, soffset=NULL)
fn enc_s_buffer_load_dwordx4(sdst: u32, sbase: u32, offset: u32) -> [u32; 2] {
    let w0 = 0xF428_0000 | (sdst << 6) | (sbase >> 1);
    let w1 = (125 << 25) | (offset & 0x1F_FFFF);
    [w0, w1]
}

/// `s_load_dwordx8 s[sdst:sdst+7], s[sbase:sbase+1], offset` (SMEM op=0x03, soffset=NULL)
fn enc_s_load_dwordx8(sdst: u32, sbase: u32, offset: u32) -> [u32; 2] {
    let w0 = 0xF40C_0000 | (sdst << 6) | (sbase >> 1);
    let w1 = (125 << 25) | (offset & 0x1F_FFFF);
    [w0, w1]
}

/// `global_load_dword vdst, v[vaddr:vaddr+1], off offset:imm` (FLAT seg=2, GFX10 op=0x0C, saddr=NULL/0x7D)
fn enc_global_load_dword(vdst: u32, vaddr: u32, offset: u32) -> [u32; 2] {
    let w0 = 0xDC00_8000 | (0x0C << 18) | (offset & 0xFFF);
    let w1 = (vdst << 24) | (0x7D << 16) | vaddr;
    [w0, w1]
}

/// `global_load_dwordx4 v[vdst:vdst+3], v[vaddr:vaddr+1], off offset:imm` (GFX10 op=0x0E)
fn enc_global_load_dwordx4(vdst: u32, vaddr: u32, offset: u32) -> [u32; 2] {
    let w0 = 0xDC00_8000 | (0x0E << 18) | (offset & 0xFFF);
    let w1 = (vdst << 24) | (0x7D << 16) | vaddr;
    [w0, w1]
}

/// `global_load_ubyte vdst, v[vaddr:vaddr+1], off offset:imm` (GFX10 op=0x08)
fn enc_global_load_ubyte(vdst: u32, vaddr: u32, offset: u32) -> [u32; 2] {
    let w0 = 0xDC00_8000 | (0x08 << 18) | (offset & 0xFFF);
    let w1 = (vdst << 24) | (0x7D << 16) | vaddr;
    [w0, w1]
}

/// `global_load_ushort vdst, v[vaddr:vaddr+1], off offset:imm` (GFX10 op=0x0A)
fn enc_global_load_ushort(vdst: u32, vaddr: u32, offset: u32) -> [u32; 2] {
    let w0 = 0xDC00_8000 | (0x0A << 18) | (offset & 0xFFF);
    let w1 = (vdst << 24) | (0x7D << 16) | vaddr;
    [w0, w1]
}

/// `global_store_dword v[vaddr:vaddr+1], vdata, off offset:imm` (op=0x1C)
fn enc_global_store_dword(vaddr: u32, vdata: u32, offset: u32) -> [u32; 2] {
    let w0 = 0xDC00_8000 | (0x1C << 18) | (offset & 0xFFF);
    let w1 = (0x7D << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

/// `global_store_byte v[vaddr:vaddr+1], vdata, off offset:imm` (op=0x18)
fn enc_global_store_byte(vaddr: u32, vdata: u32, offset: u32) -> [u32; 2] {
    let w0 = 0xDC00_8000 | (0x18 << 18) | (offset & 0xFFF);
    let w1 = (0x7D << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

/// `global_store_short v[vaddr:vaddr+1], vdata, off offset:imm` (op=0x1A)
fn enc_global_store_short(vaddr: u32, vdata: u32, offset: u32) -> [u32; 2] {
    let w0 = 0xDC00_8000 | (0x1A << 18) | (offset & 0xFFF);
    let w1 = (0x7D << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

/// `global_atomic_add vdst, v[vaddr:vaddr+1], vdata, off glc` (op=0x32, glc=1)
fn enc_global_atomic_add(vdst: u32, vaddr: u32, vdata: u32) -> [u32; 2] {
    let w0 = 0xDC00_8000 | (0x32 << 18) | (1 << 16);
    let w1 = (vdst << 24) | (0x7D << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

/// `global_atomic_cmpswap vdst, v[vaddr:vaddr+1], v[vdata:vdata+1], off glc` (op=0x31, glc=1)
fn enc_global_atomic_cmpswap(vdst: u32, vaddr: u32, vdata: u32) -> [u32; 2] {
    let w0 = 0xDC00_8000 | (0x31 << 18) | (1 << 16);
    let w1 = (vdst << 24) | (0x7D << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

/// `s_load_dword sdst, s[sbase:sbase+1], offset` (SMEM op=0x00, soffset=NULL/125)
fn enc_s_load_dword(sdst: u32, sbase: u32, offset: u32) -> [u32; 2] {
    let w0 = 0xF400_0000 | (sdst << 6) | (sbase >> 1);
    let w1 = (125 << 25) | (offset & 0x1F_FFFF);
    [w0, w1]
}

/// `image_bvh64_intersect_ray v[vdst:vdst+3], v[vaddr:vaddr+11], s[srsrc:srsrc+3] dmask:0xf unorm r128`
fn enc_image_bvh64(vdst: u32, vaddr: u32, srsrc: u32) -> [u32; 2] {
    let op: u32 = 0xE7;
    let w0 = 0xF000_0000
        | ((op & 0x7F) << 18)
        | (1 << 15) // r128
        | (1 << 12) // unorm
        | (0xF << 8) // dmask
        | ((op >> 7) & 1);
    let w1 = ((srsrc >> 2) << 16) | (vdst << 8) | vaddr;
    [w0, w1]
}

/// Build a clean-room `NOBC` + `XBCH` v3 + `FSSM` v0x101 compute DXBC container.
///
/// `user_data` entries are `(param_index, dword_count, root_dword_offset, sgpr_start)`.
fn build_fssm_compute_dxbc(
    isa_words: &[u32],
    num_thread_x: u32,
    user_sgpr_count: u32,
    user_data: &[(u32, u32, u32, u32)],
) -> (Vec<u8>, Vec<u8>) {
    let isa = words_to_bytes(isa_words);
    let code_off = 0x140usize;
    let code_size = isa.len();
    let code_end = code_off + code_size;
    let ud_off = code_end;
    let total_len = ud_off + user_data.len() * 20;
    let mut fssm = vec![0u8; total_len];
    fssm[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
    fssm[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
    fssm[0x08..0x0C].copy_from_slice(&((total_len - 16) as u32).to_le_bytes());
    fssm[0x10..0x14].copy_from_slice(&3u32.to_le_bytes());
    fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    fssm[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
    fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    if user_data.is_empty() {
        fssm[0xF0..0xF4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        fssm[0xFC..0x100].copy_from_slice(&0u32.to_le_bytes());
    } else {
        fssm[0xF0..0xF4].copy_from_slice(&(ud_off as u32).to_le_bytes());
        fssm[0xFC..0x100].copy_from_slice(&(user_data.len() as u32).to_le_bytes());
    }
    // COMPUTE_PGM_RSRC2: USER_SGPR in bits [5:1], TIDIG_COMP_CNT=0 (v0 active).
    let rsrc2 = (user_sgpr_count & 0x1F) << 1;
    fssm[0x138..0x13C].copy_from_slice(&rsrc2.to_le_bytes());
    fssm[0x13C..0x140].copy_from_slice(&num_thread_x.to_le_bytes());
    fssm[code_off..code_end].copy_from_slice(&isa);
    for (i, &(param_index, dword_count, root_dword_offset, sgpr_start)) in
        user_data.iter().enumerate()
    {
        let base = ud_off + i * 20;
        fssm[base..base + 4].copy_from_slice(&param_index.to_le_bytes());
        fssm[base + 4..base + 8].copy_from_slice(&dword_count.to_le_bytes());
        fssm[base + 8..base + 12].copy_from_slice(&root_dword_offset.to_le_bytes());
        fssm[base + 12..base + 16].copy_from_slice(&sgpr_start.to_le_bytes());
        fssm[base + 16..base + 20].copy_from_slice(&0u32.to_le_bytes());
    }

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&fssm).expect("zlib write");
    let compressed = enc.finish().expect("zlib finish");

    let mut xbch = vec![0u8; XBCH_HEADER_BYTES + compressed.len()];
    xbch[0x00..0x04].copy_from_slice(&XBCH_MAGIC);
    xbch[0x04..0x08].copy_from_slice(&XBCH_VERSION.to_le_bytes());
    xbch[0x08..0x0C].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
    xbch[0x10..0x14].copy_from_slice(&(fssm.len() as u32).to_le_bytes());
    xbch[XBCH_HEADER_BYTES..].copy_from_slice(&compressed);

    let program_version = (5u32 << 16) | (6u32 << 4);
    let total_dxil_len = 24 + NOBC_MAGIC.len() + xbch.len();
    let mut dxil = Vec::with_capacity(total_dxil_len);
    dxil.extend_from_slice(&program_version.to_le_bytes());
    dxil.extend_from_slice(&(total_dxil_len.div_ceil(4) as u32).to_le_bytes());
    dxil.extend_from_slice(b"DXIL");
    dxil.extend_from_slice(&0x0001_0000u32.to_le_bytes());
    dxil.extend_from_slice(&16u32.to_le_bytes());
    dxil.extend_from_slice(&(NOBC_MAGIC.len() as u32).to_le_bytes());
    dxil.extend_from_slice(&NOBC_MAGIC);
    dxil.extend_from_slice(&xbch);

    let header_len = 36usize;
    let mut dxbc = Vec::with_capacity(header_len + 8 + dxil.len());
    dxbc.extend_from_slice(b"DXBC");
    dxbc.extend_from_slice(&[0u8; 16]);
    dxbc.extend_from_slice(&1u32.to_le_bytes());
    dxbc.extend_from_slice(&((header_len + 8 + dxil.len()) as u32).to_le_bytes());
    dxbc.extend_from_slice(&1u32.to_le_bytes());
    dxbc.extend_from_slice(&(header_len as u32).to_le_bytes());
    dxbc.extend_from_slice(b"DXIL");
    dxbc.extend_from_slice(&(dxil.len() as u32).to_le_bytes());
    dxbc.extend_from_slice(&dxil);
    (dxbc, dxil)
}

/// The translate helper: `DontInline` with the three parameters address, size and `is_write`.
fn translate_helper_id(words: &[u32]) -> u32 {
    let (start, _) = find_func_span(words, |_, _, control, params| {
        (control & 2) != 0 && params.len() == 3
    })
    .expect("locate the translate helper");
    words[start + 2]
}

/// Where the value of an address comes from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Origin {
    /// Constants only.
    Constant,
    /// The translate helper, or the root view in push member `root_member`.
    Sound,
    /// Anything else: a guest address that reaches memory as it is.
    Guest,
}

/// Physical loads, stores and atomics outside the translate helper `va_fn`: how many there are,
/// and the pointers among them whose address does not come from the helper or the root view.
fn accesses_bypassing_translation(
    words: &[u32],
    va_fn: u32,
    root_member: u32,
) -> (usize, Vec<u32>) {
    use std::collections::{HashMap, HashSet};
    #[derive(Default)]
    struct Module<'a> {
        defs: HashMap<u32, (u32, u32, &'a [u32])>,
        constants: HashMap<u32, u32>,
        push_vars: HashSet<u32>,
        params: HashMap<u32, (u32, usize)>,
        calls: HashMap<u32, Vec<&'a [u32]>>,
    }
    fn origin(m: &Module<'_>, id: u32, va_fn: u32, member: u32, seen: &mut HashSet<u32>) -> Origin {
        if !seen.insert(id) {
            return Origin::Constant;
        }
        let Some(&(op, _, operands)) = m.defs.get(&id) else {
            return Origin::Constant;
        };
        let mut of = |v: u32| origin(m, v, va_fn, member, seen);
        // `every`: each source must be sound. Otherwise one sound operand (the base of a sum)
        // makes the value sound.
        let join = |found: Vec<Origin>, every: bool| {
            let has = |o| found.contains(&o);
            match (has(Origin::Guest), has(Origin::Sound)) {
                (true, sound) if every || !sound => Origin::Guest,
                (_, true) => Origin::Sound,
                _ => Origin::Constant,
            }
        };
        match op {
            // OpFunctionCall
            57 if operands[0] == va_fn => Origin::Sound,
            // OpLoad of the root view's push member
            61 => match m.defs.get(&operands[0]) {
                Some(&(65, _, chain))
                    if m.push_vars.contains(&chain[0])
                        && m.constants.get(&chain[1]) == Some(&member) =>
                {
                    Origin::Sound
                }
                _ => Origin::Guest,
            },
            57 => Origin::Guest,
            // OpFunctionParameter
            55 => {
                let (function, at) = m.params[&id];
                let calls = m
                    .calls
                    .get(&function)
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                if calls.is_empty() {
                    return Origin::Guest;
                }
                join(calls.iter().map(|args| of(args[at])).collect(), true)
            }
            // OpPhi, OpSelect
            245 => join(operands.iter().step_by(2).map(|&v| of(v)).collect(), true),
            169 => join(vec![of(operands[1]), of(operands[2])], true),
            // OpAccessChain, OpCompositeExtract, conversions, OpBitcast, OpCopyObject
            65 | 81 | 83 | 113 | 114 | 120 | 124 => of(operands[0]),
            // OpCompositeConstruct, integer arithmetic, shifts, bit operations
            80 | 126..=199 => join(operands.iter().map(|&v| of(v)).collect(), false),
            _ => Origin::Constant,
        }
    }

    let mut m = Module::default();
    let mut physical_types = HashSet::new();
    let mut accesses = Vec::new();
    let mut callees: HashMap<u32, Vec<u32>> = HashMap::new();
    let (mut function, mut at, mut params) = (0, 5, 0);
    while at < words.len() {
        let (count, op) = ((words[at] >> 16) as usize, words[at] & 0xFFFF);
        let ops = &words[at + 1..at + count];
        at += count;
        match op {
            // OpTypePointer of PhysicalStorageBuffer
            32 if ops[1] == 5349 => {
                physical_types.insert(ops[0]);
            }
            // OpConstant
            43 => {
                m.constants.insert(ops[1], ops[2]);
                m.defs.insert(ops[1], (op, ops[0], &ops[2..]));
            }
            // OpVariable in PushConstant
            59 if ops[2] == 9 => {
                m.push_vars.insert(ops[1]);
            }
            54 => (function, params) = (ops[1], 0),
            55 => {
                m.params.insert(ops[1], (function, params));
                params += 1;
                m.defs.insert(ops[1], (op, ops[0], &ops[2..]));
            }
            62 => accesses.push((ops[0], function)),
            228 => accesses.push((ops[0], function)),
            61
            | 65
            | 80
            | 81
            | 83
            | 113
            | 114
            | 120
            | 124
            | 126..=199
            | 245
            | 57
            | 227
            | 229..=242
                if ops.len() >= 2 =>
            {
                m.defs.insert(ops[1], (op, ops[0], &ops[2..]));
                match op {
                    61 => accesses.push((ops[2], function)),
                    227 | 229..=242 => accesses.push((ops[2], function)),
                    57 => {
                        m.calls.entry(ops[2]).or_default().push(&ops[3..]);
                        callees.entry(function).or_default().push(ops[2]);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    let mut helper = HashSet::from([va_fn]);
    let mut todo = vec![va_fn];
    while let Some(f) = todo.pop() {
        for &callee in callees.get(&f).into_iter().flatten() {
            if helper.insert(callee) {
                todo.push(callee);
            }
        }
    }
    accesses.retain(|(pointer, f)| {
        !helper.contains(f)
            && m.defs
                .get(pointer)
                .is_some_and(|&(_, ty, _)| physical_types.contains(&ty))
    });
    let bypassing = accesses
        .iter()
        .map(|&(pointer, _)| pointer)
        .filter(|&p| origin(&m, p, va_fn, root_member, &mut HashSet::new()) != Origin::Sound)
        .collect();
    (accesses.len(), bypassing)
}

fn validate_spirv_if_available(label: &str, words: &[u32]) {
    let mut cmd = Command::new("spirv-val");
    cmd.args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let Ok(mut child) = cmd.spawn() else {
        eprintln!("[fssm_va_translate_tests] spirv-val not on PATH; skipping ({label})");
        return;
    };
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(&words_to_bytes(words))
        .expect("write spirv");
    let out = child.wait_with_output().expect("wait spirv-val");
    assert!(
        out.status.success(),
        "spirv-val failed for {label}:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn emit_inst(dst: &mut Vec<u32>, op: u32, ops: &[u32]) {
    dst.push((((ops.len() + 1) as u32) << 16) | (op & 0xFFFF));
    dst.extend_from_slice(ops);
}

fn emit_str_words(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Find the word span `(start, end)` of the first function matching `pred`.
fn find_func_span(
    words: &[u32],
    pred: impl Fn(u32, u32, u32, &[(u32, u32)]) -> bool,
) -> Option<(usize, usize)> {
    let mut at = 5usize;
    while at < words.len() {
        let wc = (words[at] >> 16) as usize;
        let op = words[at] & 0xFFFF;
        if op == OP_FUNCTION {
            let start = at;
            let ret_ty = words[at + 1];
            let fn_id = words[at + 2];
            let ctrl = words[at + 3];
            let mut params = Vec::new();
            at += wc;
            while at < words.len() {
                let iwc = (words[at] >> 16) as usize;
                let iop = words[at] & 0xFFFF;
                if iop == OP_FUNCTION_PARAMETER {
                    params.push((words[at + 1], words[at + 2]));
                } else if iop == OP_FUNCTION_END {
                    let end = at + iwc;
                    if pred(ret_ty, fn_id, ctrl, &params) {
                        return Some((start, end));
                    }
                    at = end;
                    break;
                }
                at += iwc;
            }
            continue;
        }
        at += wc;
    }
    None
}

// ---------------------------------------------------------------------------
// 1. Zero-op proof for already-rooted FSSM shaders
// ---------------------------------------------------------------------------

#[test]
fn rooted_fssm_compute_is_byte_identical_noop() {
    // Rooted MUBUF: load dword at v0*4 from root UAV s[0:3], store back at offset 4.
    let mut isa = Vec::new();
    isa.push(0x7E02_0280); // v_mov_b32 v1, 0
    isa.extend_from_slice(&enc_mubuf_load(2, 1, 0, 0));
    isa.extend_from_slice(&enc_mubuf_store(2, 1, 0, 4));
    isa.push(S_ENDPGM);

    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    let (dxbc, dxil) = build_fssm_compute_dxbc(&isa, 1, 4, &[(0, 4, 0, 0)]);
    let container = parse_dxbc_container(&dxbc).expect("parse dxbc");
    let compiled =
        compile_nobc_fssm_to_spirv_with_meta(&container, &dxil, ShaderStage::Compute, Some(&rs))
            .expect("compile rooted fssm");

    validate_spirv_if_available("rooted_fssm_compute", &compiled.words);
    assert_eq!(
        rewrite_fssm_compute_va_table(&compiled.words, &rs.parameters),
        FssmVaRewriteOutcome::NoOp,
        "rooted FSSM compute shader must be a 100% no-op"
    );
    let meta = parse_compute_spirv_meta_with_roots(&compiled.words, Some(&rs.parameters));
    assert!(!meta.uses_unrooted_bda);
    assert!(!meta.uses_va_translated_bda);
    assert_eq!(meta.va_table_root_param, None);
}

// ---------------------------------------------------------------------------
// 2. Unrooted FSSM global_load / global_store / global_atomic / s_load rewrite
// ---------------------------------------------------------------------------

#[test]
fn unrooted_fssm_global_load_store_atomic_and_sload_rewrite_and_validate() {
    // s[0:3] = root UAV u0 (contains second-order guest VA at offset 0..8)
    // s[4:5] = root constants b0 (2 dwords: raw guest VA for s_load_dword)
    let mut isa = Vec::new();
    isa.push(0x7E02_0280); // v_mov_b32 v1, 0
    // Load 64-bit guest VA from u0[0..8] into v[2:3]
    isa.extend_from_slice(&enc_mubuf_load(2, 1, 0, 0));
    isa.extend_from_slice(&enc_mubuf_load(3, 1, 0, 4));
    // Unrooted global_load_dword v4, v[2:3], off
    isa.extend_from_slice(&enc_global_load_dword(4, 2, 0));
    // Unrooted global_load_dwordx4 v[8:11], v[2:3], off offset:16
    isa.extend_from_slice(&enc_global_load_dwordx4(8, 2, 16));
    // Unrooted global_store_dword v[2:3], v4, off offset:32
    isa.extend_from_slice(&enc_global_store_dword(2, 4, 32));
    // Unrooted global_atomic_add v5, v[2:3], v4, off glc
    isa.extend_from_slice(&enc_global_atomic_add(5, 2, 4));
    // Unrooted global_atomic_cmpswap v6, v[2:3], v[8:9], off glc
    isa.extend_from_slice(&enc_global_atomic_cmpswap(6, 2, 8));
    // Unrooted s_load_dword s6, s[4:5], 0
    isa.extend_from_slice(&enc_s_load_dword(6, 4, 0));
    isa.push(0x7E0E_0206); // v_mov_b32 v7, s6
    // Store results back to rooted UAV u0
    isa.extend_from_slice(&enc_mubuf_store(5, 1, 0, 64));
    isa.extend_from_slice(&enc_mubuf_store(6, 1, 0, 68));
    isa.extend_from_slice(&enc_mubuf_store(7, 1, 0, 72));
    isa.push(S_ENDPGM);

    let rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
            },
        ],
        static_samplers: Vec::new(),
    };

    // First emit raw gfx10-spv words (before rewrite) so we can inspect exact stats.
    let prog = ir::build(&words_to_bytes(&isa), false, 256).expect("ir::build");
    let root_block =
        RootBlock::layout(&[RootShape::Descriptor, RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
        (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
        (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
        (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
        (4, SgprBinding::Constant { field: 1, dword: 0 }),
        (5, SgprBinding::Constant { field: 1, dword: 1 }),
    ];
    let raw_mod = emit_compute_root_with(
        &prog,
        &Io {
            inputs: Vec::new(),
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        },
        &root_block,
        &bindings,
        [1, 1, 1],
        0,
        EmitOptions::default(),
    )
    .expect("raw emit");

    let pre_meta = parse_compute_spirv_meta_with_roots(&raw_mod.words, Some(&rs.parameters));
    assert!(pre_meta.uses_unrooted_bda, "pre-rewrite must be unrooted");
    assert!(!pre_meta.uses_va_translated_bda);

    let FssmVaRewriteOutcome::Rewritten { words, stats } =
        rewrite_fssm_compute_va_table(&raw_mod.words, &rs.parameters)
    else {
        panic!("expected FssmVaRewriteOutcome::Rewritten");
    };
    validate_spirv_if_available("unrooted_fssm_global_ops", &words);
    assert!(
        stats.helper_words <= MAX_FSSM_VA_HELPER_WORDS,
        "helper_words {} exceeds budget {}",
        stats.helper_words,
        MAX_FSSM_VA_HELPER_WORDS
    );
    // Wherever an access sits, in `main` or in a helper's clone, only the root UAV's address may
    // reach memory without the translation.
    let va_fn = translate_helper_id(&words);
    let (checked, bypassing) = accesses_bypassing_translation(&words, va_fn, 0);
    assert!(checked >= 5, "{checked} physical accesses");
    assert_eq!(bypassing, Vec::<u32>::new(), "guest addresses reach memory");
    // The same walk sees them in the module before the rewrite, which has no translation.
    assert!(
        !accesses_bypassing_translation(&raw_mod.words, 0, 0)
            .1
            .is_empty()
    );
    assert!(nyxia_d3d12::shader_capture::leaves_guest_address(
        ShaderStage::Compute,
        &raw_mod.words,
        Some(&rs)
    ));
    assert!(!nyxia_d3d12::shader_capture::leaves_guest_address(
        ShaderStage::Compute,
        &words,
        Some(&rs)
    ));
    assert!(stats.rewritten_load_sites >= 1);
    assert!(stats.rewritten_store_sites >= 1);
    assert!(stats.rewritten_atomic_sites >= 2);
    assert!(!stats.bvh_hook_replaced);

    println!(
        "[#935 metrics] global_ops: helper_words={}, orig_words={}, rewritten_words={}, delta=+{} words",
        stats.helper_words,
        stats.original_words,
        stats.rewritten_words,
        stats.rewritten_words - stats.original_words
    );

    let post_meta = parse_compute_spirv_meta_with_roots(&words, Some(&rs.parameters));
    assert!(!post_meta.uses_unrooted_bda);
    assert!(!post_meta.uses_unguarded_psb_bitcast);
    assert!(post_meta.uses_va_translated_bda);
    assert_eq!(post_meta.va_table_root_param, Some(2));

    // Also verify end-to-end through `compile_nobc_fssm_to_spirv_with_meta`!
    let (dxbc, dxil) = build_fssm_compute_dxbc(&isa, 1, 6, &[(0, 4, 0, 0), (1, 2, 0, 4)]);
    let container = parse_dxbc_container(&dxbc).expect("parse dxbc");
    let compiled =
        compile_nobc_fssm_to_spirv_with_meta(&container, &dxil, ShaderStage::Compute, Some(&rs))
            .expect("compile unrooted fssm");
    validate_spirv_if_available("unrooted_fssm_end_to_end", &compiled.words);
    let e2e_meta = parse_compute_spirv_meta_with_roots(&compiled.words, Some(&rs.parameters));
    assert!(!e2e_meta.uses_unrooted_bda);
    assert!(e2e_meta.uses_va_translated_bda);
    assert_eq!(e2e_meta.va_table_root_param, Some(2));
}

// ---------------------------------------------------------------------------
// 3. Mixed rooted MUBUF + EXEC-predicated unrooted global_* (helper cloning)
//    & subword CAS RMW loop (`global_load_ubyte` / `global_store_byte`)
// ---------------------------------------------------------------------------

/// A shader whose rooted and unrooted accesses share `gfx10-spv` memory helpers, so the VA
/// rewrite has to clone them.
fn mixed_rooted_and_unrooted_module() -> (Vec<u32>, NyrsRootSignature) {
    // Narrow EXEC on v0 < 2 so `global_load_dword` and `global_store_dword` call `gfx10-spv`'s
    // `guarded_load_helper` / `guarded_store_helper` — the SAME helpers called by rooted MUBUF!
    let mut isa = Vec::new();
    isa.push(0x7E02_0280); // v_mov_b32 v1, 0
    // Rooted MUBUF loads guest VA into v[2:3] (calls guarded_load_helper with ROOTED addr)
    isa.extend_from_slice(&enc_mubuf_load(2, 1, 0, 0));
    isa.extend_from_slice(&enc_mubuf_load(3, 1, 0, 4));
    isa.push(0x7E08_0280); // v_mov_b32 v4, 0 (old dst for EXEC select)
    isa.push(0x7E0A_0280); // v_mov_b32 v5, 0 (old dst for subword load)
    isa.push(0xBE88_047E); // s_mov_b64 s[8:9], exec
    // v_cmpx_lt_u32 v0, 2 (VOPC op 0x51: v0 < 2 -> src0 = v0 (256), vsrc1 = 2? Wait: src0=2 (0x82), vsrc1=v0 -> v_cmpx_gt_u32 2, v0 -> op 0x54!)
    isa.push(0x7DA8_0082); // v_cmpx_gt_u32 2, v0 (true when 2 > v0, i.e., v0 < 2)
    // Predicated unrooted global_load_dword & global_store_dword (calls guarded_load/store_helper with UNROOTED addr!)
    isa.extend_from_slice(&enc_global_load_dword(4, 2, 0));
    isa.extend_from_slice(&enc_global_store_dword(2, 4, 8));
    // Subword unrooted load & CAS store!
    isa.extend_from_slice(&enc_global_load_ubyte(5, 2, 12));
    isa.extend_from_slice(&enc_global_store_byte(2, 5, 13));
    isa.push(0xBEFE_0408); // s_mov_b64 exec, s[8:9]
    // Rooted MUBUF store (calls guarded_store_helper with ROOTED addr!)
    isa.extend_from_slice(&enc_mubuf_store(4, 1, 0, 16));
    isa.extend_from_slice(&enc_mubuf_store(5, 1, 0, 20));
    isa.push(S_ENDPGM);

    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    let prog = ir::build(&words_to_bytes(&isa), false, 256).expect("ir::build");
    let v0_val = prog
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|(_, v)| *v)
        .expect("v0 input");
    let root_block = RootBlock::layout(&[RootShape::Descriptor], false).expect("root");
    let bindings = [
        (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
        (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
        (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
        (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
    ];
    let raw_mod = emit_compute_root_with(
        &prog,
        &Io {
            inputs: vec![(v0_val, Input::ThreadIdInGroup(0))],
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        },
        &root_block,
        &bindings,
        [4, 1, 1],
        0,
        EmitOptions::default(),
    )
    .expect("raw emit");
    (raw_mod.words, rs)
}

#[test]
fn mixed_rooted_and_exec_predicated_unrooted_clones_shared_helpers_and_handles_subword_cas() {
    let (raw_words, rs) = mixed_rooted_and_unrooted_module();

    let FssmVaRewriteOutcome::Rewritten { words, stats } =
        rewrite_fssm_compute_va_table(&raw_words, &rs.parameters)
    else {
        panic!("expected mixed rooted+unrooted shader to rewrite cleanly");
    };
    validate_spirv_if_available("mixed_rooted_unrooted_subword_cas", &words);
    assert!(
        stats.cloned_helpers >= 2,
        "expected guarded_load_helper and guarded_store_helper to be cloned to preserve rooted MUBUF callers, got {}",
        stats.cloned_helpers
    );
    let meta = parse_compute_spirv_meta_with_roots(&words, Some(&rs.parameters));
    assert!(!meta.uses_unrooted_bda);
    assert!(!meta.uses_unguarded_psb_bitcast);
    assert!(meta.uses_va_translated_bda);
    assert!(
        !meta.uses_bvh_software_traversal,
        "non-BVH VA shader must classify as VA builder (uses_bvh_software_traversal == false)"
    );
    assert_eq!(meta.va_table_root_param, Some(1));
}

// ---------------------------------------------------------------------------
// 4. Gantry BV4 `image_bvh64_intersect_ray` (`BvhMode::Software` + `GuestVaHook`)
// ---------------------------------------------------------------------------

fn build_bvh64_fssm_isa() -> Vec<u32> {
    let mut isa = Vec::new();
    isa.push(0x7E02_0280); // v_mov_b32 v1, 0
    // Load BVH T# from root UAV u0[0..16] into s[4:7] via s_buffer_load_dwordx4
    isa.push(0xF428_0100); // s_buffer_load_dwordx4 s[4:7], s[0:3], null
    isa.push(0xFA00_0000);
    // Load 12 ray/node-ptr address dwords into v[2:13] from u0[16..64]
    for i in 0..12u32 {
        isa.extend_from_slice(&enc_mubuf_load(2 + i, 1, 0, 16 + i * 4));
    }
    // image_bvh64_intersect_ray v[16:19], v[2:13], s[4:7] dmask:0xf unorm r128
    isa.extend_from_slice(&enc_image_bvh64(16, 2, 4));
    // Store 4 BVH output dwords to u0[64..80]
    for i in 0..4u32 {
        isa.extend_from_slice(&enc_mubuf_store(16 + i, 1, 0, 64 + i * 4));
    }
    isa.push(S_ENDPGM);
    isa
}

#[test]
fn bvh64_fssm_defaults_to_software_guest_va_hook_and_allows_stub_override() {
    let isa = build_bvh64_fssm_isa();
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    let (dxbc, dxil) = build_fssm_compute_dxbc(&isa, 1, 4, &[(0, 4, 0, 0)]);
    let container = parse_dxbc_container(&dxbc).expect("parse dxbc");

    // Default production path (#936): `rs.is_some()` emits `BvhMode::Software` + `GuestVaHook`,
    // then `#935` replaces `gantry_bvh_translate_va` to call `F_va(..., false)` -> `valid ? bda : 0`.
    let sw_compiled =
        compile_nobc_fssm_to_spirv_with_meta(&container, &dxil, ShaderStage::Compute, Some(&rs))
            .expect("default software bvh + va rewrite compile");
    validate_spirv_if_available("bvh64_software_va_rewritten", &sw_compiled.words);

    let sw_meta = parse_compute_spirv_meta_with_roots(&sw_compiled.words, Some(&rs.parameters));
    assert!(
        !sw_meta.uses_unrooted_bda,
        "rewritten BVH must not be unrooted"
    );
    assert!(!sw_meta.uses_unguarded_psb_bitcast);
    assert!(
        sw_meta.uses_va_translated_bda,
        "rewritten BVH must require VA table"
    );
    assert!(
        sw_meta.uses_bvh_software_traversal,
        "rewritten BVH software traversal MUST set uses_bvh_software_traversal == true"
    );
    assert_eq!(sw_meta.va_table_root_param, Some(1));

    // Strip ALL `OpName` (opcode 5) and `OpMemberName` (opcode 6) debug instructions to prove
    // `uses_bvh_software_traversal` is 100% structural and NEVER inspects debug names!
    let mut stripped_words: Vec<u32> = sw_compiled.words[..5].to_vec();
    let mut cursor = 5usize;
    while cursor < sw_compiled.words.len() {
        let wc = (sw_compiled.words[cursor] >> 16) as usize;
        let op = sw_compiled.words[cursor] & 0xFFFF;
        if op != 5 && op != 6 {
            stripped_words.extend_from_slice(&sw_compiled.words[cursor..cursor + wc]);
        }
        cursor += wc;
    }
    let stripped_meta = parse_compute_spirv_meta_with_roots(&stripped_words, Some(&rs.parameters));
    assert!(stripped_meta.uses_va_translated_bda);
    assert!(
        stripped_meta.uses_bvh_software_traversal,
        "uses_bvh_software_traversal must remain true with all OpName/OpMemberName stripped"
    );

    // Explicit `force_bvh_stub: true` override keeps `BvhMode::StubMiss` (rooted, no VA pass).
    let stub_opts = ShaderCompileOptions {
        force_bvh_stub: true,
        ..ShaderCompileOptions::default()
    };
    let stub_compiled = compile_nobc_fssm_to_spirv_with_options_meta(
        &container,
        &dxil,
        ShaderStage::Compute,
        Some(&rs),
        stub_opts,
    )
    .expect("force_bvh_stub compile");
    validate_spirv_if_available("bvh64_force_stub", &stub_compiled.words);
    let stub_meta = parse_compute_spirv_meta_with_roots(&stub_compiled.words, Some(&rs.parameters));
    assert!(!stub_meta.uses_unrooted_bda);
    assert!(!stub_meta.uses_va_translated_bda);
    assert!(!stub_meta.uses_bvh_software_traversal);
    assert_ne!(
        sw_compiled.words, stub_compiled.words,
        "Software BVH and StubMiss must emit distinct SPIR-V modules"
    );

    // ShaderCache must keep Default (Software/CheckedPortable), StubMiss, and NativeFloatPreserve
    // in disjoint cache entries so flipping options never serves stale modules.
    let cache = nyxia_d3d12::ShaderCache::new();
    let cached_sw = cache
        .get_or_compile_with_root_options_and_budget(
            &dxbc,
            ShaderStage::Compute,
            Some(&rs),
            ShaderCompileOptions::default(),
            0,
        )
        .expect("cache software default");
    assert!(!cached_sw.cache_hit);
    let cached_stub = cache
        .get_or_compile_with_root_options_and_budget(
            &dxbc,
            ShaderStage::Compute,
            Some(&rs),
            stub_opts,
            0,
        )
        .expect("cache force stub");
    assert!(
        !cached_stub.cache_hit,
        "force_bvh_stub must miss Software cache entry"
    );
    assert_ne!(cached_sw.words.as_ref(), cached_stub.words.as_ref());
    let cached_native = cache
        .get_or_compile_with_root_options_and_budget(
            &dxbc,
            ShaderStage::Compute,
            Some(&rs),
            ShaderCompileOptions {
                bvh_float_mode: gfx10_spv::spirv::BvhFloatMode::NativeFloatPreserve,
                ..ShaderCompileOptions::default()
            },
            0,
        )
        .expect("cache native float preserve");
    assert!(
        !cached_native.cache_hit,
        "NativeFloatPreserve must miss CheckedPortable cache entry"
    );
    assert_ne!(cached_sw.words.as_ref(), cached_native.words.as_ref());

    // Also measure raw pre-rewrite vs post-rewrite word counts directly.
    let prog = ir::build(&words_to_bytes(&isa), false, 256).expect("ir::build");
    let root_block = RootBlock::layout(&[RootShape::Descriptor], false).expect("root");
    let bindings = [
        (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
        (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
        (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
        (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
    ];
    let raw_bvh = emit_compute_root_with(
        &prog,
        &Io {
            inputs: Vec::new(),
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        },
        &root_block,
        &bindings,
        [1, 1, 1],
        0,
        EmitOptions::default()
            .with_bvh_mode(BvhMode::Software(BvhSpec::rdna2_public_spec()))
            .with_bvh_address_mode(BvhAddressMode::GuestVaHook),
    )
    .expect("raw bvh emit");

    // Pre-rewrite Gantry default `gantry_bvh_translate_va` MUST fail closed (`uses_unrooted_bda`).
    let pre_meta = parse_compute_spirv_meta_with_roots(&raw_bvh.words, Some(&rs.parameters));
    assert!(
        pre_meta.uses_unrooted_bda,
        "unrewritten default gantry_bvh_translate_va returning guest_va MUST fail closed!"
    );
    assert!(!pre_meta.uses_va_translated_bda);

    let FssmVaRewriteOutcome::Rewritten { words, stats } =
        rewrite_fssm_compute_va_table(&raw_bvh.words, &rs.parameters)
    else {
        panic!("expected BVH module rewrite");
    };
    assert!(stats.bvh_hook_replaced);
    assert!(stats.helper_words <= MAX_FSSM_VA_HELPER_WORDS);
    println!(
        "[#935 metrics] bvh64_software: helper_words={}, orig_words={}, rewritten_words={}, delta=+{} words",
        stats.helper_words,
        stats.original_words,
        stats.rewritten_words,
        stats.rewritten_words - stats.original_words
    );
    assert_eq!(words.len(), sw_compiled.words.len());
}

// ---------------------------------------------------------------------------
// 5. Synthetic SPIR-V: OpBitcast (uvec2 & u64), vector load/store, OpAccessChain,
//    trailing static sampler shift, empty root sig, escaping pointer fail-closed
// ---------------------------------------------------------------------------

/// Build a minimal valid Vulkan 1.3 SPIR-V compute module exercising unrooted `OpBitcast`
/// (16B `uvec4` load/store), constant `OpAccessChain` into a PSB struct, optional trailing
/// `sampler_table` `uvec2`, or an escaping `OpConvertPtrToU`.
fn build_synthetic_psb_module(
    with_trailing_sampler: bool,
    with_access_chain: bool,
    with_escape: bool,
) -> (Vec<u32>, Vec<RootParamMeta>) {
    // Guest root_params: [Constants(2)] (va_base = 2, byte_end = 8)
    let root_params = vec![RootParamMeta::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 2,
    }];
    let mut w = vec![SPIRV_MAGIC, 0x0001_0600, 0, 128, 0];

    emit_inst(&mut w, OP_CAPABILITY, &[1]); // Shader
    emit_inst(&mut w, OP_CAPABILITY, &[11]); // Int64
    emit_inst(&mut w, OP_CAPABILITY, &[5347]); // PhysicalStorageBufferAddresses
    let ext_ops = emit_str_words("SPV_KHR_physical_storage_buffer");
    emit_inst(&mut w, OP_EXTENSION, &ext_ops);
    emit_inst(&mut w, OP_MEMORY_MODEL, &[5348, 1]); // PhysicalStorageBuffer64, GLSL450

    let fn_main = 1u32;
    let var_pc = 2u32;
    let mut ep = vec![5, fn_main];
    ep.extend(emit_str_words("main"));
    ep.push(var_pc);
    emit_inst(&mut w, OP_ENTRY_POINT, &ep);
    emit_inst(&mut w, OP_EXECUTION_MODE, &[fn_main, 17, 1, 1, 1]);

    // Annotations
    let ty_pc_struct = 10u32;
    let ty_data_struct = 11u32;
    emit_inst(&mut w, OP_DECORATE, &[ty_pc_struct, 2]); // Block
    emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_pc_struct, 0, 35, 0]);
    emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_pc_struct, 1, 35, 4]);
    if with_trailing_sampler {
        emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_pc_struct, 2, 35, 8]);
    }
    if with_access_chain {
        emit_inst(&mut w, OP_DECORATE, &[ty_data_struct, 2]); // Block
        emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_data_struct, 0, 35, 0]);
        emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_data_struct, 1, 35, 8]);
    }

    // Types & constants
    let ty_void = 20u32;
    let ty_u32 = 21u32;
    let ty_u64 = 22u32;
    let ty_v2u32 = 23u32;
    let ty_v4u32 = 24u32;
    let ptr_pc_struct = 25u32;
    let ptr_pc_u32 = 26u32;
    let ptr_pc_v2u32 = 27u32;
    let ptr_psb_v4u32 = 28u32;
    let ptr_psb_data = 29u32;
    let ptr_psb_v2u32 = 30u32;
    let ty_fn_void = 31u32;
    let c0 = 32u32;
    let c1 = 33u32;
    let c2 = 34u32;

    emit_inst(&mut w, OP_TYPE_VOID, &[ty_void]);
    emit_inst(&mut w, OP_TYPE_INT, &[ty_u32, 32, 0]);
    emit_inst(&mut w, OP_TYPE_INT, &[ty_u64, 64, 0]);
    emit_inst(&mut w, OP_TYPE_VECTOR, &[ty_v2u32, ty_u32, 2]);
    emit_inst(&mut w, OP_TYPE_VECTOR, &[ty_v4u32, ty_u32, 4]);
    if with_trailing_sampler {
        emit_inst(
            &mut w,
            OP_TYPE_STRUCT,
            &[ty_pc_struct, ty_u32, ty_u32, ty_v2u32],
        );
    } else {
        emit_inst(&mut w, OP_TYPE_STRUCT, &[ty_pc_struct, ty_u32, ty_u32]);
    }
    if with_access_chain {
        emit_inst(&mut w, OP_TYPE_STRUCT, &[ty_data_struct, ty_u32, ty_v2u32]);
    }
    emit_inst(
        &mut w,
        OP_TYPE_POINTER,
        &[ptr_pc_struct, SC_PUSH_CONSTANT, ty_pc_struct],
    );
    emit_inst(
        &mut w,
        OP_TYPE_POINTER,
        &[ptr_pc_u32, SC_PUSH_CONSTANT, ty_u32],
    );
    if with_trailing_sampler {
        emit_inst(
            &mut w,
            OP_TYPE_POINTER,
            &[ptr_pc_v2u32, SC_PUSH_CONSTANT, ty_v2u32],
        );
    }
    emit_inst(&mut w, OP_TYPE_POINTER, &[ptr_psb_v4u32, SC_PSB, ty_v4u32]);
    if with_access_chain {
        emit_inst(
            &mut w,
            OP_TYPE_POINTER,
            &[ptr_psb_data, SC_PSB, ty_data_struct],
        );
        emit_inst(&mut w, OP_TYPE_POINTER, &[ptr_psb_v2u32, SC_PSB, ty_v2u32]);
    }
    emit_inst(&mut w, OP_TYPE_FUNCTION, &[ty_fn_void, ty_void]);
    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c0, 0]);
    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c1, 1]);
    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c2, 2]);
    emit_inst(
        &mut w,
        OP_VARIABLE,
        &[ptr_pc_struct, var_pc, SC_PUSH_CONSTANT],
    );

    // Function main
    emit_inst(&mut w, OP_FUNCTION, &[ty_void, fn_main, 0, ty_fn_void]);
    emit_inst(&mut w, OP_LABEL, &[40]);
    // Load unrooted guest VA (uvec2) from root constants 0, 1
    emit_inst(&mut w, OP_ACCESS_CHAIN, &[ptr_pc_u32, 41, var_pc, c0]);
    emit_inst(&mut w, OP_LOAD, &[ty_u32, 42, 41]);
    emit_inst(&mut w, OP_ACCESS_CHAIN, &[ptr_pc_u32, 43, var_pc, c1]);
    emit_inst(&mut w, OP_LOAD, &[ty_u32, 44, 43]);
    emit_inst(&mut w, OP_COMPOSITE_CONSTRUCT, &[ty_v2u32, 45, 42, 44]);
    if with_trailing_sampler {
        // Reference trailing sampler_table at member index 2 (must shift to 10!)
        emit_inst(&mut w, OP_ACCESS_CHAIN, &[ptr_pc_v2u32, 46, var_pc, c2]);
        emit_inst(&mut w, OP_LOAD, &[ty_v2u32, 47, 46]);
    }
    // Unrooted OpBitcast uvec2 -> ptr PSB v4u32 (16B load + separate 16B store)
    emit_inst(&mut w, OP_BITCAST, &[ptr_psb_v4u32, 50, 45]);
    emit_inst(&mut w, OP_LOAD, &[ty_v4u32, 51, 50, 2, 16]);
    emit_inst(&mut w, OP_BITCAST, &[ptr_psb_v4u32, 52, 45]);
    emit_inst(&mut w, OP_STORE, &[52, 51, 2, 16]);
    if with_access_chain {
        emit_inst(&mut w, OP_BITCAST, &[ptr_psb_data, 53, 45]);
        emit_inst(&mut w, OP_ACCESS_CHAIN, &[ptr_psb_v2u32, 54, 53, c1]);
        emit_inst(&mut w, OP_LOAD, &[ty_v2u32, 55, 54, 2, 8]);
        emit_inst(&mut w, OP_STORE, &[54, 55, 2, 8]);
    }
    if with_escape {
        emit_inst(&mut w, OP_BITCAST, &[ptr_psb_v4u32, 56, 45]);
        emit_inst(&mut w, OP_CONVERT_PTR_TO_U, &[ty_u64, 57, 56]);
    }
    emit_inst(&mut w, OP_RETURN, &[]);
    emit_inst(&mut w, OP_FUNCTION_END, &[]);
    (w, root_params)
}

#[test]
fn synthetic_bitcast_access_chain_trailing_sampler_and_escape_fail_closed() {
    // 1. Vector OpBitcast + constant OpAccessChain + trailing sampler_table shift!
    let (words, root_params) = build_synthetic_psb_module(true, true, false);
    validate_spirv_if_available("synth_pre", &words);
    let FssmVaRewriteOutcome::Rewritten { words: rw, stats } =
        rewrite_fssm_compute_va_table(&words, &root_params)
    else {
        panic!("expected synthetic OpBitcast + OpAccessChain + trailing sampler to rewrite");
    };
    validate_spirv_if_available("synth_post_sampler_shift", &rw);
    assert_eq!(stats.rewritten_load_sites, 2);
    assert_eq!(stats.rewritten_store_sites, 2);
    let meta = parse_compute_spirv_meta_with_roots(&rw, Some(&root_params));
    assert!(!meta.uses_unrooted_bda);
    assert!(!meta.uses_unguarded_psb_bitcast);
    assert!(meta.uses_va_translated_bda);
    assert!(
        !meta.uses_bvh_software_traversal,
        "synthetic VA-translated non-BVH shader must not be classified as BVH traversal"
    );
    assert_eq!(meta.va_table_root_param, Some(1));

    // 2. Escaping pointer (`OpConvertPtrToU`) MUST fail closed (`LeftUnrewritten`)!
    let (esc_words, esc_params) = build_synthetic_psb_module(false, false, true);
    assert_eq!(
        rewrite_fssm_compute_va_table(&esc_words, &esc_params),
        FssmVaRewriteOutcome::LeftUnrewritten,
        "escaping PSB pointer must leave module unrewritten"
    );
    let esc_meta = parse_compute_spirv_meta_with_roots(&esc_words, Some(&esc_params));
    assert!(esc_meta.uses_unrooted_bda);
    assert!(!esc_meta.uses_va_translated_bda);
}

// ---------------------------------------------------------------------------
// 6. Negative Tamper Matrix (EVERY tamper MUST fail closed!)
// ---------------------------------------------------------------------------

#[test]
fn negative_tamper_matrix_all_rejected_fail_closed() {
    // Baseline rewritten BVH64 + global load/store/atomic module!
    let mut isa = build_bvh64_fssm_isa();
    // Insert unrooted global_load + global_store + global_atomic_add before s_endpgm
    isa.pop(); // remove s_endpgm
    isa.extend_from_slice(&enc_mubuf_load(20, 1, 0, 80));
    isa.extend_from_slice(&enc_mubuf_load(21, 1, 0, 84));
    isa.extend_from_slice(&enc_global_load_dword(22, 20, 0));
    isa.extend_from_slice(&enc_global_store_dword(20, 22, 4));
    isa.extend_from_slice(&enc_global_atomic_add(23, 20, 22));
    isa.extend_from_slice(&enc_mubuf_store(23, 1, 0, 88));
    isa.push(S_ENDPGM);

    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    let (dxbc, dxil) = build_fssm_compute_dxbc(&isa, 1, 4, &[(0, 4, 0, 0)]);
    let container = parse_dxbc_container(&dxbc).expect("parse dxbc");
    let compiled = compile_nobc_fssm_to_spirv_with_options_meta(
        &container,
        &dxil,
        ShaderStage::Compute,
        Some(&rs),
        ShaderCompileOptions {
            fssm_bvh_software_guest_va: true,
            ..ShaderCompileOptions::default()
        },
    )
    .expect("compile combined bvh + global ops");
    validate_spirv_if_available("tamper_baseline_valid", &compiled.words);

    let base_meta = parse_compute_spirv_meta_with_roots(&compiled.words, Some(&rs.parameters));
    assert!(!base_meta.uses_unrooted_bda);
    assert!(!base_meta.uses_unguarded_psb_bitcast);
    assert!(base_meta.uses_va_translated_bda);

    // Helper: inspect `u32` and `u64` constants and `bool` true/false IDs in the baseline module.
    let mut const_true = 0u32;
    let mut const_false = 0u32;
    let mut u32_ty = 0u32;
    let mut u64_ty = 0u32;
    let mut c_u32_4 = 0u32;
    let mut c_u64_non0 = 0u32;
    let mut at = 5usize;
    while at < compiled.words.len() {
        let wc = (compiled.words[at] >> 16) as usize;
        let op = compiled.words[at] & 0xFFFF;
        let ops = &compiled.words[at + 1..at + wc];
        match op {
            OP_TYPE_INT if ops.len() == 3 && ops[1] == 32 && ops[2] == 0 => u32_ty = ops[0],
            OP_TYPE_INT if ops.len() == 3 && ops[1] == 64 && ops[2] == 0 => u64_ty = ops[0],
            OP_CONSTANT_TRUE if ops.len() == 2 => const_true = ops[1],
            OP_CONSTANT_FALSE if ops.len() == 2 => const_false = ops[1],
            OP_CONSTANT if ops.len() == 3 && ops[0] == u32_ty && ops[2] == 4 => c_u32_4 = ops[1],
            OP_CONSTANT if ops.len() == 4 && ops[0] == u64_ty && (ops[2] != 0 || ops[3] != 0) => {
                if c_u64_non0 == 0 {
                    c_u64_non0 = ops[1];
                }
            }
            OP_FUNCTION => break,
            _ => {}
        }
        at += wc;
    }
    assert_ne!(const_true, 0);
    assert_ne!(const_false, 0);
    assert_ne!(c_u32_4, 0);
    assert_ne!(c_u64_non0, 0);

    // Locate `F_va` (3 params, DontInline) and `gantry_bvh_translate_va` (2 params, u64 ret, DontInline).
    let (va_start, va_end) = find_func_span(&compiled.words, |_, _, ctrl, params| {
        (ctrl & FUNC_CONTROL_DONT_INLINE) != 0 && params.len() == 3
    })
    .expect("locate F_va");
    let va_fn_id = compiled.words[va_start + 2];

    let (hook_start, hook_end) = find_func_span(&compiled.words, |ret_ty, _, ctrl, params| {
        (ctrl & FUNC_CONTROL_DONT_INLINE) != 0
            && ret_ty == u64_ty
            && params.len() == 2
            && params[0].0 == u64_ty
            && params[1].0 == u32_ty
    })
    .expect("locate gantry_bvh_translate_va");

    let assert_refused = |label: &str, tampered: &[u32]| {
        let m = parse_compute_spirv_meta_with_roots(tampered, Some(&rs.parameters));
        assert!(
            m.uses_unrooted_bda && !m.uses_va_translated_bda,
            "tamper '{label}' MUST fail closed (uses_unrooted_bda=true, uses_va_translated_bda=false), got {m:?}"
        );
    };

    // Tamper 1: Guest-derived table index inside `F_va` (replace `mid << 5` operand with `guest_lo`).
    {
        let mut t = compiled.words.clone();
        // Find `guest_lo` (first OpCompositeExtract of param 0 lane 0) and first `OpShiftLeftLogical` in `F_va`.
        let p_guest_va = t[va_start + 5 + 2]; // OpFunctionParameter 0 result ID
        let mut guest_lo = 0u32;
        let mut patched = false;
        let mut pos = va_start;
        while pos < va_end {
            let wc = (t[pos] >> 16) as usize;
            let op = t[pos] & 0xFFFF;
            if op == OP_COMPOSITE_EXTRACT && t[pos + 3] == p_guest_va && t[pos + 4] == 0 {
                guest_lo = t[pos + 2];
            } else if op == OP_SHIFT_LEFT_LOGICAL && guest_lo != 0 {
                t[pos + 3] = guest_lo;
                patched = true;
                break;
            }
            pos += wc;
        }
        assert!(patched);
        assert_refused("guest_derived_table_index", &t);
    }

    // Tamper 2: `gantry_bvh_translate_va` returns raw `guest_va` directly (instead of `valid ? bda : 0`).
    {
        let mut t = compiled.words.clone();
        let p_guest_va = t[hook_start + 5 + 2];
        let mut patched = false;
        let mut pos = hook_start;
        while pos < hook_end {
            let wc = (t[pos] >> 16) as usize;
            let op = t[pos] & 0xFFFF;
            if op == OP_RETURN_VALUE {
                t[pos + 1] = p_guest_va;
                patched = true;
                break;
            }
            pos += wc;
        }
        assert!(patched);
        assert_refused("bvh_hook_returns_raw_guest_va", &t);
    }

    // Tamper 3: `gantry_bvh_translate_va` returns non-zero on `!valid` (replaces `0u64` in `OpSelect`).
    {
        let mut t = compiled.words.clone();
        let mut patched = false;
        let mut pos = hook_start;
        while pos < hook_end {
            let wc = (t[pos] >> 16) as usize;
            let op = t[pos] & 0xFFFF;
            if op == OP_SELECT && wc == 6 {
                t[pos + 5] = c_u64_non0;
                patched = true;
                break;
            }
            pos += wc;
        }
        assert!(patched);
        assert_refused("bvh_hook_nonzero_on_miss", &t);
    }

    // Tamper 4: `gantry_bvh_translate_va` passes `is_write = true` to `F_va`.
    {
        let mut t = compiled.words.clone();
        let mut patched = false;
        let mut pos = hook_start;
        while pos < hook_end {
            let wc = (t[pos] >> 16) as usize;
            let op = t[pos] & 0xFFFF;
            if op == OP_FUNCTION_CALL && t[pos + 3] == va_fn_id {
                t[pos + 6] = const_true;
                patched = true;
                break;
            }
            pos += wc;
        }
        assert!(patched);
        assert_refused("bvh_hook_wrong_is_write", &t);
    }

    // Tamper 5: `gantry_bvh_translate_va` passes constant `4` instead of `p_byte_len`.
    {
        let mut t = compiled.words.clone();
        let mut patched = false;
        let mut pos = hook_start;
        while pos < hook_end {
            let wc = (t[pos] >> 16) as usize;
            let op = t[pos] & 0xFFFF;
            if op == OP_FUNCTION_CALL && t[pos + 3] == va_fn_id {
                t[pos + 5] = c_u32_4;
                patched = true;
                break;
            }
            pos += wc;
        }
        assert!(patched);
        assert_refused("bvh_hook_wrong_byte_len", &t);
    }

    // Tamper 6: `bvh_helper` drops the `translated_addr != 0` guard (swaps true/false branch targets!).
    {
        let mut t = compiled.words.clone();
        let hook_fn_id = t[hook_start + 2];
        let mut translated_id = 0u32;
        let mut nz_cond = 0u32;
        let mut patched = false;
        let mut pos = 5usize;
        while pos < t.len() {
            let wc = (t[pos] >> 16) as usize;
            let op = t[pos] & 0xFFFF;
            if op == OP_FUNCTION_CALL && wc == 6 && t[pos + 3] == hook_fn_id {
                translated_id = t[pos + 2];
            } else if op == OP_I_NOT_EQUAL
                && translated_id != 0
                && (t[pos + 3] == translated_id || t[pos + 4] == translated_id)
            {
                nz_cond = t[pos + 2];
            } else if op == OP_BRANCH_CONDITIONAL && nz_cond != 0 && t[pos + 1] == nz_cond {
                t.swap(pos + 2, pos + 3);
                patched = true;
                break;
            }
            pos += wc;
        }
        assert!(patched);
        assert_refused("bvh_helper_missing_nonzero_guard", &t);
    }

    // Tamper 7: Wrong `is_write` on load call (`false` -> `true`) in caller (`main`).
    {
        let mut t = compiled.words.clone();
        let mut patched = false;
        let mut pos = 5usize;
        while pos < t.len() {
            let wc = (t[pos] >> 16) as usize;
            let op = t[pos] & 0xFFFF;
            if pos < hook_start || pos >= hook_end {
                if op == OP_FUNCTION_CALL
                    && wc == 7
                    && t[pos + 3] == va_fn_id
                    && t[pos + 6] == const_false
                {
                    t[pos + 6] = const_true;
                    patched = true;
                    break;
                }
            }
            pos += wc;
        }
        assert!(patched);
        assert_refused("load_call_wrong_is_write_true", &t);
    }

    // Tamper 8: Wrong `is_write` on a store call (`true` -> `false`). Stores sit in `main` or in
    // the guarded store helper, both `void`; the atomic helpers return the old value.
    {
        let mut t = compiled.words.clone();
        let mut patched = false;
        let mut void_ty = 0;
        let mut in_void_fn = false;
        let mut pos = 5usize;
        while pos < t.len() {
            let wc = (t[pos] >> 16) as usize;
            let op = t[pos] & 0xFFFF;
            if op == OP_TYPE_VOID {
                void_ty = t[pos + 1];
            } else if op == OP_FUNCTION {
                in_void_fn = t[pos + 1] == void_ty;
            } else if in_void_fn
                && op == OP_FUNCTION_CALL
                && wc == 7
                && t[pos + 3] == va_fn_id
                && t[pos + 6] == const_true
            {
                t[pos + 6] = const_false;
                patched = true;
                break;
            }
            pos += wc;
        }
        assert!(patched);
        assert_refused("store_call_wrong_is_write_false", &t);
    }

    // Tamper 9: Unguarded atomic (swap true/false branch targets on atomic's `valid` guard).
    {
        let mut t = compiled.words.clone();
        let mut patched = false;
        // Find the function containing `OP_ATOMIC_I_ADD` and flip its preceding `OpBranchConditional`.
        let mut last_br_cond = None;
        let mut pos = 5usize;
        while pos < t.len() {
            let wc = (t[pos] >> 16) as usize;
            let op = t[pos] & 0xFFFF;
            if op == OP_BRANCH_CONDITIONAL {
                last_br_cond = Some(pos);
            } else if op == OP_ATOMIC_I_ADD
                && let Some(br_pos) = last_br_cond
            {
                t.swap(br_pos + 2, br_pos + 3);
                patched = true;
                break;
            }
            pos += wc;
        }
        assert!(patched);
        assert_refused("unguarded_atomic_branch_inverted", &t);
    }

    // Tamper 10: Partially rewritten module (unrewritten `OpConvertUToPtr` in `main` alongside
    // valid rewritten sites — replace one `OpBitcast` in `main` with raw `OpConvertUToPtr` of u64).
    {
        // Build a module with a second unrooted site tampered to read from `guest_va` directly.
        let mut t = compiled.words.clone();
        let mut patched = false;
        let mut pos = 5usize;
        while pos < t.len() {
            let wc = (t[pos] >> 16) as usize;
            let op = t[pos] & 0xFFFF;
            // Inside `F_va` or caller, find first `OpBitcast` in `main` after a `va_fn_id` call and
            // change its source operand to the `va_v2` argument (the raw untranslated guest VA!).
            if pos < hook_start || pos >= hook_end {
                if op == OP_FUNCTION_CALL && wc == 7 && t[pos + 3] == va_fn_id {
                    let raw_guest_v2 = t[pos + 4];
                    // Next `OpBitcast` within 4 instructions is the PSB pointer bitcast.
                    let mut scan = pos + wc;
                    for _ in 0..4 {
                        if scan >= t.len() {
                            break;
                        }
                        let swc = (t[scan] >> 16) as usize;
                        let sop = t[scan] & 0xFFFF;
                        if sop == OP_BITCAST && swc == 4 {
                            t[scan + 3] = raw_guest_v2;
                            patched = true;
                            break;
                        }
                        scan += swc;
                    }
                    if patched {
                        break;
                    }
                }
            }
            pos += wc;
        }
        assert!(patched);
        assert_refused("partially_rewritten_raw_guest_va_bitcast", &t);
    }

    // Tamper 11: `bvh_helper` performs `OpStore` through `translated_addr`!
    {
        let mut t = compiled.words.clone();
        let hook_fn_id = t[hook_start + 2];
        let mut in_bvh_helper = false;
        let mut patched = false;
        let mut pos = 5usize;
        while pos < t.len() {
            let wc = (t[pos] >> 16) as usize;
            let op = t[pos] & 0xFFFF;
            if op == OP_FUNCTION_CALL && wc == 6 && t[pos + 3] == hook_fn_id {
                in_bvh_helper = true;
            } else if op == OP_FUNCTION_END {
                in_bvh_helper = false;
            } else if in_bvh_helper && op == OP_LOAD && wc >= 4 {
                // Replace `OpLoad %u32 %val %ptr ...` with `OpStore %ptr %c_u32_4` + `OpCopyObject`?
                // Even simpler: keep word count identical (`wc == 6`: OpLoad %ty %res %ptr Aligned 4)
                // by replacing `OpLoad` with `OpStore %ptr %c_u32_4 Aligned 4` (5 words) + `OpNop` (1 word)!
                let ptr_id = t[pos + 3];
                if wc == 6 {
                    t[pos] = (5u32 << 16) | OP_STORE;
                    t[pos + 1] = ptr_id;
                    t[pos + 2] = c_u32_4;
                    t[pos + 3] = 2; // Aligned
                    t[pos + 4] = 4;
                    t[pos + 5] = (1u32 << 16) | 0; // OpNop
                    patched = true;
                    break;
                }
            }
            pos += wc;
        }
        assert!(patched);
        assert_refused("bvh_helper_store_through_translated_addr", &t);
    }

    // Tamper 12: Wrapping 32-bit `OpIAdd` (`0xFFFFFFF0u32 + 24u32` == `8u32` at runtime) passed
    // as `byte_len` to `gantry_bvh_translate_va`. Width-blind `u64` interval evaluation would
    // see `0x1_0000_0008` and falsely admit 64/128-byte BVH loads; verifier MUST fail closed.
    {
        let mut t = compiled.words.clone();
        let hook_fn_id = t[hook_start + 2];
        let mut bound = t[3];
        let c_hi = bound;
        bound += 1;
        let c_24 = bound;
        bound += 1;
        let wrapped_len = bound;
        bound += 1;
        t[3] = bound;

        // Locate the first `OpFunction` to insert new `u32` constants right before functions.
        let mut first_fn_pos = 5usize;
        while first_fn_pos < t.len() {
            let wc = (t[first_fn_pos] >> 16) as usize;
            if (t[first_fn_pos] & 0xFFFF) == OP_FUNCTION {
                break;
            }
            first_fn_pos += wc;
        }
        let const_words = [
            (4u32 << 16) | OP_CONSTANT,
            u32_ty,
            c_hi,
            0xFFFF_FFF0u32,
            (4u32 << 16) | OP_CONSTANT,
            u32_ty,
            c_24,
            24u32,
        ];
        t.splice(first_fn_pos..first_fn_pos, const_words);

        // Locate `bvh_helper`'s call to `hook_fn_id`, insert `OpIAdd %u32 %wrapped_len %c_hi %c_24`,
        // and pass `%wrapped_len` as the `byte_len` argument.
        let mut patched = false;
        let mut pos = 5usize;
        while pos < t.len() {
            let wc = (t[pos] >> 16) as usize;
            let op = t[pos] & 0xFFFF;
            if op == OP_FUNCTION_CALL && wc == 6 && t[pos + 3] == hook_fn_id {
                t[pos + 5] = wrapped_len;
                let add_inst = [(5u32 << 16) | OP_I_ADD, u32_ty, wrapped_len, c_hi, c_24];
                t.splice(pos..pos, add_inst);
                patched = true;
                break;
            }
            pos += wc;
        }
        assert!(patched);
        validate_spirv_if_available("tamper_wrapping_u32_add_byte_len", &t);
        assert_refused("bvh_helper_wrapping_u32_add_byte_len", &t);
    }

    // Tamper 13: Narrowing `OpUConvert` (`u64 -> u32` truncating `0x1_0000_0008` to `8u32`)
    // passed as `byte_len` to `gantry_bvh_translate_va`. Must fail closed.
    {
        let mut t = compiled.words.clone();
        let hook_fn_id = t[hook_start + 2];
        let mut bound = t[3];
        let c_u64_trunc = bound;
        bound += 1;
        let narrowed_len = bound;
        bound += 1;
        t[3] = bound;

        let mut first_fn_pos = 5usize;
        while first_fn_pos < t.len() {
            let wc = (t[first_fn_pos] >> 16) as usize;
            if (t[first_fn_pos] & 0xFFFF) == OP_FUNCTION {
                break;
            }
            first_fn_pos += wc;
        }
        let const_words = [
            (5u32 << 16) | OP_CONSTANT,
            u64_ty,
            c_u64_trunc,
            8u32, // low 32 bits (runtime truncated value)
            1u32, // high 32 bits (non-zero -> >= 2^32)
        ];
        t.splice(first_fn_pos..first_fn_pos, const_words);

        let mut patched = false;
        let mut pos = 5usize;
        while pos < t.len() {
            let wc = (t[pos] >> 16) as usize;
            let op = t[pos] & 0xFFFF;
            if op == OP_FUNCTION_CALL && wc == 6 && t[pos + 3] == hook_fn_id {
                t[pos + 5] = narrowed_len;
                let conv_inst = [
                    (4u32 << 16) | OP_U_CONVERT,
                    u32_ty,
                    narrowed_len,
                    c_u64_trunc,
                ];
                t.splice(pos..pos, conv_inst);
                patched = true;
                break;
            }
            pos += wc;
        }
        assert!(patched);
        validate_spirv_if_available("tamper_narrowing_uconvert_byte_len", &t);
        assert_refused("bvh_helper_narrowing_uconvert_byte_len", &t);
    }

    // Tamper 14: Weakening the `VA_ENTRY_FLAG_WRITE_PROTECTED` check inside `F_va` (`#1051`):
    // (a) replacing `flags_lo` lane index `2` with `3` (`flags_hi`),
    // (b) replacing `c_wp_flag` mask in `OpBitwiseAnd(flags_lo, wp_mask)` with `c_u32_4`,
    // (c) replacing `p_is_write` in `write_denied = OpLogicalAnd(p_is_write, is_wp)` with `false`.
    {
        const OP_LOGICAL_AND: u32 = 167;
        const OP_BITWISE_AND: u32 = 199;
        let p_is_write = compiled.words[va_start + 5 + 3 + 3 + 2]; // 3rd OpFunctionParameter result ID
        let mut flags_lo_pos = None;
        let mut flags_lo_id = 0u32;
        let mut wp_and_pos = None;
        let mut write_denied_pos = None;
        let mut pos = va_start;
        while pos < va_end {
            let wc = (compiled.words[pos] >> 16) as usize;
            let op = compiled.words[pos] & 0xFFFF;
            if op == OP_COMPOSITE_EXTRACT && wc == 5 && compiled.words[pos + 4] == 2 {
                // `flags_lo` is the lane-2 extract from `c_vec1` (after `len_lo` which is lane 2 of `c_vec0`).
                flags_lo_pos = Some(pos);
                flags_lo_id = compiled.words[pos + 2];
            } else if op == OP_BITWISE_AND
                && wc == 5
                && flags_lo_id != 0
                && compiled.words[pos + 3] == flags_lo_id
            {
                wp_and_pos = Some(pos);
            } else if op == OP_LOGICAL_AND
                && wc == 5
                && (compiled.words[pos + 3] == p_is_write || compiled.words[pos + 4] == p_is_write)
            {
                write_denied_pos = Some(pos);
            }
            pos += wc;
        }
        let flags_lo_pos = flags_lo_pos.expect("locate flags_lo extract in F_va");
        let wp_and_pos = wp_and_pos.expect("locate wp_bits OpBitwiseAnd in F_va");
        let write_denied_pos = write_denied_pos.expect("locate write_denied OpLogicalAnd in F_va");

        // (a) Wrong flags lane (`2 -> 3`).
        let mut t_lane = compiled.words.clone();
        t_lane[flags_lo_pos + 4] = 3;
        validate_spirv_if_available("tamper_wp_wrong_flags_lane", &t_lane);
        assert_refused("f_va_wp_wrong_flags_lane", &t_lane);

        // (b) Wrong write-protect bitmask (`16 -> 4`).
        let mut t_mask = compiled.words.clone();
        t_mask[wp_and_pos + 4] = c_u32_4;
        validate_spirv_if_available("tamper_wp_wrong_mask", &t_mask);
        assert_refused("f_va_wp_wrong_bitmask", &t_mask);

        // (c) Bypassing `p_is_write` (`p_is_write -> const_false`).
        let mut t_bypass = compiled.words.clone();
        if t_bypass[write_denied_pos + 3] == p_is_write {
            t_bypass[write_denied_pos + 3] = const_false;
        } else {
            t_bypass[write_denied_pos + 4] = const_false;
        }
        validate_spirv_if_available("tamper_wp_bypass_is_write", &t_bypass);
        assert_refused("f_va_wp_bypass_is_write", &t_bypass);
    }
}

#[test]
fn id_bound_near_u32_max_fails_closed_without_panic() {
    for bad_bound in [u32::MAX, u32::MAX - 1, 0x003F_FFFFu32, 0x003F_0000u32] {
        let (mut words, root_params) = build_synthetic_psb_module(false, false, false);
        words[3] = bad_bound;
        let outcome = rewrite_fssm_compute_va_table(&words, &root_params);
        assert!(
            matches!(outcome, FssmVaRewriteOutcome::LeftUnrewritten),
            "crafted SPIR-V with bound={bad_bound:#x} must return LeftUnrewritten without panicking"
        );
    }
}

// ---------------------------------------------------------------------------
// 7. Multi-level `DontInline` helper chains (`#969`): `rt_load_helper` +
//    `subword_load_helper` (1B/2B) + `subword_store_helper` (2B 3x CAS) +
//    `image_bvh64_intersect_ray` + inline static samplers + negative fail-closed
// ---------------------------------------------------------------------------

#[test]
fn multilevel_rt_load_helper_and_bvh64_rooted_unrooted_and_mixed() {
    let rs_uav = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    let root_uav = RootBlock::layout(&[RootShape::Descriptor], false).expect("root uav");
    let bindings_uav = [
        (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
        (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
        (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
        (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
    ];
    let bvh_emit_opts = || {
        EmitOptions::default()
            .with_bvh_mode(BvhMode::Software(BvhSpec::rdna2_public_spec()))
            .with_bvh_address_mode(BvhAddressMode::GuestVaHook)
    };

    // Case 1: Rooted-only `rt_load_helper` (`buffer_load_format_xyzw` on root UAV s[0:3]) + BVH64.
    // All helpers in the 2-level `rt_load_helper` chain must remain 100% untouched (0 clones!).
    {
        let mut isa = build_bvh64_fssm_isa();
        isa.pop(); // remove S_ENDPGM
        isa.extend_from_slice(&enc_mubuf_load_format_xyzw(20, 1, 0, 80));
        for i in 0..4u32 {
            isa.extend_from_slice(&enc_mubuf_store(20 + i, 1, 0, 96 + i * 4));
        }
        isa.push(S_ENDPGM);

        let prog = ir::build(&words_to_bytes(&isa), false, 256).expect("ir::build");
        let raw = emit_compute_root_with(
            &prog,
            &Io {
                inputs: Vec::new(),
                interps: Vec::new(),
                exports: Vec::new(),
                initialized_sgprs: None,
            },
            &root_uav,
            &bindings_uav,
            [1, 1, 1],
            0,
            bvh_emit_opts(),
        )
        .expect("raw emit rooted rt_load + bvh");

        let FssmVaRewriteOutcome::Rewritten { words, stats } =
            rewrite_fssm_compute_va_table(&raw.words, &rs_uav.parameters)
        else {
            panic!("expected rooted-only rt_load_helper + bvh64 to rewrite cleanly");
        };
        validate_spirv_if_available("multilevel_rt_load_rooted_only_bvh64", &words);
        assert!(stats.bvh_hook_replaced);
        assert_eq!(
            stats.cloned_helpers, 0,
            "rooted-only rt_load_helper + bvh64 must clone zero helpers"
        );
        assert_eq!(stats.rewritten_load_sites, 0);
        assert_eq!(stats.rewritten_store_sites, 0);
        assert_eq!(stats.rewritten_atomic_sites, 0);

        let meta = parse_compute_spirv_meta_with_roots(&words, Some(&rs_uav.parameters));
        assert!(!meta.uses_unrooted_bda);
        assert!(!meta.uses_unguarded_psb_bitcast);
        assert!(meta.uses_va_translated_bda);
        assert!(meta.uses_bvh_software_traversal);
        assert_eq!(meta.va_table_root_param, Some(1));
    }

    // Case 2: Unrooted-only `rt_load_helper` alongside direct rooted `mubuf_load` in `main` + BVH64.
    // `rt_load_helper` and both `subword_load_helper`s rewrite in place; ONLY `guarded_load_helper`
    // is cloned (shared between direct rooted `main` callers and unrooted `rt_load_helper`!).
    {
        let mut isa = build_bvh64_fssm_isa();
        isa.pop();
        // Load an unrooted V# (demote_load(Buffer) == Unrooted) into s[8:11].
        isa.extend_from_slice(&enc_s_buffer_load_dwordx4(8, 0, 80));
        isa.extend_from_slice(&enc_mubuf_load_format_xyzw(20, 1, 8, 0));
        for i in 0..4u32 {
            isa.extend_from_slice(&enc_mubuf_store(20 + i, 1, 0, 96 + i * 4));
        }
        isa.push(S_ENDPGM);

        let prog = ir::build(&words_to_bytes(&isa), false, 256).expect("ir::build");
        let raw = emit_compute_root_with(
            &prog,
            &Io {
                inputs: Vec::new(),
                interps: Vec::new(),
                exports: Vec::new(),
                initialized_sgprs: None,
            },
            &root_uav,
            &bindings_uav,
            [1, 1, 1],
            0,
            bvh_emit_opts(),
        )
        .expect("raw emit unrooted rt_load + rooted mubuf + bvh");

        let FssmVaRewriteOutcome::Rewritten { words, stats } =
            rewrite_fssm_compute_va_table(&raw.words, &rs_uav.parameters)
        else {
            panic!("expected unrooted rt_load_helper + rooted mubuf + bvh64 to rewrite cleanly");
        };
        validate_spirv_if_available("multilevel_rt_load_unrooted_with_shared_leaf_bvh64", &words);
        assert!(stats.bvh_hook_replaced);
        assert_eq!(
            stats.cloned_helpers, 1,
            "only guarded_load_helper (shared with rooted main mubuf_load) should be cloned, got {}",
            stats.cloned_helpers
        );
        assert!(stats.rewritten_load_sites >= 1);
        assert!(stats.rewritten_atomic_sites >= 3); // 1 (sub1) + 2 (sub2)

        let meta = parse_compute_spirv_meta_with_roots(&words, Some(&rs_uav.parameters));
        assert!(!meta.uses_unrooted_bda);
        assert!(!meta.uses_unguarded_psb_bitcast);
        assert!(meta.uses_va_translated_bda);
        assert!(meta.uses_bvh_software_traversal);
    }

    // Case 3: Pure unrooted-only `rt_load_helper` (no rooted `mubuf_load` in `main`) + BVH64.
    // Entire 2-level chain rewrites in place with ZERO clones!
    {
        let mut isa = Vec::new();
        // s[0:3] = root constants (unrooted V#), s[4:7] = root constants (BVH T#),
        // s[8:9] = root constants (unrooted output guest VA).
        isa.push(0x7E02_0280); // v_mov_b32 v1, 0
        isa.push(0x7E04_0208); // v_mov_b32 v2, s8
        isa.push(0x7E06_0209); // v_mov_b32 v3, s9
        // Unrooted 2-level rt_load_helper call
        isa.extend_from_slice(&enc_mubuf_load_format_xyzw(20, 1, 0, 0));
        // Unrooted global loads for BVH ray packet (no guarded_load_helper call from main!)
        for i in 0..12u32 {
            isa.extend_from_slice(&enc_global_load_dword(4 + i, 2, i * 4));
        }
        isa.extend_from_slice(&enc_image_bvh64(16, 4, 4));
        for i in 0..4u32 {
            isa.extend_from_slice(&enc_global_store_dword(2, 16 + i, 64 + i * 4));
            isa.extend_from_slice(&enc_global_store_dword(2, 20 + i, 80 + i * 4));
        }
        isa.push(S_ENDPGM);

        let rs_consts = NyrsRootSignature {
            parameters: vec![RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 10,
            }],
            static_samplers: Vec::new(),
        };
        let root_consts = RootBlock::layout(&[RootShape::Constants(10)], false).expect("root");
        let bindings_consts: Vec<(u8, SgprBinding)> = (0..10u8)
            .map(|d| {
                (
                    d,
                    SgprBinding::Constant {
                        field: 0,
                        dword: u32::from(d),
                    },
                )
            })
            .collect();
        let prog = ir::build(&words_to_bytes(&isa), false, 256).expect("ir::build");
        let raw = emit_compute_root_with(
            &prog,
            &Io {
                inputs: Vec::new(),
                interps: Vec::new(),
                exports: Vec::new(),
                initialized_sgprs: None,
            },
            &root_consts,
            &bindings_consts,
            [1, 1, 1],
            0,
            bvh_emit_opts(),
        )
        .expect("raw emit pure unrooted rt_load + bvh");

        let FssmVaRewriteOutcome::Rewritten { words, stats } =
            rewrite_fssm_compute_va_table(&raw.words, &rs_consts.parameters)
        else {
            panic!("expected pure unrooted-only rt_load_helper + bvh64 to rewrite cleanly");
        };
        validate_spirv_if_available("multilevel_rt_load_pure_unrooted_bvh64", &words);
        assert!(stats.bvh_hook_replaced);
        assert_eq!(
            stats.cloned_helpers, 0,
            "pure unrooted-only 2-level chain must rewrite in place with zero clones"
        );
        let meta = parse_compute_spirv_meta_with_roots(&words, Some(&rs_consts.parameters));
        assert!(!meta.uses_unrooted_bda);
        assert!(!meta.uses_unguarded_psb_bitcast);
        assert!(meta.uses_va_translated_bda);
        assert!(meta.uses_bvh_software_traversal);
    }

    // Case 4: Mixed rooted + unrooted `rt_load_helper` call sites in the SAME shader + BVH64!
    // Must clone `rt_load_helper`, `guarded_load_helper`, `subword_load_helper` (1B), AND
    // `subword_load_helper` (2B) so rooted callers stay direct host-BDA and unrooted callers VA-translate!
    {
        let mut isa = build_bvh64_fssm_isa();
        isa.pop();
        // Rooted `buffer_load_format_xyzw` on root UAV s[0:3]
        isa.extend_from_slice(&enc_mubuf_load_format_xyzw(20, 1, 0, 80));
        // Unrooted V# loaded from s[0:3] -> unrooted `buffer_load_format_xyzw` on s[8:11]
        isa.extend_from_slice(&enc_s_buffer_load_dwordx4(8, 0, 96));
        isa.extend_from_slice(&enc_mubuf_load_format_xyzw(24, 1, 8, 0));
        for i in 0..4u32 {
            isa.extend_from_slice(&enc_mubuf_store(20 + i, 1, 0, 112 + i * 4));
            isa.extend_from_slice(&enc_mubuf_store(24 + i, 1, 0, 128 + i * 4));
        }
        isa.push(S_ENDPGM);

        let prog = ir::build(&words_to_bytes(&isa), false, 256).expect("ir::build");
        let raw = emit_compute_root_with(
            &prog,
            &Io {
                inputs: Vec::new(),
                interps: Vec::new(),
                exports: Vec::new(),
                initialized_sgprs: None,
            },
            &root_uav,
            &bindings_uav,
            [1, 1, 1],
            0,
            bvh_emit_opts(),
        )
        .expect("raw emit mixed rt_load + bvh");

        let FssmVaRewriteOutcome::Rewritten { words, stats } =
            rewrite_fssm_compute_va_table(&raw.words, &rs_uav.parameters)
        else {
            panic!("expected mixed rooted+unrooted rt_load_helper + bvh64 to rewrite cleanly");
        };
        validate_spirv_if_available("multilevel_rt_load_mixed_bvh64", &words);
        assert!(stats.bvh_hook_replaced);
        assert_eq!(
            stats.cloned_helpers, 4,
            "expected rt_load_helper + guarded_load_helper + subword_load (1B & 2B) cloned, got {}",
            stats.cloned_helpers
        );
        let meta = parse_compute_spirv_meta_with_roots(&words, Some(&rs_uav.parameters));
        assert!(!meta.uses_unrooted_bda);
        assert!(!meta.uses_unguarded_psb_bitcast);
        assert!(meta.uses_va_translated_bda);
        assert!(meta.uses_bvh_software_traversal);

        // Also verify full production NOBC+FSSM compilation path!
        let (dxbc, dxil) = build_fssm_compute_dxbc(&isa, 1, 4, &[(0, 4, 0, 0)]);
        let container = parse_dxbc_container(&dxbc).expect("parse dxbc");
        let compiled = compile_nobc_fssm_to_spirv_with_meta(
            &container,
            &dxil,
            ShaderStage::Compute,
            Some(&rs_uav),
        )
        .expect("compile mixed rt_load + bvh64");
        validate_spirv_if_available(
            "multilevel_rt_load_mixed_bvh64_e2e_compile",
            &compiled.words,
        );
        let e2e_meta =
            parse_compute_spirv_meta_with_roots(&compiled.words, Some(&rs_uav.parameters));
        assert!(!e2e_meta.uses_unrooted_bda);
        assert!(!e2e_meta.uses_unguarded_psb_bitcast);
        assert!(e2e_meta.uses_va_translated_bda);
        assert!(e2e_meta.uses_bvh_software_traversal);
        assert_eq!(e2e_meta.va_table_root_param, Some(1));
    }
}

#[test]
fn multilevel_subword16_cas_rt_load_bvh64_and_inline_sampler_rewrite_and_validate() {
    // Combines in a SINGLE real `gfx10-spv`-compiled FSSM compute shader:
    // - mixed rooted + unrooted 2-level `rt_load_helper`
    // - mixed rooted + unrooted 16-bit straddling `subword_load_helper` (2x OpAtomicLoad)
    // - mixed rooted + unrooted 16-bit `subword_store_helper` (3x CasRmwLoop)
    // - `image_bvh64_intersect_ray` (`BvhMode::Software` + `GuestVaHook`)
    // - inline constant `SQ_IMG_SAMP` + `image_sample_lz` (trailing `sampler_table` shift!)
    let mut isa = Vec::new();
    isa.push(0x7E02_0280); // v_mov_b32 v1, 0
    // Load BVH T# from root UAV s[0:3] into s[8:11]
    isa.extend_from_slice(&enc_s_buffer_load_dwordx4(8, 0, 0));
    // Load unrooted V# from root UAV s[0:3] into s[12:15]
    isa.extend_from_slice(&enc_s_buffer_load_dwordx4(12, 0, 16));
    // Load 2D texture T# from root SRV descriptor table s[4:5] into s[16:23]
    isa.extend_from_slice(&enc_s_load_dwordx8(16, 4, 0));
    // Materialize inline constant SQ_IMG_SAMP into s[24:27]
    isa.push(0xBE98_0380); // s_mov_b32 s24, 0
    isa.push(0xBE99_0380); // s_mov_b32 s25, 0
    isa.push(0xBE9A_0380); // s_mov_b32 s26, 0
    isa.push(0xBE9B_0380); // s_mov_b32 s27, 0
    // Sample 2D texture using inline static sampler -> v[32:35]
    isa.push(0x7E04_0280); // v_mov_b32 v2, 0 (u)
    isa.push(0x7E06_0280); // v_mov_b32 v3, 0 (v)
    // image_sample_lz (op=0x27) v[32:35], v[2:3], s[16:23], s[24:27] dmask:0xf dim:2D
    isa.push(0xF09C_0F08);
    isa.push(((24 >> 2) << 21) | ((16 >> 2) << 16) | (32 << 8) | 2);

    // Load ray packet (12 dwords) into v[4:15] + unrooted guest VA into v[36:37]
    for i in 0..12u32 {
        isa.extend_from_slice(&enc_mubuf_load(4 + i, 1, 0, 32 + i * 4));
    }
    isa.extend_from_slice(&enc_mubuf_load(36, 1, 0, 80));
    isa.extend_from_slice(&enc_mubuf_load(37, 1, 0, 84));

    // BVH64 intersection -> v[16:19]
    isa.extend_from_slice(&enc_image_bvh64(16, 4, 8));

    // Mixed rooted + unrooted 2-level `rt_load_helper`
    isa.extend_from_slice(&enc_mubuf_load_format_xyzw(20, 1, 0, 96));
    isa.extend_from_slice(&enc_mubuf_load_format_xyzw(24, 1, 12, 0));

    // Rooted 16-bit `subword_load_helper` (2x OpAtomicLoad) + 16-bit `subword_store_helper` (3x CAS)
    isa.extend_from_slice(&enc_mubuf_load_ushort(28, 1, 0, 112));
    isa.extend_from_slice(&enc_mubuf_store_short(28, 1, 0, 116));

    // Unrooted 16-bit `subword_load_helper` (2x OpAtomicLoad) + 16-bit `subword_store_helper` (3x CAS)
    isa.extend_from_slice(&enc_global_load_ushort(29, 36, 3)); // straddling offset 3!
    isa.extend_from_slice(&enc_global_store_short(36, 29, 7)); // straddling offset 7!

    // Store combined results back to rooted UAV s[0:3]
    for i in 0..4u32 {
        isa.extend_from_slice(&enc_mubuf_store(16 + i, 1, 0, 128 + i * 4));
        isa.extend_from_slice(&enc_mubuf_store(20 + i, 1, 0, 144 + i * 4));
        isa.extend_from_slice(&enc_mubuf_store(24 + i, 1, 0, 160 + i * 4));
        isa.extend_from_slice(&enc_mubuf_store(32 + i, 1, 0, 176 + i * 4));
    }
    isa.extend_from_slice(&enc_mubuf_store(29, 1, 0, 192));
    isa.push(S_ENDPGM);

    let rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange {
                    kind: DescriptorKind::ShaderResourceView,
                    count: 1,
                }],
            },
        ],
        static_samplers: Vec::new(),
    };
    let (dxbc, dxil) = build_fssm_compute_dxbc(&isa, 1, 6, &[(0, 4, 0, 0), (1, 2, 0, 4)]);
    let container = parse_dxbc_container(&dxbc).expect("parse dxbc");
    let compiled =
        compile_nobc_fssm_to_spirv_with_meta(&container, &dxil, ShaderStage::Compute, Some(&rs))
            .expect("compile combined rt_load + subword16 + bvh64 + inline_sampler");

    assert_eq!(
        compiled.inline_static_samplers.len(),
        1,
        "shader must materialize 1 inline static sampler"
    );
    validate_spirv_if_available(
        "multilevel_subword16_cas_rt_load_bvh64_inline_sampler",
        &compiled.words,
    );
    let meta = parse_compute_spirv_meta_with_roots(&compiled.words, Some(&rs.parameters));
    assert!(!meta.uses_unrooted_bda);
    assert!(!meta.uses_unguarded_psb_bitcast);
    assert!(meta.uses_va_translated_bda);
    assert!(meta.uses_bvh_software_traversal);
    assert_eq!(meta.va_table_root_param, Some(2));
}

/// Build a minimal valid SPIR-V compute module with customizable helper call graphs for negative
/// fail-closed tests:
/// - `mode == 0`: mutual cycle `main -> H1 -> H2 -> H1` with param sink in `H1`
/// - `mode == 1`: self cycle `main -> H1 -> H1` with param sink in `H1`
/// - `mode == 2`: single-level mixed-within-single-call-edge `H(rooted, unrooted)`
/// - `mode == 3`: 2-level mixed-within-single-call-edge `H_mid(rooted, unrooted) -> L(p0), L(p1)`
fn build_synthetic_multilevel_negative_module(mode: u32) -> (Vec<u32>, Vec<RootParamMeta>) {
    // Guest root_params: [Uav(u0), Constants(2)] -> pc struct { uvec4, u32, u32 }
    // Member 0 = uvec4 (Buffer-rooted), members 1..2 = u32 (unrooted guest VA).
    let root_params = vec![
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        },
    ];
    let mut w = vec![SPIRV_MAGIC, 0x0001_0600, 0, 200, 0];

    emit_inst(&mut w, OP_CAPABILITY, &[1]); // Shader
    emit_inst(&mut w, OP_CAPABILITY, &[11]); // Int64
    emit_inst(&mut w, OP_CAPABILITY, &[5347]); // PhysicalStorageBufferAddresses
    let ext_ops = emit_str_words("SPV_KHR_physical_storage_buffer");
    emit_inst(&mut w, OP_EXTENSION, &ext_ops);
    emit_inst(&mut w, OP_MEMORY_MODEL, &[5348, 1]);

    let fn_main = 1u32;
    let var_pc = 2u32;
    let fn_h1 = 3u32;
    let fn_h2 = 4u32;
    let mut ep = vec![5, fn_main];
    ep.extend(emit_str_words("main"));
    ep.push(var_pc);
    emit_inst(&mut w, OP_ENTRY_POINT, &ep);
    emit_inst(&mut w, OP_EXECUTION_MODE, &[fn_main, 17, 1, 1, 1]);

    let ty_pc_struct = 10u32;
    emit_inst(&mut w, OP_DECORATE, &[ty_pc_struct, 2]); // Block
    emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_pc_struct, 0, 35, 0]);
    emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_pc_struct, 1, 35, 16]);
    emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_pc_struct, 2, 35, 20]);

    let ty_void = 20u32;
    let ty_u32 = 21u32;
    let ty_u64 = 22u32;
    let ty_v2u32 = 23u32;
    let ty_v4u32 = 24u32;
    let ptr_pc_struct = 25u32;
    let ptr_pc_u32 = 26u32;
    let ptr_pc_v4u32 = 27u32;
    let ptr_psb_u32 = 28u32;
    let ty_fn_void = 29u32;
    let ty_fn_1p = 30u32;
    let ty_fn_2p = 31u32;
    let c0 = 32u32;
    let c1 = 33u32;
    let c2 = 34u32;

    emit_inst(&mut w, OP_TYPE_VOID, &[ty_void]);
    emit_inst(&mut w, OP_TYPE_INT, &[ty_u32, 32, 0]);
    emit_inst(&mut w, OP_TYPE_INT, &[ty_u64, 64, 0]);
    emit_inst(&mut w, OP_TYPE_VECTOR, &[ty_v2u32, ty_u32, 2]);
    emit_inst(&mut w, OP_TYPE_VECTOR, &[ty_v4u32, ty_u32, 4]);
    emit_inst(
        &mut w,
        OP_TYPE_STRUCT,
        &[ty_pc_struct, ty_v4u32, ty_u32, ty_u32],
    );
    emit_inst(
        &mut w,
        OP_TYPE_POINTER,
        &[ptr_pc_struct, SC_PUSH_CONSTANT, ty_pc_struct],
    );
    emit_inst(
        &mut w,
        OP_TYPE_POINTER,
        &[ptr_pc_u32, SC_PUSH_CONSTANT, ty_u32],
    );
    emit_inst(
        &mut w,
        OP_TYPE_POINTER,
        &[ptr_pc_v4u32, SC_PUSH_CONSTANT, ty_v4u32],
    );
    emit_inst(&mut w, OP_TYPE_POINTER, &[ptr_psb_u32, SC_PSB, ty_u32]);
    emit_inst(&mut w, OP_TYPE_FUNCTION, &[ty_fn_void, ty_void]);
    emit_inst(&mut w, OP_TYPE_FUNCTION, &[ty_fn_1p, ty_u32, ty_v2u32]);
    emit_inst(
        &mut w,
        OP_TYPE_FUNCTION,
        &[ty_fn_2p, ty_u32, ty_v2u32, ty_v2u32],
    );
    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c0, 0]);
    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c1, 1]);
    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c2, 2]);
    emit_inst(
        &mut w,
        OP_VARIABLE,
        &[ptr_pc_struct, var_pc, SC_PUSH_CONSTANT],
    );

    // Helper function(s)
    match mode {
        0 => {
            // Mutual cycle: H1(p) loads p and calls H2(p); H2(p) calls H1(p).
            emit_inst(
                &mut w,
                OP_FUNCTION,
                &[ty_u32, fn_h1, FUNC_CONTROL_DONT_INLINE, ty_fn_1p],
            );
            emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_v2u32, 60]);
            emit_inst(&mut w, OP_LABEL, &[61]);
            emit_inst(&mut w, OP_BITCAST, &[ptr_psb_u32, 62, 60]);
            emit_inst(&mut w, OP_LOAD, &[ty_u32, 63, 62, 2, 4]);
            emit_inst(&mut w, OP_FUNCTION_CALL, &[ty_u32, 64, fn_h2, 60]);
            emit_inst(&mut w, OP_I_ADD, &[ty_u32, 65, 63, 64]);
            emit_inst(&mut w, OP_RETURN_VALUE, &[65]);
            emit_inst(&mut w, OP_FUNCTION_END, &[]);

            emit_inst(
                &mut w,
                OP_FUNCTION,
                &[ty_u32, fn_h2, FUNC_CONTROL_DONT_INLINE, ty_fn_1p],
            );
            emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_v2u32, 70]);
            emit_inst(&mut w, OP_LABEL, &[71]);
            emit_inst(&mut w, OP_FUNCTION_CALL, &[ty_u32, 72, fn_h1, 70]);
            emit_inst(&mut w, OP_RETURN_VALUE, &[72]);
            emit_inst(&mut w, OP_FUNCTION_END, &[]);
        }
        1 => {
            // Self cycle: H1(p) loads p and calls H1(p).
            emit_inst(
                &mut w,
                OP_FUNCTION,
                &[ty_u32, fn_h1, FUNC_CONTROL_DONT_INLINE, ty_fn_1p],
            );
            emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_v2u32, 60]);
            emit_inst(&mut w, OP_LABEL, &[61]);
            emit_inst(&mut w, OP_BITCAST, &[ptr_psb_u32, 62, 60]);
            emit_inst(&mut w, OP_LOAD, &[ty_u32, 63, 62, 2, 4]);
            emit_inst(&mut w, OP_FUNCTION_CALL, &[ty_u32, 64, fn_h1, 60]);
            emit_inst(&mut w, OP_I_ADD, &[ty_u32, 65, 63, 64]);
            emit_inst(&mut w, OP_RETURN_VALUE, &[65]);
            emit_inst(&mut w, OP_FUNCTION_END, &[]);
        }
        2 => {
            // Single-level mixed-within-single-call-edge: H1(p0, p1) loads both p0 and p1.
            emit_inst(
                &mut w,
                OP_FUNCTION,
                &[ty_u32, fn_h1, FUNC_CONTROL_DONT_INLINE, ty_fn_2p],
            );
            emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_v2u32, 60]);
            emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_v2u32, 61]);
            emit_inst(&mut w, OP_LABEL, &[62]);
            emit_inst(&mut w, OP_BITCAST, &[ptr_psb_u32, 63, 60]);
            emit_inst(&mut w, OP_LOAD, &[ty_u32, 64, 63, 2, 4]);
            emit_inst(&mut w, OP_BITCAST, &[ptr_psb_u32, 65, 61]);
            emit_inst(&mut w, OP_LOAD, &[ty_u32, 66, 65, 2, 4]);
            emit_inst(&mut w, OP_I_ADD, &[ty_u32, 67, 64, 66]);
            emit_inst(&mut w, OP_RETURN_VALUE, &[67]);
            emit_inst(&mut w, OP_FUNCTION_END, &[]);
        }
        _ => {
            // 2-level mixed-within-single-call-edge: H2(p) loads p; H1(p0, p1) calls H2(p0) & H2(p1).
            emit_inst(
                &mut w,
                OP_FUNCTION,
                &[ty_u32, fn_h2, FUNC_CONTROL_DONT_INLINE, ty_fn_1p],
            );
            emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_v2u32, 70]);
            emit_inst(&mut w, OP_LABEL, &[71]);
            emit_inst(&mut w, OP_BITCAST, &[ptr_psb_u32, 72, 70]);
            emit_inst(&mut w, OP_LOAD, &[ty_u32, 73, 72, 2, 4]);
            emit_inst(&mut w, OP_RETURN_VALUE, &[73]);
            emit_inst(&mut w, OP_FUNCTION_END, &[]);

            emit_inst(
                &mut w,
                OP_FUNCTION,
                &[ty_u32, fn_h1, FUNC_CONTROL_DONT_INLINE, ty_fn_2p],
            );
            emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_v2u32, 60]);
            emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_v2u32, 61]);
            emit_inst(&mut w, OP_LABEL, &[62]);
            emit_inst(&mut w, OP_FUNCTION_CALL, &[ty_u32, 63, fn_h2, 60]);
            emit_inst(&mut w, OP_FUNCTION_CALL, &[ty_u32, 64, fn_h2, 61]);
            emit_inst(&mut w, OP_I_ADD, &[ty_u32, 65, 63, 64]);
            emit_inst(&mut w, OP_RETURN_VALUE, &[65]);
            emit_inst(&mut w, OP_FUNCTION_END, &[]);
        }
    }

    // Function main
    emit_inst(&mut w, OP_FUNCTION, &[ty_void, fn_main, 0, ty_fn_void]);
    emit_inst(&mut w, OP_LABEL, &[40]);
    // Rooted uvec2 from member 0 (uvec4 root UAV) lanes 0..1
    emit_inst(&mut w, OP_ACCESS_CHAIN, &[ptr_pc_v4u32, 41, var_pc, c0]);
    emit_inst(&mut w, OP_LOAD, &[ty_v4u32, 42, 41]);
    emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 43, 42, 0]);
    emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 44, 42, 1]);
    emit_inst(&mut w, OP_COMPOSITE_CONSTRUCT, &[ty_v2u32, 45, 43, 44]);
    // Unrooted uvec2 from root constants members 1, 2
    emit_inst(&mut w, OP_ACCESS_CHAIN, &[ptr_pc_u32, 46, var_pc, c1]);
    emit_inst(&mut w, OP_LOAD, &[ty_u32, 47, 46]);
    emit_inst(&mut w, OP_ACCESS_CHAIN, &[ptr_pc_u32, 48, var_pc, c2]);
    emit_inst(&mut w, OP_LOAD, &[ty_u32, 49, 48]);
    emit_inst(&mut w, OP_COMPOSITE_CONSTRUCT, &[ty_v2u32, 50, 47, 49]);
    if mode <= 1 {
        emit_inst(&mut w, OP_FUNCTION_CALL, &[ty_u32, 51, fn_h1, 50]);
    } else {
        // Single call edge passing (rooted, unrooted)!
        emit_inst(&mut w, OP_FUNCTION_CALL, &[ty_u32, 51, fn_h1, 45, 50]);
    }
    // Store result to rooted UAV address so dead-code doesn't matter
    emit_inst(&mut w, OP_BITCAST, &[ptr_psb_u32, 52, 45]);
    emit_inst(&mut w, OP_STORE, &[52, 51, 2, 4]);
    emit_inst(&mut w, OP_RETURN, &[]);
    emit_inst(&mut w, OP_FUNCTION_END, &[]);
    (w, root_params)
}

#[test]
fn multilevel_negative_fail_closed_cycle_mixed_edge_tamper_and_rooted_noop() {
    // 1. Cyclic helper call graphs (mutual cycle & self-cycle) MUST return LeftUnrewritten!
    for (label, mode) in [("mutual_cycle", 0u32), ("self_cycle", 1u32)] {
        let (words, params) = build_synthetic_multilevel_negative_module(mode);
        let pre = parse_compute_spirv_meta_with_roots(&words, Some(&params));
        assert!(
            pre.uses_unrooted_bda,
            "{label}: pre-rewrite must be unrooted"
        );
        assert_eq!(
            rewrite_fssm_compute_va_table(&words, &params),
            FssmVaRewriteOutcome::LeftUnrewritten,
            "{label}: cyclic helper call graph must fail closed"
        );
    }

    // 2. Mixed rooted + unrooted sinks within a SINGLE call edge MUST return LeftUnrewritten!
    for (label, mode) in [
        ("single_level_mixed_edge", 2u32),
        ("two_level_mixed_edge", 3u32),
    ] {
        let (words, params) = build_synthetic_multilevel_negative_module(mode);
        validate_spirv_if_available(label, &words);
        let pre = parse_compute_spirv_meta_with_roots(&words, Some(&params));
        assert!(
            pre.uses_unrooted_bda,
            "{label}: pre-rewrite must be unrooted"
        );
        assert_eq!(
            rewrite_fssm_compute_va_table(&words, &params),
            FssmVaRewriteOutcome::LeftUnrewritten,
            "{label}: mixed rooted+unrooted within single call edge must fail closed"
        );
    }

    // 3. Purely rooted 2-level `rt_load_helper` module WITHOUT BVH MUST be byte-identical `NoOp`!
    {
        let mut isa = Vec::new();
        isa.push(0x7E02_0280); // v_mov_b32 v1, 0
        isa.extend_from_slice(&enc_mubuf_load_format_xyzw(4, 1, 0, 0));
        for i in 0..4u32 {
            isa.extend_from_slice(&enc_mubuf_store(4 + i, 1, 0, 16 + i * 4));
        }
        isa.push(S_ENDPGM);

        let rs = NyrsRootSignature {
            parameters: vec![RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            }],
            static_samplers: Vec::new(),
        };
        let (dxbc, dxil) = build_fssm_compute_dxbc(&isa, 1, 4, &[(0, 4, 0, 0)]);
        let container = parse_dxbc_container(&dxbc).expect("parse dxbc");
        let compiled = compile_nobc_fssm_to_spirv_with_meta(
            &container,
            &dxil,
            ShaderStage::Compute,
            Some(&rs),
        )
        .expect("compile rooted 2-level rt_load");
        validate_spirv_if_available("rooted_2level_rt_load_noop", &compiled.words);
        assert_eq!(
            rewrite_fssm_compute_va_table(&compiled.words, &rs.parameters),
            FssmVaRewriteOutcome::NoOp,
            "purely rooted 2-level rt_load_helper module without BVH must be byte-identical NoOp"
        );
        let meta = parse_compute_spirv_meta_with_roots(&compiled.words, Some(&rs.parameters));
        assert!(!meta.uses_unrooted_bda);
        assert!(!meta.uses_va_translated_bda);
        assert!(!meta.uses_bvh_software_traversal);
        assert_eq!(meta.va_table_root_param, None);
    }

    // 4. Tampered multi-level helper MUST be refused by `va_table_guard` + `psb_analysis`!
    {
        let mut isa = build_bvh64_fssm_isa();
        isa.pop();
        isa.extend_from_slice(&enc_mubuf_load_format_xyzw(20, 1, 0, 80));
        isa.extend_from_slice(&enc_s_buffer_load_dwordx4(8, 0, 96));
        isa.extend_from_slice(&enc_mubuf_load_format_xyzw(24, 1, 8, 0));
        for i in 0..4u32 {
            isa.extend_from_slice(&enc_mubuf_store(20 + i, 1, 0, 112 + i * 4));
            isa.extend_from_slice(&enc_mubuf_store(24 + i, 1, 0, 128 + i * 4));
        }
        isa.push(S_ENDPGM);

        let rs = NyrsRootSignature {
            parameters: vec![RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            }],
            static_samplers: Vec::new(),
        };
        let (dxbc, dxil) = build_fssm_compute_dxbc(&isa, 1, 4, &[(0, 4, 0, 0)]);
        let container = parse_dxbc_container(&dxbc).expect("parse dxbc");
        let compiled = compile_nobc_fssm_to_spirv_with_meta(
            &container,
            &dxil,
            ShaderStage::Compute,
            Some(&rs),
        )
        .expect("compile mixed rt_load + bvh for tamper");
        let base_meta = parse_compute_spirv_meta_with_roots(&compiled.words, Some(&rs.parameters));
        assert!(!base_meta.uses_unrooted_bda);
        assert!(base_meta.uses_va_translated_bda);
        assert!(base_meta.uses_bvh_software_traversal);

        // Locate original untouched `guarded_load_helper` (2 params: u64, bool; DontInline;
        // does NOT call `F_va`) and its cloned VA twin `guarded_load_helper_va` (calls `F_va`).
        let (va_start, _) = find_func_span(&compiled.words, |_, _, ctrl, params| {
            (ctrl & FUNC_CONTROL_DONT_INLINE) != 0 && params.len() == 3
        })
        .expect("locate F_va");
        let va_fn_id = compiled.words[va_start + 2];

        let mut const_true = 0u32;
        let mut const_false = 0u32;
        let mut u64_ty = 0u32;
        let mut at = 5usize;
        while at < compiled.words.len() {
            let wc = (compiled.words[at] >> 16) as usize;
            let op = compiled.words[at] & 0xFFFF;
            let ops = &compiled.words[at + 1..at + wc];
            match op {
                OP_TYPE_INT if ops.len() == 3 && ops[1] == 64 && ops[2] == 0 => u64_ty = ops[0],
                OP_CONSTANT_TRUE if ops.len() == 2 => const_true = ops[1],
                OP_CONSTANT_FALSE if ops.len() == 2 => const_false = ops[1],
                OP_FUNCTION => break,
                _ => {}
            }
            at += wc;
        }
        assert_ne!(const_true, 0);
        assert_ne!(const_false, 0);
        assert_ne!(u64_ty, 0);

        // Find both 2-param (u64, bool) guarded_load_helper variants and classify which calls `F_va`.
        let mut orig_guarded_load = 0u32;
        let mut va_guarded_load = 0u32;
        let mut va_guarded_span = (0usize, 0usize);
        let mut pos = 5usize;
        while pos < compiled.words.len() {
            let wc = (compiled.words[pos] >> 16) as usize;
            let op = compiled.words[pos] & 0xFFFF;
            if op == OP_FUNCTION {
                let f_start = pos;
                let fn_id = compiled.words[pos + 2];
                let ctrl = compiled.words[pos + 3];
                let mut f_params = Vec::new();
                let mut calls_va = false;
                pos += wc;
                while pos < compiled.words.len() {
                    let iwc = (compiled.words[pos] >> 16) as usize;
                    let iop = compiled.words[pos] & 0xFFFF;
                    if iop == OP_FUNCTION_PARAMETER {
                        f_params.push((compiled.words[pos + 1], compiled.words[pos + 2]));
                    } else if iop == OP_FUNCTION_CALL && compiled.words[pos + 3] == va_fn_id {
                        calls_va = true;
                    } else if iop == OP_FUNCTION_END {
                        let f_end = pos + iwc;
                        if (ctrl & FUNC_CONTROL_DONT_INLINE) != 0
                            && f_params.len() == 2
                            && f_params[0].0 == u64_ty
                            && f_params[1].0 != u64_ty
                        {
                            // Exclude `gantry_bvh_translate_va` (returns u64); guarded_load returns u32.
                            if compiled.words[f_start + 1] != u64_ty {
                                if calls_va {
                                    va_guarded_load = fn_id;
                                    va_guarded_span = (f_start, f_end);
                                } else {
                                    orig_guarded_load = fn_id;
                                }
                            }
                        }
                        pos = f_end;
                        break;
                    }
                    pos += iwc;
                }
                continue;
            }
            pos += wc;
        }
        assert_ne!(orig_guarded_load, 0, "locate untouched guarded_load_helper");
        assert_ne!(va_guarded_load, 0, "locate cloned guarded_load_helper_va");

        // Tamper A: Redirect a call to `guarded_load_helper_va` inside `rt_load_helper_va` back to
        // untouched `guarded_load_helper` -> unrooted address bypasses `F_va` -> MUST fail closed!
        {
            let mut t = compiled.words.clone();
            let mut patched = false;
            let mut cur = 5usize;
            while cur < t.len() {
                let wc = (t[cur] >> 16) as usize;
                let op = t[cur] & 0xFFFF;
                if op == OP_FUNCTION_CALL && t[cur + 3] == va_guarded_load {
                    t[cur + 3] = orig_guarded_load;
                    patched = true;
                    break;
                }
                cur += wc;
            }
            assert!(patched);
            let m = parse_compute_spirv_meta_with_roots(&t, Some(&rs.parameters));
            assert!(
                m.uses_unrooted_bda && !m.uses_va_translated_bda,
                "bypassing guarded_load_helper_va inside rt_load_helper_va must fail closed: {m:?}"
            );
        }

        // Tamper B: Flip `is_write = false` -> `true` inside `guarded_load_helper_va` -> MUST fail closed!
        {
            let mut t = compiled.words.clone();
            let mut patched = false;
            let mut cur = va_guarded_span.0;
            while cur < va_guarded_span.1 {
                let wc = (t[cur] >> 16) as usize;
                let op = t[cur] & 0xFFFF;
                if op == OP_FUNCTION_CALL
                    && wc == 7
                    && t[cur + 3] == va_fn_id
                    && t[cur + 6] == const_false
                {
                    t[cur + 6] = const_true;
                    patched = true;
                    break;
                }
                cur += wc;
            }
            assert!(patched);
            let m = parse_compute_spirv_meta_with_roots(&t, Some(&rs.parameters));
            assert!(
                m.uses_unrooted_bda && !m.uses_va_translated_bda,
                "tampered is_write inside cloned leaf helper must fail closed: {m:?}"
            );
        }
    }
}

/// Regression proof for `ClauseSet` DNF truncation overflow (`> MAX_DNF_CLAUSES = 4`):
/// when a helper's address provenance disjunctively combines more than 4 independent parameters
/// (`p0 + p1 + p2 + p3 + p4`), `ClauseSet` truncates the 5th clause and latches `overflow = true`.
/// Calling that helper with `(0, 0, 0, 0, root_bda)` (actually rooted!) MUST fail closed
/// (`LeftUnrewritten`) instead of misclassifying the dropped `p4` disjunct as unrooted and
/// translating a direct host BDA through the guest VA table! Meanwhile, a 4-parameter helper
/// (`<= MAX_DNF_CLAUSES`) classifies accurately (`NoOp` when rooted, `Rewritten` when unrooted).
#[test]
fn clauseset_dnf_overflow_fails_closed() {
    const OP_CAPABILITY: u32 = 17;
    const OP_EXTENSION: u32 = 10;
    const OP_MEMORY_MODEL: u32 = 14;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_DECORATE: u32 = 71;
    const OP_MEMBER_DECORATE: u32 = 72;
    const OP_TYPE_VOID: u32 = 19;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_TYPE_FUNCTION: u32 = 33;
    const OP_CONSTANT: u32 = 43;
    const OP_VARIABLE: u32 = 59;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_PARAMETER: u32 = 55;
    const OP_FUNCTION_END: u32 = 56;
    const OP_FUNCTION_CALL: u32 = 57;
    const OP_LABEL: u32 = 248;
    const OP_RETURN: u32 = 253;
    const OP_RETURN_VALUE: u32 = 254;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_LOAD: u32 = 61;
    const OP_STORE: u32 = 62;
    const OP_COMPOSITE_EXTRACT: u32 = 81;
    const OP_U_CONVERT: u32 = 113;
    const OP_CONVERT_U_TO_PTR: u32 = 120;
    const OP_I_ADD: u32 = 128;
    const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
    const OP_BITWISE_OR: u32 = 197;

    const SC_PUSH_CONSTANT: u32 = 9;
    const SC_PSB: u32 = 5349;

    fn emit_inst(out: &mut Vec<u32>, op: u32, ops: &[u32]) {
        out.push((((ops.len() + 1) as u32) << 16) | op);
        out.extend_from_slice(ops);
    }

    /// Build a valid Vulkan 1.3 SPIR-V compute module where helper `H` takes `n_params` `u64`
    /// parameters, sums all of them via `OpIAdd` (`p0 + p1 + ... + p_{n-1}` -> `n_params` DNF
    /// disjunctive clauses!), and performs an `OpConvertUToPtr` + `OpLoad`.
    /// `main` calls `H(0, ..., 0, last_arg)` where `last_arg` is either the rooted `RootBlock`
    /// BDA (`last_arg_rooted = true`) or a 1-hop unrooted guest VA (`last_arg_rooted = false`),
    /// and stores the loaded `u32` back into the rooted buffer.
    fn build_sum_params_module(n_params: usize, last_arg_rooted: bool) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0600, 0, 200, 0];
        let ty_void = 1u32;
        let ty_u32 = 2u32;
        let ty_u64 = 3u32;
        let ty_v4u32 = 4u32;
        let ty_pc_struct = 5u32;
        let ptr_pc_struct = 6u32;
        let ptr_pc_v4u32 = 7u32;
        let ptr_psb_u32 = 8u32;
        let ty_fn_void = 9u32;
        let ty_fn_h = 10u32;
        let c0_u32 = 11u32;
        let c32_u32 = 12u32;
        let c0_u64 = 13u32;
        let c_unrooted_u64 = 14u32;
        let var_pc = 15u32;
        let fn_main = 16u32;
        let fn_h = 17u32;

        emit_inst(&mut w, OP_CAPABILITY, &[1]); // Shader
        emit_inst(&mut w, OP_CAPABILITY, &[11]); // Int64
        emit_inst(&mut w, OP_CAPABILITY, &[5347]); // PhysicalStorageBufferAddresses
        emit_inst(
            &mut w,
            OP_EXTENSION,
            &[
                u32::from_le_bytes(*b"SPV_"),
                u32::from_le_bytes(*b"KHR_"),
                u32::from_le_bytes(*b"phys"),
                u32::from_le_bytes(*b"ical"),
                u32::from_le_bytes(*b"_sto"),
                u32::from_le_bytes(*b"rage"),
                u32::from_le_bytes(*b"_buf"),
                u32::from_le_bytes(*b"fer\0"),
            ],
        );
        emit_inst(&mut w, OP_MEMORY_MODEL, &[5348, 1]);
        emit_inst(
            &mut w,
            OP_ENTRY_POINT,
            &[5, fn_main, u32::from_le_bytes(*b"main"), 0, var_pc],
        );
        emit_inst(&mut w, OP_EXECUTION_MODE, &[fn_main, 17, 1, 1, 1]);
        emit_inst(&mut w, OP_DECORATE, &[ty_pc_struct, 2]); // Block
        emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_pc_struct, 0, 35, 0]); // Offset 0

        emit_inst(&mut w, OP_TYPE_VOID, &[ty_void]);
        emit_inst(&mut w, OP_TYPE_INT, &[ty_u32, 32, 0]);
        emit_inst(&mut w, OP_TYPE_INT, &[ty_u64, 64, 0]);
        emit_inst(&mut w, OP_TYPE_VECTOR, &[ty_v4u32, ty_u32, 4]);
        emit_inst(&mut w, OP_TYPE_STRUCT, &[ty_pc_struct, ty_v4u32]);
        emit_inst(
            &mut w,
            OP_TYPE_POINTER,
            &[ptr_pc_struct, SC_PUSH_CONSTANT, ty_pc_struct],
        );
        emit_inst(
            &mut w,
            OP_TYPE_POINTER,
            &[ptr_pc_v4u32, SC_PUSH_CONSTANT, ty_v4u32],
        );
        emit_inst(&mut w, OP_TYPE_POINTER, &[ptr_psb_u32, SC_PSB, ty_u32]);
        emit_inst(&mut w, OP_TYPE_FUNCTION, &[ty_fn_void, ty_void]);
        let mut fn_h_ops = vec![ty_fn_h, ty_u32];
        fn_h_ops.extend(std::iter::repeat_n(ty_u64, n_params));
        emit_inst(&mut w, OP_TYPE_FUNCTION, &fn_h_ops);

        emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c0_u32, 0]);
        emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c32_u32, 32]);
        emit_inst(&mut w, OP_CONSTANT, &[ty_u64, c0_u64, 0, 0]);
        emit_inst(&mut w, OP_CONSTANT, &[ty_u64, c_unrooted_u64, 0x1000, 0x7]);
        emit_inst(
            &mut w,
            OP_VARIABLE,
            &[ptr_pc_struct, var_pc, SC_PUSH_CONSTANT],
        );

        // Helper `fn_h(p0, ..., p_{n-1}) -> u32`:
        emit_inst(
            &mut w,
            OP_FUNCTION,
            &[ty_u32, fn_h, FUNC_CONTROL_DONT_INLINE, ty_fn_h],
        );
        let mut next_id = 30u32;
        let mut param_ids = Vec::with_capacity(n_params);
        for _ in 0..n_params {
            let pid = next_id;
            next_id += 1;
            emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_u64, pid]);
            param_ids.push(pid);
        }
        let h_lbl = next_id;
        next_id += 1;
        emit_inst(&mut w, OP_LABEL, &[h_lbl]);
        let mut acc = param_ids[0];
        for &pid in &param_ids[1..] {
            let sum = next_id;
            next_id += 1;
            emit_inst(&mut w, OP_I_ADD, &[ty_u64, sum, acc, pid]);
            acc = sum;
        }
        let h_ptr = next_id;
        let h_val = next_id + 1;
        next_id += 2;
        emit_inst(&mut w, OP_CONVERT_U_TO_PTR, &[ptr_psb_u32, h_ptr, acc]);
        emit_inst(&mut w, OP_LOAD, &[ty_u32, h_val, h_ptr, 2, 4]);
        emit_inst(&mut w, OP_RETURN_VALUE, &[h_val]);
        emit_inst(&mut w, OP_FUNCTION_END, &[]);

        // `main`:
        emit_inst(&mut w, OP_FUNCTION, &[ty_void, fn_main, 0, ty_fn_void]);
        let m_lbl = next_id;
        let pc_ptr = next_id + 1;
        let pc_v4 = next_id + 2;
        let lo32 = next_id + 3;
        let hi32 = next_id + 4;
        let lo64 = next_id + 5;
        let hi64 = next_id + 6;
        let hi_sh = next_id + 7;
        let root_bda = next_id + 8;
        let res = next_id + 9;
        let out_ptr = next_id + 10;
        emit_inst(&mut w, OP_LABEL, &[m_lbl]);
        emit_inst(
            &mut w,
            OP_ACCESS_CHAIN,
            &[ptr_pc_v4u32, pc_ptr, var_pc, c0_u32],
        );
        emit_inst(&mut w, OP_LOAD, &[ty_v4u32, pc_v4, pc_ptr]);
        emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, lo32, pc_v4, 0]);
        emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, hi32, pc_v4, 1]);
        emit_inst(&mut w, OP_U_CONVERT, &[ty_u64, lo64, lo32]);
        emit_inst(&mut w, OP_U_CONVERT, &[ty_u64, hi64, hi32]);
        emit_inst(
            &mut w,
            OP_SHIFT_LEFT_LOGICAL,
            &[ty_u64, hi_sh, hi64, c32_u32],
        );
        emit_inst(&mut w, OP_BITWISE_OR, &[ty_u64, root_bda, lo64, hi_sh]);
        let mut call_ops = vec![ty_u32, res, fn_h];
        for _ in 0..n_params - 1 {
            call_ops.push(c0_u64);
        }
        call_ops.push(if last_arg_rooted {
            root_bda
        } else {
            c_unrooted_u64
        });
        emit_inst(&mut w, OP_FUNCTION_CALL, &call_ops);
        emit_inst(
            &mut w,
            OP_CONVERT_U_TO_PTR,
            &[ptr_psb_u32, out_ptr, root_bda],
        );
        emit_inst(&mut w, OP_STORE, &[out_ptr, res, 2, 4]);
        emit_inst(&mut w, OP_RETURN, &[]);
        emit_inst(&mut w, OP_FUNCTION_END, &[]);
        w
    }

    let params = [RootParamMeta::Uav {
        shader_register: 0,
        register_space: 0,
    }];

    // 1. 5-param helper (`> MAX_DNF_CLAUSES = 4`) called with `(0, 0, 0, 0, root_bda)`:
    //    `p4` is truncated from the DNF formula -> `overflow = true`. MUST fail closed!
    let overflow_rooted = build_sum_params_module(5, true);
    validate_spirv_if_available("clauseset_overflow_5param_rooted", &overflow_rooted);
    assert_eq!(
        rewrite_fssm_compute_va_table(&overflow_rooted, &params),
        FssmVaRewriteOutcome::LeftUnrewritten,
        "5-clause DNF overflow with rooted 5th param MUST fail closed (never mis-translate host BDA)"
    );

    // 2. 5-param helper called with `(0, 0, 0, 0, unrooted)` -> `overflow = true` -> MUST fail closed!
    let overflow_unrooted = build_sum_params_module(5, false);
    validate_spirv_if_available("clauseset_overflow_5param_unrooted", &overflow_unrooted);
    assert_eq!(
        rewrite_fssm_compute_va_table(&overflow_unrooted, &params),
        FssmVaRewriteOutcome::LeftUnrewritten,
        "5-clause DNF overflow with unrooted 5th param MUST fail closed"
    );

    // 3. Control: 4-param helper (`== MAX_DNF_CLAUSES = 4`, NO overflow):
    //    - rooted 4th param -> `NoOp`
    //    - unrooted 4th param -> `Rewritten` + `spirv-val` clean!
    let exact4_rooted = build_sum_params_module(4, true);
    validate_spirv_if_available("clauseset_exact4_rooted", &exact4_rooted);
    assert_eq!(
        rewrite_fssm_compute_va_table(&exact4_rooted, &params),
        FssmVaRewriteOutcome::NoOp,
        "4-clause DNF without overflow with rooted 4th param must stay NoOp"
    );

    let exact4_unrooted = build_sum_params_module(4, false);
    validate_spirv_if_available("clauseset_exact4_unrooted", &exact4_unrooted);
    match rewrite_fssm_compute_va_table(&exact4_unrooted, &params) {
        FssmVaRewriteOutcome::Rewritten { words, .. } => {
            validate_spirv_if_available("clauseset_exact4_unrooted_rewritten", &words);
            let meta = parse_compute_spirv_meta_with_roots(&words, Some(&params));
            assert!(!meta.uses_unrooted_bda && meta.uses_va_translated_bda);
        }
        other => panic!(
            "4-clause DNF without overflow with unrooted 4th param must rewrite, got {other:?}"
        ),
    }
}

#[test]
fn bvh64_fssm_telemetry_counters_at_wave32_and_wave64_with_va_rewrite() {
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    let telem_opts = ShaderCompileOptions {
        bvh_telemetry: true,
        ..ShaderCompileOptions::default()
    };

    // Wave32: default-off SPIR-V must be byte-identical across repeated compiles and distinct from
    // telemetry-on SPIR-V.
    let isa_w32 = build_bvh64_fssm_isa();
    let (dxbc_w32, dxil_w32) = build_fssm_compute_dxbc(&isa_w32, 1, 4, &[(0, 4, 0, 0)]);
    let container_w32 = parse_dxbc_container(&dxbc_w32).expect("parse w32 dxbc");
    let off_a = compile_nobc_fssm_to_spirv_with_options_meta(
        &container_w32,
        &dxil_w32,
        ShaderStage::Compute,
        Some(&rs),
        ShaderCompileOptions::default(),
    )
    .expect("w32 off a");
    let off_b = compile_nobc_fssm_to_spirv_with_options_meta(
        &container_w32,
        &dxil_w32,
        ShaderStage::Compute,
        Some(&rs),
        ShaderCompileOptions::default(),
    )
    .expect("w32 off b");
    assert_eq!(
        off_a.words, off_b.words,
        "default-off SPIR-V must be byte-identical"
    );
    let off_meta = parse_compute_spirv_meta_with_roots(&off_a.words, Some(&rs.parameters));
    assert_eq!(off_meta.bvh_telemetry_root_param, None);

    let on_w32 = compile_nobc_fssm_to_spirv_with_options_meta(
        &container_w32,
        &dxil_w32,
        ShaderStage::Compute,
        Some(&rs),
        telem_opts,
    )
    .expect("w32 telemetry on");
    validate_spirv_if_available("bvh64_w32_telemetry_va_rewritten", &on_w32.words);
    assert_ne!(on_w32.words, off_a.words);
    let w32_meta = parse_compute_spirv_meta_with_roots(&on_w32.words, Some(&rs.parameters));
    assert!(!w32_meta.uses_unrooted_bda);
    assert!(!w32_meta.uses_unguarded_psb_bitcast);
    assert!(w32_meta.uses_va_translated_bda);
    assert!(w32_meta.uses_bvh_software_traversal);
    assert_eq!(w32_meta.va_table_root_param, Some(1));
    assert_eq!(w32_meta.bvh_telemetry_root_param, Some(2));

    // Wave64: trigger real Wave64 mask lowering (`required_subgroup_size == Some(64)`).
    let mut isa_w64 = vec![
        0x7D88_0084u32, // v_cmp_gt_u32 vcc, 4, v0
        0xBE88_246Au32, // s_and_saveexec_b64 s[8:9], vcc
        0x8A8A_6A08u32, // s_andn2_b64 s[10:11], s[8:9], vcc
        0xBF85_0001u32, // s_cbranch_scc1 +1
        0x7E02_0281u32, // v_mov_b32 v1, 1
        0xBEFE_0408u32, // s_mov_b64 exec, s[8:9]
    ];
    isa_w64.extend_from_slice(&build_bvh64_fssm_isa());
    let (dxbc_w64, dxil_w64) = build_fssm_compute_dxbc(&isa_w64, 64, 4, &[(0, 4, 0, 0)]);
    let container_w64 = parse_dxbc_container(&dxbc_w64).expect("parse w64 dxbc");
    let on_w64 = compile_nobc_fssm_to_spirv_with_options_meta(
        &container_w64,
        &dxil_w64,
        ShaderStage::Compute,
        Some(&rs),
        telem_opts,
    )
    .expect("w64 telemetry on");
    assert_eq!(on_w64.required_subgroup_size, Some(64));
    validate_spirv_if_available("bvh64_w64_telemetry_va_rewritten", &on_w64.words);
    let w64_meta = parse_compute_spirv_meta_with_roots(&on_w64.words, Some(&rs.parameters));
    assert!(!w64_meta.uses_unrooted_bda);
    assert!(!w64_meta.uses_unguarded_psb_bitcast);
    assert!(w64_meta.uses_va_translated_bda);
    assert!(w64_meta.uses_bvh_software_traversal);
    assert_eq!(w64_meta.va_table_root_param, Some(1));
    assert_eq!(w64_meta.bvh_telemetry_root_param, Some(2));
}

#[test]
fn fssm_va_rewrite_fva_telemetry_zero_overhead_and_tamper_matrix() {
    use nyxia_d3d12::pipeline::rewrite_fssm_compute_va_table_with_telemetry;

    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };

    // 1. Non-BVH unrooted FSSM compute shader (models a VA BVH builder): loads a guest VA from
    //    rooted UAV s[0:3], reads + writes via unrooted global_load/global_store.
    let mut builder_isa = Vec::new();
    builder_isa.push(0x7E02_0280); // v_mov_b32 v1, 0
    builder_isa.extend_from_slice(&enc_mubuf_load(2, 1, 0, 0)); // guest VA lo
    builder_isa.extend_from_slice(&enc_mubuf_load(3, 1, 0, 4)); // guest VA hi
    builder_isa.extend_from_slice(&enc_global_load_dword(4, 2, 0));
    builder_isa.extend_from_slice(&enc_global_store_dword(2, 4, 4));
    builder_isa.push(S_ENDPGM);

    let (dxbc, dxil) = build_fssm_compute_dxbc(&builder_isa, 1, 4, &[(0, 4, 0, 0)]);
    let container = parse_dxbc_container(&dxbc).expect("parse builder dxbc");

    // Telemetry OFF must emit ZERO extra words and be byte-identical to `rewrite_fssm_compute_va_table`.
    let off = compile_nobc_fssm_to_spirv_with_options_meta(
        &container,
        &dxil,
        ShaderStage::Compute,
        Some(&rs),
        ShaderCompileOptions::default(),
    )
    .expect("compile builder telemetry off");
    validate_spirv_if_available("fva_builder_telem_off", &off.words);
    let off_meta = parse_compute_spirv_meta_with_roots(&off.words, Some(&rs.parameters));
    assert!(!off_meta.uses_unrooted_bda);
    assert!(!off_meta.uses_unguarded_psb_bitcast);
    assert!(off_meta.uses_va_translated_bda);
    assert!(!off_meta.uses_bvh_software_traversal);
    assert_eq!(off_meta.va_table_root_param, Some(1));
    assert_eq!(off_meta.bvh_telemetry_root_param, None);

    // Confirm raw `rewrite_fssm_compute_va_table` and `..._with_telemetry(..., false)` are
    // byte-identical on raw `gfx10-spv` output.
    {
        let root_uav = RootBlock::layout(&[RootShape::Descriptor], false).expect("root");
        let bindings_uav = [
            (0u8, SgprBinding::Descriptor { field: 0, dword: 0 }),
            (1u8, SgprBinding::Descriptor { field: 0, dword: 1 }),
            (2u8, SgprBinding::Descriptor { field: 0, dword: 2 }),
            (3u8, SgprBinding::Descriptor { field: 0, dword: 3 }),
        ];
        let prog = ir::build(&words_to_bytes(&builder_isa), false, 256).expect("ir::build");
        let raw = emit_compute_root_with(
            &prog,
            &Io {
                inputs: Vec::new(),
                interps: Vec::new(),
                exports: Vec::new(),
                initialized_sgprs: None,
            },
            &root_uav,
            &bindings_uav,
            [1, 1, 1],
            0,
            EmitOptions::default(),
        )
        .expect("raw emit");
        assert_eq!(
            rewrite_fssm_compute_va_table(&raw.words, &rs.parameters),
            rewrite_fssm_compute_va_table_with_telemetry(&raw.words, &rs.parameters, false),
            "telemetry=false must be strictly byte-identical to rewrite_fssm_compute_va_table"
        );
    }

    // Telemetry ON: non-BVH FSSM compute shader gets guarded `F_va` telemetry increments at
    // {64, 68, 72}, passes `spirv-val`, and passes `parse_compute_spirv_meta_with_roots` cleanly!
    let on = compile_nobc_fssm_to_spirv_with_options_meta(
        &container,
        &dxil,
        ShaderStage::Compute,
        Some(&rs),
        ShaderCompileOptions {
            bvh_telemetry: true,
            ..ShaderCompileOptions::default()
        },
    )
    .expect("compile builder telemetry on");
    validate_spirv_if_available("fva_builder_telem_on", &on.words);
    assert_ne!(on.words, off.words);
    let on_meta = parse_compute_spirv_meta_with_roots(&on.words, Some(&rs.parameters));
    assert!(!on_meta.uses_unrooted_bda, "{on_meta:?}");
    assert!(!on_meta.uses_unguarded_psb_bitcast, "{on_meta:?}");
    assert!(on_meta.uses_va_translated_bda, "{on_meta:?}");
    assert!(!on_meta.uses_bvh_software_traversal, "{on_meta:?}");
    assert_eq!(on_meta.va_table_root_param, Some(1), "{on_meta:?}");
    assert_eq!(on_meta.bvh_telemetry_root_param, Some(2), "{on_meta:?}");

    // Locate the `u64` constant instructions for `{64, 68, 72}` emitted for `F_va` telemetry,
    // and prove tampering ANY of them to out-of-range `{60, 76, 80}` fails closed!
    let mut u64_ty = 0u32;
    let mut const64_pos = None;
    let mut const68_pos = None;
    let mut const72_pos = None;
    let mut pos = 5usize;
    while pos < on.words.len() {
        let wc = (on.words[pos] >> 16) as usize;
        let op = on.words[pos] & 0xFFFF;
        let ops = &on.words[pos + 1..pos + wc];
        if op == OP_TYPE_INT && ops.len() == 3 && ops[1] == 64 && ops[2] == 0 {
            u64_ty = ops[0];
        } else if op == OP_CONSTANT && ops.len() == 4 && ops[0] == u64_ty && ops[3] == 0 {
            match ops[2] {
                64 => const64_pos = Some(pos + 3),
                68 => const68_pos = Some(pos + 3),
                72 => const72_pos = Some(pos + 3),
                _ => {}
            }
        } else if op == OP_FUNCTION {
            break;
        }
        pos += wc;
    }
    let pos64 = const64_pos.expect("F_va telemetry u64 constant 64");
    let pos68 = const68_pos.expect("F_va telemetry u64 constant 68");
    let pos72 = const72_pos.expect("F_va telemetry u64 constant 72");

    for (label, idx, bad_off) in [
        ("fva_off_60", pos64, 60u32),
        ("fva_off_84", pos68, 84u32),
        ("fva_off_80", pos72, 80u32),
    ] {
        let mut tampered = on.words.clone();
        tampered[idx] = bad_off;
        validate_spirv_if_available(label, &tampered);
        let m = parse_compute_spirv_meta_with_roots(&tampered, Some(&rs.parameters));
        assert!(
            m.bvh_telemetry_root_param.is_none() && m.uses_unrooted_bda,
            "{label}: tampering F_va telemetry offset to {bad_off} must fail closed: {m:?}"
        );
    }
}

/// A VA builder with a plain load, a store, an atomic add and a compare-and-swap, all unrooted.
fn unrooted_builder_isa() -> Vec<u32> {
    let mut isa = Vec::new();
    isa.push(0x7E02_0280); // v_mov_b32 v1, 0
    isa.extend_from_slice(&enc_mubuf_load(2, 1, 0, 0));
    isa.extend_from_slice(&enc_mubuf_load(3, 1, 0, 4));
    isa.extend_from_slice(&enc_global_load_dword(4, 2, 0));
    isa.extend_from_slice(&enc_global_store_dword(2, 4, 4));
    isa.extend_from_slice(&enc_global_atomic_add(5, 2, 4));
    isa.push(0x7E10_0280); // v_mov_b32 v8, 0
    isa.push(0x7E12_0280); // v_mov_b32 v9, 0
    isa.extend_from_slice(&enc_global_atomic_cmpswap(6, 2, 8));
    isa.push(S_ENDPGM);
    isa
}

/// Digests of the VA rewrite's output with telemetry off. A change here means shaders compiled
/// without telemetry are no longer what they were: miss samples add nothing to them. The fixtures
/// that Gantry emits also move with the pin.
#[test]
fn fssm_telemetry_off_spirv_is_unchanged_by_miss_samples() {
    let digest = |words: &[u32]| blake3::hash(&words_to_bytes(words)).to_hex().to_string();
    let rewritten = |words: &[u32], params: &[RootParamMeta]| match rewrite_fssm_compute_va_table(
        words, params,
    ) {
        FssmVaRewriteOutcome::Rewritten { words, .. } => words,
        other => panic!("expected a rewrite, got {other:?}"),
    };
    let mut got: Vec<(&str, String)> = Vec::new();
    for (name, sampler, chain) in [
        ("synthetic", false, false),
        ("synthetic_sampler_chain", true, true),
        ("synthetic_chain", false, true),
    ] {
        let (words, params) = build_synthetic_psb_module(sampler, chain, false);
        got.push((name, digest(&rewritten(&words, &params))));
    }
    let (raw, rs) = mixed_rooted_and_unrooted_module();
    got.push(("split_clone", digest(&rewritten(&raw, &rs.parameters))));

    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    for (name, isa) in [
        ("builder", unrooted_builder_isa()),
        ("bvh64", build_bvh64_fssm_isa()),
    ] {
        let (dxbc, dxil) = build_fssm_compute_dxbc(&isa, 1, 4, &[(0, 4, 0, 0)]);
        let container = parse_dxbc_container(&dxbc).expect("parse");
        let compiled = compile_nobc_fssm_to_spirv_with_meta(
            &container,
            &dxil,
            ShaderStage::Compute,
            Some(&rs),
        )
        .expect("compile");
        got.push((name, digest(&compiled.words)));
    }

    let want = [
        (
            "synthetic",
            "67f42d0caec90a7f8de703fb7a7c21708772a247bc0168af144fc39f37a9778f",
        ),
        (
            "synthetic_sampler_chain",
            "7d4b054e38b53a99d84103f281ee579f563346ae87ed5b03cc59162783b3cebe",
        ),
        (
            "synthetic_chain",
            "0756cfcaaa73586a295307b4740ad34a0be978132fabe33076c8a7200cab52c1",
        ),
        (
            "split_clone",
            "cff427f65526aebf07cb7fb3447a308ae236082d83392771c69482e4f636f2d7",
        ),
        (
            "builder",
            "75d2fec6f76bbd07984e4890a16fbe67767aa9f47f8dc89372f1ac2de0e162ce",
        ),
        (
            "bvh64",
            "beb0e6a227ef25e473e63b187e6b4d5fbc64cf28d443e1a61614bd4a0e43fb35",
        ),
    ];
    let got: Vec<(&str, &str)> = got.iter().map(|(n, d)| (*n, d.as_str())).collect();
    assert_eq!(got, want);
}

/// Every `OpFunctionCall` of the translate helper in a telemetry module carries its site constant,
/// numbered from one in module order, and the miss sample writer carries the shader tag.
#[test]
fn fssm_miss_samples_carry_the_shader_tag_and_numbered_call_sites() {
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    let on = ShaderCompileOptions {
        bvh_telemetry: true,
        ..ShaderCompileOptions::default()
    };
    for (name, isa, min_sites) in [
        // The atomic add goes through a `gfx10-spv` helper shaped like a counter helper.
        ("builder", unrooted_builder_isa(), 4),
        ("bvh64", build_bvh64_fssm_isa(), 1),
    ] {
        let (dxbc, _) = build_fssm_compute_dxbc(&isa, 1, 4, &[(0, 4, 0, 0)]);
        let tag_of = blake3::hash(&dxbc);
        let tag = u32::from_be_bytes(tag_of.as_bytes()[..4].try_into().expect("four bytes"));
        let module = nyxia_d3d12::dxbc::compile_dxbc_to_spirv_with_root_options_meta(
            &dxbc,
            ShaderStage::Compute,
            Some(&rs),
            on,
        )
        .expect("telemetry compile")
        .words;
        validate_spirv_if_available(name, &module);
        let meta = parse_compute_spirv_meta_with_roots(&module, Some(&rs.parameters));
        assert!(!meta.uses_unrooted_bda, "{name}: {meta:?}");
        assert!(!meta.uses_unguarded_psb_bitcast, "{name}: {meta:?}");
        assert!(meta.uses_va_translated_bda, "{name}: {meta:?}");
        assert!(meta.bvh_telemetry_root_param.is_some(), "{name}: {meta:?}");

        let insts = instructions(&module);
        let constants: std::collections::HashMap<u32, u32> = insts
            .iter()
            .filter(|(op, ops)| *op == OP_CONSTANT && ops.len() == 3)
            .map(|(_, ops)| (ops[1], ops[2]))
            .collect();
        assert!(constants.values().any(|&v| v == tag), "{name}: shader tag");
        // The translate helper is the one function taking `(uvec2, u32, bool, u32)` whose last
        // argument is a constant: the miss helper also takes four.
        let calls: Vec<&[u32]> = insts
            .iter()
            .filter(|(op, ops)| *op == OP_FUNCTION_CALL && ops.len() == 7)
            .filter(|(_, ops)| constants.contains_key(&ops[6]))
            .map(|(_, ops)| ops.as_slice())
            .collect();
        let helper = calls.first().expect("a site-numbered call")[2];
        let sites: Vec<u32> = calls
            .iter()
            .filter(|ops| ops[2] == helper)
            .map(|ops| constants[&ops[6]])
            .collect();
        assert!(sites.len() >= min_sites, "{name}: {sites:?}");
        let count = u32::try_from(sites.len()).expect("site count");
        assert_eq!(sites, (1..=count).collect::<Vec<_>>(), "{name}");
        assert!(
            !insts
                .iter()
                .any(|(op, ops)| *op == OP_FUNCTION_CALL && ops.len() == 6 && ops[2] == helper),
            "{name}: a call without its site"
        );

        // Without telemetry nothing is added to the BVH or builder module.
        let off = nyxia_d3d12::dxbc::compile_dxbc_to_spirv_with_root_options_meta(
            &dxbc,
            ShaderStage::Compute,
            Some(&rs),
            ShaderCompileOptions::default(),
        )
        .expect("default compile")
        .words;
        let off_meta = parse_compute_spirv_meta_with_roots(&off, Some(&rs.parameters));
        assert_eq!(off_meta.bvh_telemetry_root_param, None);
        assert_eq!(
            meta.uses_bvh_software_traversal,
            off_meta.uses_bvh_software_traversal
        );
    }
}

/// `(opcode, operands)` of every instruction in a module.
fn instructions(words: &[u32]) -> Vec<(u32, Vec<u32>)> {
    let mut out = Vec::new();
    let mut pos = 5usize;
    while pos < words.len() {
        let count = (words[pos] >> 16) as usize;
        out.push((words[pos] & 0xFFFF, words[pos + 1..pos + count].to_vec()));
        pos += count;
    }
    out
}

/// The sampled ray's node words are the node's own bytes at the translated address. A recorder
/// whose reads had been translated a second time would read zeros from the miss sentinel instead.
#[test]
fn a_sampled_ray_records_the_node_bytes_at_the_translated_address() {
    use gfx10_spv::spirv::bvh_samples as samples;
    use nyxia_d3d12::cmdlist::va_table::VaTableEntry;
    use std::collections::BTreeMap;

    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    let (dxbc, _) = build_fssm_compute_dxbc(&build_bvh64_fssm_isa(), 1, 4, &[(0, 4, 0, 0)]);
    let words = nyxia_d3d12::dxbc::compile_dxbc_to_spirv_with_root_options_meta(
        &dxbc,
        ShaderStage::Compute,
        Some(&rs),
        ShaderCompileOptions {
            bvh_telemetry: true,
            ..ShaderCompileOptions::default()
        },
    )
    .expect("compile")
    .words;
    validate_spirv_if_available("bvh64_ray_samples", &words);
    let meta = parse_compute_spirv_meta_with_roots(&words, Some(&rs.parameters));
    assert!(meta.uses_va_translated_bda, "rewritten: {meta:?}");
    assert!(meta.uses_bvh_software_traversal, "{meta:?}");
    assert!(!meta.uses_unrooted_bda, "{meta:?}");

    // Guest and host addresses differ, so only one translation finds the node.
    const GUEST: u64 = 0x0000_0009_0000_0000;
    const HOST: u64 = 0x0000_0020_0000_0000;
    const UAV: u64 = 0x0000_0001_0000_0000;
    const TABLE: u64 = 0x0000_0002_0000_0000;
    const ZERO: u64 = 0x0000_0003_0000_0000;
    const SINK: u64 = 0x0000_0003_8000_0000;
    const TELEMETRY: u64 = 0x0000_0004_0000_0000;
    let region = TELEMETRY + u64::from(nyxia_d3d12::rt_control::BVH_RAY_SAMPLE_OFFSET);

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
        flags: 0,
    };
    let entry_words: Vec<u32> = entry
        .to_le_bytes()
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    put(TABLE, &entry_words);
    // A box32 node two granules into the structure: four children and bounds.
    let node: Vec<u32> = (0..32u32).map(|i| 0x4000_0000 + i * 0x0001_0101).collect();
    put(HOST + 2 * 64, &node);
    // The T# (base, size in nodes, type 8), then node pointer, extent, origin, direction and
    // inverse direction, as the shader loads them from its buffer.
    let base_40 = GUEST >> 8;
    put(
        UAV,
        &[base_40 as u32, ((base_40 >> 32) as u32) & 0xFF, 15, 8 << 28],
    );
    let node_pointer = (2u32 << 3) | 5;
    let ray = [
        100.0f32,
        0.5,
        0.25,
        0.0,
        0.0,
        0.0,
        1.0,
        f32::INFINITY,
        f32::INFINITY,
        1.0,
    ];
    let mut ray_words = vec![node_pointer, 0];
    ray_words.extend(ray.map(f32::to_bits));
    put(UAV + 16, &ray_words);
    put(region, &samples::header(1, 16, 1).expect("generation 1"));

    // Root UAV, then the VA table binding, then the telemetry address, at the offsets the module
    // declares for them.
    let push: [u32; 14] = [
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
        TELEMETRY as u32,
        (TELEMETRY >> 32) as u32,
    ];
    let loaded = spirv_interp::run(&words, &push, &mut memory);
    assert!(
        !loaded.iter().any(|&a| (GUEST..GUEST + 0x1000).contains(&a)),
        "no load may use a guest address"
    );

    let bytes: Vec<u8> = (0..u64::from(samples::REGION_BYTES / 4))
        .flat_map(|i| {
            memory
                .get(&(region + 4 * i))
                .copied()
                .unwrap_or(0)
                .to_le_bytes()
        })
        .collect();
    assert_eq!(samples::asked_count(&bytes), Ok(1));
    let rays = samples::decode(&bytes, 1).expect("decode");
    assert_eq!(rays.len(), 1, "{rays:?}");
    assert!(rays[0].torn.is_empty(), "{rays:?}");
    let step = &rays[0].steps[0];
    assert_eq!(step.node_pointer, u64::from(node_pointer));
    assert_eq!(step.base_address(), GUEST);
    assert_eq!(step.guest_address, GUEST + 2 * 64);
    assert_eq!(step.resolved_address, Some(HOST + 2 * 64));
    assert_eq!(
        step.node_words.map(|w| w.to_vec()),
        Some(node[..16].to_vec())
    );

    // With no table entry for the node the translation fails: nothing is read, and the record
    // says so instead of showing an empty node.
    for (i, word) in (0u64..).zip(samples::header(2, 16, 1).expect("generation 2")) {
        memory.insert(region + 4 * i, word);
    }
    let mut unmapped = push;
    unmapped[6] = 0;
    let loaded = spirv_interp::run(&words, &unmapped, &mut memory);
    assert!(
        !loaded
            .iter()
            .any(|&a| (GUEST..GUEST + 0x1000).contains(&a) || (HOST..HOST + 0x1000).contains(&a))
    );
    let bytes: Vec<u8> = (0..u64::from(samples::REGION_BYTES / 4))
        .flat_map(|i| {
            memory
                .get(&(region + 4 * i))
                .copied()
                .unwrap_or(0)
                .to_le_bytes()
        })
        .collect();
    let rays = samples::decode(&bytes, 2).expect("decode");
    let step = &rays[0].steps[0];
    assert_eq!(step.guest_address, GUEST + 2 * 64);
    assert_eq!(step.resolved_address, None);
    assert_eq!(step.node_words, None);
    // The failed translation left a miss sample, and it names the shader as the ray does.
    let samples_at = nyxia_d3d12::rt_control::FVA_TELEMETRY_OFFSET_SAMPLES_BASE;
    let slots = (nyxia_d3d12::rt_control::BVH_TELEMETRY_BUFFER_BYTES - samples_at) / 16;
    let miss_tags: std::collections::BTreeSet<u32> = (0..slots)
        .filter_map(|slot| {
            let at = TELEMETRY + samples_at + 16 * slot + 12;
            memory.get(&at).copied().filter(|&tag| tag != 0)
        })
        .collect();
    assert_ne!(step.shader_tag, 0);
    assert_eq!(miss_tags.into_iter().collect::<Vec<_>>(), [step.shader_tag]);
}

/// A load through one guest VA and a store through another, both from the root UAV.
fn load_here_store_there() -> (Vec<u32>, NyrsRootSignature) {
    let mut isa = Vec::new();
    isa.push(0x7E02_0280); // v_mov_b32 v1, 0
    isa.extend_from_slice(&enc_mubuf_load(2, 1, 0, 0));
    isa.extend_from_slice(&enc_mubuf_load(3, 1, 0, 4));
    isa.extend_from_slice(&enc_mubuf_load(6, 1, 0, 8));
    isa.extend_from_slice(&enc_mubuf_load(7, 1, 0, 12));
    isa.extend_from_slice(&enc_global_load_dword(4, 2, 0));
    isa.extend_from_slice(&enc_global_store_dword(6, 4, 0));
    isa.push(S_ENDPGM);
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    let (dxbc, dxil) = build_fssm_compute_dxbc(&isa, 1, 4, &[(0, 4, 0, 0)]);
    let container = parse_dxbc_container(&dxbc).expect("parse dxbc");
    let words =
        compile_nobc_fssm_to_spirv_with_meta(&container, &dxil, ShaderStage::Compute, Some(&rs))
            .expect("compile")
            .words;
    (words, rs)
}

#[test]
fn translate_helper_records_the_accesses_that_miss() {
    use nyxia_d3d12::cmdlist::va_table::{VA_ENTRY_FLAG_WRITE_PROTECTED, VaTableEntry};
    use spirv_interp::MissRecord;
    use std::collections::BTreeMap;

    let (words, _) = load_here_store_there();
    validate_spirv_if_available("va_miss_record", &words);

    const GUEST: u64 = 0x0000_0009_0000_0000;
    const HOST: u64 = 0x0000_0020_0000_0000;
    const UAV: u64 = 0x0000_0001_0000_0000;
    const TABLE: u64 = 0x0000_0002_0000_0000;
    const ZERO: u64 = 0x0000_0003_0000_0000;
    const SINK: u64 = 0x0000_0003_8000_0000;
    // Unmapped: regions 0x12_3456 (slot 0x56) and 0x9_0001 (slot 1).
    const FAR: u64 = 0x0000_0012_3456_7890;
    const PAST: u64 = GUEST + 0x1_0000;

    let run = |load: u64, store: u64, flags: u64, sink: u64| {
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
        put(
            UAV,
            &[
                load as u32,
                (load >> 32) as u32,
                store as u32,
                (store >> 32) as u32,
            ],
        );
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
            sink as u32,
            (sink >> 32) as u32,
        ];
        spirv_interp::run(&words, &push, &mut memory);
        spirv_interp::miss_record(&memory, sink)
    };
    let untouched = MissRecord::default();
    let read_far = MissRecord {
        reads: 1,
        read_regions: vec![(0x56, 0x12_3456)],
        ..MissRecord::default()
    };
    let write_past = MissRecord {
        writes: 1,
        write_regions: vec![(1, 0x9_0001)],
        ..MissRecord::default()
    };

    assert_eq!(run(GUEST + 0x40, GUEST + 0x80, 0, SINK), untouched, "hit");
    assert_eq!(run(0, 0, 0, SINK), untouched, "null address");
    assert_eq!(run(FAR, GUEST + 0x80, 0, SINK), read_far, "read miss");
    assert_eq!(run(GUEST + 0x40, PAST, 0, SINK), write_past, "write miss");
    assert_eq!(
        run(
            GUEST + 0x40,
            GUEST + 0x80,
            VA_ENTRY_FLAG_WRITE_PROTECTED,
            SINK
        ),
        MissRecord {
            writes: 1,
            write_regions: vec![(0, 0x9_0000)],
            ..MissRecord::default()
        },
        "a write-protected store is a write miss"
    );
    assert_eq!(run(FAR, PAST, 0, 0), untouched, "without a sink");
}

/// The miss helper writes through its argument, so the analysis accepts it only in the exact form
/// the rewrite emits, called by the translate helper with the record past the sink.
#[test]
fn a_tampered_miss_helper_is_refused() {
    const OP_UNDEF: u32 = 1;
    const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
    const OP_ATOMIC_I_ADD: u32 = 234;
    const OP_RETURN: u32 = 253;

    let (words, rs) = load_here_store_there();
    let meta = parse_compute_spirv_meta_with_roots(&words, Some(&rs.parameters));
    assert!(!meta.uses_unrooted_bda, "{meta:?}");
    assert!(meta.uses_va_translated_bda, "{meta:?}");

    // `(offset, opcode, operands)` of every instruction.
    let mut insts = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        insts.push((at, words[at] & 0xFFFF, words[at + 1..at + count].to_vec()));
        at += count;
    }
    // The miss helper is the only function with an atomic, this shader having none of its own.
    let atomic = insts
        .iter()
        .position(|i| i.1 == OP_ATOMIC_I_ADD)
        .expect("atomic");
    let start = insts[..atomic]
        .iter()
        .rposition(|i| i.1 == OP_FUNCTION)
        .expect("function");
    let (miss_fn, miss_ret) = (insts[start].2[1], insts[start].2[0]);
    let params: Vec<(u32, u32)> = insts[start + 1..start + 5]
        .iter()
        .map(|i| (i.2[0], i.2[1]))
        .collect();
    let bound = words[3];

    let mut tampered = Vec::new();

    // Called from `main`, with an address of the caller's own choosing.
    let mut called = words.clone();
    let first_function = insts
        .iter()
        .find(|i| i.1 == OP_FUNCTION)
        .expect("function")
        .0;
    let main_return = insts
        .iter()
        .rfind(|i| i.1 == OP_RETURN)
        .expect("main returns")
        .0;
    let mut call = Vec::new();
    emit_inst(
        &mut call,
        OP_FUNCTION_CALL,
        &[
            miss_ret,
            bound + 3,
            miss_fn,
            bound,
            bound + 1,
            bound + 2,
            bound + 2,
        ],
    );
    called.splice(main_return..main_return, call);
    let mut undefs = Vec::new();
    for (i, &(ty, _)) in (0u32..).zip(&params[..3]) {
        emit_inst(&mut undefs, OP_UNDEF, &[ty, bound + i]);
    }
    called.splice(first_function..first_function, undefs);
    called[3] = bound + 4;
    tampered.push(("called_from_main", called));

    let mut address = words.clone();
    let constant = insts
        .iter()
        .find(|i| {
            i.1 == OP_CONSTANT
                && i.2.len() == 3
                && i.2[2] == nyxia_d3d12::rt_control::VA_MISS_RECORD_OFFSET
        })
        .expect("record offset");
    address[constant.0 + 3] += 4;
    tampered.push(("other_record_address", address));

    let mut unmasked = words.clone();
    let shift = insts[start..]
        .iter()
        .find(|i| i.1 == OP_SHIFT_LEFT_LOGICAL)
        .expect("slot bytes");
    unmasked[shift.0 + 3] = params[1].1;
    tampered.push(("unmasked_slot", unmasked));

    // Called even without a sink: `is_write` in place of the guarded condition.
    let mut unguarded = words.clone();
    let call = insts
        .iter()
        .find(|i| i.1 == OP_FUNCTION_CALL && i.2[2] == miss_fn)
        .expect("miss call");
    unguarded[call.0 + 7] = call.2[5];
    tampered.push(("no_sink_guard", unguarded));

    let mut twice = words.clone();
    let (offset, _, operands) = &insts[atomic];
    let mut second = operands.clone();
    second[1] = bound;
    let mut inst = Vec::new();
    emit_inst(&mut inst, OP_ATOMIC_I_ADD, &second);
    let after = offset + inst.len();
    twice.splice(after..after, inst);
    twice[3] = bound + 1;
    tampered.push(("second_atomic", twice));

    for (label, module) in tampered {
        validate_spirv_if_available(label, &module);
        let meta = parse_compute_spirv_meta_with_roots(&module, Some(&rs.parameters));
        assert!(meta.uses_unrooted_bda, "{label}: {meta:?}");
    }
}
