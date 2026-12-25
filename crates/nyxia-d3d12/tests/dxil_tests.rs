//! Clean-room unit tests for DXIL (SM 6.0+ LLVM 3.7 bitcode) parsing and SPIR-V 1.6 emission.

use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::pipeline::{ShaderStage, TableRange};
use nyxia_d3d12::dxbc::{
    DXBC_MAGIC, compile_dxbc_to_spirv_with_root, compile_dxbc_to_spirv_with_root_meta,
};
use nyxia_d3d12::dxil::{
    DXIL_MAGIC, LLVM_BITCODE_MAGIC, compile_dxil_to_spirv, parse_dxil_bitcode,
    parse_dxil_program_header,
};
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
    out.extend_from_slice(&16u32.to_le_bytes()); // bitcode_offset relative to byte 8
    out.extend_from_slice(&(bitcode.len() as u32).to_le_bytes());
    out.extend_from_slice(bitcode);
    while out.len() % 4 != 0 {
        out.push(0);
    }
    out
}

fn build_sig_chunk(elements: &[(&str, u32, u32, u32, u32, u8)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(elements.len() as u32).to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    let str_base = 8 + elements.len() * 24;
    let mut strings = Vec::new();
    for &(name, sem_idx, sys_val, comp_ty, reg, mask) in elements {
        let name_off = str_base + strings.len();
        strings.extend_from_slice(name.as_bytes());
        strings.push(0);
        out.extend_from_slice(&(name_off as u32).to_le_bytes());
        out.extend_from_slice(&sem_idx.to_le_bytes());
        out.extend_from_slice(&sys_val.to_le_bytes());
        out.extend_from_slice(&comp_ty.to_le_bytes());
        out.extend_from_slice(&reg.to_le_bytes());
        out.push(mask);
        out.push(mask);
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out.extend_from_slice(&strings);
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

fn build_vs_6_0_cbv_dxbc() -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4); // MODULE_BLOCK_ID

    // TYPE_BLOCK_ID_NEW (17)
    // 0: void, 1: i32, 2: f32, 3: i8, 4: i1, 5: handle (opaque),
    // 6: cbuf_ret {f32,f32,f32,f32}, 7: fn void(), 8: fn f32(i32,i32,i32,i8,i32),
    // 9: fn void(i32,i32,i32,i8,f32), 10: fn handle(i32,i8,i32,i32,i1), 11: fn cbuf_ret(i32,handle,i32)
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(3, &[]); // 2: f32
    bw.unabbrev(7, &[8]); // 3: i8
    bw.unabbrev(7, &[1]); // 4: i1
    bw.unabbrev(6, &[]); // 5: opaque (handle)
    bw.unabbrev(18, &[0, 2, 2, 2, 2]); // 6: {f32, f32, f32, f32}
    bw.unabbrev(21, &[0, 0]); // 7: void()
    bw.unabbrev(21, &[0, 2, 1, 1, 1, 3, 1]); // 8: loadInput
    bw.unabbrev(21, &[0, 0, 1, 1, 1, 3, 2]); // 9: storeOutput
    bw.unabbrev(21, &[0, 5, 1, 3, 1, 1, 4]); // 10: createHandle
    bw.unabbrev(21, &[0, 6, 1, 1, 5, 1]); // 11: cbufferLoadLegacy
    bw.end_block();

    // Global functions (val_ids 0..=4)
    bw.unabbrev(8, &[7, 0, 0, 0]); // 0: main (defined)
    bw.unabbrev(8, &[8, 0, 1, 0]); // 1: dx.op.loadInput.f32
    bw.unabbrev(8, &[9, 0, 1, 0]); // 2: dx.op.storeOutput.f32
    bw.unabbrev(8, &[10, 0, 1, 0]); // 3: dx.op.createHandle
    bw.unabbrev(8, &[11, 0, 1, 0]); // 4: dx.op.cbufferLoadLegacy.f32

    // Global constants (val_ids 5..=14)
    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // SETTYPE i32
    bw.unabbrev(4, &[encode_sign_rotated(0)]); // 5: i32 0
    bw.unabbrev(4, &[encode_sign_rotated(1)]); // 6: i32 1
    bw.unabbrev(4, &[encode_sign_rotated(2)]); // 7: i32 2
    bw.unabbrev(4, &[encode_sign_rotated(3)]); // 8: i32 3
    bw.unabbrev(4, &[encode_sign_rotated(4)]); // 9: i32 4 (LOAD_INPUT)
    bw.unabbrev(4, &[encode_sign_rotated(5)]); // 10: i32 5 (STORE_OUTPUT)
    bw.unabbrev(4, &[encode_sign_rotated(57)]); // 11: i32 57 (CREATE_HANDLE)
    bw.unabbrev(4, &[encode_sign_rotated(59)]); // 12: i32 59 (CBUFFER_LOAD_LEGACY)
    bw.unabbrev(1, &[3]); // SETTYPE i8
    bw.unabbrev(4, &[encode_sign_rotated(2)]); // 13: i8 2 (CBV class)
    bw.unabbrev(1, &[4]); // SETTYPE i1
    bw.unabbrev(4, &[encode_sign_rotated(0)]); // 14: i1 0
    bw.end_block();

    // VALUE_SYMTAB_BLOCK_ID (14)
    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.loadInput.f32");
    bw.unabbrev_str(1, &[2], "dx.op.storeOutput.f32");
    bw.unabbrev_str(1, &[3], "dx.op.createHandle");
    bw.unabbrev_str(1, &[4], "dx.op.cbufferLoadLegacy.f32");
    bw.end_block();

    // METADATA_BLOCK_ID (15)
    bw.enter_subblock(15, 4);
    bw.unabbrev_str(1, &[], "cb0"); // md 0
    bw.unabbrev(2, &[1, 5]); // md 1: i32 0
    bw.unabbrev(2, &[1, 6]); // md 2: i32 1
    // md 3: CBV resource entry [range_id=0, null, name="cb0", space=0, reg=0, count=1]
    bw.unabbrev(3, &[2, 0, 1, 2, 2, 3]);
    bw.unabbrev(3, &[4]); // md 4: cbv list [md 3]
    bw.unabbrev(3, &[0, 0, 5, 0]); // md 5: dx.resources root [null, null, md 4, null]
    bw.unabbrev_str(4, &[], "dx.resources");
    bw.unabbrev(10, &[5]);
    bw.end_block();

    // FUNCTION_BLOCK_ID (12) for main (next_val = 15)
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[1]); // DECLAREBLOCKS 1
    let mut nv = 15u64;
    let rel = |target: u64, cur: u64| -> u64 { cur - target };

    // 15: handle = createHandle(58, i8 2, 0, 0, i1 0)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(3, nv),
            rel(11, nv),
            rel(13, nv),
            rel(5, nv),
            rel(5, nv),
            rel(14, nv),
        ],
    );
    nv += 1;
    // 16: cb = cbufferLoadLegacy(59, handle, 0)
    bw.unabbrev(
        34,
        &[0, 0, rel(4, nv), rel(12, nv), rel(15, nv), rel(5, nv)],
    );
    nv += 1;
    // 17: dx_off = extractvalue cb, 0
    bw.unabbrev(26, &[rel(16, nv), 0]);
    nv += 1;
    // 18..21: pos.xyzw = loadInput(4, 0, 0, 0..3, 0)
    for col in [5u64, 6, 7, 8] {
        bw.unabbrev(
            34,
            &[
                0,
                0,
                rel(1, nv),
                rel(9, nv),
                rel(5, nv),
                rel(5, nv),
                rel(col, nv),
                rel(5, nv),
            ],
        );
        nv += 1;
    }
    // 22: pos_x_shifted = fadd pos.x (18), dx_off (17)
    bw.unabbrev(2, &[rel(18, nv), rel(17, nv), 0]);
    nv += 1;
    // storeOutput(5, 0, 0, 0, pos_x_shifted)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(2, nv),
            rel(10, nv),
            rel(5, nv),
            rel(5, nv),
            rel(5, nv),
            rel(22, nv),
        ],
    );
    // storeOutput(5, 0, 0, 1..3, pos.yzw)
    for (col, src) in [(6u64, 19u64), (7, 20), (8, 21)] {
        bw.unabbrev(
            34,
            &[
                0,
                0,
                rel(2, nv),
                rel(10, nv),
                rel(5, nv),
                rel(5, nv),
                rel(col, nv),
                rel(src, nv),
            ],
        );
    }
    // 23..26: color.xyzw = loadInput(4, 1, 0, 0..3, 0)
    for col in [5u64, 6, 7, 8] {
        bw.unabbrev(
            34,
            &[
                0,
                0,
                rel(1, nv),
                rel(9, nv),
                rel(6, nv),
                rel(5, nv),
                rel(col, nv),
                rel(5, nv),
            ],
        );
        nv += 1;
    }
    for (col, src) in [(5u64, 23u64), (6, 24), (7, 25), (8, 26)] {
        bw.unabbrev(
            34,
            &[
                0,
                0,
                rel(2, nv),
                rel(10, nv),
                rel(6, nv),
                rel(5, nv),
                rel(col, nv),
                rel(src, nv),
            ],
        );
    }
    bw.unabbrev(10, &[]); // RET
    bw.end_block();
    bw.end_block(); // MODULE_BLOCK

    let dxil = build_dxil_chunk(1, 6, 0, &bw.finish());
    let isgn = build_sig_chunk(&[("POSITION", 0, 0, 3, 0, 0xF), ("COLOR", 0, 0, 3, 1, 0xF)]);
    let osgn = build_sig_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF), ("COLOR", 0, 0, 3, 1, 0xF)]);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"DXIL", &dxil)])
}

fn build_ps_6_0_dxbc() -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4);
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(3, &[]); // 2: f32
    bw.unabbrev(7, &[8]); // 3: i8
    bw.unabbrev(21, &[0, 0]); // 4: void()
    bw.unabbrev(21, &[0, 2, 1, 1, 1, 3, 1]); // 5: loadInput
    bw.unabbrev(21, &[0, 0, 1, 1, 1, 3, 2]); // 6: storeOutput
    bw.end_block();

    bw.unabbrev(8, &[4, 0, 0, 0]); // 0: main
    bw.unabbrev(8, &[5, 0, 1, 0]); // 1: dx.op.loadInput.f32
    bw.unabbrev(8, &[6, 0, 1, 0]); // 2: dx.op.storeOutput.f32

    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // i32
    bw.unabbrev(4, &[encode_sign_rotated(0)]); // 3: 0
    bw.unabbrev(4, &[encode_sign_rotated(1)]); // 4: 1
    bw.unabbrev(4, &[encode_sign_rotated(2)]); // 5: 2
    bw.unabbrev(4, &[encode_sign_rotated(3)]); // 6: 3
    bw.unabbrev(4, &[encode_sign_rotated(4)]); // 7: 4 (LOAD_INPUT)
    bw.unabbrev(4, &[encode_sign_rotated(5)]); // 8: 5 (STORE_OUTPUT)
    bw.end_block();

    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.loadInput.f32");
    bw.unabbrev_str(1, &[2], "dx.op.storeOutput.f32");
    bw.end_block();

    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[1]);
    let mut nv = 9u64;
    let rel = |target: u64, cur: u64| -> u64 { cur - target };
    for col in [3u64, 4, 5, 6] {
        bw.unabbrev(
            34,
            &[
                0,
                0,
                rel(1, nv),
                rel(7, nv),
                rel(4, nv),
                rel(3, nv),
                rel(col, nv),
                rel(3, nv),
            ],
        );
        nv += 1;
    }
    for (col, src) in [(3u64, 9u64), (4, 10), (5, 11), (6, 12)] {
        bw.unabbrev(
            34,
            &[
                0,
                0,
                rel(2, nv),
                rel(8, nv),
                rel(3, nv),
                rel(3, nv),
                rel(col, nv),
                rel(src, nv),
            ],
        );
    }
    bw.unabbrev(10, &[]);
    bw.end_block();
    bw.end_block();

    let dxil = build_dxil_chunk(0, 6, 0, &bw.finish());
    let isgn = build_sig_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF), ("COLOR", 0, 0, 3, 1, 0xF)]);
    let osgn = build_sig_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"DXIL", &dxil)])
}

fn build_cs_6_0_uav_dxbc() -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4);

    // Types: 0:void, 1:i32, 2:f32, 3:i8, 4:i1, 5:handle
    // 6: void(), 7: i32(i32,i32) threadId, 8: handle(i32,i8,i32,i32,i1) createHandle,
    // 9: void(i32,handle,i32,i32,i32,i32,i32,i32,i8,i32) rawBufferStore.i32,
    // 10: f32(i32,f32) unary.f32, 11: f32(i32,f32,f32) binary.f32,
    // 12: f32(i32,f32,f32,f32) tertiary.f32, 13: f32(i32,f32,f32,f32,f32) dot2.f32
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(3, &[]); // 2: f32
    bw.unabbrev(7, &[8]); // 3: i8
    bw.unabbrev(7, &[1]); // 4: i1
    bw.unabbrev(6, &[]); // 5: handle
    bw.unabbrev(21, &[0, 0]); // 6: void()
    bw.unabbrev(21, &[0, 1, 1, 1]); // 7: threadId
    bw.unabbrev(21, &[0, 5, 1, 3, 1, 1, 4]); // 8: createHandle
    bw.unabbrev(21, &[0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 3, 1]); // 9: rawBufferStore.i32
    bw.unabbrev(21, &[0, 2, 1, 2]); // 10: unary.f32
    bw.unabbrev(21, &[0, 2, 1, 2, 2]); // 11: binary.f32
    bw.unabbrev(21, &[0, 2, 1, 2, 2, 2]); // 12: tertiary.f32
    bw.unabbrev(21, &[0, 2, 1, 2, 2, 2, 2]); // 13: dot2.f32
    bw.end_block();

    bw.unabbrev(8, &[6, 0, 0, 0]); // 0: main
    bw.unabbrev(8, &[7, 0, 1, 0]); // 1: dx.op.threadId.i32
    bw.unabbrev(8, &[8, 0, 1, 0]); // 2: dx.op.createHandle
    bw.unabbrev(8, &[9, 0, 1, 0]); // 3: dx.op.rawBufferStore.i32
    bw.unabbrev(8, &[10, 0, 1, 0]); // 4: dx.op.unary.f32
    bw.unabbrev(8, &[11, 0, 1, 0]); // 5: dx.op.binary.f32
    bw.unabbrev(8, &[12, 0, 1, 0]); // 6: dx.op.tertiary.f32
    bw.unabbrev(8, &[13, 0, 1, 0]); // 7: dx.op.dot2.f32

    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // i32
    bw.unabbrev(4, &[encode_sign_rotated(0)]); // 8: 0
    bw.unabbrev(4, &[encode_sign_rotated(1)]); // 9: 1
    bw.unabbrev(4, &[encode_sign_rotated(4)]); // 10: 4
    bw.unabbrev(4, &[encode_sign_rotated(6)]); // 11: 6 (FAbs)
    bw.unabbrev(4, &[encode_sign_rotated(35)]); // 12: 35 (FMax)
    bw.unabbrev(4, &[encode_sign_rotated(46)]); // 13: 46 (FMad)
    bw.unabbrev(4, &[encode_sign_rotated(54)]); // 14: 54 (Dot2)
    bw.unabbrev(4, &[encode_sign_rotated(57)]); // 15: 57 (CREATE_HANDLE)
    bw.unabbrev(4, &[encode_sign_rotated(93)]); // 16: 93 (THREAD_ID)
    bw.unabbrev(4, &[encode_sign_rotated(140)]); // 17: 140 (RAW_BUFFER_STORE)
    bw.unabbrev(4, &[encode_sign_rotated(64)]); // 18: 64 (threadgroup x)
    bw.unabbrev(1, &[3]); // i8
    bw.unabbrev(4, &[encode_sign_rotated(1)]); // 19: i8 1 (UAV class / mask=1)
    bw.unabbrev(1, &[4]); // i1
    bw.unabbrev(4, &[encode_sign_rotated(0)]); // 20: i1 0
    bw.unabbrev(1, &[2]); // f32
    bw.unabbrev(6, &[u64::from(2.0f32.to_bits())]); // 21: f32 2.0
    bw.end_block();

    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.threadId.i32");
    bw.unabbrev_str(1, &[2], "dx.op.createHandle");
    bw.unabbrev_str(1, &[3], "dx.op.rawBufferStore.i32");
    bw.unabbrev_str(1, &[4], "dx.op.unary.f32");
    bw.unabbrev_str(1, &[5], "dx.op.binary.f32");
    bw.unabbrev_str(1, &[6], "dx.op.tertiary.f32");
    bw.unabbrev_str(1, &[7], "dx.op.dot2.f32");
    bw.end_block();

    // METADATA_BLOCK_ID (15)
    bw.enter_subblock(15, 4);
    bw.unabbrev_str(1, &[], "out_buf"); // md 0
    bw.unabbrev(2, &[1, 8]); // md 1: i32 0
    bw.unabbrev(2, &[1, 9]); // md 2: i32 1
    bw.unabbrev(2, &[1, 10]); // md 3: i32 4 (numThreads tag)
    bw.unabbrev(2, &[1, 18]); // md 4: i32 64
    // md 5: UAV entry [range_id=0, null, "out_buf", space=0, reg=0, count=1]
    bw.unabbrev(3, &[2, 0, 1, 2, 2, 3]);
    bw.unabbrev(3, &[6]); // md 6: uav list [md 5]
    bw.unabbrev(3, &[0, 7, 0, 0]); // md 7: dx.resources [null, md 6, null, null]
    bw.unabbrev(3, &[5, 3, 3]); // md 8: [64, 1, 1]
    bw.unabbrev(3, &[4, 9]); // md 9: props [tag=4, md 8]
    bw.unabbrev(3, &[0, 0, 0, 0, 10]); // md 10: entryPoint [null, null, null, null, md 9]
    bw.unabbrev_str(4, &[], "dx.resources");
    bw.unabbrev(10, &[7]);
    bw.unabbrev_str(4, &[], "dx.entryPoints");
    bw.unabbrev(10, &[10]);
    bw.end_block();

    // FUNCTION_BLOCK_ID (12), next_val = 22
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[1]);
    let mut nv = 22u64;
    let rel = |target: u64, cur: u64| -> u64 { cur - target };

    // 22: tid = threadId(93, 0)
    bw.unabbrev(34, &[0, 0, rel(1, nv), rel(16, nv), rel(8, nv)]);
    nv += 1;
    // 23: byte_off = shl tid, 2 (using mul by 4: BINOP MUL=2)
    bw.unabbrev(2, &[rel(22, nv), rel(10, nv), 2]);
    nv += 1;
    // 24: f_tid = uitofp tid -> f32 (CAST 5)
    bw.unabbrev(3, &[rel(22, nv), 2, 5]);
    nv += 1;
    // 25: fabs = unary(6, f_tid)
    bw.unabbrev(34, &[0, 0, rel(4, nv), rel(11, nv), rel(24, nv)]);
    nv += 1;
    // 26: fmax = binary(35, fabs, 2.0)
    bw.unabbrev(
        34,
        &[0, 0, rel(5, nv), rel(12, nv), rel(25, nv), rel(21, nv)],
    );
    nv += 1;
    // 27: fmad = tertiary(46, fmax, 2.0, 2.0)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(6, nv),
            rel(13, nv),
            rel(26, nv),
            rel(21, nv),
            rel(21, nv),
        ],
    );
    nv += 1;
    // 28: dot = dot2(54, fmad, 2.0, 2.0, 2.0)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(7, nv),
            rel(14, nv),
            rel(27, nv),
            rel(21, nv),
            rel(21, nv),
            rel(21, nv),
        ],
    );
    nv += 1;
    // 29: u_val = fptoui dot -> i32 (CAST 3)
    bw.unabbrev(3, &[rel(28, nv), 1, 3]);
    nv += 1;
    // 30: cond = icmp ugt tid, 0 (CMP2 pred=34)
    bw.unabbrev(28, &[rel(22, nv), rel(8, nv), 34]);
    nv += 1;
    // 31: sel = select cond, u_val, 1 (VSELECT)
    bw.unabbrev(29, &[rel(29, nv), rel(9, nv), rel(30, nv)]);
    nv += 1;
    // 32: handle = createHandle(58, i8 1, 0, 0, i1 0)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(2, nv),
            rel(15, nv),
            rel(19, nv),
            rel(8, nv),
            rel(8, nv),
            rel(20, nv),
        ],
    );
    nv += 1;
    // rawBufferStore(140, handle, byte_off, 0, sel, 0, 0, 0, i8 1, 4)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(3, nv),
            rel(17, nv),
            rel(32, nv),
            rel(23, nv),
            rel(8, nv),
            rel(31, nv),
            rel(8, nv),
            rel(8, nv),
            rel(8, nv),
            rel(19, nv),
            rel(10, nv),
        ],
    );
    bw.unabbrev(10, &[]);
    bw.end_block();
    bw.end_block();

    let dxil = build_dxil_chunk(5, 6, 0, &bw.finish());
    build_dxbc_container(&[(b"DXIL", &dxil)])
}

#[test]
fn dxil_vs_6_0_and_ps_6_0_compile_to_spirv16() {
    let vs_dxbc = build_vs_6_0_cbv_dxbc();
    let ps_dxbc = build_ps_6_0_dxbc();

    let root_sig = NyrsRootSignature {
        parameters: vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![TableRange {
                kind: DescriptorKind::ConstantBufferView,
                count: 1,
            }],
        }],
        static_samplers: Vec::new(),
    };

    let cache = ShaderCache::new();
    let vs_spv = cache
        .get_or_compile_with_root(&vs_dxbc, ShaderStage::Vertex, Some(&root_sig))
        .expect("compile VS 6.0 DXIL");
    assert_eq!(vs_spv[0], SPIRV_MAGIC);
    assert_eq!(vs_spv[1], 0x0001_0600);

    let vs_spv_2 = cache
        .get_or_compile_with_root(&vs_dxbc, ShaderStage::Vertex, Some(&root_sig))
        .expect("ShaderCache hit");
    assert_eq!(cache.hits(), 1);
    assert_eq!(vs_spv, vs_spv_2);

    let ps_spv = cache
        .get_or_compile(&ps_dxbc, ShaderStage::Fragment)
        .expect("compile PS 6.0 DXIL");
    assert_eq!(ps_spv[0], SPIRV_MAGIC);
    assert_eq!(ps_spv[1], 0x0001_0600);
}

#[test]
fn dxil_cs_6_0_compute_and_alu_compile_to_spirv16() {
    let cs_dxbc = build_cs_6_0_uav_dxbc();
    let root_sig = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };

    let spv = compile_dxbc_to_spirv_with_root(&cs_dxbc, ShaderStage::Compute, Some(&root_sig))
        .expect("compile CS 6.0 DXIL");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert_eq!(spv[1], 0x0001_0600);
}

#[test]
fn dxil_resources_and_threadgroup_metadata_decoded() {
    let cs_dxbc = build_cs_6_0_uav_dxbc();
    let parsed = nyxia_d3d12::dxbc::parse_dxbc_container(&cs_dxbc).expect("parse DXBC");
    let (hdr, bc) = parse_dxil_program_header(parsed.dxil_bytes.unwrap()).expect("DXIL hdr");
    assert_eq!(hdr.stage, ShaderStage::Compute);
    assert_eq!(hdr.major, 6);
    assert_eq!(hdr.minor, 0);

    let module = parse_dxil_bitcode(hdr, bc).expect("parse DXIL bitcode");
    assert_eq!(module.thread_group, [64, 1, 1]);
    assert_eq!(module.resources.len(), 1);
    assert_eq!(module.resources[0].class, 1); // UAV
    assert_eq!(module.resources[0].register, 0);
    assert_eq!(module.resources[0].name, "out_buf");
}

#[test]
fn dxil_unsupported_intrinsic_returns_unsupported_dxil() {
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4);
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(21, &[0, 0]); // 2: void()
    bw.unabbrev(21, &[0, 0, 1]); // 3: void(i32)
    bw.end_block();
    bw.unabbrev(8, &[2, 0, 0, 0]); // 0: main
    bw.unabbrev(8, &[3, 0, 1, 0]); // 1: dx.op.unknown
    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]);
    bw.unabbrev(4, &[encode_sign_rotated(999)]); // 2: 999
    bw.end_block();
    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.unknown");
    bw.end_block();
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[1]);
    bw.unabbrev(34, &[0, 0, 3 - 1, 3 - 2]);
    bw.unabbrev(10, &[]);
    bw.end_block();
    bw.end_block();

    let dxil = build_dxil_chunk(1, 6, 0, &bw.finish());
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let err = compile_dxil_to_spirv(&dxbc, ShaderStage::Vertex, None).unwrap_err();
    assert!(
        matches!(err, ShaderBridgeError::UnsupportedDxil(_)),
        "expected UnsupportedDxil, got {err:?}"
    );
}

#[test]
fn dxil_malformed_and_truncated_inputs_never_panic() {
    assert!(matches!(
        parse_dxil_program_header(&[]),
        Err(ShaderBridgeError::Malformed(_))
    ));
    assert!(matches!(
        parse_dxil_program_header(&[0u8; 24]),
        Err(ShaderBridgeError::Malformed(_))
    ));

    let bad_bc = build_dxil_chunk(1, 6, 0, &[0x42, 0x43, 0x00, 0x00]);
    let (hdr, bc) = parse_dxil_program_header(&bad_bc).expect("hdr");
    assert!(matches!(
        parse_dxil_bitcode(hdr, bc),
        Err(ShaderBridgeError::Malformed(_))
    ));

    // Truncated subblock
    let trunc_bc = build_dxil_chunk(1, 6, 0, &[0x42, 0x43, 0xC0, 0xDE, 0x21, 0x08, 0xFF]);
    let (hdr, bc) = parse_dxil_program_header(&trunc_bc).expect("hdr");
    assert!(parse_dxil_bitcode(hdr, bc).is_err());

    // Unclosed block
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4);
    let unclosed = build_dxil_chunk(1, 6, 0, &bw.finish());
    let (hdr, bc) = parse_dxil_program_header(&unclosed).expect("hdr");
    assert!(parse_dxil_bitcode(hdr, bc).is_err());
}

#[test]
fn dxil_blockinfo_define_abbrev_distinct_md_and_branch_rejection() {
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4);

    // BLOCKINFO_BLOCK (0): SETBID=15 (METADATA_BLOCK), DEFINE_ABBREV for METADATA_DISTINCT_NODE (5)
    bw.enter_subblock(0, 4);
    bw.unabbrev(1, &[15]); // SETBID 15
    // DEFINE_ABBREV: 2 ops -> Literal(5), VBR(6)
    let cw = bw.cur_width();
    bw.write_bits(2, cw); // DEFINE_ABBREV
    bw.write_vbr(2, 5); // num_ops = 2
    bw.write_bits(1, 1); // is_literal = 1
    bw.write_vbr(5, 8); // literal 5 (METADATA_DISTINCT_NODE)
    bw.write_bits(0, 1); // is_literal = 0
    bw.write_bits(2, 3); // encoding = VBR
    bw.write_vbr(6, 5); // width = 6
    bw.end_block();

    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(21, &[0, 0]); // 2: void()
    bw.end_block();

    bw.unabbrev(8, &[2, 0, 0, 0]); // 0: main

    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // i32
    bw.unabbrev(4, &[encode_sign_rotated(0)]); // 1: i32 0
    bw.unabbrev(4, &[encode_sign_rotated(3)]); // 2: i32 3 (reg 3)
    bw.unabbrev(4, &[encode_sign_rotated(1)]); // 3: i32 1
    bw.end_block();

    // METADATA_BLOCK_ID (15) using inherited abbrev #4 (METADATA_DISTINCT_NODE = 5)
    bw.enter_subblock(15, 4);
    bw.unabbrev_str(1, &[], "cb_distinct"); // md 0
    bw.unabbrev(2, &[1, 1]); // md 1: i32 0
    bw.unabbrev(2, &[1, 2]); // md 2: i32 3
    bw.unabbrev(2, &[1, 3]); // md 3: i32 1
    // md 4: CBV entry [range_id=0, null, "cb_distinct", space=0, reg=3, count=1]
    bw.unabbrev(3, &[2, 0, 1, 2, 3, 4]);
    // md 5: distinct node [md 4] encoded via BLOCKINFO abbrev #4 (code 5)
    let md_cw = bw.cur_width();
    bw.write_bits(4, md_cw);
    bw.write_vbr(5, 6); // md ref 5 (md 4)
    bw.unabbrev(3, &[0, 0, 6, 0]); // md 6: dx.resources [null, null, md 5, null]
    bw.unabbrev_str(4, &[], "dx.resources");
    bw.unabbrev(10, &[6]);
    bw.end_block();

    // FUNCTION_BLOCK_ID (12) with valid degenerate switch (folds to br 1)
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[2]); // DECLAREBLOCKS 2
    bw.unabbrev(12, &[1, 1, 1]); // valid switch -> br 1
    bw.unabbrev(10, &[]);
    bw.end_block();

    bw.end_block();

    let dxil = build_dxil_chunk(1, 6, 0, &bw.finish());
    let (hdr, bc) = parse_dxil_program_header(&dxil).expect("hdr");
    let module = parse_dxil_bitcode(hdr, bc).expect("parse distinct metadata");
    assert_eq!(module.resources.len(), 1);
    assert_eq!(module.resources[0].class, 2); // CBV
    assert_eq!(module.resources[0].register, 3);
    assert_eq!(module.resources[0].name, "cb_distinct");

    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    compile_dxil_to_spirv(&dxbc, ShaderStage::Vertex, None).expect("valid switch compiles");

    // Unsupported historical SWITCH_INST_MAGIC (0x4B5 << 16) header still fails closed.
    let mut bw_magic = BitWriter::new();
    bw_magic.enter_subblock(8, 4);
    bw_magic.enter_subblock(17, 4);
    bw_magic.unabbrev(2, &[]);
    bw_magic.unabbrev(7, &[32]);
    bw_magic.unabbrev(21, &[0, 0]);
    bw_magic.end_block();
    bw_magic.unabbrev(8, &[2, 0, 0, 0]);
    bw_magic.enter_subblock(12, 4);
    bw_magic.unabbrev(1, &[2]);
    bw_magic.unabbrev(12, &[(0x4B5u64 << 16) | 1, 1, 1]);
    bw_magic.unabbrev(10, &[]);
    bw_magic.end_block();
    bw_magic.end_block();
    let dxbc_magic =
        build_dxbc_container(&[(b"DXIL", &build_dxil_chunk(1, 6, 0, &bw_magic.finish()))]);
    let err = compile_dxil_to_spirv(&dxbc_magic, ShaderStage::Vertex, None).unwrap_err();
    assert!(matches!(err, ShaderBridgeError::UnsupportedDxil(_)));
}

#[test]
fn real_dxc_sm6_fixtures_parse_and_compile_to_spirv() {
    use nyxia_d3d12::dxbc::parse_dxbc_container;

    let vs_bytes = include_bytes!("fixtures/tri_vs_6_0.dxil");
    let ps_bytes = include_bytes!("fixtures/tri_ps_6_0.dxil");
    let cs_bytes = include_bytes!("fixtures/fill_cs_6_0.dxil");

    let vs_root = NyrsRootSignature {
        parameters: vec![RootParamMeta::Cbv {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: vec![],
    };
    let vs_c = parse_dxbc_container(vs_bytes).expect("parse vs dxbc");
    let vs_dxil = vs_c.dxil_bytes.expect("vs DXIL chunk");
    let (vs_hdr, vs_bc) = parse_dxil_program_header(vs_dxil).expect("vs hdr");
    let _vs_mod = parse_dxil_bitcode(vs_hdr, vs_bc).expect("vs bitcode");
    let vs_spv =
        compile_dxil_to_spirv(vs_bytes, ShaderStage::Vertex, Some(&vs_root)).expect("vs spirv");
    assert_eq!(vs_spv[0], SPIRV_MAGIC);

    let ps_c = parse_dxbc_container(ps_bytes).expect("parse ps dxbc");
    let ps_dxil = ps_c.dxil_bytes.expect("ps DXIL chunk");
    let (ps_hdr, ps_bc) = parse_dxil_program_header(ps_dxil).expect("ps hdr");
    let _ps_mod = parse_dxil_bitcode(ps_hdr, ps_bc).expect("ps bitcode");
    let ps_spv = compile_dxil_to_spirv(ps_bytes, ShaderStage::Fragment, None).expect("ps spirv");
    assert_eq!(ps_spv[0], SPIRV_MAGIC);

    let cs_root = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: vec![],
    };
    let cs_c = parse_dxbc_container(cs_bytes).expect("parse cs dxbc");
    let cs_dxil = cs_c.dxil_bytes.expect("cs DXIL chunk");
    let (cs_hdr, cs_bc) = parse_dxil_program_header(cs_dxil).expect("cs hdr");
    let cs_mod = parse_dxil_bitcode(cs_hdr, cs_bc).expect("cs bitcode");
    assert_eq!(cs_mod.thread_group, [8, 8, 1]);
    let cs_spv =
        compile_dxil_to_spirv(cs_bytes, ShaderStage::Compute, Some(&cs_root)).expect("cs spirv");
    assert_eq!(cs_spv[0], SPIRV_MAGIC);
}

#[test]
fn dxil_vs_6_0_vertex_id_and_instance_id_builtins() {
    // Build a VS declaring SV_VertexID (system_value_type=6) + SV_InstanceID (system_value_type=7)
    // and assert emitted SPIR-V decorates them with BuiltIn VertexIndex (42) and InstanceIndex (43).
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4);

    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(3, &[]); // 2: f32
    bw.unabbrev(7, &[8]); // 3: i8
    bw.unabbrev(21, &[0, 0]); // 4: void()
    bw.unabbrev(21, &[0, 1, 1, 1, 1, 3, 1]); // 5: i32(i32, i32, i32, i8, i32)
    bw.unabbrev(21, &[0, 0, 1, 1, 1, 3, 2]); // 6: void(i32, i32, i32, i8, f32)
    bw.end_block();

    bw.unabbrev(8, &[4, 0, 0, 0]); // 0: main
    bw.unabbrev(8, &[5, 0, 1, 0]); // 1: dx.op.loadInput.i32
    bw.unabbrev(8, &[6, 0, 1, 0]); // 2: dx.op.storeOutput.f32

    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // i32
    bw.unabbrev(4, &[encode_sign_rotated(0)]); // 3: i32 0
    bw.unabbrev(4, &[encode_sign_rotated(1)]); // 4: i32 1
    bw.unabbrev(4, &[encode_sign_rotated(4)]); // 5: i32 4 (LOAD_INPUT)
    bw.unabbrev(4, &[encode_sign_rotated(5)]); // 6: i32 5 (STORE_OUTPUT)
    bw.unabbrev(1, &[3]); // i8
    bw.unabbrev(4, &[encode_sign_rotated(0)]); // 7: i8 0
    bw.end_block();

    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.loadInput.i32");
    bw.unabbrev_str(1, &[2], "dx.op.storeOutput.f32");
    bw.end_block();

    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[1]);
    let mut nv = 8u64;
    let rel = |target: u64, cur: u64| -> u64 { cur - target };
    // 8: vid = loadInput(4, sig=0, row=0, col=0, gs=0)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(1, nv),
            rel(5, nv),
            rel(3, nv),
            rel(3, nv),
            rel(7, nv),
            rel(3, nv),
        ],
    );
    nv += 1;
    // 9: iid = loadInput(4, sig=1, row=0, col=0, gs=0)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(1, nv),
            rel(5, nv),
            rel(4, nv),
            rel(3, nv),
            rel(7, nv),
            rel(3, nv),
        ],
    );
    nv += 1;
    // 10: sum = add vid, iid (BINOP ADD=0)
    bw.unabbrev(2, &[rel(8, nv), rel(9, nv), 0]);
    nv += 1;
    // 11: fsum = uitofp sum -> f32 (CAST 5)
    bw.unabbrev(3, &[rel(10, nv), 2, 5]);
    nv += 1;
    // storeOutput(5, sig=0, row=0, col=0, fsum)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(2, nv),
            rel(6, nv),
            rel(3, nv),
            rel(3, nv),
            rel(7, nv),
            rel(11, nv),
        ],
    );
    bw.unabbrev(10, &[]);
    bw.end_block();

    bw.end_block();

    let isgn = build_sig_chunk(&[
        ("SV_VertexID", 0, 6, 1, 0, 1),
        ("SV_InstanceID", 0, 7, 1, 1, 1),
    ]);
    let osgn = build_sig_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF)]);
    let dxil = build_dxil_chunk(1, 6, 0, &bw.finish());
    let dxbc = build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"DXIL", &dxil)]);

    let spv = compile_dxil_to_spirv(&dxbc, ShaderStage::Vertex, None)
        .expect("compile VertexID+InstanceID VS");
    assert_eq!(spv[0], SPIRV_MAGIC);

    // Scan OpDecorate (opcode 71, 4 words) for BuiltIn (11) -> VertexIndex (42) and InstanceIndex (43).
    let mut has_vertex_index = false;
    let mut has_instance_index = false;
    let mut i = 5usize;
    while i < spv.len() {
        let wc = (spv[i] >> 16) as usize;
        let op = (spv[i] & 0xFFFF) as u16;
        if op == 71 && wc == 4 && spv[i + 2] == 11 {
            if spv[i + 3] == 42 {
                has_vertex_index = true;
            } else if spv[i + 3] == 43 {
                has_instance_index = true;
            }
        }
        i += wc.max(1);
    }
    assert!(has_vertex_index, "missing BuiltIn VertexIndex (42)");
    assert!(has_instance_index, "missing BuiltIn InstanceIndex (43)");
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

fn scan_glsl_ext_opcodes(spv: &[u32]) -> Vec<u32> {
    let mut ext_ops = Vec::new();
    let mut i = 5usize;
    while i < spv.len() {
        let wc = (spv[i] >> 16) as usize;
        let op = (spv[i] & 0xFFFF) as u16;
        // OpExtInst = 12: [res_ty, res_id, set, instruction, ...]
        if op == 12 && wc >= 5 {
            ext_ops.push(spv[i + 4]);
        }
        i += wc.max(1);
    }
    ext_ops
}

fn validate_spirv_if_available(name: &str, spv: &[u32]) {
    if let Ok(status) = std::process::Command::new("spirv-val")
        .arg("--version")
        .status()
    {
        if status.success() {
            let path = std::env::temp_dir().join(format!("nyxia_{name}.spv"));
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

#[test]
fn real_dxc_sm6_branch_loop_and_branch_ps_compile_to_spirv() {
    let cs_bytes = include_bytes!("fixtures/branch_loop_cs_6_0.dxil");
    let ps_bytes = include_bytes!("fixtures/branch_ps_6_0.dxil");

    let cs_root = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: vec![],
    };
    let cs_spv = compile_dxil_to_spirv(cs_bytes, ShaderStage::Compute, Some(&cs_root))
        .expect("compile branch_loop_cs_6_0");
    assert_eq!(cs_spv[0], SPIRV_MAGIC);
    let cs_ops = scan_spv_opcodes(&cs_spv);
    assert!(cs_ops.contains(&246), "missing OpLoopMerge in CS SPIR-V");
    assert!(
        cs_ops.contains(&247),
        "missing OpSelectionMerge in CS SPIR-V"
    );
    assert!(cs_ops.contains(&245), "missing OpPhi in CS SPIR-V");
    assert!(
        cs_ops.contains(&250),
        "missing OpBranchConditional in CS SPIR-V"
    );
    assert!(cs_ops.contains(&249), "missing OpBranch in CS SPIR-V");

    let ps_spv = compile_dxil_to_spirv(ps_bytes, ShaderStage::Fragment, None)
        .expect("compile branch_ps_6_0");
    assert_eq!(ps_spv[0], SPIRV_MAGIC);
    let ps_ops = scan_spv_opcodes(&ps_spv);
    assert!(
        ps_ops.contains(&247),
        "missing OpSelectionMerge in PS SPIR-V"
    );
    assert!(ps_ops.contains(&245), "missing OpPhi in PS SPIR-V");
    assert!(
        ps_ops.contains(&250),
        "missing OpBranchConditional in PS SPIR-V"
    );

    if let Ok(status) = std::process::Command::new("spirv-val")
        .arg("--version")
        .status()
    {
        if status.success() {
            for (name, spv) in [("branch_loop_cs", &cs_spv), ("branch_ps", &ps_spv)] {
                let path = std::env::temp_dir().join(format!("nyxia_{name}.spv"));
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
}

#[test]
fn dxil_cfg_math_bitwise_and_phi_ops() {
    // Exercises BINOP udiv/sdiv/urem/srem/shl/lshr/ashr/and/or/xor,
    // CAST zext/sext i1->i32 and trunc i32->i1,
    // dx.op.unary (Cos, Sin, Exp, Frc, Log, Floor, Ceil),
    // and dx.op.binary (IMax, IMin, UMax, UMin) inside an if/else + phi CFG.
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4);

    // Types: 0:void, 1:i32, 2:f32, 3:i8, 4:i1, 5:handle
    // 6:void(), 7:i32(i32,i32) threadId, 8:handle(i32,i8,i32,i32,i1) createHandle,
    // 9:void(i32,handle,i32,i32,i32,i32,i32,i32,i8,i32) rawBufferStore.i32,
    // 10:f32(i32,f32) unary.f32, 11:i32(i32,i32,i32) binary.i32
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(3, &[]); // 2: f32
    bw.unabbrev(7, &[8]); // 3: i8
    bw.unabbrev(7, &[1]); // 4: i1
    bw.unabbrev(6, &[]); // 5: handle
    bw.unabbrev(21, &[0, 0]); // 6: void()
    bw.unabbrev(21, &[0, 1, 1, 1]); // 7: threadId
    bw.unabbrev(21, &[0, 5, 1, 3, 1, 1, 4]); // 8: createHandle
    bw.unabbrev(21, &[0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 3, 1]); // 9: rawBufferStore.i32
    bw.unabbrev(21, &[0, 2, 1, 2]); // 10: unary.f32
    bw.unabbrev(21, &[0, 1, 1, 1, 1]); // 11: binary.i32
    bw.end_block();

    bw.unabbrev(8, &[6, 0, 0, 0]); // 0: main
    bw.unabbrev(8, &[7, 0, 1, 0]); // 1: dx.op.threadId.i32
    bw.unabbrev(8, &[8, 0, 1, 0]); // 2: dx.op.createHandle
    bw.unabbrev(8, &[9, 0, 1, 0]); // 3: dx.op.rawBufferStore.i32
    bw.unabbrev(8, &[10, 0, 1, 0]); // 4: dx.op.unary.f32
    bw.unabbrev(8, &[11, 0, 1, 0]); // 5: dx.op.binary.i32

    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // i32
    bw.unabbrev(4, &[encode_sign_rotated(0)]); // 6: 0
    bw.unabbrev(4, &[encode_sign_rotated(1)]); // 7: 1
    bw.unabbrev(4, &[encode_sign_rotated(3)]); // 8: 3
    bw.unabbrev(4, &[encode_sign_rotated(12)]); // 9: 12 (COS)
    bw.unabbrev(4, &[encode_sign_rotated(13)]); // 10: 13 (SIN)
    bw.unabbrev(4, &[encode_sign_rotated(21)]); // 11: 21 (EXP)
    bw.unabbrev(4, &[encode_sign_rotated(22)]); // 12: 22 (FRC)
    bw.unabbrev(4, &[encode_sign_rotated(23)]); // 13: 23 (LOG)
    bw.unabbrev(4, &[encode_sign_rotated(27)]); // 14: 27 (FLOOR)
    bw.unabbrev(4, &[encode_sign_rotated(28)]); // 15: 28 (CEIL)
    bw.unabbrev(4, &[encode_sign_rotated(37)]); // 16: 37 (IMAX)
    bw.unabbrev(4, &[encode_sign_rotated(38)]); // 17: 38 (IMIN)
    bw.unabbrev(4, &[encode_sign_rotated(39)]); // 18: 39 (UMAX)
    bw.unabbrev(4, &[encode_sign_rotated(40)]); // 19: 40 (UMIN)
    bw.unabbrev(4, &[encode_sign_rotated(57)]); // 20: 57 (CREATE_HANDLE)
    bw.unabbrev(4, &[encode_sign_rotated(93)]); // 21: 93 (THREAD_ID)
    bw.unabbrev(4, &[encode_sign_rotated(140)]); // 22: 140 (RAW_BUFFER_STORE)
    bw.unabbrev(1, &[3]); // i8
    bw.unabbrev(4, &[encode_sign_rotated(1)]); // 23: i8 1
    bw.unabbrev(1, &[4]); // i1
    bw.unabbrev(4, &[encode_sign_rotated(0)]); // 24: i1 0
    bw.unabbrev(1, &[2]); // f32
    bw.unabbrev(6, &[u64::from(1.5f32.to_bits())]); // 25: f32 1.5
    bw.end_block();

    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.threadId.i32");
    bw.unabbrev_str(1, &[2], "dx.op.createHandle");
    bw.unabbrev_str(1, &[3], "dx.op.rawBufferStore.i32");
    bw.unabbrev_str(1, &[4], "dx.op.unary.f32");
    bw.unabbrev_str(1, &[5], "dx.op.binary.i32");
    bw.end_block();

    bw.enter_subblock(15, 4);
    bw.unabbrev_str(1, &[], "u0"); // md 0
    bw.unabbrev(2, &[1, 6]); // md 1: i32 0
    bw.unabbrev(2, &[1, 7]); // md 2: i32 1
    bw.unabbrev(3, &[1, 0, 0, 1, 1, 2]); // md 3: UAV [0, null, "u0", 0, 0, 1]
    bw.unabbrev(3, &[3]); // md 4
    bw.unabbrev(3, &[0, 4, 0, 0]); // md 5
    bw.unabbrev_str(4, &[], "dx.resources");
    bw.unabbrev(10, &[5]);
    bw.end_block();

    // FUNCTION_BLOCK_ID (12), next_val = 26
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[4]); // DECLAREBLOCKS 4
    let mut nv = 26u64;
    let rel = |target: u64, cur: u64| -> u64 { cur - target };

    // BB 0:
    // 26: tid = threadId(93, 0)
    bw.unabbrev(34, &[0, 0, rel(1, nv), rel(21, nv), rel(6, nv)]);
    nv += 1;
    // 27: ud = udiv tid, 3 (BINOP 3)
    bw.unabbrev(2, &[rel(26, nv), rel(8, nv), 3]);
    nv += 1;
    // 28: sd = sdiv tid, 3 (BINOP 4)
    bw.unabbrev(2, &[rel(26, nv), rel(8, nv), 4]);
    nv += 1;
    // 29: ur = urem ud, 3 (BINOP 5)
    bw.unabbrev(2, &[rel(27, nv), rel(8, nv), 5]);
    nv += 1;
    // 30: sr = srem sd, 3 (BINOP 6)
    bw.unabbrev(2, &[rel(28, nv), rel(8, nv), 6]);
    nv += 1;
    // 31: cond = trunc tid -> i1 (CAST 0)
    bw.unabbrev(3, &[rel(26, nv), 4, 0]);
    nv += 1;
    // br cond, BB 1, BB 2
    bw.unabbrev(11, &[1, 2, rel(31, nv)]);

    // BB 1:
    // 32: zx = zext cond -> i32 (CAST 1)
    bw.unabbrev(3, &[rel(31, nv), 1, 1]);
    nv += 1;
    // 33: sx = sext cond -> i32 (CAST 2)
    bw.unabbrev(3, &[rel(31, nv), 1, 2]);
    nv += 1;
    // 34: imax = binary(37, zx, sx)
    bw.unabbrev(
        34,
        &[0, 0, rel(5, nv), rel(16, nv), rel(32, nv), rel(33, nv)],
    );
    nv += 1;
    // 35: imin = binary(38, imax, ur)
    bw.unabbrev(
        34,
        &[0, 0, rel(5, nv), rel(17, nv), rel(34, nv), rel(29, nv)],
    );
    nv += 1;
    // br BB 3
    bw.unabbrev(11, &[3]);

    // BB 2:
    // 36: umax = binary(39, sr, 3)
    bw.unabbrev(
        34,
        &[0, 0, rel(5, nv), rel(18, nv), rel(30, nv), rel(8, nv)],
    );
    nv += 1;
    // 37: umin = binary(40, umax, 1)
    bw.unabbrev(
        34,
        &[0, 0, rel(5, nv), rel(19, nv), rel(36, nv), rel(7, nv)],
    );
    nv += 1;
    // br BB 3
    bw.unabbrev(11, &[3]);

    // BB 3:
    // 38: phi = [35, BB 1], [37, BB 2]
    bw.unabbrev(
        16,
        &[
            1,
            encode_sign_rotated((nv - 35) as i64),
            1,
            encode_sign_rotated((nv - 37) as i64),
            2,
        ],
    );
    nv += 1;
    // 39..45: unary cos, sin, exp, frc, log, floor, ceil on 1.5
    let mut prev_f = 25u64;
    for op_cid in [9u64, 10, 11, 12, 13, 14, 15] {
        bw.unabbrev(34, &[0, 0, rel(4, nv), rel(op_cid, nv), rel(prev_f, nv)]);
        prev_f = nv;
        nv += 1;
    }
    // 46: f2u = fptoui prev_f -> i32 (CAST 3)
    bw.unabbrev(3, &[rel(prev_f, nv), 1, 3]);
    nv += 1;
    // 47: final_val = add phi(38), f2u(46)
    bw.unabbrev(2, &[rel(38, nv), rel(46, nv), 0]);
    nv += 1;
    // 48: handle = createHandle(57, i8 1, 0, 0, i1 0)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(2, nv),
            rel(20, nv),
            rel(23, nv),
            rel(6, nv),
            rel(6, nv),
            rel(24, nv),
        ],
    );
    nv += 1;
    // rawBufferStore(140, handle, tid, 0, final_val, final_val, final_val, final_val, i8 1)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(3, nv),
            rel(22, nv),
            rel(48, nv),
            rel(26, nv),
            rel(6, nv),
            rel(47, nv),
            rel(47, nv),
            rel(47, nv),
            rel(47, nv),
            rel(23, nv),
        ],
    );
    bw.unabbrev(10, &[]);
    bw.end_block();
    bw.end_block();

    let dxil = build_dxil_chunk(5, 6, 0, &bw.finish());
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let root = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: vec![],
    };
    let spv = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, Some(&root))
        .expect("compile cfg+math+bitwise+phi DXIL");
    assert_eq!(spv[0], SPIRV_MAGIC);
    let ops = scan_spv_opcodes(&spv);
    assert!(ops.contains(&247), "missing OpSelectionMerge");
    assert!(ops.contains(&245), "missing OpPhi");
    assert!(ops.contains(&134), "missing OpUDiv");
    assert!(ops.contains(&135), "missing OpSDiv");
    assert!(ops.contains(&138), "missing OpUMod");
    assert!(ops.contains(&139), "missing OpSRem");
    let glsl_ops = scan_glsl_ext_opcodes(&spv);
    for expected in [14u32, 13, 29, 10, 30, 8, 9] {
        assert!(
            glsl_ops.contains(&expected),
            "missing GLSL.std.450 ext opcode {expected}, got {glsl_ops:?}"
        );
    }
    validate_spirv_if_available("dxil_cfg_math_bitwise_and_phi_ops", &spv);
}

#[test]
fn dxil_loop_sole_latch_is_sel_merge_target_validates_spirv() {
    // Regression test: a loop with a single latch that is ALSO a selection-merge
    // target (e.g. `while` loop ending in `if/else` with no trailing statements)
    // must get a distinct synthetic continue block.
    // CFG: BB0 -> BB1 (header, cond -> BB2 or BB5 exit)
    //      BB2 (if cond -> BB3 or BB4)
    //      BB3 -> BB6 (latch & sel_merge of BB2)
    //      BB4 -> BB6
    //      BB6 -> BB1 (back-edge)
    //      BB5: ret
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4);
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[1]); // 2: i1
    bw.unabbrev(21, &[0, 0]); // 3: void()
    bw.unabbrev(21, &[0, 1, 1, 1]); // 4: threadId
    bw.end_block();

    bw.unabbrev(8, &[3, 0, 0, 0]); // 0: main
    bw.unabbrev(8, &[4, 0, 1, 0]); // 1: dx.op.threadId.i32

    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // i32
    bw.unabbrev(4, &[encode_sign_rotated(0)]); // 2: 0
    bw.unabbrev(4, &[encode_sign_rotated(1)]); // 3: 1
    bw.unabbrev(4, &[encode_sign_rotated(4)]); // 4: 4
    bw.unabbrev(4, &[encode_sign_rotated(93)]); // 5: 93 (THREAD_ID)
    bw.end_block();

    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.threadId.i32");
    bw.end_block();

    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[7]); // 7 blocks: 0..6
    let mut nv = 6u64;
    let rel = |target: u64, cur: u64| -> u64 { cur - target };

    // BB 0:
    // 6: tid = threadId(93, 0)
    bw.unabbrev(34, &[0, 0, rel(1, nv), rel(5, nv), rel(2, nv)]);
    nv += 1;
    bw.unabbrev(11, &[1]); // br BB 1

    // BB 1 (loop header):
    // 7: i = phi [0, BB 0], [next_i, BB 6] -> next_i is val 11
    bw.unabbrev(
        16,
        &[
            1,
            encode_sign_rotated((nv - 2) as i64),
            0,
            encode_sign_rotated(-4), // 11 - 7 = 4 -> -4
            6,
        ],
    );
    nv += 1;
    // 8: cmp = icmp ult i(7), 4(4) (op 36)
    bw.unabbrev(28, &[rel(7, nv), rel(4, nv), 36]);
    nv += 1;
    bw.unabbrev(11, &[2, 5, rel(8, nv)]); // br cmp, BB 2, BB 5

    // BB 2:
    // 9: parity = and i(7), 1(3) (BINOP 10)
    bw.unabbrev(2, &[rel(7, nv), rel(3, nv), 10]);
    nv += 1;
    // 10: c2 = trunc parity(9) -> i1 (CAST 0)
    bw.unabbrev(3, &[rel(9, nv), 2, 0]);
    nv += 1;
    bw.unabbrev(11, &[3, 4, rel(10, nv)]); // br c2, BB 3, BB 4

    // BB 3:
    bw.unabbrev(11, &[6]); // br BB 6

    // BB 4:
    bw.unabbrev(11, &[6]); // br BB 6

    // BB 5 (exit):
    bw.unabbrev(10, &[]); // ret void

    // BB 6 (sole latch AND sel_merge target of BB 2):
    // 11: next_i = add i(7), 1(3)
    bw.unabbrev(2, &[rel(7, nv), rel(3, nv), 0]);
    bw.unabbrev(11, &[1]); // br BB 1

    bw.end_block();
    bw.end_block();

    let dxil = build_dxil_chunk(5, 6, 0, &bw.finish());
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let spv = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None)
        .expect("compile sole-latch-sel-merge loop DXIL");
    assert_eq!(spv[0], SPIRV_MAGIC);
    validate_spirv_if_available("sole_latch_sel_merge_loop", &spv);
}

#[test]
fn dxil_multi_latch_deeper_dominator_validates_spirv() {
    // Regression test: multi-latch loop where both latches (BB3, BB4) are
    // dominated by BB2 (deeper than header BB1). The synthetic continue block
    // must be emitted AFTER BB3/BB4 in RPO so it follows its immediate dominator BB2.
    // CFG: BB0 -> BB1 (header, cond -> BB2 or BB5)
    //      BB2 (cond -> BB3 or BB4)
    //      BB3 -> BB1 (latch 1)
    //      BB4 -> BB1 (latch 2)
    //      BB5: ret
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4);
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[1]); // 2: i1
    bw.unabbrev(21, &[0, 0]); // 3: void()
    bw.unabbrev(21, &[0, 1, 1, 1]); // 4: threadId
    bw.end_block();

    bw.unabbrev(8, &[3, 0, 0, 0]); // 0: main
    bw.unabbrev(8, &[4, 0, 1, 0]); // 1: dx.op.threadId.i32

    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // i32
    bw.unabbrev(4, &[encode_sign_rotated(0)]); // 2: 0
    bw.unabbrev(4, &[encode_sign_rotated(1)]); // 3: 1
    bw.unabbrev(4, &[encode_sign_rotated(2)]); // 4: 2
    bw.unabbrev(4, &[encode_sign_rotated(8)]); // 5: 8
    bw.unabbrev(4, &[encode_sign_rotated(93)]); // 6: 93 (THREAD_ID)
    bw.end_block();

    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.threadId.i32");
    bw.end_block();

    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[6]); // 6 blocks: 0..5
    let mut nv = 7u64;
    let rel = |target: u64, cur: u64| -> u64 { cur - target };

    // BB 0:
    // 7: tid = threadId(93, 0)
    bw.unabbrev(34, &[0, 0, rel(1, nv), rel(6, nv), rel(2, nv)]);
    nv += 1;
    bw.unabbrev(11, &[1]); // br BB 1

    // BB 1 (header):
    // 8: i = phi [0, BB 0], [v3(12), BB 3], [v4(13), BB 4]
    bw.unabbrev(
        16,
        &[
            1,
            encode_sign_rotated((nv - 2) as i64),
            0,
            encode_sign_rotated(-4), // 12 - 8 = 4
            3,
            encode_sign_rotated(-5), // 13 - 8 = 5
            4,
        ],
    );
    nv += 1;
    // 9: cmp = icmp ult i(8), 8(5)
    bw.unabbrev(28, &[rel(8, nv), rel(5, nv), 36]);
    nv += 1;
    bw.unabbrev(11, &[2, 5, rel(9, nv)]); // br cmp, BB 2, BB 5

    // BB 2 (deeper dominator of latches BB 3 and BB 4):
    // 10: parity = and i(8), 1(3) (BINOP 10)
    bw.unabbrev(2, &[rel(8, nv), rel(3, nv), 10]);
    nv += 1;
    // 11: c2 = trunc parity(10) -> i1
    bw.unabbrev(3, &[rel(10, nv), 2, 0]);
    nv += 1;
    bw.unabbrev(11, &[3, 4, rel(11, nv)]); // br c2, BB 3, BB 4

    // BB 3 (latch 1):
    // 12: v3 = add i(8), 1(3)
    bw.unabbrev(2, &[rel(8, nv), rel(3, nv), 0]);
    nv += 1;
    bw.unabbrev(11, &[1]); // br BB 1

    // BB 4 (latch 2):
    // 13: v4 = add i(8), 2(4)
    bw.unabbrev(2, &[rel(8, nv), rel(4, nv), 0]);
    bw.unabbrev(11, &[1]); // br BB 1

    // BB 5 (exit):
    bw.unabbrev(10, &[]); // ret void

    bw.end_block();
    bw.end_block();

    let dxil = build_dxil_chunk(5, 6, 0, &bw.finish());
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let spv = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None)
        .expect("compile multi-latch deeper-dominator loop DXIL");
    assert_eq!(spv[0], SPIRV_MAGIC);
    validate_spirv_if_available("multi_latch_deeper_dom", &spv);
}

#[test]
fn real_dxc_sm6_tex_sample_tex_rw_and_sm66_heap_compile_to_spirv() {
    let ps_bytes = include_bytes!("fixtures/tex_sample_ps_6_0.dxil");
    let ps_root = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::Sampler, 1)],
            },
        ],
        static_samplers: vec![],
    };
    let ps_spv = compile_dxil_to_spirv(ps_bytes, ShaderStage::Fragment, Some(&ps_root))
        .expect("compile tex_sample_ps_6_0");
    assert_eq!(ps_spv[0], SPIRV_MAGIC);
    let ps_ops = scan_spv_opcodes(&ps_spv);
    assert!(ps_ops.contains(&86), "missing OpSampledImage");
    assert!(ps_ops.contains(&87), "missing OpImageSampleImplicitLod");
    assert!(ps_ops.contains(&88), "missing OpImageSampleExplicitLod");
    validate_spirv_if_available("tex_sample_ps_6_0", &ps_spv);

    let rw_bytes = include_bytes!("fixtures/tex_rw_cs_6_0.dxil");
    let rw_root = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 1)],
            },
        ],
        static_samplers: vec![],
    };
    let rw_spv = compile_dxil_to_spirv(rw_bytes, ShaderStage::Compute, Some(&rw_root))
        .expect("compile tex_rw_cs_6_0");
    assert_eq!(rw_spv[0], SPIRV_MAGIC);
    let rw_ops = scan_spv_opcodes(&rw_spv);
    assert!(rw_ops.contains(&95), "missing OpImageFetch");
    assert!(rw_ops.contains(&99), "missing OpImageWrite");
    validate_spirv_if_available("tex_rw_cs_6_0", &rw_spv);

    let sm66_bytes = include_bytes!("fixtures/sm66_heap_cs_6_6.dxil");
    let sm66_root = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::ResourceHeap,
        ],
        static_samplers: vec![],
    };
    let sm66_spv = compile_dxil_to_spirv(sm66_bytes, ShaderStage::Compute, Some(&sm66_root))
        .expect("compile sm66_heap_cs_6_6");
    assert_eq!(sm66_spv[0], SPIRV_MAGIC);
    validate_spirv_if_available("sm66_heap_cs_6_6", &sm66_spv);
}

#[test]
fn real_dxc_sm6_wave_tgsm_atomic_compiles_to_valid_spirv() {
    let cs_bytes = include_bytes!("fixtures/wave_tgsm_atomic_cs_6_0.dxil");
    let root = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: vec![],
    };
    let spv = compile_dxil_to_spirv(cs_bytes, ShaderStage::Compute, Some(&root))
        .expect("compile wave_tgsm_atomic_cs_6_0");
    assert_eq!(spv[0], SPIRV_MAGIC);
    let ops = scan_spv_opcodes(&spv);
    assert!(ops.contains(&224), "missing OpControlBarrier");
    assert!(ops.contains(&234), "missing OpAtomicIAdd");
    assert!(ops.contains(&241), "missing OpAtomicOr");
    assert!(ops.contains(&349), "missing OpGroupNonUniformIAdd");
    assert!(ops.contains(&345), "missing OpGroupNonUniformShuffle");
    assert!(
        ops.contains(&338),
        "missing OpGroupNonUniformBroadcastFirst"
    );
    assert!(ops.contains(&334), "missing OpGroupNonUniformAll");
    assert!(ops.contains(&335), "missing OpGroupNonUniformAny");
    assert!(ops.contains(&360), "missing OpGroupNonUniformBitwiseOr");
    validate_spirv_if_available("wave_tgsm_atomic_cs_6_0", &spv);
}

#[derive(Clone, Copy)]
enum WaveSizeMdEncoding {
    SingleNode(i64),
    RangeNode(i64, i64, i64),
    Scalar(i64),
    EmptyNode,
}

fn build_cs_with_wave_size_dxbc(wave_prop: Option<(u32, WaveSizeMdEncoding)>) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4); // MODULE_BLOCK_ID

    // TYPE_BLOCK_ID_NEW (17): 0=void, 1=i32, 2=fn void()
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(21, &[0, 0]); // 2: void()
    bw.end_block();

    // Global function 0: main
    bw.unabbrev(8, &[2, 0, 0, 0]);

    // Global constants (val_ids 1..):
    // 1: i32 4 (numthreads tag)
    // 2: i32 64
    // 3: i32 1
    // 4: i32 0 (CST_CODE_NULL — matches real DXC encoding of zero i32)
    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // SETTYPE i32
    bw.unabbrev(4, &[encode_sign_rotated(4)]); // 1: i32 4
    bw.unabbrev(4, &[encode_sign_rotated(64)]); // 2: i32 64
    bw.unabbrev(4, &[encode_sign_rotated(1)]); // 3: i32 1
    bw.unabbrev(2, &[]); // 4: i32 0 (CST_CODE_NULL)
    if let Some((tag, enc)) = wave_prop {
        bw.unabbrev(4, &[encode_sign_rotated(i64::from(tag))]); // 5: tag
        match enc {
            WaveSizeMdEncoding::SingleNode(v) | WaveSizeMdEncoding::Scalar(v) => {
                bw.unabbrev(4, &[encode_sign_rotated(v)]); // 6: wave value
            }
            WaveSizeMdEncoding::RangeNode(min, max, pref) => {
                bw.unabbrev(4, &[encode_sign_rotated(min)]); // 6: min
                if max == 0 {
                    bw.unabbrev(2, &[]); // 7: max = CST_CODE_NULL (0)
                } else {
                    bw.unabbrev(4, &[encode_sign_rotated(max)]); // 7: max
                }
                if pref == 0 {
                    bw.unabbrev(2, &[]); // 8: pref = CST_CODE_NULL (0)
                } else {
                    bw.unabbrev(4, &[encode_sign_rotated(pref)]); // 8: pref
                }
            }
            WaveSizeMdEncoding::EmptyNode => {}
        }
    }
    bw.end_block();

    // VALUE_SYMTAB_BLOCK_ID (14)
    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.end_block();

    // METADATA_BLOCK_ID (15)
    bw.enter_subblock(15, 4);
    bw.unabbrev(2, &[1, 1]); // md 0: i32 4 (numthreads tag)
    bw.unabbrev(2, &[1, 2]); // md 1: i32 64
    bw.unabbrev(2, &[1, 3]); // md 2: i32 1
    bw.unabbrev(3, &[2, 3, 3]); // md 3: [64, 1, 1]
    let props_md = match wave_prop {
        None => {
            bw.unabbrev(3, &[1, 4]); // md 4: [tag=4, md 3]
            4u64
        }
        Some((_, WaveSizeMdEncoding::SingleNode(_))) => {
            bw.unabbrev(2, &[1, 5]); // md 4: tag
            bw.unabbrev(2, &[1, 6]); // md 5: wave_val
            bw.unabbrev(3, &[6]); // md 6: [md 5]
            bw.unabbrev(3, &[1, 4, 5, 7]); // md 7: [tag=4, md 3, tag=wave, md 6]
            7u64
        }
        Some((_, WaveSizeMdEncoding::RangeNode(_, _, _))) => {
            bw.unabbrev(2, &[1, 5]); // md 4: tag
            bw.unabbrev(2, &[1, 6]); // md 5: min
            bw.unabbrev(2, &[1, 7]); // md 6: max
            bw.unabbrev(2, &[1, 8]); // md 7: pref
            bw.unabbrev(3, &[6, 7, 8]); // md 8: [md 5, md 6, md 7]
            bw.unabbrev(3, &[1, 4, 5, 9]); // md 9: [tag=4, md 3, tag=wave, md 8]
            9u64
        }
        Some((_, WaveSizeMdEncoding::Scalar(_))) => {
            bw.unabbrev(2, &[1, 5]); // md 4: tag
            bw.unabbrev(2, &[1, 6]); // md 5: wave_val
            bw.unabbrev(3, &[1, 4, 5, 6]); // md 6: [tag=4, md 3, tag=wave, md 5]
            6u64
        }
        Some((_, WaveSizeMdEncoding::EmptyNode)) => {
            bw.unabbrev(2, &[1, 5]); // md 4: tag
            bw.unabbrev(3, &[]); // md 5: []
            bw.unabbrev(3, &[1, 4, 5, 6]); // md 6: [tag=4, md 3, tag=wave, md 5]
            6u64
        }
    };
    let ep_md = props_md + 1;
    bw.unabbrev(3, &[0, 0, 0, 0, props_md + 1]); // entryPoint [null, null, null, null, props_md]
    bw.unabbrev_str(4, &[], "dx.entryPoints");
    bw.unabbrev(10, &[ep_md]);
    bw.end_block();

    // FUNCTION_BLOCK_ID (12)
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[1]);
    bw.unabbrev(10, &[]); // ret void
    bw.end_block();
    bw.end_block();

    let dxil = build_dxil_chunk(5, 6, 8, &bw.finish());
    build_dxbc_container(&[(b"DXIL", &dxil)])
}

#[test]
fn dxil_wave_size_metadata_propagates_and_validates() {
    // Tag 23 = 64 via single-element node, SM 6.8 3-element fixed node [64, 0, 0], and scalar.
    for enc in [
        WaveSizeMdEncoding::SingleNode(64),
        WaveSizeMdEncoding::RangeNode(64, 0, 0),
        WaveSizeMdEncoding::Scalar(64),
        WaveSizeMdEncoding::RangeNode(32, 64, 64),
    ] {
        let dxbc = build_cs_with_wave_size_dxbc(Some((23, enc)));
        let parsed = nyxia_d3d12::dxbc::parse_dxbc_container(&dxbc).expect("parse DXBC");
        let (hdr, bc) = parse_dxil_program_header(parsed.dxil_bytes.unwrap()).expect("DXIL hdr");
        let module = parse_dxil_bitcode(hdr, bc).expect("parse DXIL bitcode");
        assert_eq!(module.wave_size, Some(64));

        let compiled = compile_dxbc_to_spirv_with_root_meta(&dxbc, ShaderStage::Compute, None)
            .expect("compile wave64 DXIL");
        assert_eq!(compiled.words[0], SPIRV_MAGIC);
        assert_eq!(compiled.required_subgroup_size, Some(64));
        validate_spirv_if_available("wave_size_tag23_64", &compiled.words);
    }

    // Tag 23 = 32 propagates Some(32), and ShaderCache preserves required_subgroup_size.
    let dxbc_32 = build_cs_with_wave_size_dxbc(Some((23, WaveSizeMdEncoding::SingleNode(32))));
    let cache = ShaderCache::new();
    let miss = cache
        .get_or_compile_with_root_info(&dxbc_32, ShaderStage::Compute, None)
        .expect("cache miss");
    assert!(!miss.cache_hit);
    assert_eq!(miss.required_subgroup_size, Some(32));
    let hit = cache
        .get_or_compile_with_root_info(&dxbc_32, ShaderStage::Compute, None)
        .expect("cache hit");
    assert!(hit.cache_hit);
    assert_eq!(hit.required_subgroup_size, Some(32));
    assert_eq!(cache.hits(), 1);

    // DXIL 1.6/1.7 kDxilWaveSizeTag (tag 11) = 64 / 32 also propagates cleanly.
    for expected in [32u32, 64u32] {
        let dxbc_11 = build_cs_with_wave_size_dxbc(Some((
            11,
            WaveSizeMdEncoding::SingleNode(i64::from(expected)),
        )));
        let compiled = compile_dxbc_to_spirv_with_root_meta(&dxbc_11, ShaderStage::Compute, None)
            .expect("compile tag11 wave DXIL");
        assert_eq!(compiled.required_subgroup_size, Some(expected));
    }

    // Invalid WaveSize values outside {32, 64} fail closed with ShaderBridgeError::Malformed.
    for (tag, enc) in [
        (23, WaveSizeMdEncoding::SingleNode(16)),
        (23, WaveSizeMdEncoding::RangeNode(16, 0, 0)),
        (23, WaveSizeMdEncoding::Scalar(16)),
        (23, WaveSizeMdEncoding::SingleNode(0)),
        (23, WaveSizeMdEncoding::SingleNode(128)),
        (23, WaveSizeMdEncoding::RangeNode(4, 16, 0)),
        (23, WaveSizeMdEncoding::EmptyNode),
        (11, WaveSizeMdEncoding::SingleNode(16)),
    ] {
        let bad_dxbc = build_cs_with_wave_size_dxbc(Some((tag, enc)));
        let err = compile_dxbc_to_spirv_with_root_meta(&bad_dxbc, ShaderStage::Compute, None)
            .unwrap_err();
        assert!(
            matches!(err, ShaderBridgeError::Malformed(_)),
            "expected Malformed for invalid WaveSize tag {tag}, got {err:?}"
        );
    }

    // Absence of WaveSize metadata yields None (synthetic and existing DXC fixtures).
    let no_ws_dxbc = build_cs_with_wave_size_dxbc(None);
    let compiled_none =
        compile_dxbc_to_spirv_with_root_meta(&no_ws_dxbc, ShaderStage::Compute, None)
            .expect("compile DXIL without WaveSize");
    assert_eq!(compiled_none.required_subgroup_size, None);

    let existing_cs = include_bytes!("fixtures/wave_tgsm_atomic_cs_6_0.dxil");
    let existing_root = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: vec![],
    };
    let existing_compiled = compile_dxbc_to_spirv_with_root_meta(
        existing_cs,
        ShaderStage::Compute,
        Some(&existing_root),
    )
    .expect("compile wave_tgsm_atomic_cs_6_0");
    assert_eq!(existing_compiled.required_subgroup_size, None);

    let existing_vs = include_bytes!("fixtures/tri_vs_6_0.dxil");
    let vs_root = NyrsRootSignature {
        parameters: vec![RootParamMeta::Cbv {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: vec![],
    };
    let existing_vs_compiled =
        compile_dxbc_to_spirv_with_root_meta(existing_vs, ShaderStage::Vertex, Some(&vs_root))
            .expect("compile tri_vs_6_0");
    assert_eq!(existing_vs_compiled.required_subgroup_size, None);
}

/// Collect constant push-constant struct member indices accessed via `OpAccessChain` on the
/// PushConstant `OpVariable` in a SPIR-V binary.
fn collect_push_constant_member_indices(spv: &[u32]) -> Vec<u32> {
    use std::collections::HashMap;
    let mut u32_consts: HashMap<u32, u32> = HashMap::new();
    let mut pc_vars: Vec<u32> = Vec::new();
    let mut members: Vec<u32> = Vec::new();
    let mut i = 5usize;
    while i < spv.len() {
        let word = spv[i];
        let wc = (word >> 16) as usize;
        let op = word & 0xFFFF;
        if wc == 0 || i + wc > spv.len() {
            break;
        }
        match op {
            43 if wc == 4 => {
                // OpConstant: [ty, id, val]
                u32_consts.insert(spv[i + 2], spv[i + 3]);
            }
            59 if wc >= 4 && spv[i + 3] == 9 => {
                // OpVariable with StorageClass::PushConstant (9)
                pc_vars.push(spv[i + 2]);
            }
            65 if wc >= 5 => {
                // OpAccessChain: [res_ty, res_id, base, idx0, ...]
                let base = spv[i + 3];
                if pc_vars.contains(&base) {
                    if let Some(&member_idx) = u32_consts.get(&spv[i + 4]) {
                        members.push(member_idx);
                    }
                }
            }
            _ => {}
        }
        i += wc;
    }
    members
}

#[test]
fn dxil_same_register_in_distinct_spaces_compiles_to_distinct_root_slots() {
    // Compute shader reading t0 space0 & t0 space1 and writing u0 space0 & u0 space1.
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4); // MODULE_BLOCK_ID

    // TYPE_BLOCK_ID_NEW (17):
    // 0: void, 1: i32, 2: i8, 3: i1, 4: opaque (handle),
    // 5: res_ret {i32, i32, i32, i32, i32},
    // 6: void(), 7: createHandle, 8: rawBufferLoad.i32, 9: rawBufferStore.i32
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[8]); // 2: i8
    bw.unabbrev(7, &[1]); // 3: i1
    bw.unabbrev(6, &[]); // 4: opaque (handle)
    bw.unabbrev(18, &[0, 1, 1, 1, 1, 1]); // 5: {i32, i32, i32, i32, i32}
    bw.unabbrev(21, &[0, 0]); // 6: void()
    bw.unabbrev(21, &[0, 4, 1, 2, 1, 1, 3]); // 7: createHandle
    bw.unabbrev(21, &[0, 5, 1, 4, 1, 1, 2, 1]); // 8: rawBufferLoad.i32
    bw.unabbrev(21, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 2, 1]); // 9: rawBufferStore.i32
    bw.end_block();

    // Global functions (0..=3)
    bw.unabbrev(8, &[6, 0, 0, 0]); // 0: main
    bw.unabbrev(8, &[7, 0, 1, 0]); // 1: dx.op.createHandle
    bw.unabbrev(8, &[8, 0, 1, 0]); // 2: dx.op.rawBufferLoad.i32
    bw.unabbrev(8, &[9, 0, 1, 0]); // 3: dx.op.rawBufferStore.i32

    // Global constants (4..=14)
    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // i32
    bw.unabbrev(4, &[encode_sign_rotated(0)]); // 4: i32 0
    bw.unabbrev(4, &[encode_sign_rotated(1)]); // 5: i32 1
    bw.unabbrev(4, &[encode_sign_rotated(4)]); // 6: i32 4 (align / numthreads tag)
    bw.unabbrev(4, &[encode_sign_rotated(11)]); // 7: i32 11 (RawBuffer kind)
    bw.unabbrev(4, &[encode_sign_rotated(57)]); // 8: i32 57 (CREATE_HANDLE)
    bw.unabbrev(4, &[encode_sign_rotated(139)]); // 9: i32 139 (RAW_BUFFER_LOAD)
    bw.unabbrev(4, &[encode_sign_rotated(140)]); // 10: i32 140 (RAW_BUFFER_STORE)
    bw.unabbrev(1, &[2]); // i8
    bw.unabbrev(4, &[encode_sign_rotated(0)]); // 11: i8 0 (SRV class)
    bw.unabbrev(4, &[encode_sign_rotated(1)]); // 12: i8 1 (UAV class / mask=1)
    bw.unabbrev(1, &[3]); // i1
    bw.unabbrev(4, &[encode_sign_rotated(0)]); // 13: i1 0
    bw.end_block();

    // VALUE_SYMTAB_BLOCK_ID (14)
    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.createHandle");
    bw.unabbrev_str(1, &[2], "dx.op.rawBufferLoad.i32");
    bw.unabbrev_str(1, &[3], "dx.op.rawBufferStore.i32");
    bw.end_block();

    // METADATA_BLOCK_ID (15)
    bw.enter_subblock(15, 4);
    bw.unabbrev_str(1, &[], "srv_s0"); // md 0
    bw.unabbrev_str(1, &[], "srv_s1"); // md 1
    bw.unabbrev_str(1, &[], "uav_s0"); // md 2
    bw.unabbrev_str(1, &[], "uav_s1"); // md 3
    bw.unabbrev(2, &[1, 4]); // md 4: i32 0
    bw.unabbrev(2, &[1, 5]); // md 5: i32 1
    bw.unabbrev(2, &[1, 6]); // md 6: i32 4
    bw.unabbrev(2, &[1, 7]); // md 7: i32 11 (RawBuffer)
    // Resource entry fields: [range_id, null, name, space, reg, count, kind]
    // md 8: SRV range 0 -> t0, space0
    bw.unabbrev(3, &[5, 0, 1, 5, 5, 6, 8]);
    // md 9: SRV range 1 -> t0, space1
    bw.unabbrev(3, &[6, 0, 2, 6, 5, 6, 8]);
    // md 10: UAV range 0 -> u0, space0
    bw.unabbrev(3, &[5, 0, 3, 5, 5, 6, 8]);
    // md 11: UAV range 1 -> u0, space1
    bw.unabbrev(3, &[6, 0, 4, 6, 5, 6, 8]);
    bw.unabbrev(3, &[9, 10]); // md 12: srv list [md 8, md 9]
    bw.unabbrev(3, &[11, 12]); // md 13: uav list [md 10, md 11]
    bw.unabbrev(3, &[13, 14, 0, 0]); // md 14: dx.resources [srv, uav, null, null]
    bw.unabbrev(3, &[6, 6, 6]); // md 15: [1, 1, 1]
    bw.unabbrev(3, &[7, 16]); // md 16: props [tag=4, md 15]
    bw.unabbrev(3, &[0, 0, 0, 0, 17]); // md 17: entryPoint
    bw.unabbrev_str(4, &[], "dx.resources");
    bw.unabbrev(10, &[14]);
    bw.unabbrev_str(4, &[], "dx.entryPoints");
    bw.unabbrev(10, &[17]);
    bw.end_block();

    // FUNCTION_BLOCK_ID (12), next_val = 14
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[1]);
    let mut nv = 14u64;
    let rel = |target: u64, cur: u64| -> u64 { cur - target };

    // 14: h_srv0 = createHandle(57, i8 0, range=0, idx=0, i1 0) -> t0, space0
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(1, nv),
            rel(8, nv),
            rel(11, nv),
            rel(4, nv),
            rel(4, nv),
            rel(13, nv),
        ],
    );
    nv += 1;
    // 15: h_srv1 = createHandle(57, i8 0, range=1, idx=0, i1 0) -> t0, space1
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(1, nv),
            rel(8, nv),
            rel(11, nv),
            rel(5, nv),
            rel(4, nv),
            rel(13, nv),
        ],
    );
    nv += 1;
    // 16: h_uav0 = createHandle(57, i8 1, range=0, idx=0, i1 0) -> u0, space0
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(1, nv),
            rel(8, nv),
            rel(12, nv),
            rel(4, nv),
            rel(4, nv),
            rel(13, nv),
        ],
    );
    nv += 1;
    // 17: h_uav1 = createHandle(57, i8 1, range=1, idx=0, i1 0) -> u0, space1
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(1, nv),
            rel(8, nv),
            rel(12, nv),
            rel(5, nv),
            rel(4, nv),
            rel(13, nv),
        ],
    );
    nv += 1;
    // 18: r0 = rawBufferLoad(139, h_srv0, 0, 0, mask=1, align=4)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(2, nv),
            rel(9, nv),
            rel(14, nv),
            rel(4, nv),
            rel(4, nv),
            rel(12, nv),
            rel(6, nv),
        ],
    );
    nv += 1;
    // 19: v0 = extractvalue r0, 0
    bw.unabbrev(26, &[rel(18, nv), 0]);
    nv += 1;
    // 20: r1 = rawBufferLoad(139, h_srv1, 0, 0, mask=1, align=4)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(2, nv),
            rel(9, nv),
            rel(15, nv),
            rel(4, nv),
            rel(4, nv),
            rel(12, nv),
            rel(6, nv),
        ],
    );
    nv += 1;
    // 21: v1 = extractvalue r1, 0
    bw.unabbrev(26, &[rel(20, nv), 0]);
    nv += 1;
    // rawBufferStore(140, h_uav0, 0, 0, v0, 0, 0, 0, mask=1, align=4)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(3, nv),
            rel(10, nv),
            rel(16, nv),
            rel(4, nv),
            rel(4, nv),
            rel(19, nv),
            rel(4, nv),
            rel(4, nv),
            rel(4, nv),
            rel(12, nv),
            rel(6, nv),
        ],
    );
    // rawBufferStore(140, h_uav1, 0, 0, v1, 0, 0, 0, mask=1, align=4)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(3, nv),
            rel(10, nv),
            rel(17, nv),
            rel(4, nv),
            rel(4, nv),
            rel(21, nv),
            rel(4, nv),
            rel(4, nv),
            rel(4, nv),
            rel(12, nv),
            rel(6, nv),
        ],
    );
    bw.unabbrev(10, &[]); // ret void
    bw.end_block();
    bw.end_block();

    let dxil = build_dxil_chunk(5, 6, 0, &bw.finish());
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);

    let root_sig = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 1,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 1,
            },
        ],
        static_samplers: vec![],
    };

    let spv = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, Some(&root_sig))
        .expect("compile multi-space SRV/UAV DXIL");
    assert_eq!(spv[0], SPIRV_MAGIC);
    let members = collect_push_constant_member_indices(&spv);
    assert_eq!(
        members,
        vec![0, 1, 2, 3],
        "t0 space0/space1 and u0 space0/space1 must reference distinct RootBlock members"
    );
    validate_spirv_if_available("multi_space_srv_uav_cs", &spv);

    // Omitting u0, space1 must fail rather than silently aliasing onto u0, space0.
    let missing_space1 = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 1,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ],
        static_samplers: vec![],
    };
    assert!(matches!(
        compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, Some(&missing_space1)),
        Err(ShaderBridgeError::Unsupported(_))
    ));
}

#[test]
fn dxil_same_register_texture_and_sampler_in_distinct_spaces_compile_to_distinct_slots() {
    // Fragment shader sampling (t0, space0) with (s0, space0) and (t0, space1) with (s0, space1).
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4); // MODULE_BLOCK_ID

    // TYPE_BLOCK_ID_NEW (17):
    // 0: void, 1: i32, 2: f32, 3: i8, 4: i1, 5: opaque (handle),
    // 6: res_ret {f32, f32, f32, f32, i32},
    // 7: void(), 8: createHandle, 9: sample.f32, 10: storeOutput.f32
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(3, &[]); // 2: f32
    bw.unabbrev(7, &[8]); // 3: i8
    bw.unabbrev(7, &[1]); // 4: i1
    bw.unabbrev(6, &[]); // 5: opaque
    bw.unabbrev(18, &[0, 2, 2, 2, 2, 1]); // 6: {f32, f32, f32, f32, i32}
    bw.unabbrev(21, &[0, 0]); // 7: void()
    bw.unabbrev(21, &[0, 5, 1, 3, 1, 1, 4]); // 8: createHandle
    bw.unabbrev(21, &[0, 6, 1, 5, 5, 2, 2, 2, 2, 1, 1, 1, 2]); // 9: dx.op.sample.f32
    bw.unabbrev(21, &[0, 0, 1, 1, 1, 3, 2]); // 10: dx.op.storeOutput.f32
    bw.end_block();

    // Global functions (0..=3)
    bw.unabbrev(8, &[7, 0, 0, 0]); // 0: main
    bw.unabbrev(8, &[8, 0, 1, 0]); // 1: dx.op.createHandle
    bw.unabbrev(8, &[9, 0, 1, 0]); // 2: dx.op.sample.f32
    bw.unabbrev(8, &[10, 0, 1, 0]); // 3: dx.op.storeOutput.f32

    // Global constants (4..=15)
    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // i32
    bw.unabbrev(4, &[encode_sign_rotated(0)]); // 4: i32 0
    bw.unabbrev(4, &[encode_sign_rotated(1)]); // 5: i32 1
    bw.unabbrev(4, &[encode_sign_rotated(2)]); // 6: i32 2 (Texture2D kind)
    bw.unabbrev(4, &[encode_sign_rotated(14)]); // 7: i32 14 (Sampler kind)
    bw.unabbrev(4, &[encode_sign_rotated(5)]); // 8: i32 5 (STORE_OUTPUT)
    bw.unabbrev(4, &[encode_sign_rotated(57)]); // 9: i32 57 (CREATE_HANDLE)
    bw.unabbrev(4, &[encode_sign_rotated(60)]); // 10: i32 60 (SAMPLE)
    bw.unabbrev(1, &[3]); // i8
    bw.unabbrev(4, &[encode_sign_rotated(0)]); // 11: i8 0 (SRV class / col 0)
    bw.unabbrev(4, &[encode_sign_rotated(3)]); // 12: i8 3 (Sampler class)
    bw.unabbrev(1, &[4]); // i1
    bw.unabbrev(4, &[encode_sign_rotated(0)]); // 13: i1 0
    bw.unabbrev(1, &[2]); // f32
    bw.unabbrev(6, &[u64::from(0.5f32.to_bits())]); // 14: f32 0.5
    bw.unabbrev(3, &[]); // 15: undef f32
    bw.end_block();

    // VALUE_SYMTAB_BLOCK_ID (14)
    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.createHandle");
    bw.unabbrev_str(1, &[2], "dx.op.sample.f32");
    bw.unabbrev_str(1, &[3], "dx.op.storeOutput.f32");
    bw.end_block();

    // METADATA_BLOCK_ID (15)
    bw.enter_subblock(15, 4);
    bw.unabbrev_str(1, &[], "tex_s0"); // md 0
    bw.unabbrev_str(1, &[], "tex_s1"); // md 1
    bw.unabbrev_str(1, &[], "smp_s0"); // md 2
    bw.unabbrev_str(1, &[], "smp_s1"); // md 3
    bw.unabbrev(2, &[1, 4]); // md 4: i32 0
    bw.unabbrev(2, &[1, 5]); // md 5: i32 1
    bw.unabbrev(2, &[1, 6]); // md 6: i32 2 (Texture2D)
    bw.unabbrev(2, &[1, 7]); // md 7: i32 14 (Sampler)
    // md 8: SRV range 0 -> t0, space0 (Texture2D)
    bw.unabbrev(3, &[5, 0, 1, 5, 5, 6, 7]);
    // md 9: SRV range 1 -> t0, space1 (Texture2D)
    bw.unabbrev(3, &[6, 0, 2, 6, 5, 6, 7]);
    // md 10: Sampler range 0 -> s0, space0
    bw.unabbrev(3, &[5, 0, 3, 5, 5, 6, 8]);
    // md 11: Sampler range 1 -> s0, space1
    bw.unabbrev(3, &[6, 0, 4, 6, 5, 6, 8]);
    bw.unabbrev(3, &[9, 10]); // md 12: srv list
    bw.unabbrev(3, &[11, 12]); // md 13: sampler list
    bw.unabbrev(3, &[13, 0, 0, 14]); // md 14: dx.resources [srv, null, null, sampler]
    bw.unabbrev_str(4, &[], "dx.resources");
    bw.unabbrev(10, &[14]);
    bw.end_block();

    // FUNCTION_BLOCK_ID (12), next_val = 16
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[1]);
    let mut nv = 16u64;
    let rel = |target: u64, cur: u64| -> u64 { cur - target };

    // 16: h_tex0 = createHandle(57, i8 0, range=0, idx=0, i1 0) -> t0, space0
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(1, nv),
            rel(9, nv),
            rel(11, nv),
            rel(4, nv),
            rel(4, nv),
            rel(13, nv),
        ],
    );
    nv += 1;
    // 17: h_tex1 = createHandle(57, i8 0, range=1, idx=0, i1 0) -> t0, space1
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(1, nv),
            rel(9, nv),
            rel(11, nv),
            rel(5, nv),
            rel(4, nv),
            rel(13, nv),
        ],
    );
    nv += 1;
    // 18: h_smp0 = createHandle(57, i8 3, range=0, idx=0, i1 0) -> s0, space0
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(1, nv),
            rel(9, nv),
            rel(12, nv),
            rel(4, nv),
            rel(4, nv),
            rel(13, nv),
        ],
    );
    nv += 1;
    // 19: h_smp1 = createHandle(57, i8 3, range=1, idx=0, i1 0) -> s0, space1
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(1, nv),
            rel(9, nv),
            rel(12, nv),
            rel(5, nv),
            rel(4, nv),
            rel(13, nv),
        ],
    );
    nv += 1;
    // 20: s0 = sample(60, h_tex0, h_smp0, 0.5, 0.5, undef, undef, 0, 0, 0, undef)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(2, nv),
            rel(10, nv),
            rel(16, nv),
            rel(18, nv),
            rel(14, nv),
            rel(14, nv),
            rel(15, nv),
            rel(15, nv),
            rel(4, nv),
            rel(4, nv),
            rel(4, nv),
            rel(15, nv),
        ],
    );
    nv += 1;
    // 21: c0 = extractvalue s0, 0
    bw.unabbrev(26, &[rel(20, nv), 0]);
    nv += 1;
    // 22: s1 = sample(60, h_tex1, h_smp1, 0.5, 0.5, undef, undef, 0, 0, 0, undef)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(2, nv),
            rel(10, nv),
            rel(17, nv),
            rel(19, nv),
            rel(14, nv),
            rel(14, nv),
            rel(15, nv),
            rel(15, nv),
            rel(4, nv),
            rel(4, nv),
            rel(4, nv),
            rel(15, nv),
        ],
    );
    nv += 1;
    // 23: c1 = extractvalue s1, 0
    bw.unabbrev(26, &[rel(22, nv), 0]);
    nv += 1;
    // 24: sum = fadd c0, c1 (BINOP FADD=0)
    bw.unabbrev(2, &[rel(21, nv), rel(23, nv), 0]);
    nv += 1;
    // storeOutput(5, 0, 0, i8 0, sum)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(3, nv),
            rel(8, nv),
            rel(4, nv),
            rel(4, nv),
            rel(11, nv),
            rel(24, nv),
        ],
    );
    bw.unabbrev(10, &[]); // ret void
    bw.end_block();
    bw.end_block();

    let osgn = build_sig_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let dxil = build_dxil_chunk(0, 6, 0, &bw.finish());
    let dxbc = build_dxbc_container(&[(b"OSGN", &osgn), (b"DXIL", &dxil)]);

    let root_sig = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 1,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::Sampler, 1)],
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 1,
                ranges: vec![TableRange::new(DescriptorKind::Sampler, 1)],
            },
        ],
        static_samplers: vec![],
    };

    let spv = compile_dxil_to_spirv(&dxbc, ShaderStage::Fragment, Some(&root_sig))
        .expect("compile multi-space texture+sampler DXIL");
    assert_eq!(spv[0], SPIRV_MAGIC);
    let members = collect_push_constant_member_indices(&spv);
    assert_eq!(
        members,
        vec![0, 2, 1, 3],
        "t0 space0/space1 and s0 space0/space1 must reference distinct RootBlock members"
    );
    validate_spirv_if_available("multi_space_tex_sampler_ps", &spv);

    // Omitting s0, space1 must fail rather than aliasing onto s0, space0.
    let missing_sampler_space1 = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 1,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::Sampler, 1)],
            },
        ],
        static_samplers: vec![],
    };
    assert!(matches!(
        compile_dxil_to_spirv(&dxbc, ShaderStage::Fragment, Some(&missing_sampler_space1)),
        Err(ShaderBridgeError::Unsupported(_))
    ));
}
