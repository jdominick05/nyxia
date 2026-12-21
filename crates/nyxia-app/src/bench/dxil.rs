use nyxia_d3d12::dxbc::DXBC_MAGIC;
use nyxia_d3d12::dxil::{DXIL_MAGIC, LLVM_BITCODE_MAGIC};

struct DxilBitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
    width_stack: Vec<(u32, usize)>,
}

impl DxilBitWriter {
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

fn encode_dxil_sign_rotated(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn build_dxil_container(bitcode: &[u8]) -> Vec<u8> {
    let prog_ver = (5u32 << 16) | (6u32 << 4); // cs_6_0
    let total_bytes = 24 + bitcode.len();
    let size_u32 = total_bytes.div_ceil(4) as u32;
    let mut dxil = Vec::with_capacity(size_u32 as usize * 4);
    dxil.extend_from_slice(&prog_ver.to_le_bytes());
    dxil.extend_from_slice(&size_u32.to_le_bytes());
    dxil.extend_from_slice(&DXIL_MAGIC.to_le_bytes());
    dxil.extend_from_slice(&0x0001_0000u32.to_le_bytes());
    dxil.extend_from_slice(&16u32.to_le_bytes());
    dxil.extend_from_slice(&(bitcode.len() as u32).to_le_bytes());
    dxil.extend_from_slice(bitcode);
    while dxil.len() % 4 != 0 {
        dxil.push(0);
    }

    let header_size = 36usize; // 32 + 1 chunk * 4
    let total_container = header_size + 8 + dxil.len();
    let mut out = Vec::with_capacity(total_container);
    out.extend_from_slice(&DXBC_MAGIC);
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(total_container as u32).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(header_size as u32).to_le_bytes());
    out.extend_from_slice(b"DXIL");
    out.extend_from_slice(&(dxil.len() as u32).to_le_bytes());
    out.extend_from_slice(&dxil);
    out
}

/// Page 7 (`dxil-sm6`): Clean-room LLVM 3.7 Bitcode DXIL `cs_6_0` container
/// using `dx.op.threadId.i32`, `dx.op.createHandle`, and `dx.op.rawBufferStore.i32`.
#[must_use]
pub fn build_bench_dxil_sm6() -> Vec<u8> {
    let mut bw = DxilBitWriter::new();
    bw.enter_subblock(8, 4); // MODULE_BLOCK_ID

    // TYPE_BLOCK_ID_NEW (17)
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[8]); // 2: i8
    bw.unabbrev(7, &[1]); // 3: i1
    bw.unabbrev(6, &[]); // 4: handle
    bw.unabbrev(21, &[0, 0]); // 5: void()
    bw.unabbrev(21, &[0, 1, 1, 1]); // 6: i32(i32, i32) threadId
    bw.unabbrev(21, &[0, 4, 1, 2, 1, 1, 3]); // 7: handle(i32, i8, i32, i32, i1) createHandle
    bw.unabbrev(21, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 2, 1]); // 8: rawBufferStore.i32
    bw.end_block();

    // FUNCTION declarations (0..3)
    bw.unabbrev(8, &[5, 0, 0, 0]); // 0: main
    bw.unabbrev(8, &[6, 0, 1, 0]); // 1: dx.op.threadId.i32
    bw.unabbrev(8, &[7, 0, 1, 0]); // 2: dx.op.createHandle
    bw.unabbrev(8, &[8, 0, 1, 0]); // 3: dx.op.rawBufferStore.i32

    // CONSTANTS_BLOCK_ID (11), value IDs 4..20
    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // i32
    bw.unabbrev(4, &[encode_dxil_sign_rotated(0)]); // 4: 0
    bw.unabbrev(4, &[encode_dxil_sign_rotated(1)]); // 5: 1
    bw.unabbrev(4, &[encode_dxil_sign_rotated(2)]); // 6: 2
    bw.unabbrev(4, &[encode_dxil_sign_rotated(4)]); // 7: 4
    bw.unabbrev(4, &[encode_dxil_sign_rotated(8)]); // 8: 8
    bw.unabbrev(4, &[encode_dxil_sign_rotated(57)]); // 9: CREATE_HANDLE
    bw.unabbrev(4, &[encode_dxil_sign_rotated(93)]); // 10: THREAD_ID
    bw.unabbrev(4, &[encode_dxil_sign_rotated(140)]); // 11: RAW_BUFFER_STORE
    bw.unabbrev(4, &[encode_dxil_sign_rotated(128)]); // 12: 128
    bw.unabbrev(4, &[encode_dxil_sign_rotated(255)]); // 13: 255
    bw.unabbrev(
        4,
        &[encode_dxil_sign_rotated(i64::from(0xFF00_0000u32 as i32))],
    ); // 14: alpha mask
    bw.unabbrev(4, &[encode_dxil_sign_rotated(16)]); // 15: 16
    bw.unabbrev(4, &[encode_dxil_sign_rotated(2304)]); // 16: 48^2 radius^2
    bw.unabbrev(
        4,
        &[encode_dxil_sign_rotated(i64::from(0xFF40_C8F8u32 as i32))],
    ); // 17: gold RGBA8
    bw.unabbrev(4, &[encode_dxil_sign_rotated(7)]); // 18: 7
    bw.unabbrev(1, &[2]); // i8
    bw.unabbrev(4, &[encode_dxil_sign_rotated(1)]); // 19: i8 1 (UAV / mask=1)
    bw.unabbrev(1, &[3]); // i1
    bw.unabbrev(4, &[encode_dxil_sign_rotated(0)]); // 20: i1 0
    bw.end_block();

    // VALUE_SYMTAB_BLOCK_ID (14)
    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.threadId.i32");
    bw.unabbrev_str(1, &[2], "dx.op.createHandle");
    bw.unabbrev_str(1, &[3], "dx.op.rawBufferStore.i32");
    bw.end_block();

    // METADATA_BLOCK_ID (15)
    bw.enter_subblock(15, 4);
    bw.unabbrev_str(1, &[], "out_buf"); // md 0
    bw.unabbrev(2, &[1, 4]); // md 1: i32 0
    bw.unabbrev(2, &[1, 5]); // md 2: i32 1
    bw.unabbrev(2, &[1, 7]); // md 3: i32 4 (numThreads tag)
    bw.unabbrev(2, &[1, 8]); // md 4: i32 8
    bw.unabbrev(3, &[2, 0, 1, 2, 2, 3]); // md 5: UAV entry u0
    bw.unabbrev(3, &[6]); // md 6: uav list [md 5]
    bw.unabbrev(3, &[0, 7, 0, 0]); // md 7: dx.resources
    bw.unabbrev(3, &[5, 5, 3]); // md 8: [8, 8, 1]
    bw.unabbrev(3, &[4, 9]); // md 9: props [tag=4, md 8]
    bw.unabbrev(3, &[0, 0, 0, 0, 10]); // md 10: entryPoint
    bw.unabbrev_str(4, &[], "dx.resources");
    bw.unabbrev(10, &[7]);
    bw.unabbrev_str(4, &[], "dx.entryPoints");
    bw.unabbrev(10, &[10]);
    bw.end_block();

    // FUNCTION_BLOCK_ID (12), nv = 21
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[1]);
    let mut nv = 21u64;
    let rel = |target: u64, cur: u64| -> u64 { cur - target };

    // 21: tx = threadId(93, 0)
    bw.unabbrev(34, &[0, 0, rel(1, nv), rel(10, nv), rel(4, nv)]);
    nv += 1;
    // 22: ty = threadId(93, 1)
    bw.unabbrev(34, &[0, 0, rel(1, nv), rel(10, nv), rel(5, nv)]);
    nv += 1;
    // 23: row = ty << 8
    bw.unabbrev(2, &[rel(22, nv), rel(8, nv), 7]);
    nv += 1;
    // 24: idx = row + tx
    bw.unabbrev(2, &[rel(23, nv), rel(21, nv), 0]);
    nv += 1;
    // 25: byte_off = idx << 2
    bw.unabbrev(2, &[rel(24, nv), rel(6, nv), 7]);
    nv += 1;
    // 26: xor_v = tx ^ ty
    bw.unabbrev(2, &[rel(21, nv), rel(22, nv), 12]);
    nv += 1;
    // 27: dx = tx - 128
    bw.unabbrev(2, &[rel(21, nv), rel(12, nv), 1]);
    nv += 1;
    // 28: dy = ty - 128
    bw.unabbrev(2, &[rel(22, nv), rel(12, nv), 1]);
    nv += 1;
    // 29: dx2 = dx * dx
    bw.unabbrev(2, &[rel(27, nv), rel(27, nv), 2]);
    nv += 1;
    // 30: dy2 = dy * dy
    bw.unabbrev(2, &[rel(28, nv), rel(28, nv), 2]);
    nv += 1;
    // 31: d2 = dx2 + dy2
    bw.unabbrev(2, &[rel(29, nv), rel(30, nv), 0]);
    nv += 1;
    // 32: ring_sh = d2 >> 7 (ashr)
    bw.unabbrev(2, &[rel(31, nv), rel(18, nv), 9]);
    nv += 1;
    // 33: ring_band = ring_sh & 255
    bw.unabbrev(2, &[rel(32, nv), rel(13, nv), 10]);
    nv += 1;
    // 34: r_raw = tx + ring_band
    bw.unabbrev(2, &[rel(21, nv), rel(33, nv), 0]);
    nv += 1;
    // 35: r_sh = r_raw >> 1
    bw.unabbrev(2, &[rel(34, nv), rel(5, nv), 8]);
    nv += 1;
    // 36: r = r_sh & 255
    bw.unabbrev(2, &[rel(35, nv), rel(13, nv), 10]);
    nv += 1;
    // 37: g_raw = xor_v ^ ring_band
    bw.unabbrev(2, &[rel(26, nv), rel(33, nv), 12]);
    nv += 1;
    // 38: g = g_raw & 255
    bw.unabbrev(2, &[rel(37, nv), rel(13, nv), 10]);
    nv += 1;
    // 39: b_sub = 255 - ty
    bw.unabbrev(2, &[rel(13, nv), rel(22, nv), 1]);
    nv += 1;
    // 40: b = b_sub & 255
    bw.unabbrev(2, &[rel(39, nv), rel(13, nv), 10]);
    nv += 1;
    // 41: g_sh = g << 8
    bw.unabbrev(2, &[rel(38, nv), rel(8, nv), 7]);
    nv += 1;
    // 42: b_sh = b << 16
    bw.unabbrev(2, &[rel(40, nv), rel(15, nv), 7]);
    nv += 1;
    // 43: rg = r | g_sh
    bw.unabbrev(2, &[rel(36, nv), rel(41, nv), 11]);
    nv += 1;
    // 44: rgb = rg | b_sh
    bw.unabbrev(2, &[rel(43, nv), rel(42, nv), 11]);
    nv += 1;
    // 45: bg_rgba = rgb | 0xFF00_0000
    bw.unabbrev(2, &[rel(44, nv), rel(14, nv), 11]);
    nv += 1;
    // 46: in_circle = icmp ult d2, 2304
    bw.unabbrev(28, &[rel(31, nv), rel(16, nv), 36]);
    nv += 1;
    // 47: rgba = select in_circle, 0xFF40_C8F8, bg_rgba
    bw.unabbrev(29, &[rel(17, nv), rel(45, nv), rel(46, nv)]);
    nv += 1;
    // 48: handle = createHandle(57, i8 1, 0, 0, i1 0)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(2, nv),
            rel(9, nv),
            rel(19, nv),
            rel(4, nv),
            rel(4, nv),
            rel(20, nv),
        ],
    );
    nv += 1;
    // rawBufferStore(140, handle, byte_off, 0, rgba, 0, 0, 0, i8 1, 4)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(3, nv),
            rel(11, nv),
            rel(48, nv),
            rel(25, nv),
            rel(4, nv),
            rel(47, nv),
            rel(4, nv),
            rel(4, nv),
            rel(4, nv),
            rel(19, nv),
            rel(7, nv),
        ],
    );
    bw.unabbrev(10, &[]);
    bw.end_block();
    bw.end_block();

    build_dxil_container(&bw.finish())
}
