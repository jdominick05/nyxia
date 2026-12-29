//! Clean-room synthetic tests for the offline DXIL compatibility scanner (`dxil_scan`).

use gantry_host_api::pipeline::ShaderStage;
use nyxia_d3d12::dxbc::parse_dxbc_container;
use nyxia_d3d12::dxil::{
    DXIL_MAGIC, DxilProgramHeader, DxilResourceBinding, LLVM_BITCODE_MAGIC, parse_dxil_bitcode,
    parse_dxil_program_header,
};
use nyxia_d3d12::dxil_scan::{
    DXIL_NOBC_MAGIC, DxilScanOptions, DxilScanner, SCAN_CHUNK_BYTES, dxil_op_name,
    is_supported_dxil_opcode, synthesize_root_signature,
};
use nyxia_d3d12::root_sig::RootParamMeta;
use nyxia_d3d12::shader::ShaderBridgeError;

const ALL_SUPPORTED_DXOPS: &[u32] = &[
    4, 5, 6, 7, 12, 13, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 35, 36, 37, 38, 39, 40, 46, 51, 52,
    54, 55, 56, 57, 59, 60, 62, 66, 67, 68, 69, 78, 79, 80, 93, 94, 95, 96, 110, 111, 112, 113,
    114, 116, 117, 118, 119, 120, 121, 130, 131, 135, 136, 139, 140, 160, 216, 217, 218,
];

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn write_bits(&mut self, val: u64, width: u32) {
        for i in 0..width {
            let bit = ((val >> i) & 1) as u8;
            self.cur |= bit << self.bits;
            self.bits += 1;
            if self.bits == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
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
        while self.bits != 0 {
            self.write_bits(0, 1);
        }
        while self.bytes.len() % 4 != 0 {
            self.bytes.push(0);
        }
    }

    fn unabbrev_record(&mut self, abbrev_w: u32, code: u64, ops: &[u64]) {
        self.write_bits(3, abbrev_w);
        self.write_vbr(code, 6);
        self.write_vbr(ops.len() as u64, 6);
        for &op in ops {
            self.write_vbr(op, 6);
        }
    }

    fn enter_subblock(&mut self, abbrev_w: u32, block_id: u32, new_w: u32) -> usize {
        self.write_bits(1, abbrev_w);
        self.write_vbr(block_id as u64, 8);
        self.write_vbr(new_w as u64, 4);
        self.align_32();
        let len_pos = self.bytes.len();
        self.bytes.extend_from_slice(&0u32.to_le_bytes());
        len_pos
    }

    fn end_block(&mut self, abbrev_w: u32, len_pos: usize) {
        self.write_bits(0, abbrev_w);
        self.align_32();
        let words = ((self.bytes.len() - (len_pos + 4)) / 4) as u32;
        self.bytes[len_pos..len_pos + 4].copy_from_slice(&words.to_le_bytes());
    }

    fn finish(mut self) -> Vec<u8> {
        self.align_32();
        self.bytes
    }
}

fn encode_str_ops(prefix: &[u64], s: &str) -> Vec<u64> {
    let mut ops = prefix.to_vec();
    for &b in s.as_bytes() {
        ops.push(u64::from(b));
    }
    ops
}

fn build_dxil_chunk(kind: u16, major: u8, minor: u8, bitcode: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let prog_ver = (u32::from(kind) << 16) | (u32::from(major) << 4) | u32::from(minor);
    let total_bytes = 24 + bitcode.len();
    let size_u32 = total_bytes.div_ceil(4) as u32;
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
    let mut total = header_size;
    let mut offsets = Vec::with_capacity(chunks.len());
    for (_, data) in chunks {
        offsets.push(total as u32);
        total += 8 + data.len();
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    for (fourcc, data) in chunks {
        out.extend_from_slice(*fourcc);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
    out
}

fn build_valid_cs_dxbc() -> Vec<u8> {
    let mut w = BitWriter::new();
    w.bytes.extend_from_slice(&LLVM_BITCODE_MAGIC);
    let m = w.enter_subblock(2, 8, 4);

    let tb = w.enter_subblock(4, 17, 4);
    w.unabbrev_record(4, 1, &[3]);
    w.unabbrev_record(4, 2, &[]); // 0: void
    w.unabbrev_record(4, 21, &[0, 0]); // 1: void()
    w.unabbrev_record(4, 8, &[1]); // 2: void()*
    w.end_block(4, tb);

    w.unabbrev_record(4, 8, &[2, 0, 0]); // val 0: main

    let fb = w.enter_subblock(4, 12, 4);
    w.unabbrev_record(4, 1, &[1]);
    w.unabbrev_record(4, 10, &[]);
    w.end_block(4, fb);

    let vst = w.enter_subblock(4, 14, 4);
    w.unabbrev_record(4, 1, &encode_str_ops(&[0], "main"));
    w.end_block(4, vst);

    w.end_block(2, m);
    let dxil = build_dxil_chunk(5, 6, 0, &w.finish());
    build_dxbc_container(&[(b"DXIL", &dxil)])
}

fn build_dxil_with_unsupported_dxop(kind: u16, major: u8, minor: u8, opcode: u32) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.bytes.extend_from_slice(&LLVM_BITCODE_MAGIC);
    let m = w.enter_subblock(2, 8, 4);

    let tb = w.enter_subblock(4, 17, 4);
    w.unabbrev_record(4, 1, &[7]);
    w.unabbrev_record(4, 2, &[]); // 0: void
    w.unabbrev_record(4, 7, &[32]); // 1: i32
    w.unabbrev_record(4, 3, &[]); // 2: f32
    w.unabbrev_record(4, 21, &[0, 0]); // 3: void()
    w.unabbrev_record(4, 8, &[3]); // 4: void()*
    w.unabbrev_record(4, 21, &[0, 2, 1, 2]); // 5: f32(i32, f32)
    w.unabbrev_record(4, 8, &[5]); // 6: f32(i32, f32)*
    w.end_block(4, tb);

    w.unabbrev_record(4, 8, &[4, 0, 0]); // val 0: main
    w.unabbrev_record(4, 8, &[6, 0, 1]); // val 1: dx.op.unary.f32

    let cb = w.enter_subblock(4, 11, 4);
    w.unabbrev_record(4, 1, &[1]); // i32
    w.unabbrev_record(4, 4, &[u64::from(opcode) * 2]); // val 2: opcode
    w.unabbrev_record(4, 1, &[2]); // f32
    w.unabbrev_record(4, 6, &[0x3F80_0000]); // val 3: 1.0
    w.end_block(4, cb);

    let fb = w.enter_subblock(4, 12, 4);
    w.unabbrev_record(4, 1, &[1]);
    w.unabbrev_record(4, 34, &[0, 0, 3, 2, 1]);
    w.unabbrev_record(4, 10, &[]);
    w.end_block(4, fb);

    let vst = w.enter_subblock(4, 14, 4);
    w.unabbrev_record(4, 1, &encode_str_ops(&[0], "main"));
    w.unabbrev_record(4, 1, &encode_str_ops(&[1], "dx.op.unary.f32"));
    w.end_block(4, vst);

    w.end_block(2, m);
    let dxil = build_dxil_chunk(kind, major, minor, &w.finish());
    build_dxbc_container(&[(b"DXIL", &dxil)])
}

fn build_bitcode_with_shufflevector_and_indirectbr() -> Vec<u8> {
    let mut w = BitWriter::new();
    w.bytes.extend_from_slice(&LLVM_BITCODE_MAGIC);
    let m = w.enter_subblock(2, 8, 4);

    let tb = w.enter_subblock(4, 17, 4);
    w.unabbrev_record(4, 1, &[3]);
    w.unabbrev_record(4, 2, &[]); // 0: void
    w.unabbrev_record(4, 21, &[0, 0]); // 1: void()
    w.unabbrev_record(4, 8, &[1]); // 2: void()*
    w.end_block(4, tb);

    w.unabbrev_record(4, 8, &[2, 0, 0]);

    let fb = w.enter_subblock(4, 12, 4);
    w.unabbrev_record(4, 1, &[1]);
    w.unabbrev_record(4, 8, &[0, 0, 0]); // SHUFFLEVEC (8)
    w.unabbrev_record(4, 31, &[0]); // INDIRECTBR (31)
    w.end_block(4, fb);

    let vst = w.enter_subblock(4, 14, 4);
    w.unabbrev_record(4, 1, &encode_str_ops(&[0], "main"));
    w.end_block(4, vst);

    w.end_block(2, m);
    w.finish()
}

#[test]
fn dxop_name_map_covers_all_supported_opcodes() {
    assert_eq!(ALL_SUPPORTED_DXOPS.len(), 64);
    for &op in ALL_SUPPORTED_DXOPS {
        assert!(
            is_supported_dxil_opcode(op),
            "expected opcode {op} to be supported"
        );
        let name = dxil_op_name(op);
        assert_ne!(name, "unknown", "supported opcode {op} missing name");
    }
    assert!(!is_supported_dxil_opcode(83));
    assert_eq!(dxil_op_name(83), "derivCoarseX");
    assert!(!is_supported_dxil_opcode(181));
    assert_eq!(dxil_op_name(181), "rayQueryAbort");
    assert!(!is_supported_dxil_opcode(9999));
    assert_eq!(dxil_op_name(9999), "unknown");
}

#[test]
fn dxop_name_map_boundary_values_and_uniqueness() {
    use std::collections::HashMap;

    let spots = [
        (18u32, "hcos"),
        (20, "htan"),
        (47, "fma"),
        (53, "bfi"),
        (54, "dot2"),
        (151, "objectToWorld"),
        (158, "reportHit"),
        (160, "createHandleForLib"),
        (179, "rayQueryTraceRayInline"),
        (180, "rayQueryProceed"),
        (181, "rayQueryAbort"),
        (186, "rayQueryCandidateObjectToWorld3x4"),
        (197, "unknown"),
    ];
    for (op, expected) in spots {
        assert_eq!(dxil_op_name(op), expected, "opcode {op}");
    }

    let mut seen: HashMap<&'static str, u32> = HashMap::new();
    for op in 0..=260u32 {
        let name = dxil_op_name(op);
        if name == "unknown" {
            continue;
        }
        if let Some(prev) = seen.insert(name, op) {
            panic!("duplicate dxil_op_name {name:?} for opcodes {prev} and {op}");
        }
    }
}

#[test]
fn strict_parse_dxil_bitcode_remains_fail_closed() {
    // GS header must still fail strict header parse.
    let gs_chunk = build_dxil_chunk(2, 6, 0, &LLVM_BITCODE_MAGIC);
    let err = parse_dxil_program_header(&gs_chunk).unwrap_err();
    assert!(matches!(err, ShaderBridgeError::UnsupportedDxil(_)));

    // SHUFFLEVEC / INDIRECTBR must still fail strict bitcode parse.
    let bc = build_bitcode_with_shufflevector_and_indirectbr();
    let hdr = DxilProgramHeader {
        stage: ShaderStage::Compute,
        major: 6,
        minor: 0,
        size_in_uint32: 0,
        dxil_magic: DXIL_MAGIC,
        dxil_version: 0,
        bitcode_offset: 0,
        bitcode_size: 0,
    };
    let err = parse_dxil_bitcode(hdr, &bc).unwrap_err();
    assert!(matches!(err, ShaderBridgeError::UnsupportedDxil(_)));
}

#[test]
fn multi_defect_single_shader_reports_all_blockers_without_short_circuiting() {
    let mut w = BitWriter::new();
    w.bytes.extend_from_slice(&LLVM_BITCODE_MAGIC);
    let m = w.enter_subblock(2, 8, 4);

    let tb = w.enter_subblock(4, 17, 4);
    w.unabbrev_record(4, 1, &[9]);
    w.unabbrev_record(4, 2, &[]); // 0: void
    w.unabbrev_record(4, 7, &[32]); // 1: i32
    w.unabbrev_record(4, 3, &[]); // 2: f32
    w.unabbrev_record(4, 7, &[64]); // 3: i64
    w.unabbrev_record(4, 21, &[0, 0]); // 4: void()
    w.unabbrev_record(4, 8, &[4]); // 5: void()*
    w.unabbrev_record(4, 21, &[0, 2, 1, 2]); // 6: f32(i32, f32)
    w.unabbrev_record(4, 8, &[6]); // 7: f32(i32, f32)*
    w.unabbrev_record(4, 8, &[3]); // 8: i64*
    w.end_block(4, tb);

    // Module globals:
    // val 0: main (defined void())
    w.unabbrev_record(4, 8, &[5, 0, 0]);
    // val 1: dx.op.unary.f32 (proto)
    w.unabbrev_record(4, 8, &[7, 0, 1]);
    // val 2: xbox.unsupported_test_intrinsic (proto)
    w.unabbrev_record(4, 8, &[5, 0, 1]);
    // val 3: alias_to_main (alias to val 0)
    w.unabbrev_record(4, 9, &[5, 0]);

    let cb = w.enter_subblock(4, 11, 4);
    w.unabbrev_record(4, 1, &[1]); // i32
    w.unabbrev_record(4, 4, &[83 * 2]); // val 4: i32 83 (derivCoarseX)
    w.unabbrev_record(4, 4, &[2 * 2]); // val 5: i32 2 (non-unit alloca count)
    w.unabbrev_record(4, 1, &[2]); // f32
    w.unabbrev_record(4, 6, &[0x3F80_0000]); // val 6: f32 1.0
    w.end_block(4, cb);

    // Entry function body:
    // next_val starts at 7.
    let fb = w.enter_subblock(4, 12, 4);
    w.unabbrev_record(4, 1, &[2]); // 2 basic blocks
    // Block 0:
    // val 7: SHUFFLEVEC (8) — tests value-ID alignment for subsequent call!
    w.unabbrev_record(4, 8, &[0, 0, 0]);
    // val 8: ALLOCA (19) with non-unit count val 5 and i64* type 8 (flags=0)
    w.unabbrev_record(4, 19, &[8, 1, 5, 0]);
    // next_val is now 9!
    // val 9: call dx.op.unary.f32 (val 1, rel = 9 - 1 = 8) with args (val 4 rel 5, val 6 rel 3)
    w.unabbrev_record(4, 34, &[0, 0, 8, 5, 3]);
    // next_val is now 10!
    // call alias_to_main (val 3, rel = 10 - 3 = 7) — void call
    w.unabbrev_record(4, 34, &[0, 0, 7]);
    // call indirect using val 7 (placeholder, skipped? use val 4 const int for indirect!)
    // Actually use val 6 (f32 const) as callee => rel = 10 - 6 = 4 -> indirect/non-function
    // Better: use explicit fnty (ccinfo = 1 << 15 = 32768) pointing to type 4 (void()), callee val 4 (global const)
    w.unabbrev_record(4, 34, &[0, 1 << 15, 4, 6]);
    // Unsupported SWITCH_INST_MAGIC (0x4B5 << 16) header terminator (12) ends block 0
    w.unabbrev_record(4, 12, &[(0x4B5u64 << 16) | 1, 0, 1]);
    // Block 1:
    // INDIRECTBR terminator (31) ends block 1
    w.unabbrev_record(4, 31, &[0]);
    w.end_block(4, fb);

    let vst = w.enter_subblock(4, 14, 4);
    w.unabbrev_record(4, 1, &encode_str_ops(&[0], "main"));
    w.unabbrev_record(4, 1, &encode_str_ops(&[1], "dx.op.unary.f32"));
    w.unabbrev_record(
        4,
        1,
        &encode_str_ops(&[2], "xbox.unsupported_test_intrinsic"),
    );
    w.unabbrev_record(4, 1, &encode_str_ops(&[3], "alias_to_main"));
    w.end_block(4, vst);

    w.end_block(2, m);
    let dxil = build_dxil_chunk(5, 6, 0, &w.finish());
    let container = build_dxbc_container(&[(b"DXIL", &dxil)]);

    let mut scanner = DxilScanner::new(DxilScanOptions::default());
    scanner.scan_bytes(&container);
    let sum = scanner.finish();

    assert_eq!(sum.containers_unique, 1);
    assert_eq!(sum.compile_outcomes_unique.compiled_failed, 1);

    // Unsupported LLVM records: SHUFFLEVEC (8), ALLOCA (19), INDIRECTBR (31)
    let rec_codes: Vec<u64> = sum
        .unsupported_llvm_records
        .iter()
        .map(|r| r.record_code)
        .collect();
    assert!(rec_codes.contains(&8), "missing SHUFFLEVEC: {rec_codes:?}");
    assert!(rec_codes.contains(&19), "missing ALLOCA: {rec_codes:?}");
    assert!(rec_codes.contains(&31), "missing INDIRECTBR: {rec_codes:?}");

    // Unsupported dx.op.derivCoarseX (83) resolved AFTER SHUFFLEVEC (proves value-ID alignment!)
    assert!(
        sum.unsupported_dxops
            .iter()
            .any(|o| o.opcode == 83 && o.name == "derivCoarseX"),
        "missing derivCoarseX: {:?}",
        sum.unsupported_dxops
    );

    // External bodyless symbol, aliased call, and indirect call all reported
    assert!(
        sum.unsupported_intrinsics
            .iter()
            .any(|i| i.kind == "external_bodyless"
                && i.symbol == "xbox.unsupported_test_intrinsic"),
        "missing external_bodyless: {:?}",
        sum.unsupported_intrinsics
    );
    assert!(
        sum.unsupported_intrinsics
            .iter()
            .any(|i| i.kind == "aliased"),
        "missing aliased call: {:?}",
        sum.unsupported_intrinsics
    );
    assert!(
        sum.unsupported_intrinsics
            .iter()
            .any(|i| i.kind == "indirect"),
        "missing indirect call: {:?}",
        sum.unsupported_intrinsics
    );

    // Both SWITCH and INDIRECTBR CFG failures reported
    let cfg_reasons: Vec<&str> = sum.cfg_failures.iter().map(|c| c.reason.as_str()).collect();
    assert!(
        cfg_reasons.contains(&"switch_terminator"),
        "missing switch_terminator: {cfg_reasons:?}"
    );
    assert!(
        cfg_reasons.contains(&"indirectbr_terminator"),
        "missing indirectbr_terminator: {cfg_reasons:?}"
    );
}

#[test]
fn unsupported_shader_kinds_report_kind_and_model_and_still_audit_bitcode() {
    let cases = [
        (2u16, "GS", 6u8, 0u8),
        (3, "HS", 6, 0),
        (4, "DS", 6, 0),
        (6, "Lib", 6, 3),
        (13, "MS", 6, 5),
        (14, "AS", 6, 5),
    ];
    let mut scanner = DxilScanner::new(DxilScanOptions::default());
    for (kind, _name, major, minor) in cases {
        let c = build_dxil_with_unsupported_dxop(kind, major, minor, 83);
        scanner.scan_bytes(&c);
    }
    let sum = scanner.finish();
    assert_eq!(sum.containers_unique, cases.len() as u64);
    assert_eq!(
        sum.compile_outcomes_unique.skipped_unsupported_header,
        cases.len() as u64
    );
    for (_kind, name, major, minor) in cases {
        assert!(
            sum.shader_models
                .iter()
                .any(|m| m.kind == name && m.major == major && m.minor == minor && !m.supported),
            "missing shader model {name} {major}.{minor}: {:?}",
            sum.shader_models
        );
    }
    // Bitcode inside unsupported shader kinds was still audited!
    assert!(
        sum.unsupported_dxops
            .iter()
            .any(|o| o.opcode == 83 && o.unique == cases.len() as u64),
        "expected dxop 83 across all {} unsupported kinds: {:?}",
        cases.len(),
        sum.unsupported_dxops
    );
}

#[test]
fn cfg_audit_reports_irreducible_and_multi_exit_and_multiple_functions() {
    let mut w = BitWriter::new();
    w.bytes.extend_from_slice(&LLVM_BITCODE_MAGIC);
    let m = w.enter_subblock(2, 8, 4);

    let tb = w.enter_subblock(4, 17, 4);
    w.unabbrev_record(4, 1, &[4]);
    w.unabbrev_record(4, 2, &[]); // 0: void
    w.unabbrev_record(4, 7, &[1]); // 1: i1
    w.unabbrev_record(4, 21, &[0, 0]); // 2: void()
    w.unabbrev_record(4, 8, &[2]); // 3: void()*
    w.end_block(4, tb);

    // 3 defined functions: fn_switch (0), fn_irred (1), fn_multi_exit (2)
    w.unabbrev_record(4, 8, &[3, 0, 0]);
    w.unabbrev_record(4, 8, &[3, 0, 0]);
    w.unabbrev_record(4, 8, &[3, 0, 0]);

    let cb = w.enter_subblock(4, 11, 4);
    w.unabbrev_record(4, 1, &[1]); // i1
    w.unabbrev_record(4, 4, &[2]); // val 3: i1 true
    w.end_block(4, cb);

    // Function 0: unsupported historical SWITCH_INST_MAGIC (0x4B5 << 16) terminator
    let fb0 = w.enter_subblock(4, 12, 4);
    w.unabbrev_record(4, 1, &[1]);
    w.unabbrev_record(4, 12, &[(0x4B5u64 << 16) | 1, 0, 0]);
    w.end_block(4, fb0);

    // Function 1: 17-entry irreducible SCC exceeding MAX_IRRED_ENTRIES (16),
    // which must still fail closed as `irreducible_cfg`.
    let fb1 = w.enter_subblock(4, 12, 4);
    let n_entries: u64 = 17;
    let disp_base = 1u64;
    let entry_base = disp_base + (n_entries - 2);
    let exit_bb = entry_base + n_entries;
    w.unabbrev_record(4, 1, &[exit_bb + 1]);
    // next_val = 4, val 3 has rel = 1
    w.unabbrev_record(4, 11, &[entry_base, disp_base, 1]); // bb0: brcond true, E_0, D_1
    for i in 1..n_entries - 1 {
        let false_bb = if i + 2 == n_entries {
            entry_base + n_entries - 1
        } else {
            disp_base + i
        };
        w.unabbrev_record(4, 11, &[entry_base + i, false_bb, 1]);
    }
    for i in 0..n_entries {
        let next_e = entry_base + ((i + 1) % n_entries);
        w.unabbrev_record(4, 11, &[next_e, exit_bb, 1]);
    }
    w.unabbrev_record(4, 10, &[]); // exit_bb: ret void
    w.end_block(4, fb1);

    // Function 2: multi-exit loop with non-dominated non-leaf exit (cannot be cloned)
    // bb0 -> {bb1, bb3}; bb1 -> {bb2, bb3}; bb2 -> {bb1, bb4}; bb3 -> {bb5, bb5}; bb4: ret; bb5: ret
    let fb2 = w.enter_subblock(4, 12, 4);
    w.unabbrev_record(4, 1, &[6]);
    w.unabbrev_record(4, 11, &[1, 3, 1]); // bb0: brcond true, bb1, bb3
    w.unabbrev_record(4, 11, &[2, 3, 1]); // bb1: brcond true, bb2, bb3
    w.unabbrev_record(4, 11, &[1, 4, 1]); // bb2: brcond true, bb1, bb4
    w.unabbrev_record(4, 11, &[5, 5, 1]); // bb3: brcond true, bb5, bb5 (non-leaf)
    w.unabbrev_record(4, 10, &[]); // bb4: ret void
    w.unabbrev_record(4, 10, &[]); // bb5: ret void
    w.end_block(4, fb2);

    let vst = w.enter_subblock(4, 14, 4);
    w.unabbrev_record(4, 1, &encode_str_ops(&[0], "main"));
    w.unabbrev_record(4, 1, &encode_str_ops(&[1], "helper_irred"));
    w.unabbrev_record(4, 1, &encode_str_ops(&[2], "helper_multi_exit"));
    w.end_block(4, vst);

    w.end_block(2, m);
    let dxil = build_dxil_chunk(5, 6, 0, &w.finish());
    let container = build_dxbc_container(&[(b"DXIL", &dxil)]);

    let mut scanner = DxilScanner::new(DxilScanOptions::default());
    scanner.scan_bytes(&container);
    let sum = scanner.finish();

    let reasons: Vec<&str> = sum.cfg_failures.iter().map(|c| c.reason.as_str()).collect();
    assert!(
        reasons.contains(&"switch_terminator"),
        "missing switch_terminator: {reasons:?}"
    );
    assert!(
        reasons.contains(&"irreducible_cfg"),
        "missing irreducible_cfg: {reasons:?}"
    );
    assert!(
        reasons.contains(&"loop_without_structured_exit"),
        "missing loop_without_structured_exit: {reasons:?}"
    );
}

#[test]
fn root_sig_synthesis_and_incompatibility_detection() {
    // 1. Valid bounded CBV + SRV + UAV + Sampler + heaps -> clean synthesis
    let valid_res = vec![
        DxilResourceBinding {
            class: 2,
            range_id: 0,
            space: 0,
            register: 0,
            count: 1,
            kind: 13,
            stride: 0,
            globally_coherent: false,
            name: "cb0".into(),
        },
        DxilResourceBinding {
            class: 0,
            range_id: 0,
            space: 0,
            register: 0,
            count: 1,
            kind: 2,
            stride: 0,
            globally_coherent: false,
            name: "t0".into(),
        },
        DxilResourceBinding {
            class: 1,
            range_id: 0,
            space: 0,
            register: 0,
            count: 1,
            kind: 10,
            stride: 0,
            globally_coherent: false,
            name: "u0".into(),
        },
        DxilResourceBinding {
            class: 3,
            range_id: 0,
            space: 0,
            register: 0,
            count: 1,
            kind: 14,
            stride: 0,
            globally_coherent: false,
            name: "s0".into(),
        },
    ];
    let (rs, issues, blocked) = synthesize_root_signature(&valid_res, true, true);
    assert!(issues.is_empty(), "unexpected issues: {issues:?}");
    assert!(!blocked);
    assert_eq!(rs.parameters.len(), 6);
    assert!(matches!(rs.parameters[4], RootParamMeta::ResourceHeap));
    assert!(matches!(rs.parameters[5], RootParamMeta::SamplerHeap));

    // 2. Unbounded count == 0 and u32::MAX
    for bad_count in [0u32, u32::MAX] {
        let unbounded = vec![DxilResourceBinding {
            class: 0,
            range_id: 0,
            space: 0,
            register: 0,
            count: bad_count,
            kind: 2,
            stride: 0,
            globally_coherent: false,
            name: "bindless".into(),
        }];
        let (rs, issues, blocked) = synthesize_root_signature(&unbounded, false, false);
        assert!(blocked);
        assert!(issues.contains(&"unbounded_or_oversized_range"));
        assert!(rs.parameters.is_empty());
    }

    // 3. Register-space collision on SRV (t0 space0 and t0 space1)
    let collision = vec![
        DxilResourceBinding {
            class: 0,
            range_id: 0,
            space: 0,
            register: 0,
            count: 1,
            kind: 2,
            stride: 0,
            globally_coherent: false,
            name: "a".into(),
        },
        DxilResourceBinding {
            class: 0,
            range_id: 1,
            space: 1,
            register: 0,
            count: 1,
            kind: 2,
            stride: 0,
            globally_coherent: false,
            name: "b".into(),
        },
    ];
    let (_rs, issues, blocked) = synthesize_root_signature(&collision, false, false);
    assert!(!blocked);
    assert!(issues.contains(&"register_space_collision"));

    // 4. Root block exceeding 128 bytes (> 16 Table params of 8 bytes each)
    let many: Vec<DxilResourceBinding> = (0..17u32)
        .map(|i| DxilResourceBinding {
            class: 2,
            range_id: i,
            space: 0,
            register: i,
            count: 1,
            kind: 13,
            stride: 0,
            globally_coherent: false,
            name: format!("cb{i}"),
        })
        .collect();
    let (_rs, issues, blocked) = synthesize_root_signature(&many, false, false);
    assert!(!blocked);
    assert!(issues.contains(&"root_block_exceeds_128b"));
}

#[test]
fn dxil_valid_shader_compiles_cleanly_and_reports_zero_blockers() {
    let valid = build_valid_cs_dxbc();
    let mut scanner = DxilScanner::new(DxilScanOptions::default());
    scanner.scan_bytes(&valid);
    let sum = scanner.finish();

    assert_eq!(sum.containers_total, 1);
    assert_eq!(sum.containers_unique, 1);
    assert_eq!(sum.duplicates_skipped, 0);
    assert_eq!(sum.container_kinds.dxil, 1);
    assert_eq!(sum.compile_outcomes_unique.compiled_ok, 1);
    assert_eq!(sum.compile_outcomes_unique.compiled_failed, 0);
    assert!(sum.unsupported_dxops.is_empty());
    assert!(sum.unsupported_dxop_variants.is_empty());
    assert!(sum.unsupported_llvm_records.is_empty());
    assert!(sum.unsupported_insts.is_empty());
    assert!(sum.unsupported_intrinsics.is_empty());
    assert!(sum.cfg_failures.is_empty());
    assert!(sum.root_sig_issues.is_empty());
    assert!(sum.emit_errors.is_empty());
    assert!(sum.top_blockers.is_empty());
}

#[test]
fn carver_rejects_decoys_handles_chunk_boundary_straddle_and_deduplicates() {
    let valid = build_valid_cs_dxbc();
    let bad_op = build_dxil_with_unsupported_dxop(5, 6, 0, 83);

    // 1. Decoy magic with garbage header
    let mut stream = Vec::new();
    stream.extend_from_slice(b"DXBC\xff\xff\xff\xffgarbage_header_bytes_012345");
    // 2. Decoy magic with valid header size but OOB chunk offset
    stream.extend_from_slice(b"DXBC");
    stream.extend_from_slice(&[0u8; 16]);
    stream.extend_from_slice(&1u32.to_le_bytes());
    stream.extend_from_slice(&44u32.to_le_bytes()); // total_size
    stream.extend_from_slice(&1u32.to_le_bytes()); // chunk_count
    stream.extend_from_slice(&999u32.to_le_bytes()); // OOB offset
    stream.extend_from_slice(&[0u8; 8]);
    // 3. Decoy 'D' immediately followed 1 byte later by a real valid container (proves +1 advance)
    stream.extend_from_slice(b"D");
    stream.extend_from_slice(&valid);
    //Wait: "DDXBC" would match at index 1; use "DXBC" with fake byte at +1? Better: "DXBC" + "DXBC" won't overlap by 1,
    // use "DXB" then valid -> no decoy; instead place a fake "DXBC" whose overlapping second "DXBC" is impossible
    // since 'D','X','B','C' are distinct; so test decoy immediately followed by real container with 0 gap:
    let mut decoy_hdr = [0u8; 32];
    decoy_hdr[0..4].copy_from_slice(b"DXBC");
    decoy_hdr[24..28].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    stream.extend_from_slice(&decoy_hdr);
    stream.extend_from_slice(&valid); // duplicate of valid

    // 4. Pad so magic straddles the 4 MiB chunk boundary (starts at 4 MiB - 2)
    let target_magic_straddle = SCAN_CHUNK_BYTES - 2;
    assert!(stream.len() < target_magic_straddle);
    stream.resize(target_magic_straddle, 0xCC);
    stream.extend_from_slice(&bad_op);

    // 5. Pad so 32-byte header straddles the 8 MiB chunk boundary (starts at 8 MiB - 20)
    let target_hdr_straddle = SCAN_CHUNK_BYTES * 2 - 20;
    assert!(stream.len() < target_hdr_straddle);
    stream.resize(target_hdr_straddle, 0xDD);
    stream.extend_from_slice(&bad_op); // duplicate of bad_op

    let mut scanner = DxilScanner::new(DxilScanOptions::default());
    scanner.scan_bytes(&stream);
    let sum = scanner.finish();

    assert_eq!(sum.decoy_magic_hits, 3, "expected 3 decoys");
    assert_eq!(sum.containers_total, 4);
    assert_eq!(sum.containers_unique, 2);
    assert_eq!(sum.duplicates_skipped, 2);
    assert_eq!(sum.compile_outcomes_unique.compiled_ok, 1);
    assert_eq!(sum.compile_outcomes.compiled_ok, 2);
    assert_eq!(sum.unsupported_dxops.len(), 1);
    assert_eq!(sum.unsupported_dxops[0].unique, 1);
    assert_eq!(sum.unsupported_dxops[0].total, 2);
}

#[test]
fn carver_respects_max_containers_and_marks_truncated() {
    let mut stream = Vec::new();
    for op in [83u32, 84, 85, 86, 181] {
        stream.extend_from_slice(&build_dxil_with_unsupported_dxop(5, 6, 0, op));
    }
    let mut scanner = DxilScanner::new(DxilScanOptions {
        max_containers: Some(2),
        spirv_val_requested: false,
    });
    scanner.scan_bytes(&stream);
    let sum = scanner.finish();

    assert_eq!(sum.containers_total, 2);
    assert!(sum.truncated);
    assert_eq!(sum.max_containers, Some(2));
}

#[test]
fn carver_classifies_sm45_dxbc_and_no_shader_chunk_separately() {
    let sm45_stub = [0u8; 8];
    let sm45 = build_dxbc_container(&[(b"SHEX", &sm45_stub)]);
    let empty_sig = build_dxbc_container(&[(b"RDEF", &sm45_stub)]);
    let mut stream = Vec::new();
    stream.extend_from_slice(&sm45);
    stream.extend_from_slice(&empty_sig);

    let mut scanner = DxilScanner::new(DxilScanOptions::default());
    scanner.scan_bytes(&stream);
    let sum = scanner.finish();

    assert_eq!(sum.containers_unique, 2);
    assert_eq!(sum.container_kinds.dxil, 0);
    assert_eq!(sum.container_kinds.dxbc_sm45, 1);
    assert_eq!(sum.container_kinds.no_shader_chunk, 1);
    assert_eq!(sum.compile_outcomes_unique.malformed_bitcode, 0);
    assert_eq!(sum.compile_outcomes_unique.skipped_non_dxil, 2);
    assert!(sum.top_blockers.is_empty());
}

#[test]
fn unknown_func_record_suppresses_desynced_ir_and_cfg_blockers() {
    let mut w = BitWriter::new();
    w.bytes.extend_from_slice(&LLVM_BITCODE_MAGIC);
    let m = w.enter_subblock(2, 8, 4);

    let tb = w.enter_subblock(4, 17, 4);
    w.unabbrev_record(4, 1, &[7]);
    w.unabbrev_record(4, 2, &[]); // 0: void
    w.unabbrev_record(4, 7, &[32]); // 1: i32
    w.unabbrev_record(4, 3, &[]); // 2: f32
    w.unabbrev_record(4, 21, &[0, 0]); // 3: void()
    w.unabbrev_record(4, 8, &[3]); // 4: void()*
    w.unabbrev_record(4, 21, &[0, 2, 1, 2]); // 5: f32(i32, f32)
    w.unabbrev_record(4, 8, &[5]); // 6: f32(i32, f32)*
    w.end_block(4, tb);

    w.unabbrev_record(4, 8, &[4, 0, 0]); // val 0: main
    w.unabbrev_record(4, 8, &[6, 0, 1]); // val 1: dx.op.unary.f32

    let cb = w.enter_subblock(4, 11, 4);
    w.unabbrev_record(4, 1, &[1]);
    w.unabbrev_record(4, 4, &[83 * 2]); // val 2: opcode 83
    w.unabbrev_record(4, 1, &[2]);
    w.unabbrev_record(4, 6, &[0x3F80_0000]); // val 3: 1.0
    w.end_block(4, cb);

    let fb = w.enter_subblock(4, 12, 4);
    w.unabbrev_record(4, 1, &[1]);
    // Unknown FUNC_CODE 63 (may_desync_values = true)
    w.unabbrev_record(4, 63, &[1, 2, 3]);
    // Subsequent call & switch in the desynced function must NOT produce phantom IR/op/CFG blockers.
    w.unabbrev_record(4, 34, &[0, 0, 3, 2, 1]);
    w.unabbrev_record(4, 12, &[1, 0, 0]);
    w.end_block(4, fb);

    let vst = w.enter_subblock(4, 14, 4);
    w.unabbrev_record(4, 1, &encode_str_ops(&[0], "main"));
    w.unabbrev_record(4, 1, &encode_str_ops(&[1], "dx.op.unary.f32"));
    w.end_block(4, vst);

    w.end_block(2, m);
    let dxil = build_dxil_chunk(5, 6, 0, &w.finish());
    let container = build_dxbc_container(&[(b"DXIL", &dxil)]);

    let mut scanner = DxilScanner::new(DxilScanOptions::default());
    scanner.scan_bytes(&container);
    let sum = scanner.finish();

    assert!(
        sum.unsupported_llvm_records
            .iter()
            .any(|r| r.record_code == 63),
        "expected unknown record 63: {:?}",
        sum.unsupported_llvm_records
    );
    assert!(
        sum.unsupported_dxops.is_empty(),
        "expected desynced dx.op to be suppressed: {:?}",
        sum.unsupported_dxops
    );
    assert!(
        sum.cfg_failures.is_empty(),
        "expected desynced CFG check to be suppressed: {:?}",
        sum.cfg_failures
    );
    assert!(
        sum.unsupported_insts.is_empty(),
        "expected desynced IR issues to be suppressed: {:?}",
        sum.unsupported_insts
    );
}

#[test]
fn carver_catches_3byte_boundary_blind_spot_without_duplicates() {
    let valid = build_valid_cs_dxbc();
    let mut stream = vec![0xAAu8; SCAN_CHUNK_BYTES * 3 + 512];
    for off in [
        SCAN_CHUNK_BYTES - 34,
        SCAN_CHUNK_BYTES * 2 - 33,
        SCAN_CHUNK_BYTES * 3 - 32,
    ] {
        stream[off..off + valid.len()].copy_from_slice(&valid);
    }

    let mut scanner = DxilScanner::new(DxilScanOptions::default());
    scanner.scan_bytes(&stream);
    let sum = scanner.finish();

    assert_eq!(sum.containers_total, 3);
    assert_eq!(sum.containers_unique, 1);
    assert_eq!(sum.duplicates_skipped, 2);
    assert_eq!(sum.decoy_magic_hits, 0);
}

#[test]
fn carver_max_containers_exact_eof_is_not_truncated_and_trailing_magic_is_decoy() {
    let valid = build_valid_cs_dxbc();
    let other = build_dxil_with_unsupported_dxop(5, 6, 0, 83);
    let mut stream = Vec::new();
    stream.extend_from_slice(&valid);
    stream.extend_from_slice(&other);

    let mut scanner = DxilScanner::new(DxilScanOptions {
        max_containers: Some(2),
        spirv_val_requested: false,
    });
    scanner.scan_bytes(&stream);
    let sum = scanner.finish();
    assert_eq!(sum.containers_total, 2);
    assert!(!sum.truncated);

    // Trailing DXBC magic with < 32 bytes remaining at EOF counts as a decoy.
    let mut trailing = valid.clone();
    trailing.extend_from_slice(b"DXBC1234");
    let mut s2 = DxilScanner::new(DxilScanOptions::default());
    s2.scan_bytes(&trailing);
    let sum2 = s2.finish();
    assert_eq!(sum2.containers_total, 1);
    assert_eq!(sum2.decoy_magic_hits, 1);
}

#[test]
fn carver_rejects_remote_decoy_table_without_full_container_read() {
    use nyxia_d3d12::dxil_scan::PositionalRead;
    use std::cell::Cell;
    use std::io;

    struct SpyReader {
        data: Vec<u8>,
        max_read_req: Cell<usize>,
        total_len: u64,
    }

    impl PositionalRead for SpyReader {
        fn len(&self) -> u64 {
            self.total_len
        }

        fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
            self.max_read_req
                .set(self.max_read_req.get().max(buf.len()));
            if offset >= self.data.len() as u64 {
                buf.fill(0);
                return Ok(buf.len().min((self.total_len - offset) as usize));
            }
            let start = offset as usize;
            let avail = self.data.len() - start;
            let n = avail.min(buf.len());
            buf[..n].copy_from_slice(&self.data[start..start + n]);
            if n < buf.len() {
                let rem = (self.total_len - offset) as usize - n;
                let z = (buf.len() - n).min(rem);
                buf[n..n + z].fill(0);
                return Ok(n + z);
            }
            Ok(n)
        }
    }

    // Decoy at offset 0 claiming total_size = 16 MiB (> 4 MiB window) with 1 chunk
    // whose offset points to non-ASCII fourcc bytes.
    let mut data = vec![0u8; 64];
    data[0..4].copy_from_slice(b"DXBC");
    data[24..28].copy_from_slice(&(16u32 * 1024 * 1024).to_le_bytes());
    data[28..32].copy_from_slice(&1u32.to_le_bytes());
    data[32..36].copy_from_slice(&36u32.to_le_bytes()); // valid offset right after table
    data[36..40].copy_from_slice(&[0xFF, 0x00, 0x01, 0x02]); // non-printable fourcc!

    let spy = SpyReader {
        data,
        max_read_req: Cell::new(0),
        total_len: 16 * 1024 * 1024,
    };
    let mut scanner = DxilScanner::new(DxilScanOptions::default());
    scanner.scan_reader(&spy).unwrap();
    let sum = scanner.finish();

    assert_eq!(sum.containers_total, 0);
    assert_eq!(sum.decoy_magic_hits, 1);
    assert!(
        spy.max_read_req.get() <= SCAN_CHUNK_BYTES,
        "decoy triggered oversized read: {}",
        spy.max_read_req.get()
    );
}

#[test]
fn stripped_nobc_with_and_without_priv_classified_separately_from_malformed() {
    // Container A: PS 6.0 stripped NOBC + synthetic PRIV chunk.
    let ps_nobc_dxil = build_dxil_chunk(0, 6, 0, &DXIL_NOBC_MAGIC);
    let container_a =
        build_dxbc_container(&[(b"DXIL", &ps_nobc_dxil), (b"PRIV", b"synthetic-priv")]);

    // Container B: CS 6.0 stripped NOBC without PRIV chunk.
    let cs_nobc_dxil = build_dxil_chunk(5, 6, 0, &DXIL_NOBC_MAGIC);
    let container_b = build_dxbc_container(&[(b"DXIL", &cs_nobc_dxil)]);

    // Container C: duplicate of A.
    let container_c = container_a.clone();

    // Container D: VS 6.0 with bad bitcode magic b"NOPE".
    let vs_nope_dxil = build_dxil_chunk(1, 6, 0, b"NOPE");
    let container_d = build_dxbc_container(&[(b"DXIL", &vs_nope_dxil)]);

    // Container E: CS 6.0 with 5-byte b"NOBC\0" (must NOT match exact 4-byte NOBC).
    let cs_nobc5_dxil = build_dxil_chunk(5, 6, 0, b"NOBC\0");
    let container_e = build_dxbc_container(&[(b"DXIL", &cs_nobc5_dxil)]);

    // Container F: GS 6.0 (unsupported kind) stripped NOBC + PRIV chunk.
    let gs_nobc_dxil = build_dxil_chunk(2, 6, 0, &DXIL_NOBC_MAGIC);
    let container_f =
        build_dxbc_container(&[(b"DXIL", &gs_nobc_dxil), (b"PRIV", b"synthetic-priv")]);

    // Container G: valid CS 6.0 LLVM-DXIL container.
    let container_g = build_valid_cs_dxbc();

    // Direct container PRIV flag check.
    assert!(parse_dxbc_container(&container_a).unwrap().has_priv);
    assert!(!parse_dxbc_container(&container_b).unwrap().has_priv);

    let mut scanner = DxilScanner::new(DxilScanOptions::default());
    for c in [
        &container_a,
        &container_b,
        &container_c,
        &container_d,
        &container_e,
        &container_f,
        &container_g,
    ] {
        scanner.scan_bytes(c);
    }
    let sum = scanner.finish();

    assert_eq!(sum.containers_total, 7);
    assert_eq!(sum.containers_unique, 6);
    assert_eq!(sum.duplicates_skipped, 1);

    assert_eq!(sum.container_kinds.dxil, 6);
    assert_eq!(sum.container_kinds.dxbc_sm45, 0);
    assert_eq!(sum.container_kinds.no_shader_chunk, 0);

    let cu = &sum.compile_outcomes_unique;
    assert_eq!(cu.compiled_ok, 1);
    assert_eq!(cu.compiled_failed, 0);
    assert_eq!(cu.malformed_bitcode, 2);
    assert_eq!(cu.skipped_unsupported_header, 0);
    assert_eq!(cu.skipped_root_sig_blocked, 0);
    assert_eq!(cu.stripped_nobc, 3);
    assert_eq!(cu.stripped_nobc_with_priv, 2);
    assert_eq!(cu.skipped_non_dxil, 0);

    let ct = &sum.compile_outcomes;
    assert_eq!(ct.compiled_ok, 1);
    assert_eq!(ct.compiled_failed, 0);
    assert_eq!(ct.malformed_bitcode, 2);
    assert_eq!(ct.skipped_unsupported_header, 0);
    assert_eq!(ct.skipped_root_sig_blocked, 0);
    assert_eq!(ct.stripped_nobc, 4);
    assert_eq!(ct.stripped_nobc_with_priv, 3);
    assert_eq!(ct.skipped_non_dxil, 0);

    assert_eq!(sum.emit_errors.len(), 1);
    assert_eq!(sum.emit_errors[0].reason, "invalid LLVM bitcode magic");
    assert_eq!(sum.emit_errors[0].unique, 2);
    assert_eq!(sum.emit_errors[0].total, 2);

    assert_eq!(sum.shader_models.len(), 2);
    assert_eq!(sum.shader_models[0].kind, "CS");
    assert_eq!(sum.shader_models[0].major, 6);
    assert_eq!(sum.shader_models[0].minor, 0);
    assert!(sum.shader_models[0].supported);
    assert_eq!(sum.shader_models[0].unique, 2);
    assert_eq!(sum.shader_models[0].total, 2);
    assert_eq!(sum.shader_models[1].kind, "VS");
    assert_eq!(sum.shader_models[1].major, 6);
    assert_eq!(sum.shader_models[1].minor, 0);
    assert!(sum.shader_models[1].supported);
    assert_eq!(sum.shader_models[1].unique, 1);
    assert_eq!(sum.shader_models[1].total, 1);

    assert_eq!(sum.stripped_nobc_shader_models.len(), 3);
    assert_eq!(sum.stripped_nobc_shader_models[0].kind, "CS");
    assert_eq!(sum.stripped_nobc_shader_models[0].major, 6);
    assert_eq!(sum.stripped_nobc_shader_models[0].minor, 0);
    assert!(sum.stripped_nobc_shader_models[0].supported);
    assert_eq!(sum.stripped_nobc_shader_models[0].unique, 1);
    assert_eq!(sum.stripped_nobc_shader_models[0].total, 1);
    assert_eq!(sum.stripped_nobc_shader_models[1].kind, "GS");
    assert_eq!(sum.stripped_nobc_shader_models[1].major, 6);
    assert_eq!(sum.stripped_nobc_shader_models[1].minor, 0);
    assert!(!sum.stripped_nobc_shader_models[1].supported);
    assert_eq!(sum.stripped_nobc_shader_models[1].unique, 1);
    assert_eq!(sum.stripped_nobc_shader_models[1].total, 1);
    assert_eq!(sum.stripped_nobc_shader_models[2].kind, "PS");
    assert_eq!(sum.stripped_nobc_shader_models[2].major, 6);
    assert_eq!(sum.stripped_nobc_shader_models[2].minor, 0);
    assert!(sum.stripped_nobc_shader_models[2].supported);
    assert_eq!(sum.stripped_nobc_shader_models[2].unique, 1);
    assert_eq!(sum.stripped_nobc_shader_models[2].total, 2);

    assert_eq!(sum.top_blockers.len(), 1);
    assert_eq!(sum.top_blockers[0].category, "emit_error");
    assert_eq!(sum.top_blockers[0].key, "invalid LLVM bitcode magic");
    assert_eq!(sum.top_blockers[0].unique, 2);
    assert_eq!(sum.top_blockers[0].total, 2);

    // Truncated DXIL program header (< 24 bytes) still classifies as malformed_bitcode.
    let truncated_dxil = build_dxbc_container(&[(b"DXIL", &[0u8; 16])]);
    let mut s2 = DxilScanner::new(DxilScanOptions::default());
    s2.scan_bytes(&truncated_dxil);
    let sum2 = s2.finish();
    assert_eq!(sum2.compile_outcomes_unique.malformed_bitcode, 1);
    assert_eq!(sum2.compile_outcomes_unique.stripped_nobc, 0);
    assert_eq!(sum2.compile_outcomes_unique.stripped_nobc_with_priv, 0);
}
